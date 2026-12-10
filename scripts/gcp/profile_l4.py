"""Measure one embedding workload at several batch sizes on a single L4."""

from datetime import datetime, timezone
from importlib.metadata import version
import gzip
import hashlib
import json
import os
import statistics
import subprocess
import tempfile
import time

import numpy as np
import torch
from google.api_core.exceptions import NotFound
from google.cloud import storage
from sentence_transformers import SentenceTransformer

MODEL = "nvidia/Nemotron-3-Embed-1B-BF16"
REVISION = "c0c9fea93ea424587517f2c59e20db9f1d6bf615"


def encode(model, texts, batch_size):
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                        show_progress_bar=False)


def measure(model, texts, batch_size):
    encode(model, texts[:128], batch_size)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryFile(mode="w+") as samples:
        try:
            monitor = subprocess.Popen(
                ["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu",
                 "--format=csv,noheader,nounits", "--loop-ms=250"], stdout=samples)
        except OSError:
            monitor = None
        try:
            start = time.monotonic()
            for offset in range(0, len(texts), 128):
                vectors = encode(model, texts[offset:offset + 128], batch_size)
                if len(vectors) != len(texts[offset:offset + 128]) or not np.isfinite(vectors).all():
                    raise ValueError("Invalid embeddings")
            torch.cuda.synchronize()
            seconds = time.monotonic() - start
        finally:
            survived = monitor is not None and monitor.poll() is None
            if survived:
                monitor.terminate()
            if monitor is not None:
                monitor.wait()
        samples.seek(0)
        telemetry = summarize_samples(samples, survived)
    return {"status": "ok", "seconds": seconds, "chunks_per_second": len(texts) / seconds,
            **telemetry,
            "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated()}


def summarize_samples(lines, survived):
    samples = []
    malformed = False
    for line in lines:
        try:
            value = int(line.strip())
            if not 0 <= value <= 100:
                raise ValueError
            samples.append(value)
        except ValueError:
            malformed = True
    status = "complete" if survived and not malformed else "incomplete"
    if not samples:
        status = "unavailable"
    return {"telemetry_status": status, "gpu_samples": len(samples),
            "mean_gpu_util_percent": statistics.mean(samples) if status == "complete" else None}


def completed(blob, identity):
    try:
        prior = json.loads(blob.download_as_bytes())
    except NotFound:
        return False
    if any(prior.get(key) != value for key, value in identity.items()):
        raise ValueError("Incompatible checkpoint. Start a new run.")
    return True


def main():
    bucket = storage.Client().bucket(os.environ["BUCKET"])
    digest = os.environ["INPUT_SHA256"]
    run_id = os.environ["RUN_ID"]
    attempt = {"job_id": run_id, "task_index": int(os.environ["BATCH_TASK_INDEX"]),
               "retry_attempt": int(os.environ["BATCH_TASK_RETRY_ATTEMPT"])}
    identity = {"job_id": run_id, "image_uri": os.environ["IMAGE_URI"],
                "worker_sha256": os.environ["WORKER_SHA256"], "input_sha256": digest,
                "model": MODEL, "revision": REVISION, "torch_version": torch.__version__,
                "transformers_version": version("transformers"),
                "sentence_transformers_version": version("sentence-transformers")}
    prefix = f"profiles/{run_id}/{digest}"
    manifest = {**identity, **attempt, "budget_usd": os.environ["BUDGET_USD"],
                "started_at": datetime.now(timezone.utc).isoformat()}
    attempt_path = f"{prefix}/attempts/{attempt['task_index']}-{attempt['retry_attempt']}.json"
    bucket.blob(attempt_path).upload_from_string(json.dumps(manifest), content_type="application/json",
                                                 if_generation_match=0)
    source = bucket.blob(f"inputs/{digest}.json.gz").download_as_bytes()
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError("Input digest mismatch")
    rows = json.loads(gzip.decompress(source))
    if len(rows) != 4096:
        raise ValueError("Expected 4096 calibration chunks")
    texts = ["passage: " + row["text"] for row in rows]
    model = SentenceTransformer(MODEL, revision=REVISION, device="cuda",
                                model_kwargs={"torch_dtype": torch.bfloat16})
    for batch_size in (8, 16, 32, 64):
        blob = bucket.blob(f"{prefix}/{batch_size}.json")
        if completed(blob, identity):
            continue
        try:
            result = measure(model, texts, batch_size)
        except torch.cuda.OutOfMemoryError:
            result = {"status": "out_of_memory"}
        torch.cuda.empty_cache()
        result.update(identity)
        result.update(attempt)
        result.update(batch_size=batch_size, chunks=len(texts),
                      device=torch.cuda.get_device_name(0))
        data = json.dumps(result)
        blob.upload_from_string(data, content_type="application/json", if_generation_match=0)
        print(data, flush=True)


if __name__ == "__main__":
    main()
