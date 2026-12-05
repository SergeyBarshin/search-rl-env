"""Measure one embedding workload at several batch sizes on a single L4."""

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
        monitor = subprocess.Popen(
            ["nvidia-smi", "-i", "0", "--query-gpu=utilization.gpu",
             "--format=csv,noheader,nounits", "--loop-ms=250"], stdout=samples)
        try:
            start = time.monotonic()
            for offset in range(0, len(texts), 128):
                vectors = encode(model, texts[offset:offset + 128], batch_size)
                if len(vectors) != len(texts[offset:offset + 128]) or not np.isfinite(vectors).all():
                    raise ValueError("Invalid embeddings")
            torch.cuda.synchronize()
            seconds = time.monotonic() - start
        finally:
            monitor.terminate()
            monitor.wait()
        samples.seek(0)
        utilization = [int(line.strip()) for line in samples if line.strip()]
    return {"status": "ok", "seconds": seconds, "chunks_per_second": len(texts) / seconds,
            "mean_gpu_util_percent": statistics.mean(utilization), "gpu_samples": len(utilization),
            "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated()}


def main():
    bucket = storage.Client().bucket(os.environ["BUCKET"])
    digest = os.environ["INPUT_SHA256"]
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
        blob = bucket.blob(f"profiles/{os.environ['RUN_ID']}/{digest}/{batch_size}.json")
        if blob.exists():
            continue
        try:
            result = measure(model, texts, batch_size)
        except torch.cuda.OutOfMemoryError:
            result = {"status": "out_of_memory"}
        torch.cuda.empty_cache()
        result.update(batch_size=batch_size, input_sha256=digest, chunks=len(texts),
                      model=MODEL, revision=REVISION, torch_version=torch.__version__,
                      device=torch.cuda.get_device_name(0))
        data = json.dumps(result)
        blob.upload_from_string(data, content_type="application/json", if_generation_match=0)
        print(data, flush=True)


if __name__ == "__main__":
    main()
