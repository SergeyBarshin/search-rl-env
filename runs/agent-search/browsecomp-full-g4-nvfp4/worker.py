"""Воркер Batch. Сохраняет неизменяемые порции векторов в GCS."""

import gzip
import hashlib
import io
import json
import os
import time

import numpy as np
import torch
from google.cloud import storage
from vllm import LLM

MODEL = "nvidia/Nemotron-3-Embed-1B-NVFP4"
REVISION = "f630128278eb245579d3ea022b4f659fbd614318"

PROFILE = "nvfp4-vllm025-b8-s128-v1"
SHARD_SIZE = 128
BATCH_SIZE = 8


class PassageEncoder:
    def __init__(self):
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
        self.model = LLM(model=MODEL, revision=REVISION, runner="pooling", max_model_len=8192,
                         max_num_seqs=BATCH_SIZE, gpu_memory_utilization=0.85, enforce_eager=True)

    def encode_passages(self, rows):
        outputs = self.model.embed(["passage: " + row["text"] for row in rows], use_tqdm=False)
        vectors = np.asarray([out.outputs.embedding for out in outputs], dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms) & (norms > 0)):
            raise ValueError("Invalid embedding norms")
        return vectors / norms


def read_object(bucket, digest, suffix):
    data = bucket.blob(f"inputs/{digest}.{suffix}").download_as_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Неверная контрольная сумма входа.")
    return data


def encode_page(model, bucket, digest, deadline, page=None):
    records = json.loads(gzip.decompress(read_object(bucket, digest, "json.gz")))
    if page is not None:
        ids = [row["id"] for row in records]
        if ids != list(range(page["start"] + 1, page["start"] + page["count"] + 1)):
            raise ValueError("Диапазон ID не совпадает с манифестом.")
    prefix = f"vectors/{REVISION}/{digest}/{PROFILE}"
    for start in range(0, len(records), SHARD_SIZE):
        if time.time() >= deadline:
            raise TimeoutError("Общий срок задания истёк.")
        shard = bucket.blob(f"{prefix}/{start:08}.npz")
        if shard.exists():
            continue
        rows = records[start:start + SHARD_SIZE]
        begin = time.monotonic()
        vectors = model.encode_passages(rows)
        if vectors.shape != (len(rows), 2048) or not np.isfinite(vectors).all():
            raise ValueError("Некорректный результат кодирования.")
        buffer = io.BytesIO()
        np.savez(buffer, ids=np.asarray([r["id"] for r in rows]), vectors=vectors,
                 seconds=time.monotonic() - begin)
        shard.upload_from_string(buffer.getvalue(), if_generation_match=0, checksum="auto")
        print(f"Committed {start + len(rows)}/{len(records)}", flush=True)


def main():
    bucket = storage.Client().bucket(os.environ["CHECKPOINT_BUCKET"])
    manifest_sha = os.environ.get("INPUT_MANIFEST_SHA256")
    deadline = float(os.environ.get("STOP_AT_EPOCH", "inf"))
    if time.time() >= deadline:
        raise TimeoutError("Общий срок задания истёк.")
    model = PassageEncoder()
    if not manifest_sha:
        encode_page(model, bucket, os.environ["INPUT_SHA256"], deadline)
        return
    manifest = json.loads(read_object(bucket, manifest_sha, "manifest.json"))
    for page in manifest["pages"]:
        prefix = f"vectors/{REVISION}/{page['sha256']}/{PROFILE}"
        marker = bucket.blob(f"{prefix}/complete.json")
        if marker.exists():
            continue
        encode_page(model, bucket, page["sha256"], deadline, page)
        marker.upload_from_string(json.dumps(page), if_generation_match=0)
        print(f"Completed corpus rows {page['start'] + 1}–{page['start'] + page['count']}", flush=True)


if __name__ == "__main__":
    main()
