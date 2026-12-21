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
from sentence_transformers import SentenceTransformer

MODEL = "nvidia/Nemotron-3-Embed-1B-BF16"
REVISION = "c0c9fea93ea424587517f2c59e20db9f1d6bf615"

PROFILE = "bf16-passage-token-sort-b8-s128-v2"
SHARD_SIZE = 128
BATCH_SIZE = 8


class PassageEncoder(SentenceTransformer):
    """Use token lengths for the pinned encoder's internal sort and inverse permutation."""

    _passage_lengths = None

    def _input_length(self, text):
        if self._passage_lengths is None:
            return super()._input_length(text)
        return self._passage_lengths[text]

    def encode_passages(self, rows):
        texts = ["passage: " + row["text"] for row in rows]
        lengths = self.tokenizer(texts, padding=False, truncation=True, max_length=self.max_seq_length,
                                 return_length=True)["length"]
        self._passage_lengths = dict(zip(texts, lengths, strict=True))
        try:
            return self.encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True,
                               show_progress_bar=False)
        finally:
            self._passage_lengths = None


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
    model = PassageEncoder(MODEL, revision=REVISION, device="cuda",
                           model_kwargs={"torch_dtype": torch.bfloat16})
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
