"""Скачивает завершённые блоки Batch и публикует проверенный локальный FAISS."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import io
import json
from pathlib import Path
import tempfile
import time

import faiss
from google.api_core.exceptions import RetryError
from google.cloud import storage
import numpy as np

from search_rl_env.search.local import digest_file


def read_from_gcs(operation):
    # The SDK retries transient errors for two minutes. Keep a long-lived collector
    # alive through longer outages without replaying a partially downloaded page.
    while True:
        try:
            return operation()
        except RetryError as error:
            print(f"Повтор чтения из GCS через 60 секунд: {error}", flush=True)
            time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "bucket", "project", "destination", "snapshot", "model", "revision", "profile"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_bytes())
    corpus = manifest["corpus"]
    destination = Path(args.destination)
    if destination.exists():
        raise FileExistsError(destination)
    if digest_file(Path(args.snapshot)) != manifest["snapshot_sha256"]:
        raise ValueError("Локальный корпус отличается от снимка Batch.")
    bucket = storage.Client(project=args.project).bucket(args.bucket)
    cache = destination.parent / (destination.name + ".parts")
    cache.mkdir(parents=True, exist_ok=True)
    pages = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for page in manifest["pages"]:
            digest = page["sha256"]
            prefix = f"vectors/{args.revision}/{digest}/{args.profile}"
            path = cache / f"{digest}.npy"
            pages.append(path)
            if path.exists():
                continue
            marker = bucket.blob(prefix + "/complete.json")
            while not read_from_gcs(marker.exists):
                time.sleep(45)
            if json.loads(read_from_gcs(marker.download_as_bytes)) != page:
                raise ValueError("Диапазон готового блока отличается от манифеста.")

            def fetch(start):
                obj = bucket.blob(f"{prefix}/{start:08}.npz")
                with np.load(io.BytesIO(read_from_gcs(obj.download_as_bytes)), allow_pickle=False) as data:
                    count = min(128, page["count"] - start)
                    first = page["start"] + start + 1
                    ids = np.arange(first, first + count)
                    vec = data["vectors"].astype("float32", copy=False)
                    if (not np.array_equal(data["ids"], ids) or vec.shape != (count, 2048)
                            or not np.allclose(np.linalg.norm(vec, axis=1), 1.0, atol=.02)):
                        raise ValueError(f"Некорректный блок {obj.name}")
                    return vec

            vectors = np.concatenate(list(pool.map(fetch, range(0, page["count"], 128))))
            tmp = path.with_suffix(".partial")
            with tmp.open("wb") as file:
                np.save(file, vectors, allow_pickle=False)
            tmp.replace(path)
            print(f"Downloaded {page['start'] + page['count']}/{corpus['chunks']}", flush=True)

    index = faiss.IndexIDMap2(faiss.IndexFlatIP(2048))
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        # A single append avoids holding two growing flat indexes in RAM at once.
        contiguous = np.memmap(Path(tmp) / "vectors.f32", mode="w+", dtype="float32",
                               shape=(corpus["chunks"], 2048))
        count = 0
        for page, path in zip(manifest["pages"], pages, strict=True):
            vectors = np.load(path, mmap_mode="r", allow_pickle=False)
            if vectors.shape != (page["count"], 2048) or count != page["start"]:
                raise ValueError("Нарушена последовательность локальных блоков.")
            contiguous[count:count + len(vectors)] = vectors
            count += len(vectors)
        if count != corpus["chunks"]:
            raise ValueError("Неполный набор векторов.")
        index.add_with_ids(contiguous, np.arange(1, count + 1, dtype=np.int64))
        del contiguous
        build = Path(tmp) / "index"
        build.mkdir()
        filename = build / "index.faiss"
        faiss.write_index(index, str(filename))
        metadata = {"version": 1, "unit": "chunk", "corpus_id": corpus["corpus_id"],
                    "corpus_revision": corpus["corpus_revision"], "bm25_sha256": manifest["snapshot_sha256"],
                    "documents": index.ntotal, "index_sha256": digest_file(filename),
                    "encoder": {"model": args.model, "revision": args.revision, "dimensions": 2048,
                                "prefixes": ["query: ", "passage: "]}, "encoding_profile": args.profile,
                    "index": "IndexIDMap2(IndexFlatIP)", "faiss_version": version("faiss-cpu")}
        (build / "manifest.json").write_text(json.dumps(metadata, indent=2))
        build.rename(destination)


if __name__ == "__main__":
    main()
