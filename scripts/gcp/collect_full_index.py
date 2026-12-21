"""Скачивает завершённые блоки Batch и публикует проверенный локальный FAISS."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import io
import json
from pathlib import Path
import struct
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


def _header(size, dim):
    # Две шапки IndexIDMap2/IndexFlatIP и число элементов вектора float32.
    def header(tag):
        return struct.pack("<4sIqqq?I", tag, dim, size, 1 << 20, 1 << 20, True, faiss.METRIC_INNER_PRODUCT)
    return header(b"IxM2") + header(b"IxFI") + struct.pack("<Q", size * dim)


def _check_layout(dim):
    # При несовместимом изменении формата FAISS останавливаемся до записи большого индекса.
    index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
    ids = np.arange(1, 4, dtype="<i8")
    rows = np.arange(len(ids)*dim, dtype="<f4").reshape(len(ids), dim)
    index.add_with_ids(rows, ids)
    trial = _header(len(ids), dim) + rows.tobytes() + struct.pack("<Q", len(ids)) + ids.tobytes()
    if faiss.serialize_index(index).tobytes() != trial:
        raise RuntimeError("Установленный FAISS использует несовместимый формат индекса.")


def write_flat_index(filename, manifest, pages, dim=2048):
    """Пишет точный IndexIDMap2 порциями. В памяти находится максимум одна страница."""
    _check_layout(dim)
    expected = manifest["corpus"]["chunks"]
    count = 0
    with filename.open("xb") as stream:
        stream.write(_header(expected, dim))
        for page, path in zip(manifest["pages"], pages, strict=True):
            vectors = np.load(path, mmap_mode="r", allow_pickle=False)
            if (vectors.shape != (page["count"], dim) or count != page["start"]
                    or vectors.dtype != np.dtype("<f4") or not vectors.flags.c_contiguous
                    or not np.allclose(np.einsum("ij,ij->i", vectors, vectors)**0.5, 1, atol=.02)):
                raise ValueError(f"Некорректная локальная страница {path}")
            stream.write(memoryview(vectors).cast("B"))
            count += len(vectors)
            del vectors
        if count != expected:
            raise ValueError("Неполный набор векторов.")
        stream.write(struct.pack("<Q", count))
        for start in range(1, count+1, 65536):
            stream.write(np.arange(start, min(start+65536, count+1), dtype="<i8").tobytes())
    if filename.stat().st_size != len(_header(count, dim)) + count * (4*dim + 8) + 8:
        raise ValueError("Неверная длина файла индекса.")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "bucket", "project", "destination", "snapshot", "model", "revision", "profile"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 33), default=8)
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
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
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

    if args.download_only:
        return
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        build = Path(tmp) / "index"
        build.mkdir()
        filename = build / "index.faiss"
        count = write_flat_index(filename, manifest, pages)
        metadata = {"version": 1, "unit": "chunk", "corpus_id": corpus["corpus_id"],
                    "corpus_revision": corpus["corpus_revision"], "bm25_sha256": manifest["snapshot_sha256"],
                    "documents": count, "index_sha256": digest_file(filename),
                    "encoder": {"model": args.model, "revision": args.revision, "dimensions": 2048,
                                "prefixes": ["query: ", "passage: "]}, "encoding_profile": args.profile,
                    "index": "IndexIDMap2(IndexFlatIP)", "faiss_version": version("faiss-cpu")}
        (build / "manifest.json").write_text(json.dumps(metadata, indent=2))
        build.rename(destination)


if __name__ == "__main__":
    main()
