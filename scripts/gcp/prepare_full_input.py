"""Потоковая выгрузка снимка в неизменяемые входные блоки Cloud Batch."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

from google.api_core.exceptions import PreconditionFailed
from google.cloud import storage

from search_rl_env.search.agent_search import LocalAgentSearch


def put(bucket, data, kind):
    digest = hashlib.sha256(data).hexdigest()
    blob = bucket.blob(f"inputs/{digest}.{kind}")
    try:
        blob.upload_from_string(data, if_generation_match=0, checksum="auto")
    except PreconditionFailed:
        if hashlib.sha256(blob.download_as_bytes()).hexdigest() != digest:
            raise ValueError(f"Corrupt immutable object: {blob.name}")
    return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "bucket", "snapshot", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    args = parser.parse_args()
    store = LocalAgentSearch(args.snapshot)
    bucket = storage.Client(project=args.project).bucket(args.bucket)
    total = store.manifest["chunks"]
    page = 8192

    def upload(start):
        records = store.embedding_rows(start, page)
        rows = []
        for expected, (identifier, title, text) in enumerate(records, start + 1):
            if identifier != expected:
                raise ValueError("Non-contiguous snapshot IDs")
            rows.append({"id": identifier, "text": f"{title}\n{text}" if title else text})
        if len(rows) != min(page, total - start):
            raise ValueError("Unexpected input size")
        data = gzip.compress(json.dumps(rows, ensure_ascii=False).encode(), compresslevel=1, mtime=0)
        return {"start": start, "count": len(rows), "sha256": put(bucket, data, "json.gz")}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pages = []
        for item in pool.map(upload, range(0, total, page)):
            pages.append(item)
            if len(pages) % 25 == 0:
                print(f"Uploaded {len(pages)} input blocks", flush=True)
    manifest = {"snapshot_sha256": store.snapshot_digest, "corpus": store.manifest, "pages": pages}
    store.assert_snapshot()
    data = json.dumps(manifest, separators=(",", ":")).encode()
    digest = put(bucket, data, "manifest.json")
    Path(args.output).write_bytes(data)
    print(digest, flush=True)


if __name__ == "__main__":
    main()
