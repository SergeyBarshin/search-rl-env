"""Индекс смещений для скачанных JSONL и ids.txt Sherlock-Comms Wikipedia 2026-07-01."""

import argparse
import json
import re
import sqlite3
from pathlib import Path

import numpy as np

from wiki_qwen4b_search import COUNT, passage_key


ID_PREFIX = re.compile(rb'^{"id": "(\d+#\d+)"[,]')


def prepare(folder):
    with (folder / "ids.txt").open() as source:
        keys = np.fromiter((passage_key(row) for row in source), dtype=np.int64)
    if keys.shape != (COUNT,):
        raise ValueError("Неполный ids.txt.")
    db_path = folder / "locations.sqlite"
    temporary = folder / "locations.building"
    db = sqlite3.connect(temporary)
    try:
        db.execute("DROP TABLE IF EXISTS locations")
        db.execute("CREATE TABLE locations (id INTEGER PRIMARY KEY, shard INTEGER, offset INTEGER, size INTEGER)")
        total = 0
        for shard, path in enumerate(sorted(folder.glob("*.jsonl"))):
            with path.open("rb") as source:
                offset = 0
                batch = []
                for line in source:
                    prefix = ID_PREFIX.match(line)
                    identifier = prefix[1].decode("ascii") if prefix else json.loads(line)["id"]
                    key = passage_key(identifier)
                    batch.append((key, shard, offset, len(line)))
                    offset += len(line)
                    if len(batch) == 8192:
                        db.executemany("INSERT INTO locations VALUES (?,?,?,?)", batch)
                        total += len(batch)
                        batch.clear()
                db.executemany("INSERT INTO locations VALUES (?,?,?,?)", batch)
                total += len(batch)
            db.commit()
            print(path.name, total, flush=True)
        if total != COUNT:
            raise ValueError(f"Ожидалось {COUNT} текстов, получено {total}.")
    finally:
        db.close()
    np.save(folder / "passage_keys.npy", keys)
    temporary.replace(db_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    prepare(parser.parse_args().folder)
