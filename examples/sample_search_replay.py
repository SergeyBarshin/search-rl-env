"""Заморозить выборку реальных запросов GLM для парного сравнения поиска."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from search_rl_env.search.local import digest_file


def sample(dataset, output, count=1000, seed=42):
    path = dataset / "search_calls.jsonl"
    source_hash = digest_file(path)
    if json.loads((dataset / "manifest.json").read_bytes())["rows_sha256"] != source_hash:
        raise ValueError("Исходный replay не совпадает с манифестом.")
    groups = defaultdict(list)
    with path.open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            if (row["panel"] == "browsecomp-plus" and row["step"] > 0
                    and row["ok"] and row["query_parsed"]):
                groups[row["task_id"]].append(line)
    if not 0 < count <= sum(map(len, groups.values())):
        raise ValueError("Недостаточно подходящих вызовов.")
    def key(data):
        return hashlib.sha256(str(seed).encode() + b"\0" + data).digest()
    tasks = sorted(groups, key=lambda task: key(task.encode()))
    for rows in groups.values():
        rows.sort(key=key)
    selected = []
    for depth in range(max(map(len, groups.values()))):
        selected.extend(groups[task][depth] for task in tasks if depth < len(groups[task]))
        if len(selected) >= count:
            break
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "dataset"
        staged.mkdir()
        target = staged / path.name
        target.write_bytes(b"".join(selected[:count]))
        manifest = {"schema_version": 1, "panel": "browsecomp-plus", "seed": seed,
                    "selection": "successful parsed agent calls, step > 0, hash order within task, round-robin tasks",
                    "calls": count, "tasks": len({json.loads(line)["task_id"] for line in selected[:count]}),
                    "parent_rows_sha256": source_hash, "rows_sha256": digest_file(target)}
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staged.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(sample(args.dataset, args.output)))
