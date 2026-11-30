"""Фиксация входов и сравнение первых попыток SQL-эксперимента."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import mean

from dotenv import dotenv_values
from search_rl_env.search.local import digest_file
from search_rl_env.search.acceptance import write_json
import os
from urllib.parse import urlsplit

REVISION = "28763f4fdf8329605e01e8b1f4a52ef9aed9c2ce4165d74255ac6c1e458d4009"
ELIZA_URL = "https://api.eliza.yandex.net/raw/openrouter/v1/chat/completions"


def read(path):
    return json.loads(path.read_bytes())


def verify(freeze):
    manifest = read(freeze / "freeze.json")
    assert hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest() == REVISION
    for name, digest in manifest["files"].items():
        assert digest_file(freeze / name) == digest, name
    for name, expected in read(Path("docs/autoresearch-inputs.json")).items():
        path = freeze / name.removeprefix("freeze/") if name.startswith("freeze/") else Path(name)
        assert digest_file(path) == expected, name
    url = urlsplit(os.environ.get("MODEL_API_URL", dotenv_values(".env").get("MODEL_API_URL", "")))
    assert url.geturl() == ELIZA_URL, "Требуется закреплённый маршрут Eliza"
    print("H₀, оценщики, панели и снимки проверены.")


def score_bird(path):
    from score import score_db

    by_database = defaultdict(list)
    for q in read(path / "public.json"):
        if (path / "episodes" / f"sqlite-{q['question_id']}.json").exists():
            by_database[q["db_id"]].append(q)
    for db_id, tasks in sorted(by_database.items()):
        score_db("sqlite", db_id, tasks)
    print(Counter(read(p)["status"] for p in (path / "scores").glob("*.json")))


def bootstrap(groups):
    rng = Random(42)
    count = sum(map(len, groups))
    estimates = sorted(
        sum(sum(rng.choices(group, k=len(group))) for group in groups) / count
        for _ in range(10_000)
    )
    return [estimates[249], estimates[9749]]


def metric(before, after, value, strata, ids):
    assert before.keys() <= ids and after.keys() <= ids
    pairs = sorted(q for q in ids if q in before and q in after
                   and before[q][value] is not None and after[q][value] is not None)
    groups = defaultdict(list)
    for q in pairs:
        groups[strata(before[q])].append(after[q][value] - before[q][value])
    fixed = [q for q in pairs if after[q][value] > before[q][value]]
    broken = [q for q in pairs if after[q][value] < before[q][value]]
    return {
        "expected": len(ids), "paired": len(pairs),
        "missing": sorted(ids.difference(pairs)),
        "before": mean(before[q][value] for q in pairs) if pairs else None,
        "after": mean(after[q][value] for q in pairs) if pairs else None,
        "delta": mean(after[q][value] - before[q][value] for q in pairs) if pairs else None,
        "ci_95": bootstrap(list(groups.values())) if pairs else None,
        "fixed": fixed, "broken": broken,
    }


def compare(before, after, output):
    def bird(path):
        rows = (read(p) for p in (path / "bird/scores").glob("sqlite-*.json"))
        return {row["id"]: row for row in rows}

    def browse(path):
        report = path / "browse/evaluation.json"
        return {row["task_id"]: row for row in read(report)["episodes"]} if report.exists() else {}

    search_ids = {line.split("\t", 1)[0] for line in
                  Path("data/text-retrieval/browsecomp-plus/input/queries.tsv").read_text().splitlines()[:100]}
    sql = metric(bird(before), bird(after), "ex", lambda row: row["db_id"], set(range(500)))
    retrieval = metric(browse(before), browse(after), "recall_at_10", lambda _: None, search_ids)
    write_json(output, {"bird": sql, "browse": retrieval})
    for label, result in (("BIRD", sql), ("BrowseComp-Plus", retrieval)):
        print(label, {k: v for k, v in result.items() if k not in ("missing", "fixed", "broken")},
              "fixed", len(result["fixed"]), "broken", len(result["broken"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "bird-score", "compare"))
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    {"verify": verify, "bird-score": score_bird, "compare": compare}[args.action](*args.paths)
