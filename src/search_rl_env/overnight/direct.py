"""Однократный поиск по исходному вопросу на совпадающих панелях medium."""

import argparse
from collections import defaultdict
import csv
import fcntl
import json
from pathlib import Path
from statistics import mean, median
import time

from search_rl_env.search.local import digest_file
from . import run
from .backend import Backend
from .standalone import metrics

ROOT = Path("runs/three/direct")
PANELS = Path("runs/overnight-v4/matrix/rows.jsonl")
ARMS = ("bm25", "hybrid", "rerank")


def panel(name):
    ids = defaultdict(list)
    for line in PANELS.read_text().splitlines():
        row = json.loads(line)
        if row["benchmark"] == name and row["split"] == "evaluation" and row["budget"] == "medium":
            ids[row["task_id"]].append(row["mode"])
    expected = run.load(run.DATA / f"{name}.json")["evaluation"][:100 if name == "hotpot" else 50]
    if set(expected) != set(ids) or not all(sorted(modes) == list("ABC") for modes in ids.values()):
        raise ValueError(f"Неполная панель {name}")
    return expected


def labels(path, name):
    result = defaultdict(set)
    with path.open() as stream:
        for line in stream:
            task, _, doc, label = line.split()
            if float(label) > 0:
                result[task].add(doc.partition("_")[0] if name == "trust" else doc)
    return result


def score_at_10(docs, positives):
    if len(docs) > 10 or len(set(docs)) != len(docs):
        raise ValueError("Требуются уникальные документы до десятого ранга.")
    scores = metrics(docs, positives)
    return {k: scores[k] for k in ("recall_10", "ndcg_10", "precision_10")} | {
        "hit_10": int(scores["rr"] > 0), "rr_10": scores["rr"]}


def evaluate(name, arm, base):
    tasks = panel(name)
    snapshot, folder = run.PATHS[name]
    source = folder / "queries.tsv"
    with source.open() as stream:
        questions = dict(csv.reader(stream, delimiter="\t"))
    files = {"evidence": folder / "qrel_evidence.txt"}
    if name == "browse":
        files["gold"] = Path("runs/agent-search/browsecomp-qwen-two-panels/qrel_golds.txt")
    if arm == "bm25":
        backend = Backend(snapshot)
    else:
        from .three import make_backend
        backend = make_backend(name, arm)
    manifest = dict(benchmark=name, arm=arm, tasks=tasks, index=backend.manifest,
                    defaults=backend.defaults, questions_sha256=digest_file(source),
                    judgments_sha256={k: digest_file(path) for k, path in files.items()},
                    code={f: digest_file(Path(__file__).with_name(f + ".py"))
                          for f in (["backend", "direct"] + (["hybrid_backend", "three"] if arm != "bm25" else []))})
    config = base / "manifest.json"
    if config.exists() and run.load(config) != manifest:
        raise ValueError("Изменился протокол прямого поиска")
    run.write(config, manifest)
    rows = []
    for task in tasks:
        checkpoint = base / "checkpoints" / f"{run.digest(task)}.json"
        if not checkpoint.exists():
            started = time.monotonic()
            hits = backend.search(questions[task], **backend.defaults)
            elapsed = time.monotonic() - started
            row = dict(task_id=task, elapsed_s=elapsed, docs=[r["document_id"] for r in hits],
                       chunks=[r["chunk_id"] for r in hits], chars=sum(len(r["text"]) for r in hits),
                       stats=backend.drain_stats() if hasattr(backend, "drain_stats") else [])
            run.write(checkpoint, row)
        rows.append(run.load(checkpoint))
        if len(rows) % 10 == 0:
            print(name, arm, len(rows), "/", len(tasks), flush=True)
    summary = dict(benchmark=name, arm=arm, n=len(rows), median_s=median(r["elapsed_s"] for r in rows),
                   mean_s=mean(r["elapsed_s"] for r in rows))
    for label, path in files.items():
        relevant = labels(path, name)
        for row in rows:
            row[label] = score_at_10(row["docs"], relevant[row["task_id"]])
        summary[label] = {k: mean(r[label][k] for r in rows) for k in rows[0][label]}
    run.write(base / "rows.jsonl", "\n".join(map(run.encode, rows)))
    run.write(base / "summary.json", summary)
    print(summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True, choices=run.PATHS)
    parser.add_argument("--arm", required=True, choices=ARMS)
    args = parser.parse_args()
    base = ROOT / args.benchmark / args.arm
    base.mkdir(exist_ok=True, parents=True)
    with (base / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evaluate(args.benchmark, args.arm, base)


if __name__ == "__main__":
    main()
