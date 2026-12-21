"""Локальная документная оценка. Метки используются только при подсчёте метрик."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import sqlite3
import statistics
import subprocess
import time
from collections import Counter
from contextlib import closing
from pathlib import Path

from search_rl_env.evaluation.retrieval import read_evidence, read_questions
from search_rl_env.search.agent_search import LocalAgentSearch, build_agent_snapshot
from search_rl_env.search.local import digest_file
from search_rl_env.search.snippet_window import token_prefix

ROOT = Path("runs/overnight/retrieval")
ARCHIVE = Path("runs/agent-search/browsecomp-exp2-official830")
BROWSE = Path("runs/handoff/dima-full-h1/inputs/browse/input")
TRUST = Path("data/text-retrieval/trust")
REV = "074a7ac05ddf2e79ac31f96e225c069057ff1095"


def trust_download():
    folder = ROOT / "corpus"
    folder.mkdir(exist_ok=True, parents=True)
    curl = ["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "3"]
    host = "https://huggingface.co"
    artifact = f"t-tech/TRuST/tree/{REV}/benchmark/data/corpus"
    parts = json.loads(subprocess.check_output([*curl, host + "/api/datasets/" + artifact]))
    if len(parts) != 4:
        raise ValueError("Unexpected TRuST corpus")
    (ROOT / "shards.json").write_text(json.dumps(parts, indent=2))
    for part in parts:
        name = Path(part["path"]).name
        path = folder / name
        if not path.exists():
            temp = path.with_suffix(".partial")
            url = f"{host}/datasets/t-tech/TRuST/resolve/{REV}/{part['path']}"
            subprocess.run([*curl, "-C", "-", "-o", str(temp), url], check=True)
            if digest_file(temp) != part["lfs"]["oid"]:
                raise ValueError(name)
            temp.rename(path)
        if digest_file(path) != part["lfs"]["oid"]:
            raise ValueError(name)
        print(name, "verified", flush=True)


def fixed_split(name, ids):
    ids = sorted(ids, key=lambda x: hashlib.sha256(f"42:{name}:{x}".encode()).digest())
    cut = round(len(ids) * 0.1)
    return {"calibration": ids[:cut], "evaluation": ids[cut:]}


def metrics(ranking, labels):
    if not labels:
        raise ValueError("Missing positive judgments")
    docs = list(dict.fromkeys(ranking))
    scores = {}
    for k in (5, 10, 100, 1000):
        relevant = len(labels.intersection(docs[:k]))
        scores[f"recall_{k}"] = relevant / len(labels)
        scores[f"precision_{k}"] = relevant / k
    hits = [i for i, d in enumerate(docs, 1) if d in labels]
    scores["rr"] = 1 / hits[0] if hits else 0
    dcg = sum(1 / math.log2(i + 1) for i in hits if i <= 10)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(labels), 10) + 1))
    scores["ndcg_10"] = dcg / ideal
    return scores


def rank_documents(chunks, mapping, candidates, k):
    chosen = {}
    for chunk in chunks[:candidates]:
        doc, length = mapping[chunk]
        chosen.setdefault(doc, (chunk, min(length, 900)))
        if len(chosen) == k:
            break
    return list(chosen), [c for c, _ in chosen.values()], sum(n for _, n in chosen.values())


def qwen_scores(questions, pool, db):
    queries = list(questions.values())
    run = json.loads((ARCHIVE / "run.json").read_text())
    if run["dataset_sha256"] != digest_file(BROWSE / "queries.tsv"):
        raise ValueError("Unexpected query order")
    revision = run["models"]["Qwen/Qwen3-Reranker-0.6B"]
    scores = {}
    for page in sorted((ARCHIVE / "scores" / revision).glob("*.json")):
        data = json.loads(page.read_bytes())
        if digest_file(ARCHIVE / "inputs" / (page.stem + ".json.gz")) != data["input_sha256"]:
            raise ValueError("Mismatching reranker input")
        with gzip.open(ARCHIVE / "inputs" / (page.stem + ".json.gz")) as stream:
            inputs = json.load(stream)
        for record, item in zip(data["results"], inputs, strict=True):
            i = record["i"]
            if item["i"] != i or queries[i] != item["query"]:
                raise ValueError("Mismatching cached query")
            ranking = json.loads(pool.execute("SELECT ranks FROM pool WHERE i=?", (i,)).fetchone()[0])["rrf"]
            sql = "SELECT chunk_id,title,section,text FROM chunks WHERE chunk_id IN ("
            texts = {
                c: "\n".join(filter(None, fields))
                for c, *fields in db.execute(sql + ",".join("?" * len(ranking)) + ")", ranking)
            }
            if [texts[c] for c in ranking] != item["texts"]:
                raise ValueError("Mismatching reranker candidate order")
            if record["i"] in scores or not all(map(math.isfinite, record["scores"])):
                raise ValueError("Invalid cached scores")
            scores[record["i"]] = record
    return scores


def archive_order(db, i, scores):
    row = db.execute("SELECT ranks FROM pool WHERE i=?", (i,)).fetchone()
    orders = json.loads(row[0])
    pairs = list(zip(orders["rrf"], scores[i]["scores"], strict=True))
    orders["qwen25"] = [c for c, _ in sorted(pairs[:25], key=lambda x: (-x[1], x[0]))]
    orders["qwen100"] = [c for c, _ in sorted(pairs, key=lambda x: (-x[1], x[0]))]
    return orders


def snapshot(path):
    return sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


def index_map(db, orders):
    keys = sorted(set().union(*orders.values()))
    sql = "SELECT chunk_id,doc_id,length(text) FROM chunks WHERE chunk_id IN ("
    return {c: (d, n) for c, d, n in db.execute(sql + ",".join("?" * len(keys)) + ")", keys)}


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def summarize(rows):
    groups = {}
    for row in rows:
        key = (row["split"], row["judgments"], row["profile"])
        groups.setdefault(key, []).append(row)
    result = []
    for (split, judgments, profile), group in groups.items():
        stats = {k: statistics.mean(r["metrics"][k] for r in group) for k in group[0]["metrics"]}
        times = sorted(r["seconds"] for r in group if r["seconds"] is not None)
        historical = [r["archive_rerank_seconds"] for r in group if r["archive_rerank_seconds"] is not None]
        result.append(
            dict(
                split=split,
                archive_rerank_p50=statistics.median(historical) if historical else None,
                judgments=judgments,
                profile=profile,
                n=len(group),
                **stats,
                mean_chars=statistics.mean(r["chars"] for r in group),
                p50=statistics.median(times) if times else None,
                p95=times[math.ceil(0.95 * len(times)) - 1] if times else None,
            )
        )
    return result


def profiles(orders):
    for n in (10, 25, 50):
        for k in (5, 10):
            yield f"bm25_{n}_{k}", orders["bm25"], n, k
    if "qwen25" in orders:
        yield "default512", orders["qwen25"], 10, 10
    for name in orders:
        if name not in ("bm25", "qwen100"):
            yield name, orders[name], min(50, len(orders[name])), 10
        yield name + "_full", orders[name], 100, 100


def plot(result, path, title):
    rows = [
        r
        for r in result
        if r["split"] == "evaluation" and r["judgments"] == "evidence" and not r["profile"].endswith("_full")
    ]
    height = len(rows) * 38 + 82
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="730" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" fill="#172642">',
        f'<text x="18" y="34" font-size="18">{title} · Evidence Recall@10 · N={rows[0]["n"]}</text>',
    ]
    scale = 450 / max(0.01, max(r["recall_10"] for r in rows))
    for j, row in enumerate(rows):
        y = 55 + 38 * j
        x = scale * row["recall_10"]
        parts.extend(
            [
                f'<text x="18" y="{y + 17}">{row["profile"]}</text>',
                f'<rect x="152" y="{y}" width="{x:.1f}" height="22" fill="#126c73"/>',
                f'<text x="{166 + x}" y="{y + 17}">{row["recall_10"]:.2%}</text>',
            ]
        )
    path.write_text("\n".join(parts + ["</g></svg>"]))


def choose(rows):
    scores = {}
    per_id = {}
    for row in rows:
        key = row["profile"]
        if (
            row["split"] != "calibration"
            or row["judgments"] != "evidence"
            or key.endswith("_full")
            or key == "default512"
        ):
            continue
        value = row["metrics"]["recall_10"]
        scores.setdefault(key, []).append(value)
        per_id.setdefault(row["id"], []).append(value)
    means = {k: statistics.mean(v) for k, v in scores.items()}
    return {
        "bm25": max((k for k in scores if k.startswith("bm25_")), key=means.get),
        "fixed": max(means, key=means.get),
        "means": means,
        "oracle": statistics.mean(map(max, per_id.values())),
    }


def evaluate(name, limit=None, calibration_limit=None):
    if calibration_limit is not None and calibration_limit < 1:
        raise ValueError("Positive --calibration-limit required")
    if limit is not None and limit < 1:
        raise ValueError("Positive --limit required")
    folder = {"browse": BROWSE, "trust": TRUST, "hotpot": ROOT / "hotpot"}[name]
    questions = read_questions(folder / "queries.tsv")
    split = fixed_split(name, questions)
    filename = ROOT / f"{name}.json"
    if filename.exists() and json.loads(filename.read_text()) != split:
        raise ValueError("Unexpected split")
    save(filename, split)
    files = {"evidence": folder / "qrel_evidence.txt"}
    if name == "browse":
        files["gold"] = ARCHIVE.parent / "browsecomp-qwen-two-panels/qrel_golds.txt"
    judgments = {key: read_evidence(path) for key, path in files.items()}
    for qrels in judgments.values():
        if set(qrels) != set(questions):
            raise ValueError("Qrel IDs do not match questions")
    index = (
        Path("indexes/agent-search/browsecomp-plus.sqlite") if name == "browse" else ROOT / f"{name}.sqlite"
    )
    with closing(snapshot(index)) as db:
        manifest = json.loads(db.execute("SELECT value FROM manifest").fetchone()[0])
        sampled = {
            "calibration": split["calibration"][:calibration_limit],
            "evaluation": split["evaluation"][:limit],
        }
        coverage = {}
        for label, qrels in judgments.items():
            docs = set().union(*qrels.values())
            missing = {
                doc
                for doc in docs
                if not db.execute("SELECT 1 FROM documents WHERE doc_id=?", (doc,)).fetchone()
            }
            coverage[label] = {
                "unique_documents": len(docs),
                "absent_documents": len(missing),
                "affected_queries": sum(bool(missing & relevant) for relevant in qrels.values()),
            }
        manifest.update(
            coverage=coverage,
            sampled=sampled,
            seed=42,
            source=json.loads((folder / "source.json").read_text())["revision"],
            queries_sha256=digest_file(folder / "queries.tsv"),
            qrels_sha256={k: digest_file(v) for k, v in files.items()},
            split_sha256=digest_file(filename),
            scorer=digest_file(Path(__file__)),
        )
        if name == "browse":
            profile_path = Path("configs/backend/browsecomp-qwen06b-depth25.json")
            profile = json.loads(profile_path.read_text())
            tokenizer = LocalAgentSearch(index, output_window=profile["output_window"]).window_tokenizer
            manifest.update(
                default_sha256=digest_file(profile_path),
                pool_sha256=digest_file(ARCHIVE / "pool.sqlite"),
                reranker=json.loads((ARCHIVE / "run.json").read_text())["models"]["Qwen/Qwen3-Reranker-0.6B"],
            )
        save(ROOT / f"{name}-manifest.json", manifest)
        rows = []
        indices = {qid: i for i, qid in enumerate(questions)}
        archive = name == "browse"
        local = None if archive else LocalAgentSearch(index)
        with closing(snapshot(ARCHIVE / "pool.sqlite" if archive else index)) as pool:
            scores = qwen_scores(questions, pool, db) if archive else {}
            for partition, ids in sampled.items():
                for qid in ids:
                    if archive:
                        orders, elapsed = archive_order(pool, indices[qid], scores), None
                    else:
                        orders, elapsed = live_order(local, name, questions[qid])
                    mapping = index_map(db, orders)
                    for profile, chunks, n, k in profiles(orders):
                        docs, selected, chars = rank_documents(chunks, mapping, n, k)
                        if profile == "default512":
                            selected = chunks[:10]
                            chars = sum(
                                len(
                                    token_prefix(
                                        db.execute(
                                            "SELECT text FROM chunks WHERE chunk_id=?", (chunk,)
                                        ).fetchone()[0],
                                        tokenizer,
                                        512,
                                    )
                                )
                                for chunk in selected
                            )
                        for label, qrels in judgments.items():
                            previous = scores[indices[qid]]["seconds"] if profile == "qwen100_full" else None
                            rows.append(
                                {
                                    "id": qid,
                                    "archive_rerank_seconds": previous,
                                    "profile": profile,
                                    "split": partition,
                                    "judgments": label,
                                    "docs": docs,
                                    "chunks": selected,
                                    "chars": chars,
                                    "seconds": elapsed,
                                    "metrics": metrics(docs, qrels[qid]),
                                }
                            )
                if partition == "calibration":
                    choice = choose(rows)
                    save(ROOT / f"{name}-choice.json", choice)
                    print(name, choice, flush=True)
                result = summarize(rows)
                write_csv(ROOT / f"{name}-summary.csv", result)
                out = ROOT / f"{name}-scores.jsonl"
                temp = out.with_suffix(".tmp")
                with temp.open("w") as stream:
                    for row in rows:
                        print(json.dumps(row), file=stream)
                temp.replace(out)
        for label in {row["profile"] for row in rows}:
            with (ROOT / f"{name}-{label}.trec").open("w") as stream:
                for row in rows:
                    if (
                        row["split"] == "evaluation"
                        and row["judgments"] == "evidence"
                        and row["profile"] == label
                    ):
                        for rank, doc in enumerate(row["docs"], 1):
                            print(row["id"], "Q0", doc, rank, 1001 - rank, label, file=stream)
        plot(result, ROOT / f"{name}.svg", name)


def live_order(local, name, query):
    directory = ROOT / f"{name}-cache"
    directory.mkdir(exist_ok=True)
    identity = [query, local.manifest["index_revision"], "LocalAgentSearch/BM25/100/v1"]
    key = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
    filename = directory / f"{key}.json"
    if not filename.exists():
        start = time.monotonic()
        ranking = [row[0] for row in local._candidates(query, None)]
        elapsed = time.monotonic() - start
        save(filename, {"bm25": ranking, "seconds": elapsed})
        time.sleep(min(0.1, elapsed * 0.1))
    row = json.loads(filename.read_text())
    return {"bm25": row["bm25"]}, row["seconds"]


def parent_documents(rows):
    for doc_id, group in itertools.groupby(rows, key=lambda row: row[0].partition("_")[0]):
        chunks = {}
        for chunk_id, text in group:
            number = int(chunk_id.split("_", 1)[1])
            if number in chunks:
                raise ValueError(f"Duplicate TRuST chunk {chunk_id}")
            if text and text.strip():
                chunks[number] = text.replace("\0", " ")
        if chunks:
            yield {"doc_id": doc_id, "text": "\n\n".join(chunks[i] for i in sorted(chunks)), "language": "ru"}


def trust_rows(paths):
    import pyarrow.parquet as pq

    # Один и тот же родитель может встречаться в разных частях корпуса.
    # Храним только незавершённые документы, а сначала читаем одну колонку ID.
    remaining = Counter()
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(
            columns=["docid"], batch_size=65536, use_threads=False
        ):
            remaining.update(key.partition("_")[0] for key in batch.column("docid").to_pylist())
    pending = {}
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(columns=["docid", "text"], batch_size=1024, use_threads=False):
            for chunk, text in zip(
                batch.column("docid").to_pylist(), batch.column("text").to_pylist(), strict=True
            ):
                key = chunk.partition("_")[0]
                pending.setdefault(key, []).append((chunk, text))
                remaining[key] -= 1
                if remaining[key] == 0:
                    yield from pending.pop(key)
    if pending:
        raise ValueError("Incomplete TRuST data")


def trust_index(smoke=False):
    parts = json.loads((ROOT / "shards.json").read_text())
    if len(parts) != 4:
        raise ValueError("Unexpected corpus")
    if smoke:
        parts = parts[:1]
    paths = [ROOT / "corpus" / Path(part["path"]).name for part in parts]
    if any(digest_file(f) != p["lfs"]["oid"] for f, p in zip(paths, parts)):
        raise ValueError("Unexpected corpus")
    output = ROOT / ("partial/trust.sqlite" if smoke else "trust.sqlite")
    revision = REV + ("-partial150" if smoke else "")
    if output.exists():
        if LocalAgentSearch(output).manifest["corpus_revision"] != revision:
            raise ValueError("Unexpected TRuST index")
        return
    rows = parent_documents(trust_rows(paths))
    if smoke:
        rows = itertools.islice(rows, 150)
    result = build_agent_snapshot(rows, output, corpus_id="trust-ru", corpus_revision=revision)
    save(output.with_suffix(".json") if smoke else ROOT / "trust-index.json", result)
    print(result, flush=True)


def timed_browse():
    from .backend import Backend

    backend = Backend("indexes/agent-search/browsecomp-plus.sqlite")
    q = read_questions(BROWSE / "queries.tsv")
    timed = []
    for qid in fixed_split("browse", q)["calibration"][:3]:
        start = time.monotonic()
        result = backend.search(q[qid], top_k=10, chars=900, candidates=25)
        timed.append(
            {
                "id": qid,
                "seconds": time.monotonic() - start,
                "rank": [r["chunk_id"] for r in result],
                "chars": sum(len(r["text"]) for r in result),
            }
        )
    save(ROOT / "browse-timed-repeat.json", timed)


def paired_browse():
    """Парный bootstrap для документного Recall@10 на фиксированных ID."""
    import numpy as np

    root = ROOT
    records = {}
    for line in (root / "browse-scores.jsonl").open():
        row = json.loads(line)
        if row["split"] == "evaluation":
            records.setdefault((row["judgments"], row["profile"]), {})[row["id"]] = row["metrics"][
                "recall_10"
            ]
    ids = json.loads((root / "browse-manifest.json").read_text())["sampled"]["evaluation"]
    with (root / "browse-paired.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["qrels", "profile", "control", "N", "delta", "low", "high", "wins", "ties", "losses"]
        )
        for qrels in ("evidence", "gold"):
            for profile, control in [
                ("nemotron", "bm25_25_10"),
                ("rrf", "nemotron"),
                ("qwen25", "rrf"),
                ("qwen25", "bm25_25_10"),
                ("qwen25", "default512"),
            ]:
                left = records[qrels, profile]
                right = records[qrels, control]
                if left.keys() != right.keys() or left.keys() != set(ids):
                    raise ValueError("Incompatible samples")
                d = np.array([left[i] - right[i] for i in ids])
                rng = np.random.default_rng(42)
                samp = np.concatenate([rng.choice(d, (100, len(ids))).mean(1) for _ in range(50)])
                lo, hi = np.quantile(samp, [0.025, 0.975])
                writer.writerow(
                    [qrels, profile, control, len(ids), d.mean(), lo, hi, sum(d > 0), sum(d == 0), sum(d < 0)]
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "browse",
            "trust",
            "hotpot",
            "trust-download",
            "trust-index",
            "timed-browse",
            "paired-browse",
            "split",
            "trust-smoke",
        ),
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--calibration-limit", type=int)
    parser.add_argument("--all", action="store_true", help="Run the full live panel instead of 10 + 10")
    args = parser.parse_args()
    if args.all and (args.limit is not None or args.calibration_limit is not None):
        parser.error("--all is incompatible with limits")
    if args.action in {"trust", "hotpot"} and not args.all:
        if args.limit is None:
            args.limit = 10
        if args.calibration_limit is None:
            args.calibration_limit = 10
    ROOT.mkdir(exist_ok=True, parents=True)
    if args.action == "trust-download":
        trust_download()
    elif args.action == "trust-index":
        import fcntl

        with (ROOT / "trust-index.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            trust_index()
    elif args.action == "trust-smoke":
        trust_index(smoke=True)
    elif args.action == "paired-browse":
        paired_browse()
    elif args.action == "timed-browse":
        timed_browse()
    elif args.action == "split":
        for name, folder in (("browse", BROWSE), ("trust", TRUST)):
            save(ROOT / f"{name}.json", fixed_split(name, read_questions(folder / "queries.tsv")))
    else:
        evaluate(args.action, args.limit, args.calibration_limit)


if __name__ == "__main__":
    main()
