"""Парное сравнение окон на закреплённых пулах. Данные и тексты остаются локальными."""

import csv
import gzip
import hashlib
import json
import random
import re
import sqlite3
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from search_rl_env.evaluation.retrieval import read_evidence

P = Path("runs/agent-search/browsecomp-postprocess")
REV = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
TOKENIZER = Path("data/text-retrieval/tokenizers/qwen3.6-35b-a3b/tokenizer.json")
tok = Tokenizer.from_file(str(TOKENIZER))
tok.no_truncation()
tok.no_padding()
db = sqlite3.connect(
    "file:indexes/agent-search/browsecomp-plus.sqlite?mode=ro&immutable=1", uri=True
)
end_sentence = re.compile(r"""[.!?。！？]["'”’)]*\s*$""")
boundary = re.compile(r"(?<=[.!?。！？])\s+|\n\s*\n")
heading = re.compile(r"(?m)^#{1,6}[ \t]+")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=256)
def document(doc):
    return db.execute("select text from documents where doc_id=?", (doc,)).fetchone()[0]


@lru_cache(maxsize=8192)
def windows(chunk):
    doc, a, b, text = db.execute(
        "select doc_id,start_char,end_char,text from chunks where chunk_id=?", (chunk,)
    ).fetchone()
    full = document(doc)
    assert full[a:b] == text
    tokens = tok.encode(text, add_special_tokens=False)
    if len(tokens.ids) > 512:
        b = a + tokens.offsets[511][1]
        while len(tok.encode(full[a:b], add_special_tokens=False).ids) > 512:
            b -= 1
        text = full[a:b]
    base = (doc, a, b, len(tok.encode(text, add_special_tokens=False).ids))
    # Достраиваем оборванное предложение; двоеточие захватывает следующий пункт.
    left = full[max(0, a - 1800) : a]
    right = full[b : b + 1800]
    starts = list(heading.finditer(left))
    before = left[starts[-1].start() :] if starts else left
    stop = heading.search(right)
    after = right[: stop.start()] if stop else right
    opts = []
    if (
        not end_sentence.search(text.rstrip())
        and after.strip()
        and not after.startswith("\n\n#")
    ):
        m = boundary.search(after.lstrip())
        n = len(after) - len(after.lstrip()) + (m.start() if m else len(after.lstrip()))
        opts.append((a, b + n))
    if (
        before.strip()
        and not end_sentence.search(before)
        and not re.search(r"\n\s*\n\s*$", before)
        and not heading.match(text)
    ):
        cuts = list(boundary.finditer(before))
        left_start = a - len(before) + (cuts[-1].end() if cuts else 0)
        opts.append((left_start, b))
    lo, hi = a, b
    for start, end in opts:
        x, y = min(lo, start), max(hi, end)
        if len(tok.encode(full[x:y], add_special_tokens=False).ids) <= 512:
            lo, hi = x, y
    return base, (
        doc,
        lo,
        hi,
        len(tok.encode(full[lo:hi], add_special_tokens=False).ids),
    )


def format_windows(order):
    a = []
    b = []
    c = []
    for chunk in order:
        original, expanded = windows(chunk)
        if len(a) < 10:
            a.append(original)
            b.append(expanded)
        d, s, e, n = expanded
        if not any(
            d == d0 and max(0, min(e, e0) - max(s, s0)) >= 0.5 * min(e - s, e0 - s0)
            for d0, s0, e0, _ in c
        ):
            c.append(expanded)
        if len(c) == 10:
            break
    return {"A": a, "B": b, "C": c}


def summarize(items, gold):
    docs = {d for d, _, _, _ in items}
    size = sum(e - s for _, s, e, _ in items)
    covered = 0
    for d in docs:
        prev = 0
        for s, e in sorted((s, e) for doc, s, e, n in items if doc == d):
            covered += max(0, e - max(s, prev))
            prev = max(e, prev)
    return [
        len(items),
        sum(n for *_, n in items),
        1 - covered / size,
        len(docs),
        len(gold & docs) / len(gold),
        int(bool(gold & docs)),
    ]


def main():
    P.mkdir(parents=True, exist_ok=True)
    qpath = Path("runs/handoff/dima-full-h1/inputs/browse/input")
    gold = read_evidence(qpath / "qrel_evidence.txt")
    report = {
        "tokenizer_sha256": digest(TOKENIZER.read_bytes()),
        "reranker_revision": REV,
        "overlap_threshold": 0.5,
        "window_token_cap": 512,
        "qrels_sha256": digest((qpath / "qrel_evidence.txt").read_bytes()),
        "panels": {},
    }
    for panel, dirname in [
        ("official830", "browsecomp-exp2-official830"),
        ("glm1000", "browsecomp-exp2"),
    ]:
        src = P.parent / dirname
        run = json.loads((src / "run.json").read_bytes())
        if panel == "official830":
            f = qpath / "queries.tsv"
            with f.open(newline="") as h:
                ids = [i for i, q in csv.reader(h, delimiter="\t")]
        else:
            f = Path("data/agent-search/browsecomp-glm-1000-v1/search_calls.jsonl")
            ids = [json.loads(line)["task_id"] for line in f.read_bytes().splitlines()]
        if panel == "official830":
            (P / "pilot-tasks.json").write_text(
                json.dumps(random.Random(42).sample(ids, 12))
            )
        assert digest(f.read_bytes()) == run["dataset_sha256"]
        pool = sqlite3.connect(src / "pool.sqlite")
        results = {k: [] for k in "ABC"}
        changed = Counter()
        with gzip.open(P / (panel + ".jsonl.gz"), "wt") as out:
            for index in range(len(ids) // 10):
                fname = f"{index:03}.json"
                shard = json.loads((src / "scores" / REV / fname).read_bytes())
                assert shard["input_sha256"] == digest(
                    (src / "inputs" / (fname + ".gz")).read_bytes()
                )
                for j, row in enumerate(shard["results"]):
                    i = row["i"]
                    assert i == index * 10 + j
                    chunks = json.loads(
                        pool.execute(
                            "SELECT ranks FROM pool WHERE i=?", (i,)
                        ).fetchone()[0]
                    )["rrf"][:25]
                    order = [
                        chunk
                        for chunk, _ in sorted(
                            zip(chunks, row["scores"][:25], strict=True),
                            key=lambda x: (-x[1], x[0]),
                        )
                    ]
                    arms = format_windows(order)
                    for arm, items in arms.items():
                        assert all(0 < n <= 512 for *_, n in items)
                        results[arm].append(summarize(items, gold[ids[i]]))
                    changed["expanded_windows"] += sum(
                        a != b for a, b in zip(arms["A"], arms["B"])
                    )
                    changed["calls_expanded"] += arms["A"] != arms["B"]
                    changed["calls_deduplicated"] += arms["B"] != arms["C"]
                    out.write(json.dumps(dict(i=i, task_id=ids[i], arms=arms)) + "\n")
        report["panels"][panel] = dict(
            queries=len(ids),
            dataset_sha256=run["dataset_sha256"],
            changes=changed,
            metrics={
                arm: dict(
                    zip(
                        [
                            "contexts",
                            "text_tokens",
                            "overlap_char_share",
                            "unique_docs",
                            "recall",
                            "hit",
                        ],
                        np.mean(vals, axis=0),
                    )
                )
                for arm, vals in results.items()
            },
        )
        print(panel, json.dumps(report["panels"][panel]), flush=True)
    Path("docs/results/browsecomp-windows-abc.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
