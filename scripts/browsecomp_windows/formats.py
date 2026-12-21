"""Размер и количество ИК на фиксированных рангах варианта A."""
import gzip
import json
from functools import lru_cache
from pathlib import Path
from statistics import mean

from measure import P, document, read_evidence, tok
from search_rl_env.search.snippet_window import token_prefix


@lru_cache(maxsize=32000)
def prefix_size(doc, start, end, cap):
    text = token_prefix(document(doc)[start:end], tok, cap)
    return len(tok.encode(text, add_special_tokens=False).ids)


def main():
    qrels = read_evidence(Path("runs/handoff/dima-full-h1/inputs/browse/input/qrel_evidence.txt"))
    report = {}
    for panel in ("official830", "glm1000"):
        with gzip.open(P / f"{panel}.jsonl.gz", "rt") as source:
            rows = list(map(json.loads, source))
        report[panel] = {}
        for count, cap in [(5, 512), (8, 320), (10, 256), (8, 512), (10, 384), (10, 512)]:
            tokens, recall, hit = [], [], []
            for row in rows:
                windows = row["arms"]["A"][:count]
                gold = qrels[row["task_id"]]
                found = gold.intersection(doc for doc, *_ in windows)
                recall.append(len(found) / len(gold))
                hit.append(bool(found))
                tokens.append(sum(size if size <= cap else prefix_size(doc, start, end, cap)
                                  for doc, start, end, size in windows))
            report[panel][f"{count}x{cap}"] = dict(queries=len(rows), tokens=mean(tokens),
                                                     recall=mean(recall), hit=mean(hit))
    Path("docs/results/browsecomp-window-formats.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
