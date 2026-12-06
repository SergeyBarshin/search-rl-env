"""Локальная оценка сохранённых query-векторов на полном FAISS."""
import hashlib
import json
import sqlite3
from pathlib import Path
from statistics import mean

import faiss
import numpy as np

from search_rl_env.agent.tools import visible_agent_hits
from search_rl_env.contracts.types import AgentSearchHit
from search_rl_env.evaluation.retrieval import read_evidence

run = Path(__file__).resolve().parent
dataset = Path("data/agent-search/browsecomp-glm-1000-v1")
index = Path("indexes/agent-search/browsecomp-plus-nemotron-g4-nvfp4")
rows_file = (dataset / "search_calls.jsonl").read_bytes()
row_hash = hashlib.sha256(rows_file).hexdigest()
assert row_hash == json.loads((dataset / "manifest.json").read_text())["rows_sha256"]
rows = [json.loads(line) for line in rows_file.splitlines()]
shards = sorted((run / "vectors").glob("*.npz"))
parts = []
ids = []
for shard in shards:
    with np.load(shard) as part:
        parts.append(part["vectors"])
        ids.extend(part["ids"].tolist())
assert ids == list(range(1, len(rows) + 1))
queries = np.concatenate(parts)
assert queries.shape == (1000, 2048) and np.allclose(np.linalg.norm(queries, axis=1), 1, atol=1e-5)
manifest = json.loads((index / "manifest.json").read_text())
qpath = Path("data/text-retrieval/browsecomp-plus/input/qrel_evidence.txt")
qrels = read_evidence(qpath)
faiss.omp_set_num_threads(4)
print("Loading index", flush=True)
dense = faiss.read_index(str(index / "index.faiss"), faiss.IO_FLAG_MMAP)
assert dense.ntotal == manifest["documents"] and dense.d == queries.shape[1]
print("Exact search", flush=True)
scores, neighbors = dense.search(queries, 100)
assert np.all(neighbors > 0) and np.isfinite(scores).all()
np.savez(run / "rankings.npz", scores=scores, chunk_rowids=neighbors)
db = sqlite3.connect("file:indexes/agent-search/browsecomp-plus.sqlite?mode=ro", uri=True)
snapshot = json.loads(db.execute("SELECT value FROM manifest").fetchone()[0])
assert snapshot["corpus_revision"] == manifest["corpus_revision"] and snapshot["chunks"] == dense.ntotal
metrics = []
for row, values, ranking in zip(rows, scores, neighbors, strict=True):
    order = [int(i) for _, i in sorted(zip(values, ranking), key=lambda x: (-x[0],x[1]))]
    result = db.execute("SELECT rowid,doc_id FROM chunks WHERE rowid IN (" + ",".join("?" for _ in order) + ")",order)
    by_id = dict(result)
    docs = [by_id[i] for i in order]
    hits = []
    for rank, i in enumerate(order[:5], 1):
        chunk, doc, title, section, start, end, text = db.execute("SELECT chunk_id,doc_id,title,section,start_char,end_char,text FROM chunks WHERE rowid=?", (i,)).fetchone()
        hits.append(AgentSearchHit(chunk_id=chunk,doc_id=doc,title=title,section=section,offset=start,end_offset=end,snippet=text,rank=rank))
    shown = [h["doc_id"] for h in visible_agent_hits(hits,5,5000,2000)]
    relevant = qrels[row["task_id"]]
    seen = set(row["seen_document_ids"])
    record = {"displayed_count":len(shown),
              "visible_new_evidence_hit":int(bool((relevant - seen).intersection(shown))),
              "visible_unique_docs":len(set(shown))}
    for label, sequence in (("5",docs[:5]),("10",docs[:10]),("100",docs),("visible5",shown)):
        found = len(relevant.intersection(sequence))
        record["recall_"+label] = found / len(relevant)
        record["hit_"+label] = int(found > 0)
    metrics.append(record)
# Парные разности на одних вызовах. При bootstrap переносим задачу со всеми её ходами.
by_task = {}
for row, values in zip(rows, metrics, strict=True):
    gold = qrels[row["task_id"]]
    docs = [h["doc_id"] for h in sorted(row["hits"], key=lambda h: h["rank"])[:5]]
    n = len(gold.intersection(docs))
    stats = by_task.setdefault(row["task_id"], np.zeros(3))
    stats += [1, values["hit_5"] - int(n > 0), values["recall_5"] - n / len(gold)]
clusters = np.array(list(by_task.values()))
rng = np.random.default_rng(42)
samples = []
for _ in range(5000):
    sums = clusters[rng.integers(len(clusters), size=len(clusters))].sum(axis=0)
    samples.append(sums[1:] / sums[0])
delta = clusters.sum(axis=0)[1:] / len(rows)
intervals = np.quantile(samples, [.025,.975], axis=0).T
paired = {k: {"difference": float(d), "ci95": ci.tolist()}
          for k, d, ci in zip(("hit_5","recall_5"), delta, intervals, strict=True)}
summary = dict(paired_against_archive=paired,dataset_sha256=row_hash,qrels_sha256=hashlib.sha256(qpath.read_bytes()).hexdigest(),index_manifest=manifest,queries=len(rows),tasks=len({r["task_id"] for r in rows}),means={k:mean(r[k] for r in metrics) for k in metrics[0]})
(run / "quality.json").write_text(json.dumps(summary,indent=2)+"\n")
print(summary["means"],flush=True)
