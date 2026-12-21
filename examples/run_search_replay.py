"""Повторить запросы из архива через локальный агентный поиск."""

import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import httpx

from search_rl_env.agent.tools import visible_agent_hits
from search_rl_env.evaluation.retrieval import read_evidence
from search_rl_env.search.acceptance import distribution
from search_rl_env.search.agent_search_profile import load_profile, open_agent_search
from search_rl_env.search.local import digest_file
from search_rl_env.search.models import InvalidRequest


async def run(args):
    input_manifest = json.loads((args.dataset / "manifest.json").read_bytes())
    rows_path = args.dataset / "search_calls.jsonl"
    if digest_file(rows_path) != input_manifest["rows_sha256"]:
        raise ValueError("Хеш датасета не соответствует манифесту.")
    qrels = read_evidence(args.qrels) if args.qrels else {}
    profile = load_profile(args.profile)
    counts, latencies, scores = Counter(), [], []
    async with httpx.AsyncClient(timeout=180, trust_env=False) as http:
        search = open_agent_search(args.snapshot, profile, http)
        result_chars = args.max_result_chars
        snippet_chars = args.max_snippet_chars
        if search.window_tokenizer is None:
            result_chars = result_chars or 5000
            snippet_chars = snippet_chars or 2000
        top_k = args.top_k or search.default_top_k
        with rows_path.open(encoding="utf-8") as rows:
            for line in rows:
                row = json.loads(line)
                if (row["panel"] != args.panel or row["corpus_id"] != search.manifest["corpus_id"]
                        or row["corpus_revision"] not in (None, search.manifest["corpus_revision"])):
                    continue
                counts["matching_rows"] += 1
                if not row["ok"] or not row["query_parsed"]:
                    counts["archival_invalid_or_failed"] += 1
                    continue
                started = perf_counter()
                try:
                    candidates, hits = await search.search_stages(
                        row["queries"], corpus_id=row["corpus_id"], corpus_revision=row["corpus_revision"],
                        limit=top_k)
                except InvalidRequest:
                    counts["currently_invalid"] += 1
                    continue
                latencies.append(perf_counter() - started)
                shown = visible_agent_hits(hits, top_k, result_chars, snippet_chars)
                counts["evaluated"] += 1
                counts["empty"] += not shown
                if relevant := qrels.get(row["task_id"]):
                    scores.append((
                        len(relevant.intersection(candidates)) / len(relevant),
                        len(relevant.intersection(hit["doc_id"] for hit in shown)) / len(relevant),
                    ))
                if args.limit and counts["evaluated"] == args.limit:
                    break
    if not counts["evaluated"]:
        raise ValueError("У этого снимка нет подходящих запросов.")
    return {
        "panel": args.panel, "counts": dict(counts), "top_k": top_k,
        "max_result_chars": result_chars, "max_snippet_chars": snippet_chars,
        "dataset_sha256": input_manifest["rows_sha256"], "snapshot": search.manifest,
        "scored_queries": len(scores), "latency_seconds": distribution(latencies),
        "task_qrels_candidate_recall_at_100": mean(score[0] for score in scores) if scores else None,
        "task_qrels_visible_recall": mean(score[1] for score in scores) if scores else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--panel", required=True)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--qrels", type=Path)
    parser.add_argument("--top-k", type=int, choices=range(1, 11))
    parser.add_argument("--max-result-chars", type=int)
    parser.add_argument("--max-snippet-chars", type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.max_result_chars, args.max_snippet_chars, args.limit)):
        parser.error("Лимиты должны быть положительными.")
    print(json.dumps(asyncio.run(run(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
