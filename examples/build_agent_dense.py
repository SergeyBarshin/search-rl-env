"""Сборка локального FAISS-снимка для общего чанкового индекса."""

import argparse
import asyncio
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import httpx

from search_rl_env.search.agent_search import LocalAgentSearch
from search_rl_env.search.agent_search_profile import load_encoder, load_profile
from search_rl_env.search.embedding_index import build_embedding_index


async def run(args):
    settings = load_profile(args.profile)["encoder"]
    store = LocalAgentSearch(args.snapshot)
    async with httpx.AsyncClient(timeout=180, trust_env=False) as http:
        encoder = load_encoder(http, settings)
        if args.sample is not None:
            chunk_count = store.manifest["chunks"]
            ids = sorted(random.Random(42).sample(range(1, chunk_count + 1), min(args.sample, chunk_count)))
            rows = [store.embedding_rows(rowid - 1, 1)[0] for rowid in ids]
            batches = [[f"{title}\n{text}" if title else text for _, title, text in rows[i:i + args.batch_size]]
                       for i in range(0, len(rows), args.batch_size)]
            await encoder.encode(batches[0], query=False)
            started = perf_counter()
            for batch in batches:
                await encoder.encode(batch, query=False)
            seconds = perf_counter() - started
            return {"sample_chunks": len(rows), "corpus_chunks": chunk_count, "seconds": seconds,
                    "seed": 42, "median_chars": median(len(text) for _, _, text in rows),
                    "chunks_per_second": len(rows) / seconds,
                    "estimated_encoding_hours": seconds * chunk_count / (len(rows) * 3600)}
        return await build_embedding_index(store, encoder, args.output, batch_size=args.batch_size, chunks=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path)
    target.add_argument("--sample", type=int)
    parser.add_argument("--batch-size", type=int, default=8, choices=range(1, 129))
    args = parser.parse_args()
    if args.sample is not None and not 1 <= args.sample <= 4096:
        parser.error("--sample должен быть в диапазоне 1–4096.")
    print(json.dumps(asyncio.run(run(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
