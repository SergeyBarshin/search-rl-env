"""Dense-поиск по готовому индексу английской Wikipedia от 1 июля 2026 г."""

import asyncio
import json
import os
import sqlite3
from pathlib import Path

from search_rl_env.contracts import SearchHit
from search_rl_env.search.snippets import SnippetTokenSearch

CORPUS = "Sherlock-Comms/wikipedia-en-2026-07-01-passages"
REVISION = "2ecdc0f07cb612ae74c9257c40294c0a9ef34bf8"
INDEX_REVISION = "11e0d44163d5644c7794f309c5241fef2bd9b0ff"
MODEL = "qwen/qwen3-embedding-4b"
COUNT = 17_473_199


def passage_key(passage_id):
    page, chunk = map(int, passage_id.split("#"))
    if page < 0 or not 0 <= chunk < 1_000_000:
        raise ValueError(f"Некорректный ID фрагмента {passage_id}")
    return page * 1_000_000 + chunk


class WikiSearch:
    def __init__(self, folder, encoder):
        import faiss
        import numpy as np

        self.folder = Path(folder)
        self.encoder = encoder
        self.index = faiss.read_index(str(self.folder / "ivfpq.faiss"),
                                      faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY)
        faiss.ParameterSpace().set_index_parameter(self.index, "nprobe", 64)
        self.keys = np.load(self.folder / "passage_keys.npy", mmap_mode="r", allow_pickle=False)
        self.paths = sorted(self.folder.glob("*.jsonl"))
        if (self.index.ntotal != COUNT or self.keys.shape != (COUNT,) or self.index.d != 1024
                or self.index.metric_type != faiss.METRIC_INNER_PRODUCT):
            raise ValueError("Параметры корпуса и индекса расходятся.")

    def lookup(self, vector, limit):
        import faiss
        import numpy as np

        faiss.omp_set_num_threads(1)
        query = np.ascontiguousarray(vector[:, :1024], dtype=np.float32)
        if vector.shape != (1, 2560) or not np.isfinite(query).all() or not np.any(query):
            raise ValueError("Некорректный вектор Qwen3-Embedding-4B.")
        faiss.normalize_L2(query)
        _, positions = self.index.search(query, limit)
        hits = []
        db = sqlite3.connect((self.folder / "locations.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
        try:
            for position in positions[0]:
                if position < 0:
                    continue
                key = int(self.keys[position])
                shard, offset, size = db.execute("SELECT shard, offset, size FROM locations WHERE id=?", (key,)).fetchone()
                with self.paths[shard].open("rb") as source:
                    row = json.loads(os.pread(source.fileno(), size, offset))
                if passage_key(row["id"]) != key:
                    raise ValueError("Текст не совпадает с ID поискового результата.")
                snippet = "\n".join(filter(None, (row["title"], row["section"], row["text"])))
                hits.append(SearchHit(doc_id=row["id"], rank=len(hits) + 1, snippet=snippet))
        finally:
            db.close()
        return hits

    async def search(self, query, *, corpus_id, corpus_revision, limit):
        if (corpus_id, corpus_revision) != (CORPUS, REVISION):
            raise ValueError("Неизвестный снимок Wikipedia.")
        result = await self.encoder.complete(query)
        return await asyncio.to_thread(self.lookup, result.vector, min(limit, 3))


def build_search(folder, encoder, tokenizer):
    return SnippetTokenSearch(WikiSearch(folder, encoder), tokenizer, 256)
