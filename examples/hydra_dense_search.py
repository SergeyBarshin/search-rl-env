"""Поиск по опубликованным пассажам CoRAG для снимка KILT Wikipedia."""

import asyncio
from bisect import bisect_right
from functools import lru_cache

from search_rl_env.contracts import SearchHit
from search_rl_env.search.snippets import SnippetTokenSearch

CORPUS = "corag/kilt-corpus"
REVISION = "bf95d9b4b19c68420395efad7498d0ef5052ab4b"
INDEX_REVISION = "3323bca563d855b43a5c41e12a4f7fb20e46859b"
SNIPPET_TOKENS = 256


class PassageIndex:
    def __init__(self, folder, encoder):
        import faiss
        import pyarrow.parquet as pq

        self.encoder = encoder
        self.index = faiss.read_index(str(folder / "kilt_qwen.faiss"),
                                      faiss.IO_FLAG_MMAP | faiss.IO_FLAG_READ_ONLY)
        faiss.ParameterSpace().set_index_parameter(self.index, "nprobe", 64)
        self.files = [pq.ParquetFile(p) for p in sorted(folder.glob("train-*.parquet"))]
        self.ends = []
        self.groups = []
        total = 0
        for file in self.files:
            for i in range(file.num_row_groups):
                total += file.metadata.row_group(i).num_rows
                self.ends.append(total)
                self.groups.append((file, i))
        if (total != self.index.ntotal or total != 35_678_076 or self.index.d != 1024
                or self.index.metric_type != faiss.METRIC_INNER_PRODUCT):
            raise ValueError("Индекс и корпус не соответствуют опубликованному снимку.")

    @lru_cache(maxsize=32)
    def group(self, number):
        file, i = self.groups[number]
        return file.read_row_group(i, columns=["id", "contents", "title"])

    def lookup(self, vector, limit):
        import faiss
        import numpy as np

        faiss.omp_set_num_threads(1)
        vector = vector / np.linalg.norm(vector)
        _, hits = self.index.search(vector, limit)
        results = []
        for position in hits[0]:
            if position < 0:
                continue
            pos = int(position)
            group = bisect_right(self.ends, pos)
            row = self.group(group).slice(pos - (self.ends[group - 1] if group else 0), 1).to_pylist()[0]
            if int(row["id"]) != pos:
                raise ValueError("Идентификатор пассажа не совпадает со строкой индекса.")
            body = row["contents"]
            if not body.startswith(row["title"] + "\n"):
                body = row["title"] + "\n" + body
            results.append(SearchHit(doc_id=str(row["id"]), rank=len(results) + 1,
                                     snippet=body.strip()))
        return results

    async def search(self, query, *, corpus_id, corpus_revision, limit):
        if (corpus_id, corpus_revision) != (CORPUS, REVISION):
            raise ValueError("Неизвестная версия корпуса.")
        response = await self.encoder.complete(query)
        return await asyncio.to_thread(self.lookup, response.vector, min(limit, 3))


def build_search(folder, encoder, tokenizer):
    return SnippetTokenSearch(PassageIndex(folder, encoder), tokenizer, SNIPPET_TOKENS)
