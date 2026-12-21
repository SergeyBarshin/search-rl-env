"""BM25 + Nemotron по точному IndexFlatIP. Оценочные метки здесь недоступны."""

from contextlib import closing
from functools import lru_cache
import json
from pathlib import Path
import re
import struct
import threading
from numbers import Integral
from time import monotonic

from search_rl_env.search.agent_search import CANDIDATES, RRF_CONSTANT, _fuse
from search_rl_env.search.local import digest_file
from search_rl_env.search.models import StorageError
from .backend import Backend


def _signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=16)
def _digest(path, signature):
    value = digest_file(path)
    if signature != _signature(path):
        raise StorageError("Снимок изменён во время проверки.")
    return value


def _flat_ip(path, n, d):
    """Только формат IndexIDMap2(IndexFlatIP) с последовательными ID из нашего сборщика."""
    import numpy as np

    # Два заголовка FAISS, массив float32 и массив int64. Незнакомый формат отклоняем.
    header = struct.Struct("<4siqqq?i")
    with path.open("rb") as stream:
        for magic in (b"IxM2", b"IxFI"):
            tag, dim, count, _, _, trained, metric = header.unpack(stream.read(header.size))
            if (tag, dim, count, trained, metric) != (magic, d, n, True, 0):
                raise StorageError("Неверный заголовок FAISS.")
        if stream.read(8) != struct.pack("<Q", n*d):
            raise StorageError("Неверная длина матрицы FAISS.")
        offset = stream.tell()
        stream.seek(offset + n*d*4)
        if stream.read(8) != struct.pack("<Q", n) or stream.tell() + n*8 != path.stat().st_size:
            raise StorageError("Неверная длина таблицы ID FAISS.")
        for start in range(0, n, 65536):
            stop = min(start + 65536, n)
            ids = np.frombuffer(stream.read((stop-start)*8), dtype="<i8")
            if not np.array_equal(ids, np.arange(start+1, stop+1)):
                raise StorageError("FAISS требует последовательных rowid от 1 до N.")
    return np.memmap(path, dtype="<f4", mode="r", offset=offset, shape=(n, d))


class HybridBackend(Backend):
    """encode(query) возвращает вектор, rank(query, texts) — оценки в исходном порядке."""

    def __init__(self, path, dense_path=None, *, encode=None, mode="hybrid", rank=None,
                 encoder_manifest=None, reranker_manifest=None, remote_dense=None, remote_manifest=None):
        super().__init__(path)
        if mode not in ("hybrid", "rerank") or (mode == "rerank" and not callable(rank)):
            raise ValueError("Нужны режим hybrid или rerank и, в режиме rerank, реранкер.")
        self._remote_dense = remote_dense
        if remote_dense is None:
            if dense_path is None or not callable(encode):
                raise ValueError("Нужны кодировщик и локальный снимок FAISS.")
            directory = Path(dense_path).resolve()
            model = json.loads((directory / "manifest.json").read_bytes())
            filename = directory / "index.faiss"
            sig = _signature(filename)
            if (model.get("unit") != "chunk" or model.get("version") != 1
                    or model.get("index") != "IndexIDMap2(IndexFlatIP)"
                    or model["index_sha256"] != _digest(filename, sig)):
                raise StorageError("Неверная версия или контрольная сумма индекса FAISS.")
            self._file, self._signature = filename, sig
            self._vectors = _flat_ip(filename, model["documents"], model["encoder"]["dimensions"])
        else:
            if not callable(remote_dense) or remote_manifest is None or dense_path is not None or encode is not None:
                raise ValueError("Удалённый индекс требует отдельного манифеста.")
            model = dict(remote_manifest)
        if (model["documents"] != self.manifest["chunks"]
                or any(model[k] != self.manifest[k] for k in ("corpus_id", "corpus_revision"))
                or not model.get("encoder")
                or (encoder_manifest is not None and model["encoder"] != encoder_manifest)
                or model["bm25_sha256"] != _digest(self.index.path, _signature(self.index.path))):
            raise StorageError("Снимки BM25, FAISS и кодировщик несовместимы.")
        self._encode, self._rank = encode, rank if mode == "rerank" else None
        self._stats = threading.local()
        self.manifest = dict(self.manifest, dense=model, retrieval=mode, rrf_constant=RRF_CONSTANT,
                             channel_depth=CANDIDATES, rerank_depth=25 if self._rank else 0,
                             reranker=reranker_manifest if self._rank else None)

    def _knn(self, vectors):
        import faiss
        import numpy as np

        batch = np.stack([np.asarray(v, dtype=np.float32).reshape(-1) for v in vectors])
        if (batch.shape[1] != self._vectors.shape[1] or not np.isfinite(batch).all()
                or not (np.linalg.norm(batch, axis=1) > 0).all()):
            raise StorageError("Некорректный вектор запроса.")
        scores, ids = faiss.knn(batch, self._vectors, min(CANDIDATES, len(self._vectors)),
                                metric=faiss.METRIC_INNER_PRODUCT)
        return [[int(i)+1 for i in row[np.lexsort((row, -values))]]
                for row, values in zip(ids, scores, strict=True)]

    def drain_stats(self):
        """Список фактических поисков текущего потока с прошлого чтения."""
        events = getattr(self._stats, "events", [])
        self._stats.events = []
        return events

    def get_stats(self):
        return dict(getattr(self._stats, "last", {}))

    def _fused(self, terms, dense, limit):
        expression = " OR ".join(f'"{term}"' for term in terms)
        deadline = monotonic() + 20
        with closing(self.index._connect()) as db:
            db.set_progress_handler(lambda: int(monotonic() > deadline), 50000)
            pairs = db.execute("""
                SELECT rowid, rank FROM chunk_fts WHERE chunk_fts MATCH ? ORDER BY rank LIMIT ?
                """, (expression, CANDIDATES + 1)).fetchall()
            if len(pairs) > CANDIDATES and pairs[-1][1] == pairs[-2][1]:
                pairs = db.execute("""
                    SELECT chunks.rowid, bm25(chunk_fts) AS score FROM chunk_fts
                    JOIN chunks ON chunks.rowid=chunk_fts.rowid WHERE chunk_fts MATCH ?
                    ORDER BY score, chunk_id LIMIT ?
                    """, (expression, CANDIDATES)).fetchall()
            lexical = [i for i, _ in pairs[:CANDIDATES]]
            ids = sorted(set(lexical).union(dense))
            marks = ",".join("?" for _ in ids)
            found = {rowid: row for rowid, *row in db.execute(f"""
                SELECT rowid, chunk_id, doc_id, title, section, start_char, end_char, text
                FROM chunks WHERE rowid IN ({marks})
                """, ids)}
        scores = dict(pairs)
        lexical.sort(key=lambda i: (scores[i], found[i][0]))
        return _fuse([[found[i] for i in channel] for channel in (lexical, dense)], limit)

    def search(self, query, *, top_k, chars, candidates):
        import numpy as np

        stats = self._stats.last = dict(remote_s=0., encode_s=0., dense_s=0., bm25_rrf_s=0., rerank_s=0.,
                                        rerank_candidates=0)
        if not hasattr(self._stats, "events"):
            self._stats.events = []
        self._stats.events.append(stats)
        if not 1 <= top_k <= candidates <= CANDIDATES or chars < 1:
            raise ValueError("Недопустимый размер выдачи.")
        terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query.casefold())))[:32]
        if not terms:
            return []
        if self._remote_dense is None:
            if _signature(self._file) != self._signature:
                raise StorageError("Векторный снимок изменён.")
            start = monotonic()
            vector = self._encode(query)
            stats["encode_s"] = monotonic() - start
            start = monotonic()
            dense, = self._knn([vector])
            stats["dense_s"] = monotonic() - start
        else:
            start = monotonic()
            try:
                dense = list(self._remote_dense(query))
            finally:
                stats["remote_s"] = monotonic() - start
            n = self.manifest["chunks"]
            if (len(dense) != min(CANDIDATES, n)
                    or any(isinstance(i, bool) or not isinstance(i, Integral) or not 1 <= i <= n for i in dense)
                    or len(set(dense)) != len(dense)):
                raise StorageError("Удалённый dense вернул некорректные ID фрагментов.")
            dense = list(map(int, dense))
        start = monotonic()
        rows = self._fused(terms, dense, candidates)
        stats["bm25_rrf_s"] = monotonic() - start
        if self._rank and rows:
            rows = rows[:25]
            texts = ["\n".join(filter(None, (r[2], r[3], r[6]))) for r in rows]
            stats["rerank_candidates"] = len(rows)
            start = monotonic()
            try:
                scores = np.asarray(self._rank(query, texts), dtype=float)
            finally:
                stats["rerank_s"] = monotonic() - start
            if scores.shape != (len(rows),) or not np.isfinite(scores).all():
                raise StorageError("Некорректный ответ реранкера.")
            rows = [rows[i] for i in sorted(range(len(rows)), key=lambda i: (-scores[i], rows[i][0]))]
        hits, seen = [], set()
        for chunk, doc, title, _, offset, _, text in rows:
            if doc in seen:
                continue
            seen.add(doc)
            hits.append(dict(chunk_id=chunk, document_id=doc, title=title, offset=offset,
                             rank=len(hits)+1, text=text[:chars]))
            if len(hits) == top_k:
                break
        return hits
