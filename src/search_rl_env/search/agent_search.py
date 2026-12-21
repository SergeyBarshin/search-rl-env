"""Локальный снимок чанков и операции поиска и навигации для агента."""

from collections import defaultdict
from contextlib import closing
import hashlib
import math
import json
import os
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

from pydantic import Field

from search_rl_env.contracts.types import AgentSearchHit

from .environments import CorpusDocument
from .local import digest_file, fingerprint, joined_thread, require_standalone
from .models import InvalidRequest, StorageError, UnknownId
from .snippet_window import token_prefix


INDEX_VERSION = "agent-chunk-fts5-v1"
DEFAULT_CHUNK_CHARS = 1800
CANDIDATES = 100
RRF_CONSTANT = 60
PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")
HEADING = re.compile(r"(?m)^(#{1,6})[ \t]+([^\n]+)")


class AgentCorpusDocument(CorpusDocument):
    # Некоторые документы BrowseComp длиннее лимита синтетических сред.
    text: str = Field(min_length=1)


def chunk_ranges(text, limit):
    headings = list(HEADING.finditer(text))
    boundaries = [0, *(match.start() for match in headings if match.start()), len(text)]
    section = []
    section_index = 0
    for start, end in zip(boundaries, boundaries[1:]):
        if section_index < len(headings) and headings[section_index].start() == start:
            match = headings[section_index]
            level = len(match[1])
            section = [(depth, title) for depth, title in section if depth < level]
            section.append((level, match[2].strip()[:200]))
            section_index += 1
        label = " / ".join(title for _, title in section)
        while start < end:
            stop = min(start + limit, end)
            if stop < end:
                breaks = list(PARAGRAPH_BREAK.finditer(text, start + limit // 2, stop))
                if breaks:
                    stop = breaks[-1].end()
                else:
                    space = text.rfind(" ", start + limit // 2, stop)
                    if space >= start + limit // 2:
                        stop = space + 1
            if text[start:stop].strip():
                yield start, stop, label
            start = stop


def build_agent_snapshot(documents, output, *, corpus_id, corpus_revision=None, chunk_chars=DEFAULT_CHUNK_CHARS):
    if not corpus_id.strip() or not 1 <= chunk_chars <= 8000:
        raise ValueError("Недопустимый корпус или размер чанка.")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256()
    document_count = chunk_count = 0
    with TemporaryDirectory(prefix=".agent-index-", dir=output.parent) as tmp:
        staged = Path(tmp) / "search.sqlite"
        with closing(sqlite3.connect(staged)) as db:
            db.executescript("""
                CREATE TABLE manifest (value TEXT NOT NULL);
                CREATE TABLE documents (doc_id TEXT PRIMARY KEY, title TEXT NOT NULL, text TEXT NOT NULL);
                CREATE TABLE chunks (chunk_id TEXT UNIQUE NOT NULL, doc_id TEXT NOT NULL,
                    title TEXT NOT NULL, section TEXT NOT NULL, start_char INTEGER NOT NULL,
                    end_char INTEGER NOT NULL, text TEXT NOT NULL);
                CREATE VIRTUAL TABLE chunk_fts USING fts5(title, section, text, content='chunks',
                    content_rowid='rowid', tokenize='unicode61');
            """)
            for document in documents:
                document = AgentCorpusDocument.model_validate(document)
                doc_id, title, text = document.doc_id, document.title, document.text
                source_hash.update(document.model_dump_json().encode() + b"\n")
                db.execute("INSERT INTO documents VALUES (?, ?, ?)", (doc_id, title, text))
                document_count += 1
                revision = hashlib.sha256(text.encode()).hexdigest()
                chunks = [
                    (fingerprint([doc_id, revision, INDEX_VERSION, start, end]), doc_id, title,
                     section, start, end, text[start:end])
                    for start, end, section in chunk_ranges(text, chunk_chars)
                ]
                db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)", chunks)
                chunk_count += len(chunks)
            if not chunk_count:
                raise ValueError("Корпус не содержит индексируемых фрагментов.")
            db.execute("INSERT INTO chunk_fts(chunk_fts) VALUES ('rebuild')")
            manifest = {
                "version": INDEX_VERSION, "corpus_id": corpus_id,
                "corpus_revision": corpus_revision or source_hash.hexdigest(),
                "source_sha256": source_hash.hexdigest(), "chunk_chars": chunk_chars,
                "documents": document_count, "chunks": chunk_count, "sqlite_version": sqlite3.sqlite_version,
            }
            manifest["index_revision"] = fingerprint(manifest)
            db.execute("INSERT INTO manifest VALUES (?)", (json.dumps(manifest),))
            db.commit()
            if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                raise StorageError("Проверка локального снимка не пройдена.")
        os.link(staged, output)
    return manifest


class LocalAgentSearch:
    def __init__(self, path, *, dense_path=None, encoder=None, reranker=None, mode='hybrid',
                 rerank_depth=CANDIDATES, default_top_k=5, output_window=None):
        self.path = Path(path).resolve()
        require_standalone(self.path)
        self._signature = self._stat()
        with closing(self._connect()) as db:
            self.manifest = json.loads(db.execute("SELECT value FROM manifest").fetchone()[0])
        if self.manifest["version"] != INDEX_VERSION:
            raise StorageError("Версия снимка поиска не поддерживается.")
        if (dense_path is None) != (encoder is None) or mode not in {"dense", "hybrid"}:
            raise ValueError("Для dense нужны индекс, эмбеддер и допустимый режим.")
        if mode == "dense" and dense_path is None:
            raise ValueError("Для dense нужен векторный индекс.")
        if type(rerank_depth) is not int or not 1 <= rerank_depth <= CANDIDATES:
            raise ValueError("Глубина реранкинга должна быть от 1 до 100.")
        if type(default_top_k) is not int or not 1 <= default_top_k <= 10:
            raise ValueError("Размер выдачи должен быть от 1 до 10.")
        self.window_tokenizer = None
        if output_window is not None:
            from tokenizers import Tokenizer

            path = Path(output_window["tokenizer_path"])
            if digest_file(path) != output_window["tokenizer_sha256"]:
                raise ValueError("Хеш токенизатора выдачи отличается от профиля.")
            cap = output_window["max_tokens"]
            if type(cap) is not int or cap < 1:
                raise ValueError("Лимит токенов ИК должен быть положительным целым.")
            self.window_tokenizer = Tokenizer.from_file(str(path))
            self.window_tokenizer.no_truncation()
            self.window_tokenizer.no_padding()
            self.manifest["output_window"] = dict(output_window)
        self.rerank_depth = rerank_depth
        self.default_top_k = default_top_k
        self.manifest["default_top_k"] = default_top_k
        if reranker:
            self.manifest["rerank_depth"] = rerank_depth
        self.encoder, self.reranker, self.mode = encoder, reranker, mode
        self.dense = self._load_dense(Path(dense_path)) if dense_path is not None else None
        self.manifest["retrieval"] = mode if self.dense is not None else "bm25"
        self.manifest["reranker"] = reranker.manifest if reranker else None

    @property
    def snapshot_digest(self):
        self.assert_snapshot()
        return digest_file(self.path)

    def assert_snapshot(self):
        if self._stat() != self._signature:
            raise StorageError("Поисковый снимок изменён.")

    def _load_dense(self, path):
        import faiss

        model = json.loads((path / "manifest.json").read_bytes())
        filename = path / "index.faiss"
        if (model.get("unit") != "chunk" or model["bm25_sha256"] != self.snapshot_digest
                or model["encoder"] != self.encoder.manifest or model["index_sha256"] != digest_file(filename)
                or model["corpus_id"] != self.manifest["corpus_id"]
                or model["corpus_revision"] != self.manifest["corpus_revision"]):
            raise StorageError("Векторный индекс не соответствует корпусу и эмбеддеру.")
        index = faiss.read_index(str(filename))
        if (not isinstance(index, faiss.IndexIDMap2) or index.ntotal != self.manifest["chunks"]
                or index.d != self.encoder.manifest["dimensions"]
                or index.metric_type != faiss.METRIC_INNER_PRODUCT):
            raise StorageError("Неверный формат векторного индекса.")
        self.manifest["dense"] = model
        return index

    def embedding_rows(self, after, size):
        with closing(self._connect()) as db:
            return db.execute("""
                SELECT rowid, trim(title || char(10) || section), text
                FROM chunks WHERE rowid > ? ORDER BY rowid LIMIT ?
            """, (after, size)).fetchall()

    def _stat(self):
        stat = self.path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def _connect(self):
        self.assert_snapshot()
        return sqlite3.connect(self.path.as_uri() + "?mode=ro&immutable=1", uri=True)

    def _scope(self, corpus_id, corpus_revision):
        if (corpus_id != self.manifest["corpus_id"] or
                corpus_revision not in (None, self.manifest["corpus_revision"])):
            raise UnknownId("Неизвестный корпус или ревизия.")

    def _candidates(self, query, vector):
        terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query.casefold())))
        if not terms:
            raise InvalidRequest("Запрос должен содержать слова.")
        with closing(self._connect()) as db:
            rankings = []
            if vector is None or self.mode == "hybrid":
                expression = " OR ".join(f'"{term}"' for term in terms[:32])
                rankings.append([row[0] for row in db.execute("""
                    SELECT chunks.rowid FROM chunk_fts JOIN chunks ON chunks.rowid = chunk_fts.rowid
                    WHERE chunk_fts MATCH ? ORDER BY bm25(chunk_fts), chunk_id LIMIT ?
                """, (expression, CANDIDATES))])
            if vector is not None:
                scores, ids = self.dense.search(vector, CANDIDATES)
                rankings.append([int(rowid) for _, rowid in sorted(
                    zip(scores[0], ids[0], strict=True), key=lambda pair: (-pair[0], pair[1])
                ) if rowid >= 0])
            identifiers = sorted({rowid for ranking in rankings for rowid in ranking})
            if not identifiers:
                return []
            marks = ", ".join("?" for _ in identifiers)
            found = {rowid: row for rowid, *row in db.execute(f"""
                SELECT rowid, chunk_id, doc_id, title, section, start_char, end_char, text
                FROM chunks WHERE rowid IN ({marks})
            """, identifiers)}
        return _fuse([[found[rowid] for rowid in ranking] for ranking in rankings], CANDIDATES)

    async def search_stages(self, queries, *, corpus_id, corpus_revision, limit):
        self._scope(corpus_id, corpus_revision)
        vectors = await self.encoder.encode(queries, query=True) if self.dense is not None else None
        retrieved, rankings = [], []
        for position, query in enumerate(queries):
            candidates = await joined_thread(
                self._candidates, query, vectors[position:position + 1] if vectors is not None else None)
            retrieved.append(candidates)
            if self.reranker and candidates:
                candidates = await self.reranker.rank(query, candidates[:self.rerank_depth])
            rankings.append(candidates)
        hits = []
        for rank, (chunk_id, doc_id, title, section, start, end, text) in enumerate(_fuse(rankings, limit), 1):
            if self.window_tokenizer is not None:
                text = token_prefix(text, self.window_tokenizer, self.manifest["output_window"]["max_tokens"])
                end = start + len(text)
            hits.append(AgentSearchHit(chunk_id=chunk_id, doc_id=doc_id, title=title, section=section,
                                       offset=start, end_offset=end, snippet=text, rank=rank))
        return [row[1] for row in _fuse(retrieved, CANDIDATES)], hits

    async def search_many(self, queries, *, corpus_id, corpus_revision, limit):
        _, hits = await self.search_stages(queries, corpus_id=corpus_id, corpus_revision=corpus_revision, limit=limit)
        return hits

    async def search(self, query, *, corpus_id, corpus_revision, limit):
        return await self.search_many([query], corpus_id=corpus_id, corpus_revision=corpus_revision, limit=limit)

    def _document(self, doc_id):
        with closing(self._connect()) as db:
            row = db.execute("SELECT text FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
        if row is None:
            raise UnknownId("Неизвестный документ.")
        return row[0]

    async def open_document(self, doc_id, *, corpus_id, corpus_revision, offset, limit):
        self._scope(corpus_id, corpus_revision)
        text = await joined_thread(self._document, doc_id)
        if offset > len(text):
            raise InvalidRequest("Offset за пределами документа.")
        end = min(offset + limit, len(text))
        return {"doc_id": doc_id, "text": text[offset:end], "offset": offset, "end_offset": end,
                "next_offset": end if end < len(text) else None}

    async def find_document(self, doc_id, *, corpus_id, corpus_revision, pattern, max_chars):
        self._scope(corpus_id, corpus_revision)
        text = await joined_thread(self._document, doc_id)
        matches = []
        start = 0
        remaining = max_chars
        for _ in range(5):
            offset = text.find(pattern, start)
            if offset < 0 or len(pattern) > remaining:
                break
            end = offset + len(pattern)
            context_chars = min(96, (remaining - len(pattern)) // 2)
            left, right = max(0, offset - context_chars), min(len(text), end + context_chars)
            matches.append({"match_offset": offset, "match_end_offset": end, "offset": left,
                            "end_offset": right, "text": text[left:right]})
            start = end
            remaining -= right - left
        return {"doc_id": doc_id, "matches": matches, "truncated": text.find(pattern, start) >= 0}


def _fuse(rankings, limit):
    if len(rankings) == 1:
        return rankings[0][:limit]
    scores = defaultdict(float)
    found = {}
    for ranking in rankings:
        for rank, row in enumerate(ranking, 1):
            scores[row[0]] += 1 / (RRF_CONSTANT + rank)
            found[row[0]] = row
    return [found[key] for key in sorted(scores, key=lambda identifier: (-scores[identifier], identifier))[:limit]]


class HttpReranker:
    def __init__(self, http, base_url, *, model, revision):
        self.http = http
        self.endpoint = base_url.rstrip("/") + "/rerank"
        self.manifest = {"model": model, "revision": revision}

    async def rank(self, query, candidates):
        response = await self.http.post(self.endpoint, json={
            "model": self.manifest["model"], "query": query, "return_documents": False,
            "documents": ["\n".join(filter(None, (row[2], row[3], row[6]))) for row in candidates],
        })
        response.raise_for_status()
        scores = {}
        for result in response.json()["results"]:
            index, score = result["index"], result["relevance_score"]
            if (type(index) is not int or index in scores or type(score) not in {int, float}
                    or not math.isfinite(score)):
                raise StorageError("Неверный ответ реранкера.")
            scores[index] = score
        if set(scores) != set(range(len(candidates))):
            raise StorageError("Ответ реранкера не покрывает пул кандидатов.")
        return [candidates[i] for i in sorted(scores, key=lambda i: (-scores[i], candidates[i][0]))]
