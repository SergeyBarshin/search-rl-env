"""Полностью удалённые поиск и чтение. Локальный индекс открывается только при проверке."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import csv
from pathlib import Path
import threading
import time

from . import run, three
from .backend import Backend


class FullBackend:
    defaults = Backend.defaults
    ranges = Backend.ranges

    def __init__(self, api, manifest, *, lexical=False):
        self.kind = "bm25" if lexical else "search"
        self.api = api
        self.manifest = manifest
        self._stats = threading.local()

    def drain_stats(self):
        events = getattr(self._stats, "events", [])
        self._stats.events = []
        return events

    def _call(self, kind, query, **params):
        start = time.monotonic()
        result = self.api.call(kind, query, params)
        if kind == "open" and result.get("invalid_offset"):
            raise ValueError("Offset")
        try:
            rows = result["rows"]
            if not isinstance(rows, list) or len(rows) > params.get("top_k", 1):
                raise ValueError("Нарушена длина выдачи")
            for rank, row in enumerate(rows, 1):
                if (row["rank"] != rank or not isinstance(row["document_id"], str)
                        or not isinstance(row["text"], str) or len(row["text"]) > params["chars"]):
                    raise ValueError("Нарушен формат выдачи")
                if kind == self.kind and not row["chunk_id"]:
                    raise ValueError("Нет ID фрагмента")
                if kind == "open" and row["document_id"] != params["document_id"]:
                    raise ValueError("Открыт другой документ")
                if kind == "find" and row["document_id"] not in params["document_ids"]:
                    raise ValueError("Найден посторонний документ")
            if kind == self.kind:
                stats = dict(result["stats"], remote_s=time.monotonic()-start)
                if not 0 <= stats["rerank_candidates"] <= min(25, params["candidates"]) or stats["rerank_s"] < 0:
                    raise ValueError("Некорректная статистика реранкера")
                if kind == "bm25" and (stats["rerank_candidates"] or stats["rerank_s"] or stats["dense_s"]):
                    raise ValueError("Для BM25 вызваны модели")
                if not hasattr(self._stats, "events"):
                    self._stats.events = []
                self._stats.events.append(stats)
            return rows
        except (KeyError, ValueError, TypeError) as exc:
            three._STATE.failure = "Некорректный ответ поискового сервера"
            raise three.Unavailable(three._STATE.failure) from exc

    def search(self, query, *, top_k, chars, candidates):
        return self._call(self.kind, query, top_k=top_k, chars=chars, candidates=candidates)

    def open(self, document_id, offset, *, chars):
        return self._call("open", "", document_id=document_id, offset=offset, chars=chars)

    def find(self, document_ids, query, *, top_k, chars):
        return self._call("find", query, document_ids=document_ids, top_k=top_k, chars=chars)


def reference(name, lexical=False):
    return three.ROOT / "direct" / name / ("bm25" if lexical else "rerank")


def make_backend(name, lexical=False):
    api = three.Remote(name)
    api.verify()
    source = run.load(reference(name) / "manifest.json")
    index = source["index"]
    if (source["benchmark"] != name or source["arm"] != "rerank"
            or index["dense"]["input_sha256"] != api.digest
            or source["defaults"] != FullBackend.defaults):
        raise ValueError("Сервер несовместим с контрольным запуском")
    if lexical:
        baseline = run.load(reference(name, True) / "manifest.json")
        expected = {k: v for k, v in index.items()
                    if k not in {"dense", "channel_depth", "rerank_depth", "rrf_constant"}}
        expected.update(retrieval="bm25", reranker=None)
        if (baseline["arm"] != "bm25" or baseline["index"] != expected
                or any(baseline[k] != source[k] for k in ("benchmark", "defaults", "tasks", "questions_sha256"))):
            raise ValueError("Снимок BM25 не совпадает с сервером")
        index = baseline["index"]
    return FullBackend(api, index, lexical=lexical)


def compare_task(backend, local, question, raw):
    """Сверяем ID и порядок по исходному checkpoint без qrels, тексты по снимку."""
    hits = backend.search(question, **backend.defaults)
    backend.drain_stats()
    chunks = [h["chunk_id"] for h in hits]
    docs = [h["document_id"] for h in hits]
    record = dict(task_id=raw["task_id"], chunks=chunks, docs=docs,
                  ids_ok=chunks == raw["chunks"] and docs == raw["docs"],
                  contents_ok=False, open_ok=False, find_ok=False)
    if not hits:
        return record
    with closing(local.index._connect()) as db:
        expected = []
        for rank, chunk in enumerate(chunks, 1):
            row = db.execute("SELECT doc_id,title,start_char,text FROM chunks WHERE chunk_id=?",
                             (chunk,)).fetchone()
            if row is None:
                return record
            doc, title, offset, text = row
            expected.append(dict(document_id=doc, title=title, offset=offset, chunk_id=chunk,
                                 text=text[:backend.defaults["chars"]], rank=rank))
    record["contents_ok"] = hits == expected
    head = expected[0]
    doc, offset = head["document_id"], head["offset"]
    target = local.open(doc, offset, chars=384)
    record["open_ok"] = backend.open(doc, offset, chars=384) == target
    query = target[0]["text"][:24].strip()
    target = local.find([doc], query, top_k=2, chars=256)
    record["find_ok"] = bool(target) and backend.find([doc], query, top_k=2, chars=256) == target
    return record


def check(name, workers, lexical=False):
    backend = make_backend(name, lexical=lexical)
    base = reference(name, lexical)
    filename = f"{name}-bm25.json" if lexical else f"{name}.json"
    job = backend.api.prefix.split("/")[-1]
    output = three.ROOT / "parity" / job / filename
    manifest = run.load(base / "manifest.json")
    n = 100 if name == "hotpot" else 50
    tasks = run.load(run.DATA / f"{name}.json")["evaluation"][:n]
    snapshot, folder = run.PATHS[name]
    source = folder / "queries.tsv"
    if (len(set(tasks)) != n or tasks != manifest["tasks"]
            or three.sha(source) != manifest["questions_sha256"]):
        raise ValueError("Контрольная панель изменилась")
    with source.open() as stream:
        questions = dict(csv.reader(stream, delimiter="\t"))
    local = Backend(snapshot)
    if local.manifest["index_revision"] != backend.manifest["index_revision"]:
        raise ValueError("Локальная ревизия не совпала")
    report = dict(benchmark=name, job=job, input_sha256=backend.api.digest,
                  code_sha256=three.sha(Path(__file__)), passed=False, rows=[])
    if lexical:
        report["arm"] = "bm25"
    run.write(output, report)

    def compare(task):
        path = base / "checkpoints" / f"{run.digest(task)}.json"
        raw = run.load(path)
        if raw["task_id"] != task or "evidence" in raw or "gold" in raw:
            raise ValueError("Ожидался исходный checkpoint без оценок")
        return compare_task(backend, local, questions[task], raw)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, record in enumerate(pool.map(compare, tasks), 1):
            report["rows"].append(record)
            if i % 10 == 0:
                run.write(output, report)
                print(name, i, "/", n, flush=True)
    keys = ("ids_ok", "contents_ok", "open_ok", "find_ok")
    counts = {key: sum(row[key] for row in report["rows"]) for key in keys}
    report.update(counts=counts, passed=all(value == n for value in counts.values()))
    run.write(output, report)
    print(name, counts, flush=True)
    return report["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=run.PATHS)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 13))
    parser.add_argument("--execute", action="store_true", required=True)
    parser.add_argument("--lexical", action="store_true", help="Сверить только BM25")
    args = parser.parse_args()
    default = ("trust", "hotpot") if args.lexical else run.PATHS
    checks = [check(name, args.workers, args.lexical) for name in ([args.benchmark] if args.benchmark else default)]
    if not all(checks):
        raise SystemExit("Есть расхождения с контрольным поиском")


if __name__ == "__main__":
    main()
