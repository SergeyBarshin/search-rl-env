"""Сверка серверного BM25 и старого Backend без облачных вызовов."""
from contextlib import closing
import importlib.util
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from search_rl_env.overnight import full_remote, run, three
from search_rl_env.overnight.backend import Backend
from search_rl_env.search.agent_search import build_agent_snapshot


@pytest.mark.skipif(not shutil.which("c++"), reason="Нет C++ компилятора")
def test_lexical_wire_and_ranking(tmp_path):
    root = Path(__file__).resolve().parents[2] / "scripts/gcp"
    spec = importlib.util.spec_from_file_location("full_worker", root / "full_worker.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    library = tmp_path / "ranking.so"
    subprocess.run(["c++", "-std=c++17", "-shared", "-fPIC", str(root / "full_bm25.cpp"),
                    "-lsqlite3", "-o", str(library)], check=True)
    path = tmp_path / "index.sqlite"
    docs = [dict(doc_id=f"d{i}", title="green", text=("синий green " * (400 if i == 0 else 10)))
            for i in range(35)]
    build_agent_snapshot(docs, path, corpus_id="toy", corpus_revision="1")
    local = Backend(path)
    with closing(module.Corpus(library)) as server, closing(local.index._connect()) as db:
        for i, row in enumerate(db.execute(
            "SELECT chunk_id,doc_id,title,section,start_char,end_char,text FROM chunks ORDER BY rowid"
        ), 1):
            server.add(dict(id=i, text=row[-1]), row[:-1])

        def call(kind, query, params):
            assert kind == "bm25"
            return server.request(dict(kind=kind, query=query, docs=params), None, None)

        backend = full_remote.FullBackend(SimpleNamespace(call=call), local.manifest, lexical=True)
        for query in ("синий green", "green", "absent", "..."):
            for candidates in (10, 25, 100):
                params = dict(top_k=10, chars=128, candidates=candidates)
                assert backend.search(query, **params) == local.search(query, **params)
                stats, = backend.drain_stats()
                assert stats["rerank_candidates"] == stats["dense_s"] == stats["rerank_s"] == 0


def test_bm25_snapshot_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(three, "ROOT", tmp_path)
    verified = []
    api = SimpleNamespace(verify=lambda: verified.append(True), digest="hash")
    monkeypatch.setattr(three, "Remote", lambda name: api)
    index = dict(index_revision="v1", retrieval="bm25", reranker=None)
    common = dict(benchmark="trust", tasks=["t"], defaults=Backend.defaults, questions_sha256="hash")
    hybrid = dict(index, dense=dict(input_sha256="hash"), retrieval="rerank", reranker={"model": "q"})
    run.write(full_remote.reference("trust") / "manifest.json", dict(common, arm="rerank", index=hybrid))
    path = full_remote.reference("trust", True) / "manifest.json"
    run.write(path, dict(common, arm="bm25", index=index))
    backend = full_remote.make_backend("trust", lexical=True)
    assert backend.kind == "bm25" and backend.manifest == index and verified
    run.write(path, dict(common, arm="bm25", index=dict(index, index_revision="v2")))
    with pytest.raises(ValueError, match="BM25"):
        full_remote.make_backend("trust", lexical=True)
