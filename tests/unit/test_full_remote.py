"""Клиент полного поискового сервера без сетевого доступа."""
from types import SimpleNamespace

import pytest

from search_rl_env.overnight import full_remote, three
from search_rl_env.search.agent_search import build_agent_snapshot


@pytest.fixture
def pair(tmp_path):
    path = tmp_path / "test.sqlite"
    docs = [dict(doc_id=f"d{i}", title=f"Title {i}", text=f"evidence {i}") for i in range(3)]
    build_agent_snapshot(docs, path, corpus_id="toy", corpus_revision="1")
    local = full_remote.Backend(path)

    def call(kind, query, params):
        if kind == "open":
            assert query == ""
            return dict(rows=local.open(**params))
        rows = getattr(local, kind)(query=query, **params)
        return dict(rows=rows, stats=dict(rerank_candidates=3, rerank_s=0.1))

    client = full_remote.FullBackend(SimpleNamespace(call=call), local.manifest)
    return local, client


def test_parity_and_rank_order(pair):
    local, client = pair
    hits = local.search("evidence", **local.defaults)
    raw = dict(task_id="t", chunks=[r["chunk_id"] for r in hits], docs=[r["document_id"] for r in hits])
    record = full_remote.compare_task(client, local, "evidence", raw)
    assert all(record[key] for key in ("ids_ok", "contents_ok", "open_ok", "find_ok"))
    raw["chunks"].reverse()
    assert not full_remote.compare_task(client, local, "evidence", raw)["ids_ok"]


def test_remote_stats_and_offset(pair):
    _, client = pair
    client.search("evidence", **client.defaults)
    assert client.drain_stats()[0]["rerank_candidates"] == 3
    assert client.drain_stats() == []
    client.api.call = lambda *args: dict(invalid_offset=True)
    with pytest.raises(ValueError, match="Offset"):
        client.open("d1", 999, chars=100)


def test_wrong_document_rejected(pair, monkeypatch):
    _, client = pair
    monkeypatch.setattr(three._STATE, "failure", None, raising=False)
    client.api.call = lambda *args: dict(rows=[dict(document_id="d0", text="evidence", rank=1)])
    with pytest.raises(three.Unavailable):
        client.find(["d1"], "evidence", top_k=1, chars=100)
    assert three._STATE.failure
