"""Документы, фрагменты, проверка удалённого поиска и локального IndexFlatIP."""
import json

import pytest

from search_rl_env.overnight.hybrid_backend import HybridBackend
from search_rl_env.search.agent_search import LocalAgentSearch, build_agent_snapshot
from search_rl_env.search.embedding_index import build_embedding_index
from search_rl_env.search.models import StorageError


@pytest.fixture
def snapshot(tmp_path):
    p = tmp_path / "test.sqlite"
    docs = [dict(doc_id=f"d{i}", title=f"Title {i}", text=f"evidence {i}") for i in range(32)]
    build_agent_snapshot(docs, p, corpus_id="toy", corpus_revision="1")
    return p


def remote(snapshot, ids, **kwargs):
    store = LocalAgentSearch(snapshot)
    manifest = dict(corpus_id="toy", corpus_revision="1", documents=store.manifest["chunks"],
                    bm25_sha256=store.snapshot_digest, encoder={"model": "toy"})
    return HybridBackend(snapshot, remote_dense=lambda q: ids, remote_manifest=manifest, **kwargs)


def test_remote_rerank(snapshot):
    def rank(query, texts):
        assert query == "nothing"
        assert texts[0] == "Title 31\nevidence 31"
        return list(range(len(texts)))

    backend = remote(snapshot, range(32, 0, -1), mode="rerank", rank=rank)
    result = backend.search("nothing", **backend.defaults)
    assert result[0]["document_id"] == "d7"
    assert backend.open("d7", 0, chars=100)[0]["text"] == "evidence 7"
    assert backend.search("nothing", top_k=2, candidates=10, chars=4)[0]["text"] == "evid"
    assert [s["rerank_candidates"] for s in backend.drain_stats()] == [25, 10]
    assert backend.drain_stats() == []


@pytest.mark.parametrize("ids", [[1]*32, range(32), range(1,32), range(2,34)])
def test_bad_ids(snapshot, ids):
    api = remote(snapshot, ids)
    with pytest.raises(StorageError):
        api.search("evidence", **api.defaults)


def test_bad_ranker(snapshot):
    api = remote(snapshot, range(1,33), mode="rerank", rank=lambda q, t: [float("nan")]*len(t))
    with pytest.raises(StorageError):
        api.search("evidence", **api.defaults)


async def test_local_matches_remote_and_repo(snapshot, tmp_path):
    pytest.importorskip("faiss")
    np = pytest.importorskip("numpy")

    class Encoder:
        manifest = {"model": "toy", "dimensions": 2}

        async def encode(self, texts, *, query):
            return np.array([[i, 1] for i in range(len(texts))], dtype="float32")

    path = tmp_path / "dense"
    await build_embedding_index(LocalAgentSearch(snapshot), Encoder(), path, batch_size=32, chunks=True)
    local = HybridBackend(snapshot, path, encode=lambda q: [1, 0])
    original = LocalAgentSearch(snapshot, dense_path=path, encoder=Encoder())
    ids = remote(snapshot, range(32,0,-1))
    query = "evidence 1"
    result = local.search(query, **local.defaults)
    assert ids.search(query, **ids.defaults) == result
    assert [r["chunk_id"] for r in result] == [
        r[0] for r in original._candidates(query, np.array([[1,0]], dtype="float32"))[:10]]
    metadata = json.loads((path/"manifest.json").read_text())
    metadata["corpus_revision"] = "2"
    with pytest.raises(StorageError):
        HybridBackend(snapshot, remote_dense=lambda q: [], remote_manifest=metadata)
