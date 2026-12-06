import json

import httpx
import pytest

from search_rl_env.search.agent_search import HttpReranker, LocalAgentSearch, build_agent_snapshot
from search_rl_env.search.embedding_index import build_embedding_index
from search_rl_env.search.models import UnknownId


async def test_chunk_dense_and_reranker_share_local_snapshot(tmp_path):
    pytest.importorskip("faiss")
    np = pytest.importorskip("numpy")

    class Encoder:
        manifest = {"model": "fixture", "dimensions": 2}

        async def encode(self, texts, *, query):
            return np.asarray([[1, 0] if "alpha" in text else [0, 1] for text in texts], dtype=np.float32)

    snapshot = tmp_path / "chunk.sqlite"
    build_agent_snapshot([{"doc_id": "a", "text": "key alpha"}, {"doc_id": "b", "text": "key beta"}],
                         snapshot, corpus_id="fixture", corpus_revision="1")
    dense = tmp_path / "dense"
    await build_embedding_index(LocalAgentSearch(snapshot), Encoder(), dense, chunks=True)

    def rerank(request):
        data = json.loads(request.content)
        assert request.url.path == "/v1/rerank"
        assert set(data["documents"]) == {"key alpha", "key beta"}
        return httpx.Response(200, json={"results": [
            {"index": i, "relevance_score": float("beta" in text)} for i, text in enumerate(data["documents"])
        ]})

    scope = {"corpus_id": "fixture", "corpus_revision": "1"}
    plain = LocalAgentSearch(snapshot, dense_path=dense, encoder=Encoder(), mode="dense")
    assert [hit.doc_id for hit in await plain.search("alpha", limit=2, **scope)] == ["a", "b"]
    async with httpx.AsyncClient(transport=httpx.MockTransport(rerank)) as http:
        search = LocalAgentSearch(snapshot, dense_path=dense, encoder=Encoder(),
                                  reranker=HttpReranker(http, "http://localhost/v1", model="fixture", revision="1"))
        candidates, hits = await search.search_stages(["key alpha", "key beta"], limit=2, **scope)
        assert set(candidates) == {"a", "b"}
        assert [hit.doc_id for hit in hits] == ["b", "a"]
        with pytest.raises(UnknownId):
            await search.open_document("a", corpus_id="other", corpus_revision="1", offset=0, limit=1)
