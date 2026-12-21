"""Проверка эквивалентности вызовов, учёта и изоляции программируемого поиска."""

import asyncio
import json

import pytest

from search_rl_env.overnight.interfaces import Interface


class DummyBackend:
    defaults = {"top_k": 2, "chars": 256, "candidates": 10}
    ranges = {"top_k": (1, 10), "chars": (128, 1800), "candidates": (10, 100)}
    documents = {"a": "prefix " + "x" * 800, "b": "y" * 800 + " suffix"}

    def __init__(self):
        self.calls = []

    def search(self, query, *, top_k, chars, candidates):
        self.calls.append((query, top_k, chars, candidates))
        if query == "fail":
            raise RuntimeError("private diagnostic")
        return [self.row(doc, i, 0, chars) for i, doc in enumerate(list(self.documents)[:top_k], 1)]

    def row(self, doc, rank, offset, chars):
        return dict(document_id=doc, chunk_id=f"{doc}:0", rank=rank, offset=offset,
                    text=self.documents[doc][offset:offset + chars])

    def open(self, doc, offset, *, chars):
        return [self.row(doc, 1, offset, chars)] if offset < len(self.documents[doc]) else []

    def find(self, ids, query, *, top_k, chars):
        docs = [doc for doc in ids if query in self.documents[doc]]
        return [self.row(doc, i, self.documents[doc].index(query), chars)
                for i, doc in enumerate(docs[:top_k], 1)]


def interface(mode, **limits):
    defaults = dict(operations=8, reads=4, candidates=200, output_chars=30000)
    return Interface(mode, DummyBackend(), defaults | limits)


async def invoke(api, name="search_corpus", **kwargs):
    tool = next(t for t in api.tools() if t.name == name)
    response = await tool.on_invoke_tool(None, json.dumps(kwargs))
    assert api.events[-1]["observation"] == response
    return json.loads(response) if response else None


async def test_equivalent_operations():
    a, b, c = map(interface, "ABC")
    assert [t.name for t in c.tools()] == ["python"]
    assert set(a.tools()[0].params_json_schema["properties"]) == {"query"}
    assert b.tools()[0].params_json_schema["properties"]["chars"]["minimum"] == 128
    for name, args in (
        ("search_corpus", {"query": "q"}),
        ("open_document", {"document_id": "a", "offset": 806}),
        ("search_document", {"document_ids": ["b"], "query": "suffix"}),
    ):
        code = f"{name}(" + ", ".join(f"{key}={value!r}" for key, value in args.items()) + ")"
        fixed = await invoke(a, name, **args)
        assert fixed == await invoke(b, name, **args) == await invoke(c, "python", code=code)
        assert fixed == c.events[-2]["rows"]
    assert fixed[0]["text"] == "suffix"
    assert a.summary()["reads"] == 2
    assert a.summary()["operations"] == 3
    assert a.events[2]["rows"][0]["text"] == "x"
    assert await invoke(a, "open_document", document_id="a", offset=807) == []
    assert await invoke(a, "search_document", document_ids=["a"], query="suffix") == []


async def test_overrides_are_applied_and_unsupported_options_rejected():
    a, b = map(interface, "AB")
    assert "error" in await invoke(a, query="x", top_k=1)
    for params in ({"chars": 127}, {"mode": "hybrid"}, {"top_k": True}, {"candidates": 101}):
        assert "error" in await invoke(b, query="x", **params)
    assert "error" in await invoke(b, "open_document", document_id="missing", offset=0)
    assert b.summary()["operations"] == 0
    overrides = dict(chars=128, top_k=1, candidates=15)
    rows = await invoke(b, query="x", **overrides)
    assert len(rows) == 1 and len(rows[0]["text"]) == 128
    assert b.backend.calls == [("x", 1, 128, 15)]
    assert b.events[-2]["requested"] == b.events[-2]["params"] == overrides
    assert b.summary()["overrides"] == [overrides]


async def test_count_nested_operations_and_filter_documents():
    c = interface("C", operations=3)
    result = await invoke(c, "python", code="""
by_id = {}
for q in ['a', 'b', 'c']:
    for row in search_corpus(q, chars=128):
        if row['document_id'] == 'b':
            by_id[row['document_id']] = row
list(by_id.values())
""")
    assert [r["document_id"] for r in result] == ["b"]
    summary = c.summary()
    assert summary["python_calls"] == summary["tool_calls"] == 1
    assert summary["operations"] == len(c.backend.calls) == 3
    assert summary["backend_ids"] == ["a", "b"]
    assert summary["shown_ids"] == ["b"]
    assert "limit" in (await invoke(c, "python", code="search_corpus('four')"))["error"]
    assert len(c.backend.calls) == 3


async def test_candidate_limit_and_failed_operations():
    c = interface("C", candidates=20, reads=0)
    error = await invoke(c, "python", code="search_corpus('fail')")
    assert "private diagnostic" not in str(error)
    assert c.events[0]["error"] == "RuntimeError"
    error = await invoke(c, "python", code="search_corpus('q')\n1/0")
    assert "error" in error
    assert "Read limit" in (await invoke(c, "python", code="open_document('a', 0)"))["error"]
    assert "Candidate budget" in (await invoke(c, "python", code="search_corpus('q')"))["error"]
    assert c.summary()["operations"] == 2
    assert c.summary()["candidates"] == 20


async def test_python_unknown_provenance_and_isolation(tmp_path, monkeypatch):
    file = tmp_path / "secret.txt"
    file.write_text("hidden-content")
    monkeypatch.setenv("FAKE_KEY", "hidden-content")
    c = interface("C")
    value = await invoke(c, "python", code="x = search_corpus('abc')\nx[0]['text'][:5]")
    assert value == "prefi" and c.summary()["shown_ids"] is None
    for code in ("x", f"open({str(file)!r}).read()", "import socket", "import os\nos.getenv('FAKE_KEY')"):
        result = await invoke(c, "python", code=code)
        assert "error" in result and "hidden-content" not in str(result)
    other = interface("C")
    assert "error" in await invoke(other, "python", code="open_document('a', 0)")
    assert other.summary()["backend_ids"] == []


@pytest.mark.parametrize("mode", ["A", "B", "C"])
async def test_output_budget(mode):
    api = interface(mode, output_chars=400)
    result = await (invoke(api, "python", code="search_corpus('q')") if mode == "C" else invoke(api, query="q"))
    assert [row["document_id"] for row in result] == ["a"]
    assert api.events[-1]["truncated"]
    assert api.summary()["shown_ids"] == ["a"]
    assert api.summary()["backend_ids"] == ["a", "b"]
    assert api.summary()["output_chars"] <= 400


async def test_concurrent_calls_share_limit():
    api = interface("B", operations=1)
    results = await asyncio.gather(invoke(api, query="q"), invoke(api, query="r"))
    assert sum("error" in r for r in results) == 1
    assert len(api.backend.calls) == 1


async def test_sandbox_timeout_keeps_costs():
    api = interface("C")
    response = await invoke(api, "python", code="search_corpus('q')\nwhile True: pass")
    assert "Timeout" in response["error"]
    summary = api.summary()
    assert summary["timeouts"] == summary["tool_errors"] == 1
    assert summary["operations"] == 1 and summary["candidates"] == 10
    assert summary["backend_ids"] == ["a", "b"] and summary["shown_ids"] == []


def with_feedback(mode, **limits):
    base = interface(mode, **limits)
    return Interface(mode, base.backend, base.limits, feedback=True)


@pytest.mark.parametrize("mode", ["A", "B", "C"])
async def test_visible_truncation_and_counters(mode):
    api = with_feedback(mode, output_chars=2)
    result = await (invoke(api, "python", code="search_corpus('q')") if mode == "C" else invoke(api, query="q"))
    assert result == {
        "result": [], "truncated": True,
        "remaining": {"operations": 7, "reads": 4, "candidates": 190, "output_chars": 0},
    }
    assert api.events[-1]["empty_after_cut"]
    assert api.events[-1]["payload_chars"] == api.summary()["output_chars"] == 2
    assert api.should_finalize()
    error = await (invoke(api, "python", code="1") if mode == "C" else invoke(api, query="q"))
    assert error["error"] == "Output budget exhausted."
    assert api.summary()["output_chars"] == 2


async def test_candidate_exhaustion_preserves_reads():
    api = with_feedback("B", candidates=15, reads=1)
    response = await invoke(api, query="q")
    assert response["remaining"]["candidates"] == 5
    assert not response["truncated"] and not api.should_finalize()
    error = await invoke(api, query="q")
    assert "Candidate budget" in error["error"]
    assert error["remaining"]["operations"] == 7
    response = await invoke(api, "open_document", document_id="a", offset=0)
    assert response["remaining"]["reads"] == 0
    assert api.should_finalize()


async def test_nested_counters_and_unwrapped_python_rows():
    api = with_feedback("C", operations=2)
    response = await invoke(api, "python", code="hits = search_corpus('q')\nopen_document(hits[0]['document_id'], 0)")
    assert response["result"][0]["document_id"] == "a"
    assert response["remaining"]["operations"] == 0 and response["remaining"]["reads"] == 3
    assert api.should_finalize()


def test_fixed_and_adjustable_search_minimum():
    a, b = [with_feedback(mode, candidates=10) for mode in "AB"]
    for api in [a, b]:
        api.backend.defaults = dict(api.backend.defaults, candidates=25)
    assert a.should_finalize() and not b.should_finalize()
    assert "candidates=25" in a.tools()[0].description
    assert "match_offset" in b.tools()[2].description
