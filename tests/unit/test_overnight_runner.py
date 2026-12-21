"""Локальная проверка полного пути через SDK, без сети."""

import json
from argparse import Namespace

import pytest

from search_rl_env.contracts.types import ModelResponse, Usage
from search_rl_env.overnight import run
from search_rl_env.search.agent_search import build_agent_snapshot


@pytest.fixture
def index(tmp_path):
    path = tmp_path / "mini.sqlite"
    build_agent_snapshot(
        [
            {"doc_id": "d1", "title": "Polar", "text": "Polar " + "x" * 600 + " ice"},
            {"doc_id": "d2", "title": "Polar", "text": "Polar bears"},
        ],
        path,
        corpus_id="toy",
        corpus_revision="1",
    )
    return path


def test_window(index):
    backend = run.Backend(index)
    rows = backend.search("polar", **backend.defaults)
    assert {row["document_id"] for row in rows} == {"d1", "d2"}
    assert len(backend.search("polar", top_k=1, candidates=10, chars=128)) == 1
    assert backend.open("d1", 609, chars=128)[0]["text"] == "e"
    assert backend.open("d1", 610, chars=128)[0]["next_offset"] is None
    with pytest.raises(ValueError):
        backend.open("d1", 611, chars=128)
    assert not backend.find(["d1"], "bears", top_k=5, chars=128)
    assert backend.find(["d1", "d2"], "BEARS", top_k=5, chars=128)[0]["document_id"] == "d2"


async def test_sdk_resume(index, tmp_path, monkeypatch):
    cfg = run.load(run.CONF)
    root = tmp_path / "output"
    monkeypatch.setattr(run, "ROOT", root)
    monkeypatch.setattr(run, "DATA", tmp_path)
    monkeypatch.setitem(run.PATHS, "browse", (index, tmp_path))
    monkeypatch.setattr(run, "estimate", lambda parts: 0)
    monkeypatch.setattr(run, "score", lambda row: row.update(recall=0.5))
    monkeypatch.setattr(run, "load_api_key", lambda: "local")
    monkeypatch.setenv("MODEL_API_URL", "https://invalid.example")
    monkeypatch.setattr(run, "load_dotenv", lambda *a: None)
    (tmp_path / "queries.tsv").write_text("1\tpolar\n")
    run.write(tmp_path / "browse.json", {"calibration": ["1"], "evaluation": []})
    calls = []

    async def complete(self, messages, *, tools, **kwargs):
        calls.append(len(messages))
        assert not any("private_label" in str(m) for m in messages)
        name = tools[0]["function"]["name"]
        if len(messages) == 2:
            args = {"code": "search_corpus('polar')"} if name == "python" else {"query": "polar"}
            message = dict(
                role="assistant",
                content=None,
                tool_calls=[
                    dict(id="i", type="function", function=dict(name=name, arguments=json.dumps(args)))
                ],
            )
        else:
            assert messages[-1]["role"] == "tool"
            assert json.loads(messages[-1]["content"])[0]["rank"] == 1
            message = dict(role="assistant", content="ice")
        return ModelResponse(
            message=message,
            model=cfg["model"],
            usage=Usage(prompt_tokens=21, completion_tokens=8, cost=0.0001, total_tokens=29),
            finish_reason="stop" if message["content"] else "tool_calls",
        )

    monkeypatch.setattr(run.ChatCompletionsClient, "complete", complete)
    args = Namespace(stage="smoke", benchmark="browse", budget="medium", repeat=0, n=1, execute=True)
    await run.main(args)
    await run.main(args)
    assert calls == [2, 4] * 3
    rows = [json.loads(line) for line in next(root.rglob("rows.jsonl")).read_text().splitlines()]
    assert len(rows) == 3
    assert all(row["answer"] == "ice" and row["operations"] == 1 for row in rows)
    assert all(row["cached_tokens"] is None for row in rows)
    assert rows[0]["shown_ids"] == rows[1]["shown_ids"] == rows[2]["shown_ids"] == ["d1", "d2"]
