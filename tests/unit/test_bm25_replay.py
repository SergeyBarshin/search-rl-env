"""Проверка протокола BM25 v2 и возобновления без платных вызовов."""
import json

from search_rl_env.contracts.types import ModelResponse, Usage
from search_rl_env.overnight import replay, run
from search_rl_env.search.agent_search import build_agent_snapshot


def test_replay_config_and_resume(tmp_path, monkeypatch):
    cfg = run.load(replay.CONF)
    path = tmp_path / "mini.sqlite"
    build_agent_snapshot([dict(doc_id="d", title="Island", text="Polar bears")], path,
                         corpus_id="toy", corpus_revision="1")
    monkeypatch.setattr(run, "DATA", tmp_path)
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(replay, "ROOT", tmp_path / "v2")
    monkeypatch.setattr(run, "PATHS", {name: (path, tmp_path) for name in cfg["benchmarks"]})
    monkeypatch.setattr(run, "score", lambda row: row.update(quality=1))
    monkeypatch.setattr(run, "estimate", lambda parts: 0)
    monkeypatch.setattr(run, "load_api_key", lambda: "fake")
    monkeypatch.setattr(run, "load_dotenv", lambda *args: None)
    monkeypatch.setenv("MODEL_API_URL", "https://api.eliza.yandex.net/test")
    (tmp_path / "queries.tsv").write_text("1\tpolar\n")
    for name in run.PATHS:
        run.write(tmp_path / f"{name}.json", {"evaluation": ["1"]})
    old = [dict(benchmark=name, budget=budget, mode=mode, task_id="1", repeat=0)
           for name in run.PATHS for budget in cfg["budgets"] for mode in cfg["modes"]]
    run.write(tmp_path / "matrix/rows.jsonl", "\n".join(map(run.encode, old)))

    async def complete(self, messages, *, tools, max_output_tokens, **kwargs):
        assert self._temperature == 0.6 and self._reasoning_effort == "low"
        assert max_output_tokens is None
        if len(messages) == 2:
            name = tools[0]["function"]["name"]
            args = {"code": "search_corpus('polar')"} if name == "python" else {"query": "polar"}
            message = dict(role="assistant", content=None, tool_calls=[
                dict(id="i", type="function", function=dict(name=name, arguments=json.dumps(args)))])
        else:
            observation = json.loads(messages[-1]["content"])
            assert observation["result"][0]["document_id"] == "d"
            assert observation["remaining"]["operations"] in {3, 7, 15}
            message = dict(role="assistant", content="bears")
        return ModelResponse(message=message, model=cfg["model"],
                             usage=Usage(prompt_tokens=21, completion_tokens=8, total_tokens=29, cost=0.001),
                             finish_reason="stop" if message["content"] else "tool_calls")

    monkeypatch.setattr(run.ChatCompletionsClient, "complete", complete)
    jobs = replay.prepare(False, cfg)
    assert len(jobs) == 27
    assert {spec["prompt"] for _, spec, *_ in jobs} == {run.SEARCH_PROMPT}
    assert all(term not in run.SEARCH_PROMPT.lower() for term in ("bm25", "budget", "tokens"))
    replay.execute(jobs, cfg, 3)
    assert not replay.prepare(False, cfg)
    records = [run.load(p) for p in replay.ROOT.glob("agent/*/*/checkpoints/*.json")]
    assert len(records) == 27
    assert all(r["row"]["answer"] == "bears" and r["row"]["llm_calls"] == 2 for r in records)


def test_interrupted_tool_needs_matching_timeout_receipt():
    from search_rl_env.overnight.audit import interrupted_tool
    trace = dict(error="rollout_timeout", history=[
        dict(role="assistant", tool_calls=[dict(id="p")]),
        dict(role="tool", tool_call_id="p", content='{"ok":false,"error":{"code":"rollout_timeout"}}'),
    ])
    assert interrupted_tool(trace, [], [{"call": 1}])
    assert not interrupted_tool(trace, [], [{"call": 2}])
    trace["history"][-1]["tool_call_id"] = "stray"
    assert not interrupted_tool(trace, [], [])
    trace["history"][-1].update(tool_call_id="p", content='{"ok":true}')
    assert not interrupted_tool(trace, [], [])
