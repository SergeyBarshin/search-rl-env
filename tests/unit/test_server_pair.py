"""Проверка допуска ответа и паритета без облачных запросов."""
import json

import pytest

from search_rl_env.contracts.types import ModelResponse, Usage
from search_rl_env.overnight import audit, replay, run, server_pair
from search_rl_env.search.agent_search import build_agent_snapshot


def test_parity_gate(tmp_path, monkeypatch):
    monkeypatch.setattr(server_pair.three, "ROOT", tmp_path)
    monkeypatch.setattr(server_pair.three, "sha", lambda path: "sha")
    for passed in (None, False, True):
        if passed is not None:
            run.write(tmp_path/"parity/job/trust.json", dict(passed=passed, job="job", benchmark="trust",
                                                            code_sha256="sha", input_sha256="sha"))
        if passed:
            server_pair.verify_parity("job", "trust")
        else:
            with pytest.raises(ValueError):
                server_pair.verify_parity("job", "trust")


@pytest.mark.parametrize("required,document,expected", [
    (False, "d", "first"),
    (True, "d", "later"),
    (True, "unknown", None),
])
async def test_followup_gate(tmp_path, monkeypatch, required, document, expected):
    path = tmp_path / "mini.sqlite"
    build_agent_snapshot([dict(doc_id="d", title="Polar", text="polar bear")], path,
                         corpus_id="toy", corpus_revision="1")
    monkeypatch.setattr(run, "estimate", lambda parts: sum(map(len, parts)))
    cfg = dict(run.load(replay.CONF), initial_search=True)
    backend = run.Backend(path)
    spec = run.protocol("browse", cfg, backend, cfg["budgets"]["medium"])
    spec.update(require_followup=required, prompt=server_pair.PROMPT, prompt_hash=run.digest(server_pair.PROMPT))
    row = dict(task_id="1", benchmark="browse", mode="B", protocol=run.digest(spec))
    requests = []

    class Local:
        async def complete(self, messages, *, tools, **kwargs):
            requests.append(messages)
            message = dict(role="assistant", content="first" if len(requests)==1 else "later")
            if len(requests)==2:
                args = dict(document_id=document, offset=0)
                message = dict(role="assistant", content=None, tool_calls=[dict(id="c", type="function",
                    function=dict(name="open_document", arguments=json.dumps(args)))])
            return ModelResponse(message=message, model=cfg["model"],
                usage=Usage(prompt_tokens=21, completion_tokens=8, total_tokens=29, cost=.001),
                finish_reason="tool_calls" if "tool_calls" in message else "stop")

    async with run.RolloutRunner() as runner:
        result = await run.one(runner, run.Meter(Local(),cfg), backend, spec, row, "polar bear")
    assert row["answer"] == expected
    assert row["llm_calls"] <= spec["limits"]["turns"]
    assert row["agent_tool_calls"] == int(required)
    assert not audit.validate(result, spec)
    if expected is None:
        assert row["error"] == "missing_followup"
    elif required:
        assert row["llm_calls"] == 3
        assert "additional" in requests[1][-1]["content"]
    else:
        assert row["llm_calls"] == 1
        assert "missing_followup" in audit.validate(result, dict(spec, require_followup=True))


def test_start_conditions(monkeypatch, tmp_path):
    import sys
    calls = []

    def queue(name, smoke, cfg, arms):
        calls.append((name,smoke,cfg['request_timeout_s'],arms))
        return []

    monkeypatch.setattr(server_pair.three,'ROOT',tmp_path)
    monkeypatch.setattr(server_pair,'paired_jobs',queue)
    monkeypatch.setattr(server_pair.three,'collect',lambda arm: None)
    monkeypatch.setattr(sys,'argv',['server_pair','--compare-start','--benchmark','trust'])
    server_pair.main()
    assert calls == [('trust',False,90,('server_plain','server_auto'))]
    assert 'If initial_search is provided' in server_pair.START_PROMPT
