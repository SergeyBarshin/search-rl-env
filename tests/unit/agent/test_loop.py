import asyncio
import json
from copy import deepcopy

import pytest
from pydantic import ValidationError

from search_rl_env.agent import run_episode, save_episode
from search_rl_env.agent.mocks import MockModel, MockSearch
from search_rl_env.agent.prompts import SYSTEM_PROMPT
from search_rl_env.contracts import AgentTask, EpisodeConfig, EpisodeResult, SearchHit
from search_rl_env.contracts.types import ModelResponse, RetrievalRoundConfig, StopReason, Usage
from search_rl_env.environment.sql import MockSql
from search_rl_env.evaluation.retrieval import score_retrieval
from search_rl_env.evaluation.search_replay import export_replay
from search_rl_env.search.agent_search import LocalAgentSearch, build_agent_snapshot


@pytest.fixture
def task():
    return AgentTask(task_id="test-1", question="Когда перенесли срок?", language="ru", corpus_id="demo", corpus_revision="v1")


@pytest.fixture
def search(task):
    return MockSearch([
        SearchHit(doc_id="doc-1", snippet="Срок перенесён на ноябрь.", rank=1),
        SearchHit(doc_id="doc-2", snippet="Обновлённый план.", rank=2),
    ], corpus_id=task.corpus_id, corpus_revision=task.corpus_revision)


def action(name, arguments, *, call_id="call-1", tokens=1):
    return ModelResponse(
        message={"role": "assistant", "content": None, "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
        }]},
        usage=Usage(prompt_tokens=5, completion_tokens=tokens, total_tokens=5 + tokens, cost=0.0),
        finish_reason="tool_calls", model="scripted-test-model",
    )


class ScriptedModel:
    metadata = {"adapter": "scripted"}

    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    async def complete(self, messages, **kwargs):
        self.requests.append({"messages": deepcopy(messages), **kwargs})
        return next(self.responses)


async def test_local_agent_search_navigation_budget_and_replay(task, tmp_path):
    source = "# Срок\nПеренесён на ноябрь. 🗓 Подтверждение."
    index = tmp_path / "corpus.sqlite"
    build_agent_snapshot([{"doc_id": "doc-1", "text": source, "title": "Проект"}], index,
                         corpus_id=task.corpus_id, corpus_revision=task.corpus_revision)
    model = ScriptedModel([
        action("open", {"doc_id": "doc-1"}, call_id="unknown"),
        action("search", {"queries": ["срок", "ноябрь"]}, call_id="search"),
        action("open", {"doc_id": "doc-1", "offset": source.index("🗓"), "limit": 1}, call_id="open"),
        action("find", {"doc_id": "doc-1", "pattern": "Подтверждение"}, call_id="find"),
        action("search", {"query": "проект"}, call_id="limit"),
        MockModel().final_message("В ноябре."),
    ])
    config = EpisodeConfig(max_search_queries=2, max_search_result_chars=24, max_snippet_chars=15)
    episode = await run_episode(task, model, LocalAgentSearch(index), config)
    assert episode.stop_reason == StopReason.FINISHED
    assert {"search", "open", "find"} <= {tool["function"]["name"] for tool in model.requests[0]["tools"]}
    observations = [step.actions[0].result for step in episode.trajectory if step.actions]
    assert observations[0]["error"]["code"] == "unknown_document"
    hit, = observations[1]["hits"]
    assert observations[1]["query_count"] == 2
    assert hit["snippet"] == source[hit["offset"]:hit["end_offset"]]
    assert hit["section"] == "Срок"
    assert observations[2]["text"] == "🗓"
    match, = observations[3]["matches"]
    assert match["text"] == source[match["offset"]:match["end_offset"]]
    assert len(match["text"]) <= 24
    assert observations[4]["error"]["code"] == "search_budget"
    assert episode.search_calls == 1

    raw = episode.model_dump(mode="json")
    raw["reward"], raw["answer"], raw["native_trace"] = 1.0, ["do not export"], {"gold": "do not export"}
    episodes = tmp_path / "episodes"
    episodes.mkdir()
    (episodes / "000.json").write_text(json.dumps(raw), encoding="utf-8")
    exported = tmp_path / "replay"
    manifest = export_replay([("demo", episodes)], exported)
    text = (exported / "search_calls.jsonl").read_text(encoding="utf-8")
    first, second = [json.loads(line) for line in text.splitlines()]
    assert manifest["panels"]["demo"]["calls"] == 2
    assert first["queries"] == ["срок", "ноябрь"]
    assert second["seen_document_ids"] == ["doc-1"]
    assert second["previous_queries"] == first["queries"]
    assert "do not export" not in text


@pytest.mark.parametrize("has_search,has_sql,rounds", [
    (True, False, None), (True, False, RetrievalRoundConfig()),
    (True, False, RetrievalRoundConfig(preserve_ranking=True)), (False, True, None), (True, True, None),
])
async def test_common_final_message(task, search, has_search, has_sql, rounds):
    text = "SELECT 1" if not has_search else "Итоговый ответ."
    model = ScriptedModel([MockModel().final_message(text)])
    result = await run_episode(task, model, search if has_search else None,
                               EpisodeConfig(retrieval_rounds=rounds), sql=MockSql() if has_sql else None)
    request = model.requests[0]
    assert request["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    tools = {tool["function"]["name"] for tool in request["tools"]}
    assert ("sql" in tools) == has_sql
    assert ("search" in tools) == has_search
    assert "finish" not in tools
    assert result.answer == [text]
    assert result.stop_reason == StopReason.FINISHED


async def test_retrieval_round_only_carries_selected_evidence(task, search):
    checkpoint = action("save_and_advance", {
        "document_ids": ["doc-1"], "summary": "Срок перенесён.", "unresolved": ["Какая дата?"],
        "next_goal": "Искать точную дату.",
    }, call_id="save")
    checkpoint.message["tool_calls"] += action("search", {"query": "too early"}, call_id="early").message["tool_calls"]
    model = ScriptedModel([
        action("search", {"query": "срок", "top_k": 2}),
        checkpoint,
        action("finish", {"document_ids": ["doc-2"]}, call_id="unknown"),
        action("finish", {"document_ids": ["doc-1"]}, call_id="finish"),
    ])
    events = []
    config = EpisodeConfig(completion_mode="legacy_finish", retrieval_rounds=RetrievalRoundConfig(max_rounds=2, max_turns=2))
    result = await run_episode(task, model, search, config, on_event=events.append)

    assert result.stop_reason == StopReason.FINISHED
    assert result.selected_document_ids == ["doc-1"]
    assert result.search_calls == 1
    assert result.invalid_actions == 1
    assert result.trajectory[1].actions[1].result["error"]["code"] == "round_advanced"
    assert [step.retrieval_round for step in result.trajectory] == [1, 1, 2, 2]
    assert any(event.kind == "retrieval_round_started" for event in events)
    assert {item["function"]["name"] for item in model.requests[1]["tools"]} == {"save_and_advance", "finish"}
    assert {item["function"]["name"] for item in model.requests[2]["tools"]} == {"search", "finish", "python"}
    messages = model.requests[2]["messages"]
    assert [message["role"] for message in messages] == ["system", "user", "user"]
    assert json.loads(messages[-1]["content"]) == {
        "retrieval_round": 2,
        "saved_evidence": [{"doc_id": "doc-1", "snippet": "Срок перенесён на ноябрь."}],
        "summary": "Срок перенесён.", "unresolved": ["Какая дата?"], "next_goal": "Искать точную дату.",
    }


async def test_trust_recall_cuts_raw_chunk_ranking_before_document_dedup(task, search):
    episode = await run_episode(task, MockModel(), search, EpisodeConfig())
    episode.selected_document_ids = [f"101_{i}" for i in range(10)] + ["202_0"]
    score = score_retrieval(episode, {"101", "202"}, "trust")
    assert score["recall_at_10"] == 0.5


async def test_bounded_retrieval_preserves_seed_hits_when_generation_is_truncated(task, search):
    response = ModelResponse(message={"role": "assistant", "content": None},
                             usage=Usage(prompt_tokens=4, completion_tokens=10, cost=0.0), finish_reason="length")
    model = ScriptedModel([response])
    result = await run_episode(task, model, search, EpisodeConfig(completion_mode="legacy_finish",
        retrieval_rounds=RetrievalRoundConfig(preserve_ranking=True),
    ))

    assert [item["query"] for item in search.calls] == [task.question]
    assert [step.step for step in result.trajectory] == [0, 1]
    assert result.trajectory[0].actions[0].name == "search"
    assert [message["role"] for message in model.requests[0]["messages"]] == ["system", "user", "user"]
    assert result.stop_reason == StopReason.MAX_OUTPUT_TOKENS
    assert result.ranking_source == "retrieval_fallback"
    assert result.selected_document_ids == ["doc-1", "doc-2"]
    assert score_retrieval(result, {"doc-2"}, "fixture")["recall_at_10"] == 1.0


async def test_bounded_retrieval_reserves_a_compact_finish_turn(task, search):
    model = ScriptedModel([
        action("search", {"query": "точная дата"}),
        action("finish", {"document_ids": ["doc-2"]}, call_id="finish"),
    ])
    result = await run_episode(task, model, search, EpisodeConfig(completion_mode="legacy_finish",
        max_steps=2, max_snippet_chars=8, retrieval_rounds=RetrievalRoundConfig(preserve_ranking=True),
    ))

    assert len(model.requests) == 2
    final = model.requests[-1]
    assert [tool["function"]["name"] for tool in final["tools"]] == ["finish"]
    assert [message["role"] for message in final["messages"]] == ["system", "user", "user"]
    evidence = json.loads(final["messages"][-1]["content"])["evidence"]
    assert [hit["doc_id"] for hit in evidence] == ["doc-1", "doc-2"]
    assert all(len(hit["snippet"]) <= 8 for hit in evidence)
    assert result.ranking_source == "model_plus_retrieval"
    assert result.selected_document_ids == ["doc-2", "doc-1"]


async def test_complete_episode_and_public_trace_roundtrip(task, search, tmp_path):
    result = await run_episode(task, MockModel(), search, EpisodeConfig())
    assert result.stop_reason == StopReason.FINISHED
    assert result.selected_document_ids == ["doc-1", "doc-2"]
    assert not result.truncated
    assert result.search_calls == 1
    assert result.usage.completion_tokens == 2
    assert [a.name for step in result.trajectory for a in step.actions] == ["search"]
    assert search.calls[0] == {"query": task.question, "corpus_id": "demo", "corpus_revision": "v1", "limit": 10}
    assert [m["tool_call_id"] for m in result.history if m["role"] == "tool"] == ["mock-call-1"]
    assert result.schema_version == "5"
    assert result.model_metadata["framework"] == "openai-agents"
    assert result.native_trace is None
    assert result.prompt_revision
    assert result.reward is None
    path = save_episode(result, tmp_path / "nested/episode.json")
    assert EpisodeResult.model_validate_json(path.read_text()) == result
    assert list(path.parent.iterdir()) == [path]


def test_task_rejects_reference_fields(task):
    with pytest.raises(ValidationError):
        AgentTask.model_validate({**task.model_dump(), "gold": {"relevant_doc_ids": ["doc-1"]}})


async def test_model_decides_searches_and_order_without_default_caps(task, search):
    model = ScriptedModel([
        *(action("search", {"query": f"уточнение {i}"}, call_id=f"s-{i}") for i in range(7)),
        action("finish", {"document_ids": ["doc-2", "doc-1", "doc-2"]}, call_id="finish"),
    ])
    result = await run_episode(task, model, search, EpisodeConfig(completion_mode="legacy_finish"))
    assert result.stop_reason == StopReason.FINISHED
    assert result.search_calls == 7
    assert result.selected_document_ids == ["doc-2", "doc-1"]
    assert result.config.max_steps is result.config.max_output_tokens is None
    assert "remaining_budget" not in json.dumps(model.requests, ensure_ascii=False)


async def test_step_limit_does_not_select_all_found_documents(task, search):
    result = await run_episode(task, MockModel(), search, EpisodeConfig(completion_mode="legacy_finish", max_steps=1))
    assert result.stop_reason == StopReason.MAX_STEPS
    assert result.truncated
    assert result.selected_document_ids == []
    assert len(result.trajectory) == 1


async def test_last_turn_can_be_reserved_for_finish(task, search):
    model = ScriptedModel([
        action("search", {"query": "срок"}),
        action("finish", {"document_ids": ["doc-1"]}, call_id="finish"),
    ])
    result = await run_episode(task, model, search, EpisodeConfig(completion_mode="legacy_finish", max_steps=2, finish_on_last_step=True))

    assert {item["function"]["name"] for item in model.requests[0]["tools"]} == {"search", "finish", "python"}
    assert [item["function"]["name"] for item in model.requests[1]["tools"]] == ["finish"]
    assert model.requests[1]["messages"][-1]["content"].startswith("This is the final turn.")
    assert result.stop_reason == StopReason.FINISHED
    assert result.selected_document_ids == ["doc-1"]


async def test_native_output_cap_is_checked_between_turns(task, search):
    model = ScriptedModel([
        action("search", {"query": "срок"}, tokens=2),
        action("finish", {"document_ids": ["doc-1"]}, call_id="call-2", tokens=2),
    ])
    result = await run_episode(task, model, search, EpisodeConfig(completion_mode="legacy_finish", max_output_tokens=3, max_tokens_per_step=10))
    assert [request["max_output_tokens"] for request in model.requests] == [10, 10]
    assert result.stop_reason == StopReason.FINISHED
    assert result.usage.completion_tokens == 4


async def test_output_budget_stops_before_next_model_request(task, search):
    model = ScriptedModel([action("search", {"query": "срок"}, tokens=3)])
    result = await run_episode(task, model, search, EpisodeConfig(completion_mode="legacy_finish", max_output_tokens=3))
    assert result.stop_reason == StopReason.MAX_OUTPUT_TOKENS
    assert result.truncated
    assert len(model.requests) == 1
    assert result.selected_document_ids == []


async def test_truncated_generation_does_not_execute_tools(task, search):
    response = action("search", {"query": "срок"})
    response.finish_reason = "length"
    result = await run_episode(task, ScriptedModel([response]), search, EpisodeConfig())
    assert result.stop_reason == StopReason.MAX_OUTPUT_TOKENS
    assert not search.calls


@pytest.mark.parametrize(("name", "arguments"), [
    ("read", {"doc_id": "doc-1"}),
    ("search", {"query": 123}),
    ("search", {"query": "  "}),
    ("search", {"query": "срок", "corpus_id": "other"}),
    ("finish", {"document_ids": "doc-1"}),
    ("finish", {"document_ids": ["invented"]}),
])
async def test_invalid_action_is_returned_and_can_be_repaired(task, search, name, arguments):
    model = ScriptedModel([
        action(name, arguments, call_id="bad"),
        action("finish", {"document_ids": []}, call_id="fixed"),
    ])
    result = await run_episode(task, model, search, EpisodeConfig(completion_mode="legacy_finish", max_steps=3))
    assert result.stop_reason == StopReason.FINISHED
    assert result.error is None
    assert result.invalid_actions == 1
    assert not search.calls
    tool = next(m for m in model.requests[-1]["messages"] if m.get("tool_call_id") == "bad")
    assert tool["content"]
    assert result.trajectory[0].actions[0].result["ok"] is False


async def test_malformed_json_is_returned_to_model(task, search):
    response = action("search", {})
    response.message["tool_calls"][0]["function"]["arguments"] = "{broken"
    model = ScriptedModel([response, action("finish", {"document_ids": []}, call_id="fixed")])
    result = await run_episode(task, model, search, EpisodeConfig(completion_mode="legacy_finish", max_steps=3))
    assert result.stop_reason == StopReason.FINISHED
    assert result.invalid_actions == 1
    assert not search.calls


async def test_more_than_two_errors_do_not_force_stop(task, search):
    model = ScriptedModel([
        *(action("finish", {"document_ids": ["invented"]}, call_id=f"bad-{i}") for i in range(3)),
        action("search", {"query": "срок"}, call_id="search"),
        action("finish", {"document_ids": ["doc-1"]}, call_id="finish"),
    ])
    result = await run_episode(task, model, search, EpisodeConfig(completion_mode="legacy_finish"))
    assert result.stop_reason == StopReason.FINISHED
    assert result.invalid_actions == 3
    assert result.selected_document_ids == ["doc-1"]


async def test_search_deduplication_and_observation_limits(task):
    class UnboundedSearch:
        async def search(self, *args, **kwargs):
            return [
                SearchHit(doc_id="doc-1", snippet="abcdef", rank=1),
                SearchHit(doc_id="doc-1", snippet="duplicate", rank=2),
                SearchHit(doc_id="doc-2", snippet="other", rank=3),
            ]

    model = ScriptedModel([
        action("search", {"query": "срок"}),
        action("finish", {"document_ids": ["doc-2"]}, call_id="bad"),
        action("finish", {"document_ids": ["doc-1"]}, call_id="fixed"),
    ])
    result = await run_episode(task, model, UnboundedSearch(), EpisodeConfig(completion_mode="legacy_finish", search_limit=1, max_snippet_chars=3))
    assert result.trajectory[0].actions[0].result["hits"] == [{"doc_id": "doc-1", "snippet": "abc", "rank": 1}]
    assert result.trajectory[1].actions[0].result["error"]["code"] == "unknown_document"
    assert result.selected_document_ids == ["doc-1"]


async def test_missing_usage_is_an_infrastructure_error(task, search):
    response = action("search", {"query": "срок"})
    response.usage = Usage()
    result = await run_episode(task, ScriptedModel([response]), search, EpisodeConfig())
    assert result.stop_reason == StopReason.INFRASTRUCTURE_ERROR
    assert result.error.code == "missing_usage"
    assert result.usage.completion_tokens is None
    assert result.usage.cost is None
    assert not search.calls


async def test_backend_failure_is_distinct_and_redacted(task):
    class BrokenSearch:
        async def search(self, *args, **kwargs):
            raise RuntimeError("credentials=should-not-appear")

    result = await run_episode(task, MockModel(), BrokenSearch(), EpisodeConfig())
    assert result.stop_reason == StopReason.INFRASTRUCTURE_ERROR
    assert result.error.code == "search_error"
    assert "should-not-appear" not in result.model_dump_json()


async def test_model_failure_is_recorded(task, search):
    class BrokenModel(MockModel):
        async def complete(self, *args, **kwargs):
            raise RuntimeError("credentials=should-not-appear")

    result = await run_episode(task, BrokenModel(), search, EpisodeConfig())
    assert result.error.code == "model_error"
    assert result.usage.cost is None
    assert len(result.trajectory) == 1
    assert "should-not-appear" not in result.model_dump_json()


async def test_text_without_finish_is_unsuccessful_termination(task, search):
    response = ModelResponse(message={"role": "assistant", "content": "Готово."},
                             usage=Usage(prompt_tokens=5, completion_tokens=1), finish_reason="stop")
    model = ScriptedModel([response])
    result = await run_episode(task, model, search, EpisodeConfig(completion_mode="legacy_finish"))
    assert result.stop_reason == StopReason.INVALID_ACTION
    assert result.error.code == "missing_finish"
    assert len(model.requests) == 1
    assert result.selected_document_ids == []


async def test_empty_response_can_recover_and_submit_real_tool_answer(task, search):
    empty = ModelResponse(message={"role": "assistant", "content": None},
        usage=Usage(prompt_tokens=5, completion_tokens=0, total_tokens=5), finish_reason="stop")
    model = ScriptedModel([empty, action("search", {"query": "срок"}),
        action("finish", {"document_ids": ["doc-1"]}, call_id="finish")])
    result = await run_episode(task, model, search, EpisodeConfig(completion_mode="legacy_finish", max_finish_retries=2))
    assert result.stop_reason == StopReason.FINISHED
    assert result.selected_document_ids == ["doc-1"]
    assert len(result.trajectory) == 3
    assert result.usage.prompt_tokens == 15
    assert "No final answer has been submitted" in model.requests[1]['messages'][-1]['content']
    assert len(result.trajectory) == 3


async def test_missing_finish_recovery_is_bounded(task, search):
    empty = ModelResponse(message={"role": "assistant", "content": None},
        usage=Usage(prompt_tokens=5, completion_tokens=0, total_tokens=5), finish_reason="stop")
    model = ScriptedModel([empty, empty, empty])
    result = await run_episode(task, model, search, EpisodeConfig(completion_mode="legacy_finish", max_finish_retries=2))
    assert result.error.code == "missing_finish"
    assert len(model.requests) == len(result.trajectory) == 3
    assert result.answer is None


async def test_uncapped_episode_can_finish_after_more_than_eight_turns(task, search):
    model = ScriptedModel([
        *(action("search", {"query": f"query {i}"}, call_id=f"s-{i}") for i in range(10)),
        action("finish", {"document_ids": ["doc-1"]}, call_id="finish"),
    ])
    result = await run_episode(task, model, search, EpisodeConfig(completion_mode="legacy_finish", max_finish_retries=2))
    assert result.stop_reason == StopReason.FINISHED
    assert len(result.trajectory) == 11
    assert result.search_calls == 10


async def test_multiple_calls_are_sequential_and_finish_stops_remaining_actions(task, search):
    response = action("search", {"query": "срок"})
    response.message["tool_calls"] += action("finish", {"document_ids": ["doc-1"]}, call_id="finish").message["tool_calls"]
    response.message["tool_calls"] += action("search", {"query": "лишний"}, call_id="extra").message["tool_calls"]
    result = await run_episode(task, ScriptedModel([response]), search, EpisodeConfig(completion_mode="legacy_finish"))
    assert result.stop_reason == StopReason.FINISHED
    assert len(search.calls) == 1
    assert result.trajectory[0].actions[-1].result["error"]["code"] == "episode_stopped"


async def test_deterministic_replay_from_saved_model_messages(task, search, tmp_path):
    original = await run_episode(task, MockModel(), search, EpisodeConfig(seed=42))
    saved = EpisodeResult.model_validate_json(save_episode(original, tmp_path / "episode.json").read_text())
    messages = [m for m in saved.history if m["role"] == "assistant"]
    replay_model = ScriptedModel([
        ModelResponse(message=message, usage=step.usage, finish_reason=step.finish_reason)
        for message, step in zip(messages, saved.trajectory, strict=True)
    ])
    replay = await run_episode(saved.task, replay_model, search, saved.config)
    assert replay.selected_document_ids == saved.selected_document_ids
    assert replay.stop_reason == saved.stop_reason
    assert replay.history == saved.history
    assert replay.usage == saved.usage


async def test_python_tool_in_hybrid_episode(task, search, monkeypatch):
    monkeypatch.setenv("MONTY_BIN", "/unused-monty-override")
    model = ScriptedModel([
        action("search", {"query": "срок"}, call_id="search"),
        action("sql", {"query": "SELECT * FROM orders"}, call_id="sql"),
        action("python", {"code": "saved = sum(data)\nprint(saved)\nsaved", "input": [3, 4]}, call_id="python"),
        action("python", {"code": "saved", "input": None}, call_id="fresh"),
        MockModel().final_message("Итого 7."),
    ])
    result = await run_episode(task, model, search, EpisodeConfig(), sql=MockSql())
    assert result.stop_reason == StopReason.FINISHED
    assert (result.search_calls, result.sql_calls, result.python_calls) == (1, 1, 2)
    assert result.trajectory[2].actions[0].result == {"ok": True, "value": 7, "stdout": "7\n"}
    assert json.loads(model.requests[3]["messages"][-1]["content"])["value"] == 7
    assert result.trajectory[3].actions[0].result["error"]["code"] == "python_code_error"


async def test_python_disabled_for_archived_episode_configs(task, search):
    original = await run_episode(task, MockModel(), search, EpisodeConfig())
    raw = original.model_dump(mode="json")
    del raw["config"]["python_enabled"]
    del raw["python_calls"]
    archived = EpisodeResult.model_validate_json(json.dumps(raw))
    assert not archived.config.python_enabled
    assert archived.python_calls == 0

    model = ScriptedModel([
        action("python", {"code": "1 + 1", "input": None}),
        MockModel().final_message("Итог."),
    ])
    replay = await run_episode(task, model, search, archived.config)
    assert {tool["function"]["name"] for tool in model.requests[0]["tools"]} == {"search"}
    assert replay.trajectory[0].actions[0].result["error"]["code"] == "unavailable_tool"
    assert replay.python_calls == 0


@pytest.mark.parametrize(("code", "error_code"), [
    ('open("/dev/null")', "python_code_error"),
    ('import os\nos.getenv("HOME")', "python_code_error"),
    ('import socket', "python_code_error"),
    ('while True: pass', "python_timeout"),
    ('print("x" * 17000)', "python_limit"),
    ('"x" * 17000', "python_limit"),
])
async def test_python_boundary_returns_recoverable_observations(task, search, code, error_code):
    model = ScriptedModel([
        action("python", {"code": code, "input": None}),
        MockModel().final_message("Итог."),
    ])
    result = await run_episode(task, model, search, EpisodeConfig())
    assert result.stop_reason == StopReason.FINISHED
    assert result.trajectory[0].actions[0].result["error"]["code"] == error_code


async def test_progress_is_emitted_before_model_and_tool_execution(task, search):
    events = []

    class ObservedModel(MockModel):
        async def complete(self, *args, **kwargs):
            assert events[-1].kind == "model_started"
            return await super().complete(*args, **kwargs)

    await run_episode(task, ObservedModel(), search, EpisodeConfig(), on_event=events.append)
    actions = [event for event in events if event.kind in {'model_started', 'model_finished', 'tool_started', 'tool_finished'}]
    assert [event.kind for event in actions] == [
        "model_started", "model_finished", "tool_started", "tool_finished",
        "model_started", "model_finished",
    ]
    assert actions[3].details["result"]["hits"][0]["doc_id"] == "doc-1"
    assert events[0].kind == 'episode_started'
    assert events[-1].kind == 'episode_finished'
    assert all(event.episode_id for event in events)


async def test_cancellation_preserves_completed_search_and_unknown_pending_usage(task, search):
    waiting = asyncio.Event()
    partial = []

    class BlockedAfterSearch(MockModel):
        async def complete(self, messages, **kwargs):
            if any(message["role"] == "tool" for message in messages):
                waiting.set()
                await asyncio.Event().wait()
            return await super().complete(messages, **kwargs)

    operation = asyncio.create_task(run_episode(task, BlockedAfterSearch(), search, EpisodeConfig(), on_interrupted=partial.append))
    await asyncio.wait_for(waiting.wait(), timeout=15)
    operation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await operation
    result = partial[0]
    assert result.error.code == "interrupted"
    assert result.search_calls == 1
    assert len(result.trajectory) == 2
    assert result.trajectory[0].actions[0].result["ok"]
    assert result.usage.completion_tokens is None
    assert result.usage.cost is None


async def test_runner_timeout_keeps_standard_asyncio_semantics(task, search):
    class BlockedModel(MockModel):
        async def complete(self, *args, **kwargs):
            await asyncio.Event().wait()

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.01):
            await run_episode(task, BlockedModel(), search, EpisodeConfig())


async def test_cancellation_during_search_records_pending_action(task):
    waiting = asyncio.Event()
    partial = []

    class BlockedSearch:
        async def search(self, *args, **kwargs):
            waiting.set()
            await asyncio.Event().wait()

    operation = asyncio.create_task(run_episode(task, MockModel(), BlockedSearch(), EpisodeConfig(), on_interrupted=partial.append))
    await asyncio.wait_for(waiting.wait(), timeout=15)
    operation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await operation
    result = partial[0]
    assert result.error.code == 'interrupted'
    assert result.search_calls == 1
    assert result.trajectory[0].actions[0].result['error']['code'] == 'interrupted'
    assert result.usage.completion_tokens == 1
    assert json.loads(result.history[-1]['content'])['error']['code'] == 'interrupted'


async def test_final_answer_and_trace_recall_are_independent(task, search):
    model = ScriptedModel([
        action("search", {"query": "срок"}),
        action("search", {"query": " СРОК "}, call_id="repeat"),
        MockModel().final_message("В ноябре. doc-invented"),
    ])
    result = await run_episode(task, model, search, EpisodeConfig())
    assert result.answer == ["В ноябре. doc-invented"]
    assert result.ranking_source == "trace_rrf"
    result.selected_document_ids = ["doc-invented"]
    score = score_retrieval(result, {"doc-1", "absent"}, "fixture")
    assert score["trace_recall_at_10"] == 0.5


async def test_bounded_final_turn_accepts_only_text(task, search):
    model = ScriptedModel([MockModel().final_message("Ноябрь.")])
    result = await run_episode(task, model, search, EpisodeConfig(
        max_steps=1, retrieval_rounds=RetrievalRoundConfig(preserve_ranking=True)))
    assert model.requests[0]["tools"] == []
    assert result.answer == ["Ноябрь."]
    assert result.selected_document_ids == ["doc-1", "doc-2"]


@pytest.mark.parametrize("text,reason,stop", [
    ("  ", "stop", StopReason.INVALID_ACTION),
    ("Частичный ответ", "length", StopReason.MAX_OUTPUT_TOKENS),
])
async def test_empty_or_truncated_text_is_not_a_final_answer(task, search, text, reason, stop):
    message = MockModel().final_message(text)
    message.finish_reason = reason
    result = await run_episode(task, ScriptedModel([message]), search, EpisodeConfig())
    assert result.stop_reason == stop
    assert result.answer is None


async def test_trace_rrf_uses_one_visible_ranking_per_distinct_query(task):
    class Search:
        async def search(self, query, **kwargs):
            identifiers = {"first": ["a", "b"], "repeat": ["c"], "second": ["b", "d"]}[query.strip()]
            return [SearchHit(doc_id=doc, rank=i, snippet=doc) for i, doc in enumerate(identifiers, 1)]

    # Повтор того же запроса не должен вытеснить b, найденный в двух различных выдачах.
    queries = ["repeat", "repeat ", "first", "second"]
    model = ScriptedModel([
        *(action("search", {"query": query}, call_id=str(i)) for i, query in enumerate(queries)),
        MockModel().final_message("Ответ."),
    ])
    result = await run_episode(task, model, Search(), EpisodeConfig())
    assert result.selected_document_ids == ["b", "a", "c", "d"]
    from search_rl_env.environment.evidence import trace_document_ids
    assert trace_document_ids(result.trajectory, limit=2) == ["b", "a"]


@pytest.mark.parametrize("footer,expected,source", [
    ('["doc-2"]', ["doc-2", "doc-1"], "model_plus_retrieval"),
    ('["doc-2","doc-1"]', ["doc-2", "doc-1"], "model"),
    ('["invented"]', ["doc-1", "doc-2"], "retrieval_fallback"),
])
async def test_bounded_answer_preserves_model_ranking_then_rrf(task, search, footer, expected, source):
    message = MockModel().final_message("Ноябрь.\nEVIDENCE_IDS: " + footer)
    result = await run_episode(task, ScriptedModel([message]), search, EpisodeConfig(
        max_steps=1, retrieval_rounds=RetrievalRoundConfig(preserve_ranking=True)))
    assert result.answer == ["Ноябрь."]
    assert result.selected_document_ids == expected
    assert result.ranking_source == source
    assert result.history[-1] == message.message
