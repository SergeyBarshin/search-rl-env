"""Досрочный ответ при исчерпании поиска и восстановление после преждевременного ответа."""

import pytest
from agents import FunctionTool

from search_rl_env.agent.runner import RolloutRunner
from search_rl_env.contracts.types import AgentTask, EpisodeConfig, ModelResponse, Usage


class Script:
    metadata = {"model": "local"}

    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.offered = []

    async def complete(self, messages, *, tools, **kwargs):
        self.offered.append(bool(tools))
        content = next(self.outputs)
        message = {"role": "assistant", "content": content}
        if content is None:
            message["tool_calls"] = [
                {"id": "i", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
            ]
        return ModelResponse(
            message=message, model="local", finish_reason="stop" if content else "tool_calls",
            usage=Usage(prompt_tokens=5, completion_tokens=1, total_tokens=6, cost=0.0),
        )


@pytest.mark.parametrize("steps,exhausted", [(7, True), (3, False)])
async def test_search_reminder_and_reserved_answer(steps, exhausted):
    calls = []

    async def lookup(_context, _arguments) -> str:
        calls.append(True)
        return "evidence"

    tool = FunctionTool(name="lookup", description="Lookup", params_json_schema={"type": "object", "properties": {}},
                        on_invoke_tool=lookup)
    model = Script(["I'll search.", None, "answer"])
    task = AgentTask(task_id="1", question="Question?", language="en", corpus_id="toy")
    config = EpisodeConfig(max_steps=steps, finish_on_last_step=True)
    async with RolloutRunner(model, object(), config) as runner:
        result = await runner.run(task, episode_tools=[tool], should_finalize=lambda: exhausted and bool(calls))
    assert result.answer == ["answer"]
    assert calls == [True]
    assert model.offered == [True, True, False]
    assert result.usage.completion_tokens == 3
    assert "Search the corpus" in result.history[3]["content"]
    assert "final turn" in result.history[-2]["content"]


@pytest.mark.parametrize("enabled,steps,turns", [(True, 7, 2), (False, 7, 1), (True, 2, 1)])
async def test_search_reminder_at_most_once(enabled, steps, turns):
    async def lookup(_context, _arguments) -> str:
        return "evidence"

    tool = FunctionTool(name="lookup", description="Lookup", params_json_schema={"type": "object", "properties": {}},
                        on_invoke_tool=lookup)
    model = Script(["first", "second"])
    task = AgentTask(task_id="1", question="Question?", language="en", corpus_id="toy")
    config = EpisodeConfig(max_steps=steps, finish_on_last_step=True)
    async with RolloutRunner(model, object(), config) as runner:
        result = await runner.run(task, episode_tools=[tool], should_finalize=(lambda: False) if enabled else None)
    assert result.answer == (["first"] if turns == 1 else ["second"])
    assert len(result.trajectory) == turns


async def test_repeated_observations_warn_then_finish():
    async def lookup(_context, _arguments):
        return "same data"

    tool = FunctionTool(name="lookup", description="Lookup", params_json_schema={"type": "object", "properties": {}},
                        on_invoke_tool=lookup)
    model = Script([None, None, None, "answer"])
    task = AgentTask(task_id="1", question="Question?", language="en", corpus_id="toy")
    config = EpisodeConfig(max_steps=9, finish_on_last_step=True)
    async with RolloutRunner(model, object(), config) as runner:
        result = await runner.run(task, episode_tools=[tool], should_finalize=lambda: False)
    assert model.offered == [True, True, True, False]
    assert sum("same actions" in (m.get("content") or "") for m in result.history) == 1
    assert result.answer == ["answer"]


async def test_empty_stop_is_recoverable():
    class EmptyFirst(Script):
        async def complete(self, messages, **kwargs):
            result = await super().complete(messages, **kwargs)
            if len(self.offered) == 1:
                result.message["content"] = None
            return result

    async def lookup(_context, _arguments):
        return "data"

    tool = FunctionTool(name="lookup", description="Lookup", params_json_schema={"type": "object", "properties": {}},
                        on_invoke_tool=lookup)
    model = EmptyFirst(["placeholder", None, "answer"])
    task = AgentTask(task_id="1", question="Question?", language="en", corpus_id="toy")
    async with RolloutRunner(model, object(), EpisodeConfig(max_steps=3, finish_on_last_step=True)) as runner:
        result = await runner.run(task, episode_tools=[tool], should_finalize=lambda: False)
    assert model.offered == [True, True, False]
    assert result.answer == ["answer"]
    assert result.history[2]["content"] is None
