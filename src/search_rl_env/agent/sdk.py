"""Адаптер OpenAI Agents SDK для инструментов и итогового ответа."""

from __future__ import annotations

import asyncio
import json
from contextvars import ContextVar
from copy import deepcopy
from hashlib import sha256
from importlib.metadata import version
from time import perf_counter, time

import httpx
from agents import (
    Agent, FunctionTool, MaxTurnsExceeded, OpenAIChatCompletionsModel, RunConfig, Runner, ToolsToFinalOutputResult,
)
from pydantic import ValidationError

from search_rl_env.contracts.types import (
    EpisodeError, EpisodeEvent, EpisodeResult, EpisodeStep, ModelError, StopReason, ToolExecution, Usage,
)
from search_rl_env.environment.rewards import score_episode
from search_rl_env.environment.state import SearchState
from search_rl_env.profiling import EpisodeRecorder, observe_http

from .prompts import LEGACY_FINISH_PROMPT, SYSTEM_PROMPT
from search_rl_env.environment.evidence import trace_document_ids
from .repetition import RepetitionGuard
from .rounds import EvidenceRanking, RetrievalRounds
from .tools import ToolCall, execute_tool, invalid_action, supports_agent_search, tool_error, tool_schemas

SDK_VERSION = version("openai-agents")
BATCH_TOOL = "execute_episode_actions"
FINISH_REMINDER = (
    "No final answer has been submitted. Use finish to submit the best supported result "
    "according to its schema. If another observation is needed, you may request it before finish."
)


class SdkEpisode:
    def __init__(self, task, model, search, config, sql, on_event, episode_tools=None, should_finalize=None, initial_search=None, followup_done=None):
        self.task, self.model, self.search, self.config, self.sql = task, model, search, config, sql
        self.recorder = EpisodeRecorder(on_event)
        self.state = SearchState()
        self.rounds = RetrievalRounds(config.retrieval_rounds) if config.retrieval_rounds else None
        self.ranking = EvidenceRanking() if config.retrieval_rounds and config.retrieval_rounds.preserve_ranking else None
        self.legacy_finish = config.completion_mode == "legacy_finish"
        self.prompt = config.system_prompt or (LEGACY_FINISH_PROMPT if self.legacy_finish else SYSTEM_PROMPT)
        self.prompt_revision = sha256(self.prompt.encode()).hexdigest()
        public_task = task.model_dump(exclude_none=True)
        if config.max_steps is not None:
            public_task["max_turns_including_finish"] = config.max_steps
        if sql is not None:
            public_task["sql_schema"] = sql.schema
            if dialect := getattr(sql, "dialect", None):
                public_task["sql_dialect"] = dialect
        if self.ranking is not None:
            public_task["search_limit"] = config.search_limit
            if not self.legacy_finish:
                public_task["evidence_ranking"] = (
                    'After your answer, add a final line starting with EVIDENCE_IDS: followed by a JSON array '
                    'of up to ten visible document IDs ranked by support for the question. Use [] if none.'
                )
        self.user_prompt = json.dumps(public_task, ensure_ascii=False)
        self.history = [{"role": "system", "content": self.prompt}, {"role": "user", "content": self.user_prompt}]
        self.context = list(self.history)
        self.schemas = tool_schemas(sql is not None, retrieval_rounds=self.rounds is not None,
                                    sql_only=sql is not None and search is None, legacy_finish=self.legacy_finish,
                                    python_enabled=config.python_enabled, agent_search=supports_agent_search(search))
        if should_finalize is not None and episode_tools is None:
            raise ValueError("Для досрочной финализации нужны инструменты эпизода.")
        if initial_search is not None and episode_tools is None:
            raise ValueError("Начальный поиск требует инструментов эпизода.")
        if followup_done is not None and (initial_search is None or config.max_steps is None):
            raise ValueError("Для обязательного действия нужны автопоиск и ограничение числа ходов.")
        self.followup_done = followup_done
        self.initial_search = initial_search
        self.has_initial_evidence = False
        self.should_finalize = should_finalize
        self.repetitions = RepetitionGuard() if should_finalize is not None else None
        self.repeat_status = None
        self.retry_search = False
        self.episode_tools = {}
        if episode_tools is not None:
            if self.rounds or self.legacy_finish or sql is not None:
                raise ValueError("Для собственных инструментов нужен режим assistant без SQL и раундов.")
            self.episode_tools = {tool.name: tool for tool in episode_tools}
            if not self.episode_tools or BATCH_TOOL in self.episode_tools or len(self.episode_tools) != len(episode_tools):
                raise ValueError("Нужен непустой набор инструментов с уникальными именами.")
            self.schemas = [
                {"type": "function", "function": {"name": tool.name, "description": tool.description,
                                                 "parameters": tool.params_json_schema}}
                for tool in episode_tools
            ]
        self.tool_names = {schema["function"]["name"] for schema in self.schemas}
        self.offered = self.tool_names
        self.trajectory: list[EpisodeStep] = []
        self.model_turns = 0
        self.pending: list[ToolCall] = []
        self.action_started = None
        self.tool_task = None
        self.finish_retries = 0
        self.usage = Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0, cost=0.0)

    def emit(self, kind, **details):
        self.recorder.emit(EpisodeEvent(kind=kind, step=self.model_turns, details=deepcopy(details)))

    def stop(self, reason, code=None, message=None):
        self.state.stop_reason = reason
        if code is not None:
            self.state.error = EpisodeError(code=code, message=message)

    def check_output_budget(self):
        cap = self.config.max_output_tokens
        if self.state.stop_reason is None and cap is not None and self.usage.completion_tokens >= cap:
            self.stop(StopReason.MAX_OUTPUT_TOKENS)

    def remember(self, message):
        self.history.append(message)
        self.context.append(message)

    async def complete(self):
        self.model_turns += 1
        step = EpisodeStep(step=self.model_turns, request_max_output_tokens=self.config.max_tokens_per_step)
        schemas = self.schemas
        final_turn = step.step == self.config.max_steps
        if self.rounds is not None:
            self.rounds.turns += 1
            step.retrieval_round = self.rounds.number
            available = self.rounds.tools_for_turn(self.context, final_turn=final_turn, legacy_finish=self.legacy_finish)
            if "search" in available and self.config.python_enabled:
                available.add("python")
            if self.ranking is not None and not available.difference({"finish"}):
                self.prepare_finalization()
            schemas = [schema for schema in self.schemas if schema["function"]["name"] in available]
        elif ((self.config.finish_on_last_step and final_turn)
              or self.repeat_status == "finish"
              or (self.should_finalize is not None and self.should_finalize())):
            self.remember({"role": "user", "content": (
                "This is the final turn. Submit the best supported result through finish using its schema."
                if self.legacy_finish else "This is the final turn. Give your best supported answer now."
            )})
            schemas = [schema for schema in self.schemas if schema["function"]["name"] == "finish"]
        elif self.repeat_status == "warn":
            self.remember({"role": "user", "content": (
                "The same actions returned the same results. Try a different query, inspect "
                "a different passage, or answer using the evidence already gathered."
            )})
        self.repeat_status = None
        self.offered = {schema["function"]["name"] for schema in schemas}
        self.trajectory.append(step)
        self.emit("model_started", max_output_tokens=step.request_max_output_tokens)
        started = perf_counter()

        def progress(profile, phase, status):
            step.http_profile = profile
            self.emit("model_progress", phase=phase, status=status, http_profile=profile.model_dump(mode="json"))

        try:
            # Каноническая wire-история включает поля провайдера, которые SDK
            # может не представить в унифицированных Responses items.
            with observe_http(progress):
                response = await self.model.complete(
                    deepcopy(self.context), tools=deepcopy(schemas),
                    max_output_tokens=step.request_max_output_tokens, seed=self.config.seed,
                )
        except asyncio.CancelledError as error:
            step.http_profile = getattr(error, "http_profile", step.http_profile)
            self.usage = self.usage.add(step.usage)
            raise
        except Exception as error:
            step.http_profile = getattr(error, "http_profile", step.http_profile)
            self.usage = self.usage.add(step.usage)
            code, message = (error.code, str(error)) if isinstance(error, ModelError) else (
                "model_error", f"Ошибка модели: {type(error).__name__}.")
            self.stop(StopReason.INFRASTRUCTURE_ERROR, code, message)
            return self.sdk_response()
        finally:
            step.model_duration_seconds = perf_counter() - started

        step.usage = response.usage
        step.http_profile = response.http_profile or step.http_profile
        step.model, step.provider = response.model, response.provider
        step.response_id, step.finish_reason = response.response_id, response.finish_reason
        self.usage = self.usage.add(step.usage)
        self.remember(deepcopy(response.message))
        self.emit("model_finished", model=step.model, usage=step.usage.model_dump(), message=response.message,
                  duration_seconds=step.model_duration_seconds, response_id=step.response_id,
                  http_profile=step.http_profile.model_dump(mode="json") if step.http_profile else None)

        if step.finish_reason == "length":
            self.stop(StopReason.MAX_OUTPUT_TOKENS)
        elif step.finish_reason == "error":
            self.stop(StopReason.INFRASTRUCTURE_ERROR, "provider_error", "Провайдер вернул ошибку генерации.")
        elif step.usage.prompt_tokens is None or step.usage.completion_tokens is None:
            self.stop(StopReason.INFRASTRUCTURE_ERROR, "missing_usage", "Нет токенной статистики ответа модели.")
        else:
            try:
                self.pending = [ToolCall.model_validate(call) for call in response.message.get("tool_calls") or []]
            except (TypeError, ValidationError):
                self.stop(StopReason.INFRASTRUCTURE_ERROR, "model_error", "Неверный формат вызовов инструментов.")
        content = response.message.get("content")
        if (not self.legacy_finish and self.state.stop_reason is None and not self.pending
                and step.finish_reason == "stop"):
            # Один шанс исправить преждевременный или пустой ответ. Ошибка и length остаются ошибками.
            if self.followup_done is not None and not self.followup_done():
                if self.offered and self.model_turns + 1 < self.config.max_steps:
                    self.retry_search = True
                else:
                    self.stop(StopReason.INVALID_ACTION, "missing_followup", "Нет дополнительного свидетельства.")
            elif (self.should_finalize is not None and self.offered and self.model_turns == 1
                    and not (self.has_initial_evidence and isinstance(content, str) and content.strip())
                    and (self.config.max_steps is None or self.config.max_steps >= 3)):
                self.retry_search = True
            elif isinstance(content, str) and content.strip():
                answer = content.strip()
                if self.ranking is not None:
                    answer, self.state.selected_ids = self.ranking.parse_answer(answer, self.rounds.visible)
                if answer:
                    self.state.answer = [answer]
                    self.stop(StopReason.FINISHED)
        if self.pending:
            self.finish_retries = 0
        return self.sdk_response()

    def sdk_response(self):
        step = self.trajectory[-1]
        content = self.state.answer[0] if self.state.answer and not self.legacy_finish else "Turn completed."
        message = {"role": "assistant", "content": content}
        finish_reason = "stop"
        if self.pending:
            # SDK может выполнять инструменты одного ответа конкурентно.
            # Для нескольких действий SDK вызывает один диспетчер, который
            # сохраняет порядок, исходные id и наблюдение для каждого действия.
            first = self.pending[0]
            name = first.function.name if len(self.pending) == 1 and first.function.name in self.tool_names else BATCH_TOOL
            message = {"role": "assistant", "content": None, "tool_calls": [{
                "id": f"call_{step.step}", "type": "function",
                "function": {"name": name, "arguments": "{}"},
            }]}
            finish_reason = "tool_calls"
        prompt_tokens = step.usage.prompt_tokens or 0
        completion_tokens = step.usage.completion_tokens or 0
        return {
            "id": f"chatcmpl-{self.recorder.episode_id}-{step.step}", "object": "chat.completion",
            "created": int(time()), "model": step.model or "model",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens},
        }

    def record_action(self, call, result, duration, *, model_tool=True):
        action = ToolExecution(tool_call_id=call.id, name=call.function.name, arguments=call.function.arguments,
                               result=result, duration_seconds=duration)
        self.trajectory[-1].actions.append(action)
        if model_tool:
            content = result.get("observation") if self.episode_tools else None
            self.remember({"role": "tool", "tool_call_id": call.id,
                           "content": content if isinstance(content, str) else json.dumps(result, ensure_ascii=False)})
        self.emit("tool_finished", **action.model_dump())
        return result

    async def execute(self, call):
        if self.rounds is not None and self.rounds.checkpoint is not None and self.state.stop_reason is None:
            return tool_error("round_advanced", "The next round starts after this tool batch.")
        if self.state.stop_reason is None and call.function.name not in self.offered:
            return invalid_action(self.state, "unavailable_tool", "This tool is unavailable on the current turn.")
        if self.episode_tools:
            tool = self.episode_tools.get(call.function.name)
            if tool is None or self.state.stop_reason is not None:
                return tool_error("unavailable_tool", "Unavailable tool.")
            output = await tool.on_invoke_tool(None, call.function.arguments)
            return {"observation": output}
        visible_ids = None
        if self.rounds is not None and self.state.stop_reason is None:
            name = call.function.name
            if name == "search" and not self.rounds.can_search(self.context):
                return invalid_action(self.state, "search_locked", "Save this round or complete the task.")
            if name == "save_and_advance":
                return self.rounds.save(call.function.arguments, self.state)
            visible_ids = set(self.rounds.visible)
        result = await execute_tool(call, task=self.task, search=self.search, config=self.config,
                                    state=self.state, sql=self.sql, visible_ids=visible_ids,
                                    on_search_hits=self.ranking.remember if self.ranking is not None else None)
        if self.rounds is not None and call.function.name == "search" and result["ok"]:
            self.rounds.remember_hits(result)
        return result

    async def invoke_tools(self, _context, _arguments):
        self.tool_task = asyncio.current_task()
        try:
            results = []
            for call in self.pending:
                self.action_started = perf_counter()
                self.emit("tool_started", tool_call_id=call.id, name=call.function.name, arguments=call.function.arguments)
                result = await self.execute(call)
                results.append(self.record_action(call, result, perf_counter() - self.action_started))
                self.action_started = None
            if self.repetitions is not None:
                self.repeat_status = self.repetitions.observe(
                    (call.function.name, call.function.arguments, result.get("observation", result))
                    for call, result in zip(self.pending, results, strict=True)
                )
                if self.repeat_status:
                    self.emit("repeated_tool_turn", decision=self.repeat_status)
            self.pending.clear()
            return json.dumps(results, ensure_ascii=False)
        finally:
            self.tool_task = None

    def after_tools(self, _context, _results):
        self.check_output_budget()
        ended = self.state.stop_reason is not None or (self.rounds is not None and self.rounds.checkpoint is not None)
        return ToolsToFinalOutputResult(is_final_output=ended, final_output="Turn completed." if ended else None)

    async def run(self, agent, run_config):
        if self.initial_search is not None:
            self.emit("episode_phase", phase="initial_search", status="started")
            started = perf_counter()
            result = await self.initial_search(self.task.question)
            self.has_initial_evidence = bool(result.get("result")) and "error" not in result
            self.remember({"role": "user", "content": json.dumps(
                {"initial_search": result}, ensure_ascii=False, separators=(",", ":"))})
            self.emit("episode_phase", phase="initial_search", status="complete",
                      duration_seconds=perf_counter()-started, has_evidence=self.has_initial_evidence)
        if self.ranking is not None:
            await self.bootstrap_search()
        while self.state.stop_reason is None:
            remaining = None if self.config.max_steps is None else self.config.max_steps - self.model_turns
            if self.rounds is not None:
                round_remaining = self.rounds.config.max_turns - self.rounds.turns
                remaining = round_remaining if remaining is None else min(round_remaining, remaining)
            if remaining == 0:
                self.stop(StopReason.MAX_STEPS)
                break
            try:
                await Runner.run(agent, self.user_prompt, max_turns=remaining, run_config=run_config)
            except MaxTurnsExceeded:
                self.stop(StopReason.MAX_STEPS)
            self.check_output_budget()
            if self.state.stop_reason is not None:
                break
            if self.rounds is not None and self.rounds.checkpoint is not None:
                self.context = self.history[:2]
                self.remember(self.rounds.advance())
                self.finish_retries = 0
                self.emit("retrieval_round_started", retrieval_round=self.rounds.number)
                continue
            if self.retry_search:
                self.retry_search = False
                reminder = ("Use a tool to retrieve at least one additional nonempty passage before answering."
                            if self.followup_done is not None else "Search the corpus for evidence before answering.")
                self.remember({"role": "user", "content": reminder})
                continue
            if self.finish_retries == self.config.max_finish_retries:
                self.stop(StopReason.INVALID_ACTION, "missing_finish" if self.legacy_finish else "missing_answer",
                          "Модель не сдала результат.")
                break
            self.finish_retries += 1
            self.remember({"role": "user", "content": FINISH_REMINDER if self.legacy_finish else
                           "Provide a final answer or use an available tool to gather evidence."})

    async def bootstrap_search(self):
        self.trajectory.append(EpisodeStep(step=0, retrieval_round=1, request_max_output_tokens=None))
        call = ToolCall.model_validate({
            "id": "initial_search", "type": "function",
            "function": {"name": "search", "arguments": json.dumps({"query": self.task.question}, ensure_ascii=False)},
        })
        started = perf_counter()
        self.emit("tool_started", tool_call_id=call.id, name="search", arguments=call.function.arguments)
        result = await self.execute(call)
        self.record_action(call, result, perf_counter() - started, model_tool=False)
        if result["ok"]:
            self.remember({"role": "user", "content": json.dumps({"initial_search": result["hits"]}, ensure_ascii=False)})

    def prepare_finalization(self):
        ids = self.ranking.top_ids(limit=20)
        snippet_limit = self.rounds.config.final_snippet_chars
        if self.config.max_snippet_chars is not None:
            snippet_limit = min(self.config.max_snippet_chars, snippet_limit or self.config.max_snippet_chars)
        self.rounds.visible = {identifier: self.ranking.snippets[identifier][:snippet_limit] for identifier in ids}
        self.context = self.history[:2]
        self.remember({"role": "user", "content": json.dumps({
            "instruction": ("Call finish now. Rank up to ten of the supplied evidence IDs by support for the question."
                            if self.legacy_finish else "Answer the original question using the evidence below."),
            "evidence": [{"doc_id": identifier, "snippet": snippet} for identifier, snippet in self.rounds.visible.items()],
        }, ensure_ascii=False)})

    def incomplete_actions(self):
        if not self.pending:
            return
        completed = len(self.trajectory[-1].actions)
        for index, call in enumerate(self.pending[completed:]):
            elapsed = perf_counter() - self.action_started if index == 0 and self.action_started is not None else 0
            self.record_action(call, {"ok": False, "error": self.state.error.model_dump()}, elapsed)
        self.pending.clear()

    def result(self, profile):
        reason = self.state.stop_reason
        if self.trajectory:
            self.trajectory[-1].error = self.state.error
        finished = reason == StopReason.FINISHED
        selected = self.state.selected_ids if finished else []
        ranking_source = "model" if finished and self.ranking is not None else None
        if self.ranking is not None and reason != StopReason.INFRASTRUCTURE_ERROR:
            ranking = list(dict.fromkeys([*selected, *self.ranking.top_ids()]))[:10]
            if not selected and not self.legacy_finish:
                ranking_source = "retrieval_fallback"
            if ranking != selected:
                ranking_source = "model_plus_retrieval" if selected else "retrieval_fallback"
            selected = ranking
        if not self.legacy_finish and self.ranking is None:
            selected = trace_document_ids(self.trajectory)
            ranking_source = "trace_rrf" if self.search is not None else None
        return EpisodeResult(
            schema_version="4" if self.legacy_finish else "5", task_id=self.task.task_id, episode_id=self.recorder.episode_id, task=self.task,
            config=self.config, model_metadata={**deepcopy(self.model.metadata), "framework": "openai-agents",
                                                "framework_version": SDK_VERSION},
            selected_document_ids=selected, ranking_source=ranking_source, stop_reason=reason,
            truncated=reason in {StopReason.MAX_STEPS, StopReason.MAX_OUTPUT_TOKENS},
            history=self.history, trajectory=self.trajectory, usage=self.usage, search_calls=self.state.searches,
            invalid_actions=self.state.invalid_actions, started_at=self.recorder.started_at,
            duration_seconds=profile.wall_seconds, error=self.state.error, profile=profile,
            answer=self.state.answer if finished else None, sql_calls=self.state.sql_calls,
            python_calls=self.state.python_calls,
            sql_enabled=self.sql is not None, prompt_revision=self.prompt_revision,
        )


_active_episode: ContextVar[SdkEpisode] = ContextVar("active_sdk_episode")


async def dispatch_completion(_request):
    episode = _active_episode.get()
    return httpx.Response(200, json=await episode.complete())


async def run_sdk_episode(task, model, search, config, *, client, sql=None, on_event=None, on_interrupted=None,
                          reference_document_ids=None, reference_answer=None, episode_tools=None, should_finalize=None, initial_search=None, followup_done=None):
    if sql is not None and config.retrieval_rounds is not None:
        raise ValueError("Раунды retrieval предназначены для текстового поиска.")
    if sql is None and reference_document_ids == []:
        raise ValueError("Для Recall нужно непустое множество эталонных документов.")
    episode = SdkEpisode(task, model, search, config, sql, on_event, episode_tools, should_finalize, initial_search, followup_done)
    episode.emit("episode_started", model=model.metadata.get("model"), adapter=model.metadata.get("adapter"),
                 framework_version=SDK_VERSION, config=config.model_dump(mode="json"),
                 corpus_id=task.corpus_id, corpus_revision=task.corpus_revision)
    episode.emit("episode_phase", phase="setup", status="started")
    tools = [FunctionTool(name=spec["name"], description=spec["description"], params_json_schema=spec["parameters"],
                          on_invoke_tool=episode.invoke_tools, strict_json_schema=False)
             for spec in (schema["function"] for schema in episode.schemas)]
    tools.append(FunctionTool(name=BATCH_TOOL, description="Dispatch an ordered tool batch.",
                              params_json_schema={"type": "object", "properties": {}, "additionalProperties": False},
                              on_invoke_tool=episode.invoke_tools))
    agent = Agent(name="search_rl_env", instructions=episode.prompt, tools=tools, tool_use_behavior=episode.after_tools,
                  model=OpenAIChatCompletionsModel(model=model.metadata.get("model") or "model", openai_client=client))
    run_config = RunConfig(tracing_disabled=True, trace_include_sensitive_data=False)
    setup = perf_counter() - episode.recorder.started
    episode.emit("episode_phase", phase="setup", status="complete", duration_seconds=setup)
    token = _active_episode.set(episode)
    cancelled = False
    try:
        async with asyncio.timeout(config.rollout_timeout_seconds):
            await episode.run(agent, run_config)
    except asyncio.CancelledError:
        cancelled = True
        episode.stop(StopReason.INFRASTRUCTURE_ERROR, "interrupted", "Эпизод отменён во время выполнения.")
        raise
    except TimeoutError:
        episode.stop(StopReason.INFRASTRUCTURE_ERROR, "rollout_timeout", "Истекло время выполнения эпизода.")
    except Exception as error:
        episode.stop(StopReason.INFRASTRUCTURE_ERROR, "framework_error", f"Ошибка Agents SDK: {type(error).__name__}.")
    finally:
        _active_episode.reset(token)
        if episode.tool_task is not None:
            # SDK может отменить дочернюю задачу до завершения очистки бэкенда.
            tool_task = episode.tool_task
            if not tool_task.cancelling():
                tool_task.cancel()
            await asyncio.gather(tool_task, return_exceptions=True)
        if episode.state.stop_reason is not None:
            episode.incomplete_actions()
            profile = episode.recorder.summary(episode.trajectory, setup_seconds=setup)
            result = episode.result(profile)
            episode.emit("episode_finished", profile=profile.model_dump(mode="json"),
                         status="cancelled" if cancelled else result.stop_reason.value)
            if cancelled and on_interrupted is not None:
                on_interrupted(result)
    result.reward = score_episode(result, reference_document_ids=reference_document_ids, reference_answer=reference_answer)
    return result
