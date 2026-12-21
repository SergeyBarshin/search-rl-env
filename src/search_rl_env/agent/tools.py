"""Схемы инструментов и проверка аргументов до обращения к бэкенду."""

import json
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError, field_validator, model_validator

from search_rl_env.contracts.types import (
    AgentSearchHit,
    AgentTask,
    Contract,
    EpisodeError,
    SearchBackend,
    SearchHit,
    StopReason,
    SqlBackend,
    SqlQueryError,
    SqlResult,
)
from search_rl_env.search.models import InvalidRequest, UnknownId

from .python_tool import MAX_ARGUMENT_BYTES, MAX_CALLS, PythonArguments, PythonToolError, run_python


class SearchArguments(Contract):
    query: str = Field(min_length=1)


class RoundSearchArguments(SearchArguments):
    top_k: int | None = Field(default=None, ge=1, description="Number of hits up to the configured search limit.")


class AgentSearchArguments(Contract):
    queries: list[Annotated[str, Field(min_length=1, max_length=2000)]] | None = Field(
        default=None, min_length=1, max_length=3, description="Focused corpus queries for currently missing clues.")
    query: str | None = Field(default=None, min_length=1, max_length=2000, description="Legacy single query.")
    top_k: int = Field(default=5, ge=1, le=10)

    @model_validator(mode="after")
    def one_query_form(self):
        if (self.queries is None) == (self.query is None):
            raise ValueError("Укажите queries или query.")
        if any(not query.strip() for query in self.items):
            raise ValueError("Запрос не может быть пустым.")
        return self

    @property
    def items(self):
        return self.queries if self.queries is not None else [self.query]


class OpenArguments(Contract):
    doc_id: str = Field(min_length=1, max_length=4096)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=2000, ge=1, le=8000)


class FindArguments(Contract):
    doc_id: str = Field(min_length=1, max_length=4096)
    pattern: str = Field(min_length=1, max_length=256, description="Case-sensitive literal substring.")


class FinishArguments(Contract):
    document_ids: list[str]


class RankedFinishArguments(FinishArguments):
    document_ids: list[str] = Field(max_length=10)


class SaveRoundArguments(Contract):
    document_ids: list[str] = Field(min_length=1, max_length=15)
    summary: str = Field(min_length=1, max_length=2000)
    unresolved: list[Annotated[str, Field(min_length=1, max_length=256)]] = Field(max_length=12)
    next_goal: str = Field(min_length=1, max_length=1000)


class SqlArguments(Contract):
    query: str = Field(min_length=1)


class HybridFinishArguments(FinishArguments):
    answer: list[str]

    @field_validator("answer", mode="before")
    @classmethod
    def wrap_text_answer(cls, value):
        return [value] if isinstance(value, str) else value


class FunctionCall(Contract):
    name: str = Field(min_length=1)
    arguments: str


class ToolCall(Contract):
    # Например, OpenRouter может вернуть index и в нестриминговом ответе.
    # Эти метаданные сохраняются в history, но не меняют проверку аргументов.
    model_config = ConfigDict(extra="ignore", strict=True)

    id: str = Field(min_length=1)
    type: Literal["function"]
    function: FunctionCall


_search_hits = TypeAdapter(list[SearchHit])
_agent_search_hits = TypeAdapter(list[AgentSearchHit])


def supports_agent_search(backend):
    return all(callable(getattr(backend, name, None)) for name in ("search_many", "open_document", "find_document"))


def visible_agent_hits(hits, limit, char_budget, max_snippet_chars):
    shown = []
    seen = set()
    for hit in hits[:limit]:
        if char_budget is not None and char_budget <= 0:
            break
        if hit.chunk_id in seen:
            continue
        seen.add(hit.chunk_id)
        snippet = hit.snippet[:max_snippet_chars][:char_budget]
        data = hit.model_dump()
        data.update(snippet=snippet, end_offset=hit.offset + len(snippet))
        shown.append(data)
        if char_budget is not None:
            char_budget -= len(snippet)
    return shown


@lru_cache(maxsize=32)
def tool_schemas(enable_sql: bool = False, *, retrieval_rounds: bool = False, sql_only: bool = False,
                 legacy_finish: bool = False, python_enabled: bool = True, agent_search: bool = False) -> list[dict]:
    definitions = []
    if not sql_only:
        definitions.append((
            "search", "Search corpus passages for a missing clue using exact names or distinctive phrases. "
            "Follow up on new entities.", AgentSearchArguments if agent_search else
            RoundSearchArguments if retrieval_rounds else SearchArguments,
        ))
        if agent_search:
            definitions.extend([
                ("open", "Read original text from a visible document. Offsets count Unicode characters.", OpenArguments),
                ("find", "Find a literal substring in a visible document and return surrounding text.", FindArguments),
            ])
    if legacy_finish:
        if sql_only:
            finish = ("finish", "Submit one complete read-only query answering the question in the supplied "
                      "database dialect.", SqlArguments)
        elif enable_sql:
            finish = ("finish", "Submit the supported answer and IDs of retrieved documents used. Use [] when SQL "
                      "suffices. Identify unresolved gaps in the answer.", HybridFinishArguments)
        else:
            finish = ("finish", "Submit visible document IDs ranked by explicit support for the question, covering "
                      "distinct clues. An empty list is allowed.", RankedFinishArguments if retrieval_rounds else FinishArguments)
        definitions.append(finish)
    if enable_sql:
        definitions.append((
            "sql", "Run a read-only query using sql_schema and sql_dialect. Inspect ambiguous keys or values. "
            "Aggregate in the database if truncated rows could change the answer.", SqlArguments,
        ))
    if python_enabled:
        definitions.append((
            "python", "Run a short Monty Python snippet to calculate or transform visible data. "
            "Use data for the JSON input and return a JSON-compatible final expression. "
            "Files, network, third-party packages, and state from earlier calls are unavailable.", PythonArguments,
        ))
    if retrieval_rounds:
        definitions.append((
            "save_and_advance", "Start a new round. Only selected visible passages, your summary, unresolved clues "
            "and next goal carry forward.", SaveRoundArguments,
        ))
    return [
        {"type": "function", "function": {
            "name": name, "description": description, "parameters": arguments.model_json_schema(),
        }}
        for name, description, arguments in definitions
    ]


def tool_error(code: str, message: str) -> dict:
    return {"ok": False, "error": {"code": code, "message": message}}


def invalid_action(state, code: str, message: str) -> dict:
    state.invalid_actions += 1
    return tool_error(code, message)


async def execute_python(arguments: str, config, state) -> dict:
    if state.python_calls >= MAX_CALLS:
        return invalid_action(state, "python_budget", "The episode has used all Python calls.")
    try:
        if len(arguments) > MAX_ARGUMENT_BYTES or len(arguments.encode()) > MAX_ARGUMENT_BYTES:
            return invalid_action(state, "invalid_arguments", "Python arguments exceed 64 KiB.")
        parsed = PythonArguments.model_validate_json(arguments)
        if not parsed.code.strip():
            return invalid_action(state, "invalid_arguments", "Provide a non-empty Python snippet.")
        json.dumps(parsed.input, allow_nan=False)
    except (ValueError, RecursionError):
        return invalid_action(state, "invalid_arguments", "Provide Python code and finite JSON input.")

    state.python_calls += 1
    try:
        return await run_python(parsed, seed=config.seed)
    except PythonToolError as error:
        return tool_error(error.code, str(error))
    except Exception as error:
        state.stop_reason = StopReason.INFRASTRUCTURE_ERROR
        state.error = EpisodeError(code="python_worker_error", message=f"Ошибка воркера Monty: {type(error).__name__}.")
        return tool_error(state.error.code, state.error.message)


async def execute_document_tool(name, arguments, task, search, config, state, on_search_hits):
    scope = {"corpus_id": task.corpus_id, "corpus_revision": task.corpus_revision}
    try:
        parsed = {"search": AgentSearchArguments, "open": OpenArguments, "find": FindArguments}[
            name].model_validate_json(arguments)
    except ValidationError:
        return invalid_action(state, "invalid_arguments", f"Аргументы {name} не соответствуют схеме.")
    try:
        char_budget = config.max_search_result_chars
        if isinstance(parsed, AgentSearchArguments):
            if "top_k" in parsed.model_fields_set and parsed.top_k > config.search_limit:
                return invalid_action(state, "invalid_arguments", f"Максимальный top_k: {config.search_limit}.")
            top_k = parsed.top_k if "top_k" in parsed.model_fields_set else getattr(search, "default_top_k", parsed.top_k)
            limit = min(top_k, config.search_limit)
            if config.max_search_queries is not None and state.search_queries + len(parsed.items) > config.max_search_queries:
                return invalid_action(state, "search_budget", "The episode has used its search query budget.")
            state.searches += 1
            state.search_queries += len(parsed.items)
            hits = _agent_search_hits.validate_python(await search.search_many(parsed.items, limit=limit, **scope))
            token_window = getattr(search, "window_tokenizer", None) is not None
            fields = config.model_fields_set
            shown = visible_agent_hits(
                hits, limit, char_budget if not token_window or "max_search_result_chars" in fields else None,
                config.max_snippet_chars if not token_window or "max_snippet_chars" in fields else None,
            )
            if on_search_hits is not None:
                on_search_hits(parsed.items, _agent_search_hits.validate_python(shown))
            state.discovered_ids.update(hit["doc_id"] for hit in shown)
            return {"ok": True, "hits": shown, "query_count": len(parsed.items)}
        if parsed.doc_id not in state.discovered_ids:
            return invalid_action(state, "unknown_document", "Use a document ID returned earlier in this episode.")
        if isinstance(parsed, OpenArguments):
            result = await search.open_document(
                parsed.doc_id, offset=parsed.offset, limit=min(parsed.limit, char_budget), **scope)
        else:
            if len(parsed.pattern) > char_budget:
                return invalid_action(state, "invalid_arguments", "The pattern exceeds the result budget.")
            result = await search.find_document(
                parsed.doc_id, pattern=parsed.pattern, max_chars=char_budget, **scope)
        return {"ok": True, **result}
    except InvalidRequest as exc:
        return invalid_action(state, "invalid_arguments", str(exc))
    except UnknownId:
        return invalid_action(state, "unknown_document", "Документ или корпус недоступен.")
    except Exception as exc:
        state.stop_reason = StopReason.INFRASTRUCTURE_ERROR
        state.error = EpisodeError(code="search_error", message=f"Ошибка поиска: {type(exc).__name__}.")
        return tool_error(state.error.code, state.error.message)


async def execute_tool(
    call: ToolCall,
    *,
    task: AgentTask,
    search: SearchBackend | None,
    config,
    state,
    sql: SqlBackend | None = None,
    visible_ids: set[str] | None = None,
    on_search_hits=None,
) -> dict:
    if state.stop_reason is not None:
        return tool_error("episode_stopped", "Эпизод уже остановлен; действие не выполнено.")

    name, arguments = call.function.name, call.function.arguments
    if name in {"search", "open", "find"} and supports_agent_search(search):
        return await execute_document_tool(name, arguments, task, search, config, state, on_search_hits)
    if name == "python" and config.python_enabled:
        return await execute_python(arguments, config, state)
    if search is None and name == "search":
        return invalid_action(state, "unknown_tool", "Поиск документов недоступен в этой среде.")
    if name not in ({"search", "sql", "finish"} if sql is not None else {"search", "finish"}):
        return invalid_action(state, "unknown_tool", "Неизвестный инструмент.")
    try:
        if name == "search":
            validator = SearchArguments if visible_ids is None else RoundSearchArguments
            parsed = validator.model_validate_json(arguments)
            if not parsed.query.strip():
                return invalid_action(state, "invalid_arguments", "Запрос не может быть пустым.")
            limit = parsed.top_k if isinstance(parsed, RoundSearchArguments) and parsed.top_k else config.search_limit
            if limit > config.search_limit:
                return invalid_action(state, "invalid_arguments", f"Максимальный top_k: {config.search_limit}.")
        elif name == "finish" and search is None and sql is not None:
            query = SqlArguments.model_validate_json(arguments).query
            if not query.strip():
                return invalid_action(state, "invalid_arguments", "Нужен непустой SQL-запрос.")
            state.answer = [query]
            state.stop_reason = StopReason.FINISHED
            return {"ok": True, "query": query}
        elif name == "sql":
            parsed = SqlArguments.model_validate_json(arguments)
        else:
            validator = HybridFinishArguments if sql is not None else RankedFinishArguments if visible_ids is not None else FinishArguments
            parsed = validator.model_validate_json(arguments)
    except ValidationError:
        return invalid_action(state, "invalid_arguments", f"Аргументы {name} не соответствуют схеме.")

    if isinstance(parsed, FinishArguments):
        document_ids = list(dict.fromkeys(parsed.document_ids))
        allowed = state.discovered_ids if visible_ids is None else visible_ids
        if any(doc_id not in allowed for doc_id in document_ids):
            return invalid_action(state, "unknown_document", "В finish разрешены только показанные id.")
        state.selected_ids = document_ids
        if isinstance(parsed, HybridFinishArguments):
            state.answer = list(dict.fromkeys(parsed.answer))
        state.stop_reason = StopReason.FINISHED
        return {"ok": True, "document_ids": document_ids, **(
            {"answer": state.answer} if isinstance(parsed, HybridFinishArguments) else {})}

    if isinstance(parsed, SqlArguments):
        state.sql_calls += 1
        try:
            result = SqlResult.model_validate(await sql.query(parsed.query))
            return {"ok": True, **result.model_dump()}
        except SqlQueryError as exc:
            return invalid_action(state, "sql_query_error", str(exc))
        except Exception as exc:
            state.stop_reason = StopReason.INFRASTRUCTURE_ERROR
            state.error = EpisodeError(code="sql_error", message=f"Ошибка SQL-бэкенда: {type(exc).__name__}.")
            return tool_error(state.error.code, state.error.message)

    state.searches += 1
    try:
        raw_hits = await search.search(
            parsed.query,
            corpus_id=task.corpus_id,
            corpus_revision=task.corpus_revision,
            limit=limit,
        )
        hits = _search_hits.validate_python(raw_hits, strict=True)
    except Exception as exc:
        state.stop_reason = StopReason.INFRASTRUCTURE_ERROR
        # Текст исключения бэкенда может содержать URL, credentials или тело запроса.
        state.error = EpisodeError(code="search_error", message=f"Ошибка поиска: {type(exc).__name__}.")
        return tool_error(state.error.code, state.error.message)

    if on_search_hits is not None:
        on_search_hits(parsed.query, hits[:limit])
    shown = []
    seen_in_search = set() if visible_ids is None else visible_ids.copy()
    for hit in hits:
        if hit.doc_id in seen_in_search:
            continue
        seen_in_search.add(hit.doc_id)
        shown.append(hit.model_copy(update={"snippet": hit.snippet[: config.max_snippet_chars]}))
        if len(shown) == limit:
            break
    state.discovered_ids.update(hit.doc_id for hit in shown)
    return {"ok": True, "hits": [hit.model_dump() for hit in shown]}
