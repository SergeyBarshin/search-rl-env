"""Схемы инструментов и проверка аргументов до обращения к бэкенду."""

from functools import lru_cache
from typing import Annotated, Literal

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError, field_validator

from search_rl_env.contracts.types import (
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


class SearchArguments(Contract):
    query: str = Field(min_length=1)


class RoundSearchArguments(SearchArguments):
    top_k: int | None = Field(default=None, ge=1, description="Number of hits up to the configured search limit.")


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


@lru_cache(maxsize=8)
def tool_schemas(enable_sql: bool = False, *, retrieval_rounds: bool = False, sql_only: bool = False,
                 legacy_finish: bool = False) -> list[dict]:
    definitions = []
    if not sql_only:
        definitions.append((
            "search", "Search corpus passages for a missing clue using exact names or distinctive phrases. "
            "Follow up on new entities.", RoundSearchArguments if retrieval_rounds else SearchArguments,
        ))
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
