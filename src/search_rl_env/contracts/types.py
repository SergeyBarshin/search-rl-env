"""Контракты первого retrieval-эпизода без эталонных данных."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class AgentTask(Contract):
    task_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    language: str = Field(min_length=1)
    corpus_id: str = Field(min_length=1)
    corpus_revision: str | None = None
    source_description: str | None = None
    answer_format: str | None = None


class SearchHit(Contract):
    doc_id: str = Field(min_length=1)
    snippet: str
    rank: int = Field(ge=1)


class AgentSearchHit(SearchHit):
    chunk_id: str = Field(min_length=1)
    title: str
    section: str
    offset: int = Field(ge=0)
    end_offset: int = Field(ge=0)

    @model_validator(mode="after")
    def matching_offsets(self):
        if self.end_offset != self.offset + len(self.snippet):
            raise ValueError("Размер фрагмента не соответствует смещениям.")
        return self


class SearchBackend(Protocol):
    async def search(
        self,
        query: str,
        *,
        corpus_id: str,
        corpus_revision: str | None,
        limit: int,
    ) -> list[SearchHit]: ...


class SqlResult(Contract):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    columns: list[str]
    rows: list[list[str | int | float | None]]
    truncated: bool = False

    @model_validator(mode="after")
    def matching_columns(self):
        if any(len(row) != len(self.columns) for row in self.rows):
            raise ValueError("Число значений в строке должно совпадать с числом колонок.")
        return self


class SqlQueryError(ValueError):
    """Ошибка запроса с безопасным для наблюдения сообщением."""


class SqlBackend(Protocol):
    @property
    def schema(self) -> str: ...

    async def query(self, query: str) -> SqlResult: ...


class RetrievalRoundConfig(Contract):
    max_rounds: int = Field(default=5, ge=1)
    context_tokens: int = Field(default=32768, ge=128)
    max_turns: int = Field(default=60, ge=1)
    search_lock_ratio: float = Field(default=0.75, gt=0, lt=1)
    preserve_ranking: bool = False
    final_snippet_chars: int | None = Field(default=1000, ge=1)


class EpisodeConfig(Contract):
    completion_mode: Literal["assistant", "legacy_finish"] = "assistant"
    system_prompt: str | None = Field(default=None, min_length=1)
    max_finish_retries: int = Field(default=0, ge=0)
    rollout_timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    max_steps: int | None = Field(default=None, ge=1)
    finish_on_last_step: bool = False
    max_output_tokens: int | None = Field(default=None, ge=1)
    max_tokens_per_step: int | None = Field(default=512, ge=1)
    search_limit: int = Field(default=10, ge=1)
    max_snippet_chars: int | None = Field(default=2000, ge=1)
    max_search_queries: int | None = Field(default=None, ge=1)
    max_search_result_chars: int = Field(default=5000, ge=1)
    python_enabled: bool = True
    seed: int | None = None
    retrieval_rounds: RetrievalRoundConfig | None = None


class Usage(BaseModel):
    # Сохраняем дополнительные поля провайдера, включая reasoning и cached tokens.
    model_config = ConfigDict(extra="allow", strict=True)

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    cost: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    def add(self, other: Usage) -> Usage:
        totals = {}
        for field in type(self).model_fields:
            left, right = getattr(self, field), getattr(other, field)
            totals[field] = None if left is None or right is None else left + right
        return Usage(**totals)


class HttpPhase(Contract):
    name: str
    offset_seconds: float = Field(ge=0)
    duration_seconds: float = Field(ge=0)
    status: Literal["running", "complete", "failed", "cancelled"]
    error_type: str | None = None


class HttpProfile(Contract):
    request_id: str
    duration_seconds: float = Field(ge=0)
    status: Literal["running", "complete", "failed", "cancelled"] = "running"
    time_to_headers_seconds: float | None = None
    time_to_first_body_byte_seconds: float | None = None
    request_prepare_seconds: float | None = None
    time_to_transport_seconds: float | None = None
    body_read_seconds: float | None = None
    decode_seconds: float | None = None
    status_code: int | None = None
    http_version: str | None = None
    connection_reused: bool | None = None
    request_bytes: int | None = None
    response_bytes: int = 0
    provider_request_id: str | None = None
    provider_timing_seconds: dict[str, float] = Field(default_factory=dict)
    error_code: str | None = None
    phases: list[HttpPhase] = Field(default_factory=list)


class EpisodeProfile(Contract):
    version: Literal['1'] = '1'
    wall_seconds: float = Field(ge=0)
    setup_seconds: float = Field(ge=0)
    model_seconds: float = Field(ge=0)
    tools_seconds: float = Field(ge=0)
    finalize_seconds: float = Field(ge=0)
    scoring_seconds: float = Field(ge=0)
    other_seconds: float = Field(ge=0)
    framework_seconds: dict[str, float] = Field(default_factory=dict)


class ModelResponse(Contract):
    message: dict[str, Any]
    usage: Usage = Field(default_factory=Usage)
    finish_reason: str | None = None
    response_id: str | None = None
    model: str | None = None
    provider: str | None = None
    http_profile: HttpProfile | None = None


class ModelError(RuntimeError):
    """Безопасное для журнала сообщение об ошибке адаптера модели."""

    code = "model_error"
    http_profile: HttpProfile | None = None


class ModelTransportError(ModelError):
    code = "model_transport_error"


class ModelTimeoutError(ModelTransportError):
    code = "model_timeout"


class ModelAuthenticationError(ModelError):
    """HTTP 401 with a rejected credential."""


class ModelContextError(ModelError):
    code = "model_context_limit"


class ChatModel(Protocol):
    @property
    def metadata(self) -> dict[str, Any]: ...

    async def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]],
        max_output_tokens: int | None,
        seed: int | None,
    ) -> ModelResponse: ...


class StopReason(str, Enum):
    FINISHED = "finished"
    MAX_STEPS = "max_steps"
    MAX_OUTPUT_TOKENS = "max_output_tokens"
    INVALID_ACTION = "invalid_action"
    INFRASTRUCTURE_ERROR = "infrastructure_error"


class EpisodeError(Contract):
    code: str
    message: str


class ToolExecution(Contract):
    tool_call_id: str
    name: str
    arguments: str
    result: dict[str, Any]
    duration_seconds: float = Field(ge=0)


class EpisodeStep(Contract):
    step: int
    retrieval_round: int | None = Field(default=None, ge=1)
    request_max_output_tokens: int | None
    model_duration_seconds: float = Field(default=0, ge=0)
    usage: Usage = Field(default_factory=Usage)
    response_id: str | None = None
    model: str | None = None
    provider: str | None = None
    finish_reason: str | None = None
    actions: list[ToolExecution] = Field(default_factory=list)
    error: EpisodeError | None = None
    http_profile: HttpProfile | None = None


class EpisodeEvent(Contract):
    kind: Literal["model_started", "model_finished", "tool_started", "tool_finished",
                  "episode_started", "episode_phase", "episode_finished", "model_progress", "retrieval_round_started", "repeated_tool_turn"]
    step: int
    details: dict[str, Any]
    episode_id: str | None = None
    elapsed_seconds: float | None = None
    timestamp: datetime | None = None


class EpisodeResult(Contract):
    @field_validator("config", mode="before")
    @classmethod
    def restore_python_enabled(cls, config):
        if isinstance(config, dict) and "python_enabled" not in config:
            return {**config, "python_enabled": False}
        return config

    @model_validator(mode="after")
    def restore_completion_mode(self):
        if self.schema_version != "5" and "completion_mode" not in self.config.model_fields_set:
            self.config = self.config.model_copy(update={"completion_mode": "legacy_finish"})
        return self

    schema_version: Literal["2", "3", "4", "5"] = "3"
    task_id: str
    episode_id: str
    task: AgentTask
    config: EpisodeConfig
    model_metadata: dict[str, Any]
    selected_document_ids: list[str]
    ranking_source: Literal["model", "model_plus_retrieval", "retrieval_fallback", "trace_rrf"] | None = None
    stop_reason: StopReason
    truncated: bool
    history: list[dict[str, Any]]
    trajectory: list[EpisodeStep]
    usage: Usage
    search_calls: int
    invalid_actions: int
    started_at: datetime
    duration_seconds: float = Field(ge=0)
    error: EpisodeError | None = None
    reward: float | None = None
    native_trace: dict[str, Any] | None = None
    sql_enabled: bool = False
    prompt_revision: str | None = None
    answer: list[str] | None = None
    sql_calls: int = 0
    python_calls: int = 0
    profile: EpisodeProfile | None = None
