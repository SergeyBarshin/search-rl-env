"""Общий API поиска и изолированный Monty для парных экспериментов."""

import asyncio
import json
from datetime import datetime, timezone
from functools import partial
from time import perf_counter

from agents import FunctionTool
from pydantic_monty import AsyncMonty, CollectString, MontyRuntimeError, MontySyntaxError

from search_rl_env.agent.python_tool import MAX_ARGUMENT_BYTES, monty_binary

_REQUIRED = {
    "search_corpus": ("query",),
    "open_document": ("document_id", "offset"),
    "search_document": ("document_ids", "query"),
    "python": ("code",),
}
_PARAMS = {
    "search_corpus": ("top_k", "chars", "candidates"),
    "open_document": ("chars",),
    "search_document": ("top_k", "chars"),
}
_DESCRIPTIONS = {
    "search_corpus": "Search the indexed corpus.",
    "open_document": "Read a previously retrieved document at a zero-based character offset.",
    "search_document": "Find text within one or more previously retrieved documents.",
}
_MEANING = {
    "top_k": "maximum results",
    "chars": "characters per result",
    "candidates": "candidate pool before deduplication (at least top_k)",
}
_SEARCH_DESCRIPTIONS = {
    "search_corpus": (
        "Search across the corpus for relevant passages. Returns ranked snippets, one per "
        "document, with document_id, title, chunk_id, rank, text and zero-based character "
        "offset in the full document. Each search uses one operation and the full requested "
        "candidate count even when fewer results are returned."
    ),
    "open_document": (
        "Read a previously retrieved document from a zero-based character offset. "
        "Start at 0 for the beginning or use next_offset from the previous page "
        "(null at end). Costs one operation and one read."
    ),
    "search_document": (
        "Find a case-insensitive literal substring in 1 to 10 previously retrieved documents. "
        "Use a short exact phrase. Returns surrounding text in document input order with "
        "zero-based snippet offset and match_offset. Costs one operation and one read."
    ),
}
_SEARCH_MEANING = {
    "top_k": "maximum results across all documents",
    "chars": "maximum characters per snippet",
    "candidates": "passages considered before deduplication (at least top_k)",
}
_FEEDBACK = (
    " The response contains result or error and remaining limits. "
    "A truncated result omits data to fit output_chars (JSON characters)."
)
_FIELDS = {
    "query": {"type": "string", "minLength": 1, "maxLength": 4096},
    "offset": {"type": "integer", "minimum": 0, "maximum": 2**31 - 1},
    "document_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 10},
    "document_id": {"type": "string"},
    "code": {"type": "string", "minLength": 1},
}


class _Invalid(ValueError):
    """Сообщение без внутренней диагностики backend, доступное модели."""


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class Interface:
    """Создаётся заново для каждой траектории. Все счётчики находятся на хосте."""

    def __init__(self, mode: str, backend, limits: dict, *, feedback: bool = False):
        if mode not in ("A", "B", "C"):
            raise ValueError("Expected A, B or C")
        self.mode = mode
        self.feedback = feedback
        self.backend = backend
        self.limits = dict(limits)
        self.events = []
        self._lock = asyncio.Lock()
        self._known = set()
        self._calls = self._operations = self._reads = self._candidates = self._output = 0

    def _remaining(self):
        return {
            "operations": self.limits["operations"] - self._operations,
            "reads": self.limits["reads"] - self._reads,
            "candidates": self.limits["candidates"] - self._candidates,
            "output_chars": self.limits["output_chars"] - self._output,
        }

    def followup_done(self) -> bool:
        for event in self.events:
            if (event["kind"] == "tool" and not event.get("origin") and not event["error"]
                    and event["shown_ids"]):
                rows = json.loads(event["observation"])["result"]
                if any(row["text"].strip() for row in rows):
                    return True
        return False

    def should_finalize(self) -> bool:
        left = self._remaining()
        if left["operations"] <= 0 or left["output_chars"] < 2:
            return True
        if self._known and left["reads"] > 0:
            return False
        key = "candidates" if "candidates" in self.backend.defaults else "top_k"
        minimum = self.backend.defaults[key] if self.mode == "A" else self.backend.ranges[key][0]
        return left["candidates"] < minimum

    def _meaning(self, key):
        return (_SEARCH_MEANING if self.feedback else _MEANING)[key]

    def _options(self, name):
        if self.mode == "A":
            return {}
        options = {}
        for key in _PARAMS[name]:
            if key in self.backend.defaults:
                low, high = self.backend.ranges[key]
                options[key] = {
                    "type": "integer", "minimum": low, "maximum": high,
                    "description": f"{self._meaning(key)}, default {self.backend.defaults[key]}",
                }
        return options

    def _python_description(self):
        lines = [
            "Run isolated Monty Python. No host files, network or persistent variables. "
            "Return JSON via the last expression; prefer a list of original result dictionaries. "
            "All calls count, even before an error. Each function returns a list of dicts "
            "with document_id, chunk_id, offset, rank, text. Optional parameters are keyword-only.",
        ]
        descriptions = _SEARCH_DESCRIPTIONS if self.feedback else _DESCRIPTIONS
        if self.feedback:
            lines.append("Call the functions directly without imports. Only the outer Python "
                         "response includes remaining limits. Failed scripts lose their results.")
        for name, description in descriptions.items():
            args = [*_REQUIRED[name]]
            options = self._options(name)
            if options:
                args.append("*")
            args.extend(f"{k}={self.backend.defaults[k]}" for k in options)
            lines.append(f"{name}({', '.join(args)}): {description}")
        for key, option in self._options("search_corpus").items():
            lines.append(f"{key} ({option['minimum']}..{option['maximum']}): {self._meaning(key)}")
        return "\n".join(lines)

    def tools(self) -> list[FunctionTool]:
        tools = []
        for name in (["python"] if self.mode == "C" else _DESCRIPTIONS):
            fields = {k: _FIELDS[k] for k in _REQUIRED[name]}
            if name == "python":
                description = self._python_description()
            else:
                description = _DESCRIPTIONS[name]
                fields.update(self._options(name))
            if self.feedback:
                if name != "python":
                    description = _SEARCH_DESCRIPTIONS[name]
                    if self.mode == "A":
                        fixed = ", ".join(
                            f"{key}={self.backend.defaults[key]}" for key in _PARAMS[name]
                            if key in self.backend.defaults
                        )
                        description += f" Fixed settings: {fixed}."
                description += _FEEDBACK
            tools.append(FunctionTool(
                name=name, description=description, strict_json_schema=False,
                params_json_schema={
                    "type": "object", "properties": fields,
                    "required": list(_REQUIRED[name]), "additionalProperties": False,
                },
                on_invoke_tool=partial(self._invoke, name),
            ))
        return tools

    def _operation(self, name, *args, **kwargs):
        required = _REQUIRED[name]
        if len(args) > len(required) or set(required[:len(args)]) & kwargs.keys():
            raise _Invalid("Unexpected or duplicate positional arguments.")
        kwargs.update(zip(required, args))
        if not set(required) <= kwargs.keys():
            raise _Invalid(f"Required arguments: {required}")
        fields = {k: kwargs.pop(k) for k in required}
        options = self._options(name)
        if kwargs.keys() - options.keys():
            raise _Invalid(f"Allowed optional arguments: {list(options)}")
        for key, value in kwargs.items():
            lo, hi = self.backend.ranges[key]
            if type(value) is not int or not lo <= value <= hi:
                raise _Invalid(f"{key} must be an integer in {lo}..{hi}")
        params = {k: self.backend.defaults[k] for k in _PARAMS[name] if k in self.backend.defaults}
        changes = {k: v for k, v in kwargs.items() if params[k] != v}
        params.update(kwargs)
        if "query" in fields:
            query = fields["query"]
            if not isinstance(query, str) or not query.strip() or len(query) > 4096:
                raise _Invalid("Expected nonempty query of at most 4096 characters.")
        search = name == "search_corpus"
        candidates = params.get("candidates", params.get("top_k", 1)) if search else 0
        if search and candidates < params["top_k"]:
            raise _Invalid("candidates must be at least top_k.")
        if not search:
            if "offset" in fields:
                offset = fields["offset"]
                if type(offset) is not int or not 0 <= offset < 2**31:
                    raise _Invalid("Invalid character offset.")
            ids = fields.get("document_ids", [fields.get("document_id")])
            if not isinstance(ids, list) or not 1 <= len(ids) <= 10:
                raise _Invalid("Expected 1..10 document IDs.")
            if any(not isinstance(doc, str) or doc not in self._known for doc in ids):
                raise _Invalid("Use previously retrieved document IDs only.")
        if self._operations >= self.limits["operations"]:
            raise _Invalid("Operation limit reached.")
        if not search and self._reads >= self.limits["reads"]:
            raise _Invalid("Read limit reached.")
        if self._candidates + candidates > self.limits["candidates"]:
            raise _Invalid("Candidate budget exceeded.")
        self._operations += 1
        self._reads += int(not search)
        self._candidates += candidates
        event = dict(kind="operation", name=name, call=self._calls, arguments=fields, requested=kwargs,
                     params=params, overrides=changes, candidates=candidates, rows=[], error=None)
        self.events.append(event)
        start = perf_counter()
        try:
            method = {"search_corpus": "search", "open_document": "open", "search_document": "find"}[name]
            rows = getattr(self.backend, method)(*fields.values(), **params)
            self._known.update(row["document_id"] for row in rows)
            event["rows"] = rows
            return rows
        except Exception as exc:
            event["error"] = type(exc).__name__
            raise _Invalid("Backend operation failed.") from None
        finally:
            event["seconds"] = perf_counter() - start

    async def _python(self, code, remaining):
        if not isinstance(code, str) or not code.strip():
            raise _Invalid("Expected nonempty Python code.")
        output = CollectString(max_bytes=remaining * 4)
        callbacks = {name: partial(self._operation, name) for name in _PARAMS}
        try:
            async with AsyncMonty(binary_path=monty_binary(), max_processes=1, request_timeout=5) as pool:
                async with pool.checkout(
                    limits={"max_memory": 16 * 1024 * 1024, "max_feed_duration_secs": 1.0,
                            "max_suspensions": 64},
                    os_policy={"datetime": datetime(2000, 1, 1, tzinfo=timezone.utc),
                               "random_start": {"seed": 0}, "sleep": "call_host"},
                ) as session:
                    value = await session.feed_run(code, external_lookup=callbacks, print_callback=output)
        except MontyRuntimeError as exc:
            raise _Invalid(exc.display("type-msg")[:512]) from None
        except MontySyntaxError as exc:
            raise _Invalid(str(exc)[:512]) from None
        return {"stdout": output.output, "value": value} if output.output else value

    def _shown(self, value, start):
        # Для произвольной агрегации нельзя доказать происхождение текста.
        rows = value if isinstance(value, list) else [value]
        originals = [row for event in self.events[start:] for row in event["rows"]]
        ids = []
        for row in rows:
            if not isinstance(row, dict) or row not in originals:
                return None
            ids.append(row["document_id"])
        return sorted(set(ids))

    async def initial_search(self, question):
        """Первый поиск хоста использует те же счётчики и список доступных документов."""
        if self._calls or not self.feedback:
            raise ValueError("Начальный поиск доступен только в начале эпизода с обратной связью.")
        raw = await self._invoke("search_corpus", None, _json({"query": question}))
        for event in self.events:
            event["origin"] = "initial_search"
        return json.loads(raw)

    async def _invoke(self, name, context, raw):
        async with self._lock:
            self._calls += 1
            start = perf_counter()
            first = len(self.events)
            remaining = self.limits["output_chars"] - self._output
            event = dict(kind="tool", name=name, call=self._calls, arguments=raw, error=None, shown_ids=[])
            try:
                if remaining < 2:
                    raise _Invalid("Output budget exhausted.")
                if len(raw.encode()) > MAX_ARGUMENT_BYTES:
                    raise _Invalid("Tool arguments exceed 64 KiB.")
                arguments = json.loads(raw)
                if not isinstance(arguments, dict):
                    raise _Invalid("Expected a JSON object.")
                if name == "python":
                    if set(arguments) != {"code"}:
                        raise _Invalid("Expected only code.")
                    value = await self._python(arguments["code"], remaining)
                else:
                    value = self._operation(name, **arguments)
                observation = _json(value)
                if len(observation) > remaining:
                    if self.feedback:
                        event["truncated"] = True
                    if not isinstance(value, list):
                        raise _Invalid("Return a shorter result.")
                    kept = []
                    used = 2
                    for row in value:
                        size = len(_json(row)) + int(bool(kept))
                        if used + size > remaining:
                            break
                        used += size
                        kept.append(row)
                    if self.feedback:
                        event["empty_after_cut"] = not kept
                    value = kept
                    observation = _json(value)
                    event["truncated"] = True
                event["shown_ids"] = self._shown(value, first)
            except Exception as exc:
                message = str(exc) if isinstance(exc, _Invalid) else type(exc).__name__
                event["error"] = message
                observation = _json({"error": message})
            if len(observation) > remaining:
                event["truncated"] = True
                observation = "{}" if remaining >= 2 else ""
            self._output += len(observation)
            if self.feedback:
                # Служебные счётчики доступны даже при исчерпанном лимите данных.
                event["payload_chars"] = len(observation)
                response = {"truncated": event.get("truncated", False), "remaining": self._remaining()}
                if event["error"]:
                    # Не пропускаем произвольный текст из Python за пределы лимита.
                    response["error"] = event["error"] if observation not in ("", "{}") else "Output budget exhausted."
                else:
                    response["result"] = value
                observation = _json(response)
            event.update(observation=observation, seconds=perf_counter() - start)
            self.events.append(event)
            return observation

    def summary(self) -> dict:
        tools = [event for event in self.events if event["kind"] == "tool"]
        shown = None if any(e["shown_ids"] is None for e in tools) else sorted({
            doc for e in tools for doc in e["shown_ids"]
        })
        errors = [event["error"] for event in tools if event["error"]]
        return dict(
            tool_errors=len(errors), timeouts=sum("timeout" in e.lower() for e in errors),
            operations=self._operations, reads=self._reads, candidates=self._candidates,
            python_calls=sum(t["name"] == "python" for t in tools), tool_calls=self._calls,
            output_chars=self._output, rerank_candidates=0,
            overrides=[e["overrides"] for e in self.events if e.get("overrides")],
            backend_ids=sorted(self._known), shown_ids=shown,
        )
