"""Исполнение Python в отдельном воркере Monty."""

import json
from datetime import datetime, timezone
from functools import lru_cache
from importlib.metadata import distribution

from pydantic import Field, JsonValue, TypeAdapter
from pydantic_monty import (
    AsyncMonty, CollectString, MontyConversionError, MontyCrashedError, MontyRuntimeError, MontySyntaxError,
)

from search_rl_env.contracts.types import Contract

MAX_CALLS = 8
MAX_ARGUMENT_BYTES = 64 * 1024
MAX_OUTPUT_BYTES = 16 * 1024
_json_value = TypeAdapter(JsonValue)


class PythonArguments(Contract):
    code: str = Field(min_length=1, description="Monty Python code. The last expression is returned.")
    input: JsonValue = Field(description="JSON data from visible observations, bound to the variable data.")


class PythonToolError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@lru_cache(maxsize=1)
def monty_binary():
    # Закрепляем бинарник из wheel. MONTY_BIN и PATH могут указывать на другой рантайм.
    runtime = distribution("pydantic-monty-runtime")
    for path in runtime.files or ():
        if path.name in {"monty", "monty.exe"}:
            return runtime.locate_file(path).resolve(strict=True)
    raise FileNotFoundError("The installed Monty runtime does not include its worker binary.")


async def run_python(arguments: PythonArguments, *, seed: int | None) -> dict:
    output = CollectString(max_bytes=MAX_OUTPUT_BYTES)
    try:
        async with AsyncMonty(binary_path=monty_binary(), max_processes=1, request_timeout=3.0) as pool:
            async with pool.checkout(
                limits={"max_memory": 16 * 1024 * 1024, "max_feed_duration_secs": 1.0, "max_suspensions": 32},
                os_policy={
                    "datetime": datetime(2000, 1, 1, tzinfo=timezone.utc),
                    "random_start": {"seed": 0 if seed is None else seed},
                    "sleep": "call_host",
                },
            ) as session:
                value = await session.feed_run(arguments.code, inputs={"data": arguments.input}, print_callback=output)
    except MontyCrashedError as error:
        if error.timed_out:
            raise PythonToolError("python_timeout", "Python worker exceeded its deadline.") from error
        raise
    except MontyRuntimeError as error:
        cause = error.exception()
        if isinstance(cause, TimeoutError):
            raise PythonToolError("python_timeout", "Python execution exceeded its time limit.") from error
        if isinstance(cause, MemoryError):
            raise PythonToolError("python_limit", "Python exceeded its memory or print limit.") from error
        raise PythonToolError("python_code_error", error.display("type-msg")[:512]) from error
    except (MontySyntaxError, MontyConversionError) as error:
        raise PythonToolError("python_code_error", str(error)[:512]) from error

    try:
        result = {"ok": True, "value": _json_value.validate_python(value, strict=True), "stdout": output.output}
        encoded = json.dumps(result, ensure_ascii=False, allow_nan=False).encode()
    except (ValueError, RecursionError, TypeError) as error:
        raise PythonToolError("python_result_error", "Return a finite, JSON-compatible value.") from error
    if len(encoded) > MAX_OUTPUT_BYTES:
        raise PythonToolError("python_limit", "Python result exceeds 16 KiB.")
    return result
