"""Один диагностический ход после пустой реплики, без исполнения кода и изменения оценки."""
import argparse
import asyncio
import os
from pathlib import Path
from urllib.parse import urlparse

from search_rl_env.overnight import replay, run


async def main(execute):
    dest = Path("runs/overnight-v2") / "probe-empty"
    dest.mkdir(exist_ok=True)
    plan = dest / "plan.json"
    if not plan.exists():
        paths = []
        for path in sorted(Path("runs/overnight-v2").glob("agent/browse/*/checkpoints/*.json")):
            saved = run.load(path)
            row, hist = saved["row"], saved["trace"]["history"]
            if (row["split"] == "evaluation" and row["mode"] == "C" and row["error"] == "missing_answer"
                    and len(hist) == 3 and not hist[-1].get("content") and not hist[-1].get("tool_calls")):
                paths.append(str(path))
        if len(paths) < 10:
            raise ValueError("Недостаточно эпизодов")
        run.write(plan, paths[:10])
    cfg = run.load(replay.CONF)
    if not execute:
        return
    run.load_dotenv(".env")
    endpoint = os.environ["MODEL_API_URL"]
    if (urlparse(endpoint).scheme, urlparse(endpoint).hostname) != ("https", "api.eliza.yandex.net"):
        raise ValueError("Требуется HTTPS Элизы")
    async with run.ChatCompletionsClient(api_key=run.load_api_key(), model=cfg["model"], endpoint=endpoint,
            auth_scheme=os.getenv("MODEL_AUTH_SCHEME", "Bearer"), temperature=cfg["temperature"],
            reasoning_effort=cfg["reasoning_effort"], timeout_seconds=45) as client:
        for i, path in enumerate(run.load(plan)):
            out = dest / f"{i}.json"
            if out.exists():
                continue
            trace = run.load(Path(path))["trace"]
            tools = [dict(type="function", function=s) for s in trace["schemas"]]
            assert run.digest(tools) == trace["calls"][0]["schema_hash"]
            messages = trace["history"] + [dict(role="user", content="Search the corpus for evidence before answering.")]
            claim = out.with_suffix(".claim")
            claim.touch(exist_ok=False)
            try:
                reply = await client.complete(messages, tools=tools, max_output_tokens=None, seed=None)
                names = [c["function"]["name"] for c in reply.message.get("tool_calls") or []]
                result = dict(names=names, usage=reply.usage.model_dump(exclude_unset=True),
                              message=reply.message, model=reply.model)
            except run.ModelError as exc:
                result = dict(error=exc.code)
            run.write(out, dict(source=path, reminder=messages[-1], **result))
            claim.unlink()
            print(i, result.get("names"), result.get("error"), result.get("usage", {}).get("cost"), flush=True)
            if result.get("usage", {}).get("cost") is None:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    asyncio.run(main(parser.parse_args().execute))
