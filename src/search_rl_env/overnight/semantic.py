"""Независимая оценка сохранённых ответов medium. Приватные данные остаются в оценщике."""
import argparse
import ast
import asyncio
import fcntl
import hashlib
import json
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import re
from urllib.parse import urlparse
import warnings

from . import run, judge

ROOT = Path("runs/three/judge")
PRIVATE = ROOT / "private"
MODEL = "qwen/qwen3-32b"
RUBRIC = "71fb29f51a56cea9fe647331d525648474195fa4816f7d05632459d572419d90"
POLICY = dict(model=MODEL, temperature=0, reasoning_enabled=False, rubric_sha256=RUBRIC)
STOP = 4.5


@lru_cache
def rubric(name):
    script = judge.SOURCES / {"browse": "browse/scripts_evaluation/evaluate_run.py",
                              "trust": "trust_eval.py"}[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        node = next(n for n in ast.parse(script.read_text()).body if isinstance(n, ast.Assign)
                    and getattr(n.targets[0], "id", None) == "GRADER_TEMPLATE")
    template = ast.literal_eval(node.value.func.value).strip()
    if hashlib.sha256(template.encode()).hexdigest() != RUBRIC:
        raise ValueError("Шаблон upstream изменился")
    return template


@lru_cache
def labels(name):
    judge.references(name)  # проверяет контрольную сумму
    return {str(r["query_id"]): r for r in judge.read(judge.PRIVATE / f"{name}.jsonl")}


def verdict(text):
    matches = re.findall(r"^\s*correct\s*:\s*(yes|no)\b", (text or "").replace("**", ""), re.I | re.M)
    return float(matches[0].lower() == "yes") if len(matches) == 1 else None


def plan(source):
    rows, requests, seen = [], {}, set()
    for rec in judge.read(source):
        if rec["budget"] != "medium" or rec["split"] != "evaluation" or rec["status"] not in ("completed", "error"):
            continue
        name, task = rec["benchmark"], str(rec["task_id"])
        identity = name, task, rec["mode"], rec["repeat"]
        if identity in seen:
            raise ValueError(f"Дубликат {identity}")
        seen.add(identity)
        r = {k:rec[k] for k in ("benchmark","mode","model","protocol","split","budget","task_id","repeat","status","trace")}
        r.update(em_original=rec.get("quality"), judge_key=None, quality=None, scorer=MODEL if name != "hotpot" else "answer_em")
        rows.append(r)
        if rec["status"] == "error":
            r["quality"] = 0.
        elif name == "hotpot":
            from .hotpot import score
            r["quality"] = score(task, rec["answer"])["em"]
        else:
            label = labels(name)[task]
            answer = rec["answer"]
            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("Отсутствует ответ завершённого эпизода")
            prompt = rubric(name).format(question=label["query"], response=answer, correct_answer=label["answer"])
            key = run.digest([POLICY, name, task, prompt])
            r["judge_key"] = key
            requests[key] = prompt
    return rows, requests


def accounting():
    spent = run.load(ROOT / "probe.json")["usage"]["cost"] if (ROOT / "probe.json").exists() else 0
    count, missing = 0, 0
    for p in PRIVATE.glob("*.json"):
        obj = run.load(p)
        cost = obj["usage"].get("cost")
        count += 1
        missing += cost is None
        spent += cost or 0
    return dict(observed_usd=round(spent, 9), requests=count, unpriced=missing,
                unresolved=len(list(PRIVATE.glob("*.claim"))))


async def execute(requests):
    money = accounting()
    if money["unpriced"] or money["unresolved"]:
        raise RuntimeError("Проверьте незавершённые вызовы")
    run.load_dotenv(".env")
    endpoint = os.environ["MODEL_API_URL"]
    if (urlparse(endpoint).scheme, urlparse(endpoint).hostname) != ("https", "api.eliza.yandex.net"):
        raise ValueError("Требуется HTTPS Элизы")
    queue = [(k,p) for k,p in requests.items() if not (PRIVATE / f"{k}.json").exists()]
    spend = money["observed_usd"]
    if not queue:
        return
    async with run.ChatCompletionsClient(api_key=run.load_api_key(), model=MODEL, endpoint=endpoint,
            auth_scheme=os.getenv("MODEL_AUTH_SCHEME","Bearer"), temperature=0,
            reasoning_enabled=False, timeout_seconds=90) as client:
        async def worker():
            nonlocal spend
            while queue and spend < STOP:
                k, prompt = queue.pop()
                out = PRIVATE / f"{k}.json"
                claim = out.with_suffix(".claim")
                claim.touch(exist_ok=False)
                try:
                    reply = await client.complete([dict(role="user",content=prompt)],
                                                  tools=[], max_output_tokens=None, seed=None)
                    text = reply.message.get("content")
                    result = dict(key=k, policy=POLICY, model=reply.model, finish_reason=reply.finish_reason,
                                  usage=reply.usage.model_dump(exclude_unset=True), text=text,
                                  quality=verdict(text) if reply.finish_reason == "stop" else None)
                    run.write(out,result)
                    out.chmod(0o600)
                    claim.unlink()
                    if reply.model != MODEL or reply.usage.cost is None:
                        raise ValueError("Неверная модель либо отсутствует цена")
                    spend += reply.usage.cost
                except Exception:
                    queue.clear()
                    raise
        results = await asyncio.gather(*(worker() for _ in range(4)), return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result


def summarize(rows, dest, source, requests):
    groups = defaultdict(list)
    for row in rows:
        k = row["judge_key"]
        if k and (PRIVATE / f"{k}.json").exists():
            saved = run.load(PRIVATE / f"{k}.json")
            parsed = verdict(saved["text"]) if saved["finish_reason"] == "stop" else None
            if (saved["key"], saved["policy"], saved["quality"], saved["model"]) != (k, POLICY, parsed, MODEL):
                raise ValueError(f"Ошибка аудита {k}")
            row["quality"] = parsed
        groups[row["benchmark"]+"-"+row["mode"]].append(row)
    summary = {}
    for key, group in sorted(groups.items()):
        valid = [r for r in group if r["quality"] is not None]
        summary[key] = dict(n=len(group), scored=len(valid), correct=sum(r["quality"] for r in valid),
                            errors=sum(r["status"]=="error" for r in group),
                            em=sum(r["em_original"] for r in group if r["em_original"] is not None))
    dest.mkdir(exist_ok=True,parents=True)
    judge.write(dest/"rows.jsonl", rows)
    manifest = dict(policy=POLICY, source=str(source), source_sha256=judge.digest(source),
                    code_sha256=judge.digest(Path(__file__)), unique=len(requests), groups=summary,
                    accounting_all_arms=accounting())
    run.write(dest/"manifest.json", manifest)
    print(summary, manifest["accounting_all_arms"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", type=str)
    parser.add_argument("source",type=Path)
    parser.add_argument("--execute",action="store_true")
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.arm) or args.arm=="private":
        parser.error("Неверное имя серии")
    PRIVATE.mkdir(exist_ok=True,parents=True,mode=0o700)
    with (ROOT/"judge.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows, requests = plan(args.source)
        if args.smoke:
            rows = [next(r for r in rows if r["benchmark"]==n and r["judge_key"]) for n in ("browse","trust")]
            requests = {r["judge_key"]:requests[r["judge_key"]] for r in rows}
        dest = ROOT / (args.arm + ("-smoke" if args.smoke else ""))
        print("rows",len(rows),"unique",len(requests),flush=True)
        try:
            if args.execute:
                asyncio.run(execute(requests))
        finally:
            summarize(rows,dest,args.source,requests)


if __name__ == "__main__":
    main()
