"""Повтор фиксированной матрицы BM25. Отдельные снимки и журнал затрат."""
import argparse
import asyncio
import csv
import threading
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from itertools import zip_longest
import os
import subprocess
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

from . import run, matrix, audit

ROOT = Path("runs/overnight-v4")
CONF = Path("configs/overnight-v2.json")


def prepare(smoke, cfg):
    panels = defaultdict(set)
    for old in matrix.records(run.ROOT / "matrix/rows.jsonl"):
        panels[old["benchmark"], old["budget"]].add((old["task_id"], old["mode"], old["repeat"]))
    jobs = []
    for name, (path, source) in run.PATHS.items():
        backend = run.Backend(path)
        questions = source / "queries.tsv"
        with questions.open() as stream:
            queries = dict(csv.reader(stream, delimiter="\t"))
        for budget in (["medium"] if smoke else cfg["budgets"]):
            spec = run.protocol(name, cfg, backend, cfg["budgets"][budget])
            spec.update(questions_sha256=hashlib.sha256(questions.read_bytes()).hexdigest(),
                        split_sha256=hashlib.sha256((run.DATA / f"{name}.json").read_bytes()).hexdigest(),
                        revision=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                        token_estimator="qwen3.6-35b-a3b (approximate)", model_seed=None)
            guard = Path("src/search_rl_env/agent/repetition.py")
            spec["code"][str(guard)] = hashlib.sha256(guard.read_bytes()).hexdigest()
            spec.update(repetition_guard={"periods": [1, 2], "warn": 2, "finish": 3},
                        retry_empty_first_turn=True)
            spec["code"][__file__] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
            panel = panels[name, budget]
            args = SimpleNamespace(benchmark=name, budget=budget, stage="smoke" if smoke else "full",
                                   n=1 if smoke else len(panel)//3, repeat=0)
            rows = list(run.plan(args, cfg, spec))
            if not smoke and {(r["task_id"], r["mode"], r["repeat"]) for r in rows} != panel:
                raise ValueError(f"Изменилась панель {name} {budget}")
            folder = ROOT / "agent" / name / run.digest(spec)[:16]
            base = folder / f"{args.stage}-{args.n}-r0"
            run.write(base / "manifest.json", dict(protocol=spec, rows=rows))
            for row in rows:
                checkpoint = folder / "checkpoints" / (run.digest(row)+".json")
                row["trace"] = str(checkpoint)
                if checkpoint.exists():
                    row.update(run.load(checkpoint)["row"])
                    run.score(row)
                else:
                    jobs.append((backend, spec, row, queries[row["task_id"]], base, rows))
            run.write(base / "rows.jsonl", "\n".join(map(run.encode, rows)))
    # Чередование корпусов уменьшает перекос локальной нагрузки SQLite.
    by_corpus = defaultdict(list)
    for job in jobs:
        by_corpus[job[2]["benchmark"]].append(job)
    return [job for group in zip_longest(*by_corpus.values()) for job in group if job is not None]


def execute(jobs, cfg, concurrency):
    run.load_dotenv(".env")
    endpoint = os.environ["MODEL_API_URL"]
    if urlparse(endpoint).hostname != "api.eliza.yandex.net" or urlparse(endpoint).scheme != "https":
        raise ValueError("Требуется HTTPS Элизы")
    spent = sum(c.get("raw", {}).get("cost") or 0
                for path in ROOT.glob("agent/*/*/checkpoints/*.json")
                for c in run.load(path)["trace"]["calls"])
    failures = 0
    lock = threading.Lock()
    for _, _, row, _, _, _ in jobs:
        if Path(row["trace"]).with_suffix(".claim").exists():
            raise RuntimeError("Незавершённый запрос. Проверьте расходы перед повтором.")

    async def shard(concurrency):
        async with run.ChatCompletionsClient(api_key=run.load_api_key(), model=cfg["model"], endpoint=endpoint,
                auth_scheme=os.getenv("MODEL_AUTH_SCHEME","Bearer"), temperature=cfg["temperature"],
                reasoning_effort=cfg["reasoning_effort"], timeout_seconds=45) as client, \
                run.RolloutRunner(concurrency=concurrency) as runner:
            async def worker():
                nonlocal spent, failures
                while True:
                    with lock:
                        if not jobs or failures >= 3 or spent >= 20:
                            return
                        backend, spec, row, question, base, rows = jobs.pop(0)
                    path = Path(row["trace"])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    claim = path.with_suffix(".claim")
                    claim.touch(exist_ok=False)
                    meter = run.Meter(client, cfg)
                    result = await run.one(runner, meter, backend, spec, row, question)
                    run.write(path, result)
                    claim.unlink()
                    with lock:
                        spent += meter.spent
                    issues = audit.validate(result, spec)
                    if issues or meter.blocked:
                        raise RuntimeError((path, issues, meter.blocked))
                    run.score(row)
                    with lock:
                        run.write(base / "rows.jsonl", "\n".join(map(run.encode, rows)))
                    print(len(jobs), row["benchmark"], row["budget"], row["mode"], row["stop"], row["error"],
                          row["operations"], row["reasoning_tokens"], round(spent,6), flush=True)
                    with lock:
                        failures = failures+1 if row["stop"] == "infrastructure_error" else 0
            await asyncio.gather(*(worker() for _ in range(concurrency)))

    # У синхронного SQLite отдельные циклы событий. Ограничиваем число одновременных поисков.
    threads = min(3, concurrency)
    with ThreadPoolExecutor(max_workers=threads) as pool:
        futures = [pool.submit(asyncio.run, shard(len(range(i, concurrency, threads)))) for i in range(threads)]
        for future in futures:
            future.result()
    if jobs:
        raise RuntimeError("Остановлено по расходам или ошибкам")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--concurrency", type=int, default=12, choices=range(1,25))
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = run.load(CONF)
        jobs = prepare(args.smoke, cfg)
        print("Осталось", len(jobs), flush=True)
        if args.execute and jobs:
            execute(jobs, cfg, args.concurrency)
        matrix.ROOT = ROOT
        matrix.DEST = audit.DEST = ROOT / "matrix"
        matrix.collect()
        if audit.audit():
            raise RuntimeError("Ошибка проверки трасс")


if __name__ == "__main__":
    main()
