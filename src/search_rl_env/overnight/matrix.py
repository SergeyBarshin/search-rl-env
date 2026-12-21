"""Ограниченная очередь блоков и объединение только совместимых результатов."""

import argparse
import asyncio
import csv
import fcntl
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from . import run
from .report import build_report

ROOT = run.ROOT
DEST = ROOT / "matrix"
DEADLINE = datetime(2026, 12, 21, 7, 45, tzinfo=ZoneInfo("Europe/Moscow"))
# Резерв последней пачки учитывается до старта. Денежные пороги проверяются между запросами.
STOP_USD = 1.50
CALL_LIMIT = 6500


def records(path):
    with path.open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def snapshots():
    return sorted(ROOT.glob("agent/*/*/*/rows.jsonl")) + sorted(ROOT.glob("technical/agent/*/*/*/rows.jsonl"))


def inventory():
    unique = {}
    for file in snapshots():
        for row in records(file):
            previous = unique.get(row["trace"])
            if previous is None or row["status"] in ("completed", "error"):
                unique[row["trace"]] = row
    return list(unique.values())


def accounting(rows):
    spent, calls = 0, 0
    unanswered = unpriced = 0
    for p in ROOT.glob("probe*.log"):
        for line in p.read_text().splitlines():
            if line.startswith("["):
                spent += json.loads(line)[1]["cost"]
                calls += 1
    for row in rows:
        calls += row.get("llm_calls", 0)
        if row.get("cost") is not None:
            spent += row["cost"]
        elif row["status"] in ("completed", "error"):
            # При тайм-ауте оплачиваемое потребление запроса неизвестно. Не теряем
            # известные начисления за другие запросы в той же траектории.
            attempts = run.load(Path(row["trace"]))["trace"]["calls"]
            for call in attempts:
                amount = call.get("raw", {}).get("cost")
                if amount is not None:
                    spent += amount
                elif "raw" not in call:
                    unanswered += 1
                else:
                    unpriced += 1
    return dict(
        observed_usd=round(spent, 9),
        requests=calls,
        unpriced=unpriced,
        unanswered=unanswered,
        reserve_usd=round(0.01 * unanswered, 2),
        status=dict(Counter(r["status"] for r in rows)),
        unknown_cost=sum(r["status"] in ("completed", "error") and r.get("cost") is None for r in rows),
    )


def refresh(rows):
    keys = {}
    for row in rows:
        if row["split"] != "evaluation" or "/technical/" in row["trace"]:
            continue
        key = row["benchmark"], row["budget"]
        if keys.setdefault(key, row["protocol"]) != row["protocol"]:
            raise ValueError(f"Несовместимые серии {key}")
        yield row


def collect():
    rows = inventory()
    info = accounting(rows)
    print(info, flush=True)
    DEST.mkdir(parents=True, exist_ok=True)
    run.write(DEST / "accounting.json", info)
    merged = list(refresh(rows))
    if not merged:
        return
    target = DEST / "rows.jsonl"
    with (DEST / "traces.tmp").open("w") as stream:
        for row in merged:
            if row["status"] not in ("completed", "error"):
                continue
            trace = run.load(Path(row["trace"]))["trace"]
            # Повторный scoring не меняет контрольную точку и не вызывает агента.
            run.score(row)
            if row["benchmark"] == "hotpot" and row["status"] == "error":
                row.update(em=0.0, f1=0.0)
            row["llm_s"] = sum(c["seconds"] for c in trace["calls"])
            row["retries"] = sum(c["retry"] > 0 for c in trace["calls"])
            for usage, call in zip(row["usage"], trace["calls"], strict=True):
                usage.update(seconds=call["seconds"], retry=call["retry"])
            print(run.encode(dict(row=row, trace=trace)), file=stream)
    (DEST / "traces.tmp").replace(DEST / "traces.jsonl")
    run.write(target, "\n".join(map(run.encode, merged)))
    build_report(target, DEST / "report")
    for group in {r["benchmark"] for r in merged}:
        for budget in {r["budget"] for r in merged if r["benchmark"] == group}:
            source = DEST / "report" / "summary.csv"
            with source.open() as f, (DEST / f"{group}-{budget}.csv").open("w", newline="") as out:
                reader = csv.DictReader(f)
                writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
                writer.writeheader()
                writer.writerows(r for r in reader if (r["benchmark"], r["budget"]) == (group, budget))


def blocks(size):
    yield "smoke", "medium", 2
    yield "pilot", "medium", 10
    for budget in ("small", "large"):
        yield "full", budget, 10
    for n in range(20, size + 1, 10):
        for budget in ("medium", "small", "large"):
            yield "full", budget, n


def next_block(rows, size, blocked):
    for stage, budget, n in blocks(size):
        for name, (index, _) in run.PATHS.items():
            if name in blocked or not index.is_file() or not (run.DATA / f"{name}.json").exists():
                continue
            split = "calibration" if stage == "smoke" else "evaluation"
            matching = [
                r
                for r in rows
                if r["benchmark"] == name
                and r["budget"] == budget
                and r["split"] == split
                and r["repeat"] == 0
                and "/technical/" not in r["trace"]
                and r["status"] in ("completed", "error")
            ]
            if len(matching) >= 3 * n:
                continue
            return argparse.Namespace(benchmark=name, stage=stage, budget=budget, n=n, repeat=0, execute=True)


def check_resume(args, rows):
    # Не открывать оплачиваемую серию при несовместимых хешах одной ячейки.
    existing = {
        r["protocol"]
        for r in rows
        if r["benchmark"] == args.benchmark and r["split"] == "evaluation" and r["budget"] == args.budget
    }
    if not existing:
        return
    cfg = run.load(run.CONF)
    path, source = run.PATHS[args.benchmark]
    spec = run.protocol(args.benchmark, cfg, run.Backend(path), cfg["budgets"][args.budget])
    for key, file in (
        ("questions_sha256", source / "queries.tsv"),
        ("split_sha256", run.DATA / f"{args.benchmark}.json"),
    ):
        spec[key] = run.hashlib.sha256(file.read_bytes()).hexdigest()
    spec["revision"] = run.subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    spec["token_estimator"] = "qwen3.6-35b-a3b (approximate)"
    if existing != {run.digest(spec)}:
        raise ValueError("protocol mismatch")


def remaining_block(rows, size, blocked):
    """После симметричных 30 ID расширяем средний бюджет малыми пачками."""
    first = next_block(rows, min(size, 30), blocked)
    if first:
        return first
    for name, n in [(name, 40) for name in run.PATHS] + [
        (name, n)
        for name in ("hotpot", "browse", "trust")
        for n in range(50, size + 1, 10)
        if name == "hotpot" or n <= 50
    ]:
        if n > size or name in blocked or not run.PATHS[name][0].exists():
            continue
        done = sum(
            r["benchmark"] == name
            and r["budget"] == "medium"
            and r["split"] == "evaluation"
            and r["status"] in ("completed", "error")
            and r["repeat"] == 0
            for r in rows
        )
        if done < 3 * n:
            return argparse.Namespace(
                benchmark=name, stage="full", budget="medium", n=n, repeat=0, execute=True
            )


def allowance(args, info, cfg, reduced):
    cap = cfg["batch_stop_usd"]
    if reduced:
        cap = min(cap, 0.18 if args.budget == "large" else 0.10)
        if args.benchmark == "hotpot":
            cap = min(cap, 0.035)
    remaining = STOP_USD - info["observed_usd"] - info["reserve_usd"]
    return cap if cap <= remaining else None


async def run_batch(args, cap):
    # Лимит очереди не влияет на формат запроса или версии весов.
    original = run.Meter

    class BatchMeter(original):
        def __init__(self, client, config):
            super().__init__(client, {**config, "batch_stop_usd": cap})

    try:
        run.Meter = BatchMeter
        await run.main(args)
    finally:
        run.Meter = original


async def queue(size, wait, reduced=False):
    cfg = run.load(run.CONF)
    blocked = set()
    while datetime.now(DEADLINE.tzinfo) < DEADLINE:
        rows = inventory()
        info = accounting(rows)
        if (
            info["requests"] + cfg["max_requests_per_batch"] > CALL_LIMIT
            or info["unpriced"]
            or (ROOT / "STOP").exists()
        ):
            print("Достигнут порог остановки", info, flush=True)
            break
        args = (remaining_block if reduced else next_block)(rows, size, blocked)
        if args is None:
            if not wait or all(n in blocked or p.exists() for n, (p, _) in run.PATHS.items()):
                break
            await asyncio.sleep(45)
            continue
        cap = allowance(args, info, cfg, reduced)
        if cap is None:
            if not reduced:
                break
            blocked.add(args.benchmark)
            continue
        run.write(
            DEST / "job.json",
            dict(
                pid=os.getpid(),
                batch_usd=cap,
                started=datetime.now(DEADLINE.tzinfo).isoformat(),
                args=vars(args),
                before=info,
                blocked=sorted(blocked),
            ),
        )
        prompt = run.PROMPT
        if args.benchmark == "hotpot":
            run.PROMPT = (
                "Final answer must consist of the shortest exact answer span only, "
                "e.g. a name, a number, yes or no. No preamble or explanation. " + prompt
            )
        try:
            check_resume(args, rows)
            await run_batch(args, cap)
            new = inventory()
            added = [
                r
                for r in new
                if r["status"] in ("completed", "error")
                and r["trace"] not in {x["trace"] for x in rows if x["status"] in ("completed", "error")}
            ]
            if not added or sum(r.get("stop") == "infrastructure_error" for r in added) >= 2:
                blocked.add(args.benchmark)
        except Exception as exc:
            blocked.add(args.benchmark)
            print("Пауза", args.benchmark, type(exc).__name__, flush=True)
        finally:
            run.PROMPT = prompt
        collect()
    run.write(
        DEST / "job.json", dict(finished=datetime.now(DEADLINE.tzinfo).isoformat(), blocked=sorted(blocked))
    )
    collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("status", "collect", "queue"))
    parser.add_argument("--size", type=int, choices=range(10, 101, 10), default=100)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--reduced", action="store_true")
    parser.add_argument("--execute", action="store_true")
    options = parser.parse_args()
    if options.action == "status":
        print(accounting(inventory()))
        if (DEST / "job.json").exists():
            print(run.load(DEST / "job.json"))
    elif options.action == "collect":
        collect()
    elif options.execute:
        DEST.mkdir(exist_ok=True, parents=True)
        with (DEST / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            asyncio.run(queue(options.size, options.wait, options.reduced))
    else:
        parser.error("Для платного запуска требуется --execute.")
