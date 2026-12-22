"""Замороженная проверка BM25 и гибрида с реранкером на новых вопросах."""
import argparse
import csv
import fcntl
import math
from pathlib import Path
import subprocess

from . import audit, full_remote, replay, run, server_pair, three

ARMS = ("held_bm25", "held_rerank")
OLD = {"trust": 100, "hotpot": 100}
TIMEOUTS = Path("configs/server-timeouts.json")


def config():
    values = run.load(TIMEOUTS)
    keys = ("request_timeout_s", "episode_timeout_s")
    if any(type(values.get(k)) not in (int, float) or not math.isfinite(values[k]) or values[k] <= 0
           for k in keys):
        raise ValueError("Неверные тайм-ауты")
    return dict(run.load(replay.CONF), initial_search=True, **{k: values[k] for k in keys})


def panel(name):
    split = run.load(run.DATA / f"{name}.json")
    reserved = run.load(three.ROOT / "reserved.json")[name]
    excluded = set(split["evaluation"][:OLD[name]]) | set(split["calibration"])
    if (not isinstance(reserved, list) or len(reserved) != 100
            or not all(isinstance(q, str) and q for q in reserved)
            or len(set(reserved)) != 100 or excluded.intersection(reserved)
            or not set(reserved).issubset(split["evaluation"])):
        raise ValueError(f"{name} требует 100 новых уникальных вопросов из evaluation")
    return split["calibration"][0], reserved


def parity(job, name):
    reports = {}
    for arm, suffix in zip(ARMS, ("-bm25", ""), strict=True):
        path = three.ROOT / "parity" / job / f"{name}{suffix}.json"
        record = run.load(path) if path.is_file() else {}
        if (record.get("passed") is not True or record.get("job") != job or record.get("benchmark") != name
                or record.get("arm", "rerank") != arm.removeprefix("held_")
                or record.get("code_sha256") != three.sha(Path(full_remote.__file__))
                or record.get("input_sha256") != three.sha(three.MANIFESTS[name])):
            raise ValueError(f"Нет подтверждения эквивалентности {arm} {job} {name}")
        reports[arm] = three.sha(path)
    return reports


def protocol(name, cfg, backend, arm, job, report):
    spec = run.protocol(name, cfg, backend, cfg["budgets"]["medium"])
    prompt = server_pair.START_PROMPT
    spec.update(arm=arm, control_arm=ARMS[0], selection=["B"], job=job, parity_sha256=report,
                prompt=prompt, prompt_hash=run.digest(prompt), require_followup=False,
                timeout=cfg["episode_timeout_s"], request_timeout_s=cfg["request_timeout_s"],
                questions_sha256=three.sha(run.PATHS[name][1] / "queries.tsv"),
                split_sha256=three.sha(run.DATA / f"{name}.json"),
                reserved_sha256=three.sha(three.ROOT / "reserved.json"),
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                model_seed=None, repetition_guard={"periods": [1, 2], "warn": 2, "finish": 3},
                retry_empty_first_turn=True, token_estimator="qwen3.6-35b-a3b (approximate)")
    files = [Path(m.__file__) for m in (three, server_pair, full_remote, audit)]
    files += [Path("scripts/gcp") / filename for filename in
              ("full_bm25.cpp", "full_worker.py", "full_main.py", "three_worker.py", "server_job.py")]
    for path in [Path(__file__), Path("src/search_rl_env/agent/repetition.py"), *files]:
        spec["code"][str(path)] = three.sha(path)
    return spec


def prepare(name, smoke, ids, questions, backend, spec):
    digest = run.digest(spec)
    folder = three.ROOT / spec["arm"] / "agent" / name / digest[:16]
    base = folder / ("smoke-1-r0" if smoke else "full-100-r0")
    for previous in folder.parent.glob("*/*/manifest.json"):
        if run.load(previous)["protocol"] != spec:
            raise ValueError(f"Смешение протоколов {previous}")
    rows = [dict(benchmark=name, model=spec["model"], budget="medium", mode="B", task_id=q,
                 repeat=0, status="planned", split="calibration" if smoke else "evaluation",
                 protocol=digest) for q in ids]
    run.write(base / "manifest.json", dict(protocol=spec, rows=rows))
    pending = {}
    for row in rows:
        path = folder / "checkpoints" / (run.digest(row) + ".json")
        row["trace"] = str(path)
        if path.exists():
            result = run.load(path)
            if (audit.validate(result, spec) or result["row"]["task_id"] != row["task_id"]
                    or result["row"]["trace"] != str(path)):
                raise ValueError(path)
            row.update(result["row"])
            run.score(row)
        else:
            if path.with_suffix(".claim").exists():
                raise RuntimeError(f"Прерванный вызов {path}")
            q = row["task_id"]
            pending[q] = (backend, spec, row, questions[q], base, rows)
    run.write(base / "rows.jsonl", "\n".join(map(run.encode, rows)))
    return pending


def paired_jobs(name, smoke, cfg):
    job = (three.ROOT / "active").read_text().strip()
    calibration, reserved = panel(name)
    ids = [calibration] if smoke else reserved
    reports = parity(job, name)
    with (run.PATHS[name][1] / "queries.tsv").open() as stream:
        questions = dict(csv.reader(stream, delimiter="\t"))
    if not all(questions.get(q, "").strip() for q in ids):
        raise ValueError(f"Нет текста вопроса {name}")
    pending = {}
    common = None
    for arm in ARMS:
        backend = full_remote.make_backend(name, lexical=arm == ARMS[0])
        spec = protocol(name, cfg, backend, arm, job, reports[arm])
        matching = {k: v for k, v in spec.items() if k not in ("index", "arm", "parity_sha256")}
        if common is not None and common != matching:
            raise ValueError("Условия запуска различаются")
        common = matching
        pending[arm] = prepare(name, smoke, ids, questions, backend, spec)
    return [pending[arm][q] for i, q in enumerate(ids)
            for arm in (ARMS if i % 2 == 0 else ARMS[::-1]) if q in pending[arm]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=OLD)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 13))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if three.sha(three.ROOT/"reserved.json") != "2aa126622ff34669622189574b7fff6464567d6bb7a3f15b101e91d0c65ccd03":
        raise ValueError("Состав панели не соответствует опубликованному протоколу")
    cfg = config()
    with (three.ROOT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = []
        for name in ([args.benchmark] if args.benchmark else OLD):
            jobs.extend(paired_jobs(name, args.smoke, cfg))
        print("Осталось", len(jobs), flush=True)
        if args.execute and jobs:
            three.execute(jobs, cfg, args.workers)
        for arm in ARMS:
            three.collect(arm)


if __name__ == "__main__":
    main()
