"""Диагностика пар после независимой оценки. Не изменяет исходные ответы и баллы."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from compare_bm25_v2 import read_run, verify
from search_rl_env.overnight import behavior, hotpot, judge


def main():
    root = Path("runs/overnight-v4")
    old, specs = read_run(Path("runs/overnight"))
    new, current = read_run(root)
    verify(specs, current)
    groups = defaultdict(Counter)
    lengths = defaultdict(list)
    details = []
    for key in sorted(old.keys() & new.keys()):
        name, budget, mode, _, task, _ = key
        a, b = old[key], new[key]
        normalize = hotpot._normalize if name == "hotpot" else judge.normalize
        before, after = normalize(a.get("answer") or ""), normalize(b.get("answer") or "")
        gained = b["quality"] == 1 and a["quality"] == 0
        contained = bool(gained and after and f" {after} " in f" {before} ")
        row = dict(benchmark=name, budget=budget, mode=mode, task_id=task, gained=int(gained),
                   lost=int(b["quality"] == 0 and a["quality"] == 1), contained=int(contained))
        counts = groups[name]
        counts.update(tasks=1, gained=row["gained"], lost=row["lost"], contained=row["contained"])
        for prefix, record in (("old", a), ("new", b)):
            trace = json.loads(Path(record["trace"]).read_text())["trace"]
            measures = behavior.measures(trace)
            if record["answer"]:
                lengths[name, prefix].append(len(record["answer"]))
            for field in ("rejected_candidates", "cuts_to_empty", "no_search", "program_errors"):
                counts[f"{prefix}_{field}"] += measures[field]
                row[f"{prefix}_{field}"] = measures[field]
            row[f"{prefix}_trace"] = record["trace"]
            reminder = any(m["role"] == "user" and m["content"].startswith("Search the corpus for evidence")
                           for m in trace["history"])
            counts[f"{prefix}_reminders"] += int(reminder)
            counts[f"{prefix}_recovered"] += int(reminder and record["operations"] and record["answer"] is not None)
        details.append(row)
    dest = root / "comparison"
    with (dest / "diagnostics.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    summary = {k: dict(v, old_chars=median(lengths[k, "old"]), new_chars=median(lengths[k, "new"]))
               for k, v in groups.items()}
    (dest / "diagnostics.json").write_text(json.dumps(summary, indent=2))
    print(summary)


if __name__ == "__main__":
    main()
