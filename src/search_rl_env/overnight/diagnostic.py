"""Диагностика упоминаний и признаков отказа. Не оценивает правильность ответа."""

import argparse
from collections import defaultdict
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from statistics import mean

from . import judge
from .report import GROUP, ID, atomic, bootstrap, prepare, table

REFUSAL = re.compile(
    r"\b(?:i (?:cannot|can.t|could not|couldn.t|was unable to|am unable to) "
    r"(?:answer|confirm|determine|find|identify|verify|locate|establish|provide)|"
    r"i (?:do not|don.t) know|(?:insufficient|not enough) (?:evidence|information)|"
    r"не (?:могу|удалось|получилось|смог[ла]?) (?:ответить|найти|установить|определить|подтвердить|уточнить)|"
    r"не знаю|недостаточно (?:данных|информации|сведений|доказательств))\b"
)
FIELDS = ("mention", "non_refusal_mention", "refusal_marker")


def words(value):
    return re.findall(r"[^\W_]+", judge.normalize(value))


def detect(answer, reference):
    tokens = words(answer)
    marker = bool(REFUSAL.search(judge.normalize(answer))) if tokens else None
    target = words(reference) if reference else []
    # Одно короткое слово и числовые ответы дают случайные совпадения в рассуждениях.
    eligible = bool(target and any(c.isalpha() for c in "".join(target)) and len("".join(target)) >= 5)
    hit = None
    if eligible:
        hit = any(tokens[i:i + len(target)] == target for i in range(len(tokens) - len(target) + 1))
    return dict(mention=hit, non_refusal_mention=(hit and not marker) if eligible else None,
                refusal_marker=marker, answer_words=len(tokens), reference_available=reference is not None)


def inspect(row):
    name, task = row["benchmark"], row["task_id"]
    answer = row.get("answer") or ""
    reference = None
    if name in ("browse", "trust") and (judge.PRIVATE / f"{name}.jsonl").is_file():
        reference = judge.references(name).get(task)
    elif name == "hotpot":
        from .hotpot import DATA, _parse
        path = DATA / "labels.sqlite"
        if path.is_file():
            with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
                result = db.execute("SELECT answer FROM labels WHERE id=?", (task,)).fetchone()
            reference = result[0] if result else None
        answer, _ = _parse(answer)
    return dict({k: row[k] for k in ID}, status=row["status"], **detect(answer, reference))


def analyze(source, destination, seed=42, draws=2000):
    data = source.read_bytes()
    groups = prepare(json.loads(line) for line in data.splitlines() if line.strip())
    destination.mkdir(parents=True, exist_ok=True)
    records, summaries, comparisons = [], [], []
    for group, modes in sorted(groups.items()):
        meta = dict(zip(GROUP, group))
        completed = {}
        for mode, keyed in sorted(modes.items()):
            attempts = {k: inspect(r) for k, r in keyed.items() if r["status"] in ("completed", "error")}
            completed[mode] = attempts
            records.extend(attempts.values())
            summary = dict(meta, mode=mode, planned=len(keyed), recorded=len(attempts),
                           errors=sum(r["status"] == "error" for r in attempts.values()),
                           missing_reference=sum(not r["reference_available"] for r in attempts.values()))
            for field in FIELDS:
                values = defaultdict(list)
                for key, row in attempts.items():
                    if row[field] is not None:
                        values[key[0]].append(int(row[field]))
                summary[field + "_n"] = len(values)
                summary[field] = mean(mean(v) for v in values.values()) if values else None
            summaries.append(summary)
        for left, right in ("AB", "BC", "AC"):
            a, b = completed.get(left, {}), completed.get(right, {})
            for field in FIELDS:
                deltas = defaultdict(list)
                for key in sorted(a.keys() & b.keys()):
                    if a[key][field] is not None and b[key][field] is not None:
                        deltas[key[0]].append(int(b[key][field]) - int(a[key][field]))
                values = [mean(v) for v in deltas.values()]
                low, high = bootstrap(values, seed, draws)
                comparisons.append(dict(meta, pair=f"{right}-{left}", metric=field, questions=len(values),
                                        delta=mean(values) if values else None, ci_low=low, ci_high=high))
    judge.write(destination / "diagnostics.jsonl", records)
    table(destination / "summary.csv", summaries, (*GROUP, "mode"))
    table(destination / "pairs.csv", comparisons, (*GROUP, "pair", "metric"))
    manifest = dict(rows=len(records), input_sha256=sha256(data).hexdigest(), seed=seed, draws=draws,
                    diagnostic="lexical mention, not accuracy", revision=judge.digest(Path(__file__)))
    atomic(destination / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.source, args.destination)))


if __name__ == "__main__":
    main()
