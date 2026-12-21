"""Парное сравнение двух запусков BM25 по локальным снимкам, без API."""

import argparse
import csv
import json
import random
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import mean

KEY = ("benchmark", "budget", "mode", "model", "task_id", "repeat")
METRICS = (
    "quality", "recall", "f1", "cost", "operations", "tool_errors", "llm_calls",
    "latency_s", "output_tokens", "reasoning_tokens", "input_tokens", "limit_stops",
)


def read_run(root):
    rows, specs = {}, {}
    for path in sorted(root.glob("agent/*/*/*/rows.jsonl")):
        spec = json.loads(path.with_name("manifest.json").read_text())["protocol"]
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["split"] != "evaluation" or row["status"] not in ("completed", "error"):
                continue
            # Параллельный воркер мог записать промежуточную строку до завершения scoring.
            if "scorer" not in row:
                if Path(row["trace"]).exists():
                    from search_rl_env.overnight.run import score
                    score(row)
                else:
                    continue
            key = tuple(row[k] for k in KEY)
            if row["protocol"][:16] != path.parent.parent.name:
                raise ValueError(f"Неверный протокол в {path}")
            if key[:2] in specs and specs[key[:2]] != spec:
                raise ValueError(f"Смешаны протоколы в {root} для {key[:2]}")
            specs[key[:2]] = spec
            if key in rows and rows[key]["trace"] != row["trace"]:
                raise ValueError(f"Две траектории для {key}")
            if row["status"] == "error":
                row["quality"] = 0.0
                if row["benchmark"] == "hotpot":
                    row["f1"] = 0.0
            if row.get("quality") is None:
                raise ValueError(f"Нет оценки для {key}, завершите scoring")
            rows[key] = row
    return rows, specs


def verify(old, new):
    for key in old.keys() & new.keys():
        a, b = old[key], new[key]
        for field in ("index", "questions_sha256", "split_sha256", "model", "seed"):
            if a[field] != b[field]:
                raise ValueError(f"Различается {field} для {key}")
        for field in ("operations", "reads", "candidates", "output_chars", "turns"):
            if a["limits"][field] != b["limits"][field]:
                raise ValueError(f"Различается лимит {field} для {key}")


def interval(group):
    # Повторные прохождения одного вопроса остаются вместе.
    by_task = defaultdict(list)
    for pair in group:
        by_task[pair["task_id"]].append(pair["new_quality"] - pair["old_quality"])
    clusters = [(sum(values), len(values)) for values in by_task.values()]
    if len(clusters) < 2:
        return None, None
    rng = random.Random(42)
    samples = []
    for _ in range(4000):
        scores, counts = zip(*rng.choices(clusters, k=len(clusters)))
        samples.append(sum(scores) / sum(counts))
    samples.sort()
    return samples[100], samples[3899]


def summarize(key, group):
    result = dict(zip(KEY[:4], key, strict=True))
    result.update(n=len(group), questions=len({r["task_id"] for r in group}))
    for metric in METRICS:
        valid = [r for r in group if all(r[f"{v}_{metric}"] is not None for v in ("old", "new"))]
        result[f"n_{metric}"] = len(valid)
        for version in ("old", "new"):
            name = f"{version}_{metric}"
            result[name] = mean(r[name] for r in valid) if valid else None
        result[f"delta_{metric}"] = result[f"new_{metric}"] - result[f"old_{metric}"] if valid else None
    result["ci_low"], result["ci_high"] = interval(group)
    for version in ("old", "new"):
        result[f"{version}_errors"] = sum(r[f"{version}_status"] == "error" for r in group)
    return result


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def label(row):
    return f'{row["benchmark"]} / {row["budget"]} / {row["mode"]}'


def plot(path, rows, metric, title):
    height = 98 + 28 * len(rows)
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="950" height="{height}" '
        'font-family="sans-serif" font-size="14" fill="#192d47">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="16" y="26" font-size="18">{title}, %</text>',
        '<text x="614" y="26" fill="#974210">● Исходный</text>',
        '<text x="770" y="26" fill="#066c79">◆ Обновлённый</text>',
    ]
    for pct in range(0, 101, 20):
        x = 225 + 5.5 * pct
        svg.append(f'<path d="M{x} 62 V{height-18}" stroke="#d8e2eb"/>')
        svg.append(f'<text x="{x}" y="55" text-anchor="middle">{pct}</text>')
    for i, row in enumerate(rows):
        y = 81 + i * 28
        n = row[f"n_{metric}"]
        svg.append(f'<text x="16" y="{y+5}">{escape(label(row))} ({n})</text>')
        if not n:
            continue
        a, b = row[f"old_{metric}"], row[f"new_{metric}"]
        x, z = 225 + 550 * a, 225 + 550 * b
        svg.extend([
            f'<path d="M{x} {y-3} L{z} {y+3}" stroke="#9eafbf" stroke-width="2"/>',
            f'<circle cx="{x}" cy="{y-3}" r="5" fill="#974210"/>',
            f'<path d="M{z} {y-3} l6 6 -6 6 -6 -6 Z" fill="#066c79"/>',
            f'<text x="808" y="{y+5}">{100*a:.1f} → {100*b:.1f}</text>',
        ])
    path.write_text("\n".join(svg + ["</svg>"]))


def report(out, rows, old, new, n):
    lines = [
        "# Парное сравнение двух версий харнесса BM25", "",
        f'Модель `{rows[0]["model"]}`. Совпало {n} эпизодов из {old} исходных и {new} новых.',
        "Учтены завершённые эпизоды и ошибки на evaluation. Ошибки дают ноль по EM.",
        "Пары совпадают по набору, бюджету, режиму, модели, вопросу и номеру повтора.",
        "Каждая строка охватывает только доступные пары. При неполном запуске оценки предварительные.",
        "", "![Точное совпадение](quality.svg)", "",
        "На Hotpot используется EM ответа. На Browse и TRuST локальное нормализованное совпадение"
        " чувствительно к многословию и формату. Улучшение EM может отражать более короткий ответ.",
        "Интервалы изменения EM получены парным бутстрэпом по вопросам, 4000 выборок, seed 42."
        " При малом числе несовпадающих пар интервал может быть вырожденным."
        " Изменения харнесса оцениваются совместно.", "",
        "| Срез | Пар | EM до → после, % | Δ, п.п. | 95% ДИ, п.п. | Ошибок до → после |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        ci = "—" if r["ci_low"] is None else f'{100*r["ci_low"]:+.1f} … {100*r["ci_high"]:+.1f}'
        lines.append(
            f'| {label(r)} | {r["n"]} | {100*r["old_quality"]:.1f} → {100*r["new_quality"]:.1f} '
            f'| {100*r["delta_quality"]:+.1f} | {ci} | {r["old_errors"]} → {r["new_errors"]} |'
        )
    lines += [
        "", "![Полнота поиска](recall.svg)", "",
        "Полнота учитывает документы, найденные бэкендом. Агент мог увидеть только часть этих документов.",
        "Числа в скобках на графиках показывают количество пар с обеими оценками.", "",
        "## Расходы и поведение агента", "",
        "Средние на эпизод до и после. Стоимость указана за 1000 эпизодов при тех же средних расходах."
        " В скобках указано число пар с известной стоимостью.", "",
        "| Срез | USD за 1000 | Вызовов модели | Ошибок инструментов | Токенов рассуждения |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        columns = [label(row)]
        for metric in ("cost", "llm_calls", "tool_errors", "reasoning_tokens"):
            if not row[f"n_{metric}"]:
                columns.append("—")
                continue
            scale = 1000 if metric == "cost" else 1
            values = " → ".join(f"{row[v + '_' + metric] * scale:.2f}" for v in ("old", "new"))
            if metric == "cost":
                values += f' ({row["n_cost"]})'
            columns.append(values)
        lines.append("| " + " | ".join(columns) + " |")
    lines += [
        "",
        "[Сводка](summary.csv) содержит средние по парам с известными значениями с обеих сторон,"
        " включая стоимость в USD, задержку в секундах и расход токенов. "
        "[Данные по парам](paired.csv) содержат пути к исходным трассам.", "",
    ]
    (out / "REPORT.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, default=Path("runs/overnight"))
    parser.add_argument("--new", type=Path, default=Path("runs/overnight-v2"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.new / "comparison"
    old, old_specs = read_run(args.old)
    new, new_specs = read_run(args.new)
    verify(old_specs, new_specs)
    groups = defaultdict(list)
    pairs = []
    for key in sorted(old.keys() & new.keys()):
        pair = dict(zip(KEY, key, strict=True))
        if old[key]["scorer"] != new[key]["scorer"]:
            raise ValueError(f"Оценщики различаются для {key}")
        for version, row in (("old", old[key]), ("new", new[key])):
            for field in ("status", "trace", "protocol", "scorer", *METRICS):
                pair[f"{version}_{field}"] = row.get(field)
        groups[key[:4]].append(pair)
        pairs.append(pair)
    if not pairs:
        raise SystemExit("Нет совпадающих завершённых эпизодов evaluation")
    if len({k[3] for k in groups}) != 1:
        raise ValueError("Для отчёта выберите одну модель")
    rows = [summarize(k, g) for k, g in groups.items()]
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "paired.csv", pairs)
    write_csv(out / "summary.csv", rows)
    plot(out / "quality.svg", rows, "quality", "Точное совпадение ответа")
    plot(out / "recall.svg", rows, "recall", "Полнота поиска по эталонным документам")
    report(out, rows, len(old), len(new), len(pairs))
    print(f"{len(pairs)} пар, {len(rows)} срезов. {out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
