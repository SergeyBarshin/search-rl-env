"""Парная оценка A/B/C. Вход — снимок состояния одного протокола, одна строка на попытку."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from html import escape
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import NamedTemporaryFile

GROUP = ("benchmark", "model", "split", "budget")
ID = (*GROUP, "mode", "task_id", "repeat")
TOKENS = ("input_tokens", "cached_tokens", "uncached_tokens", "cache_write_tokens",
          "output_tokens", "reasoning_tokens")
RESOURCES = (*TOKENS, "cost", "uncached_cost", "operations", "llm_calls", "tool_calls", "tool_errors",
             "python_calls", "reads", "candidates", "output_chars", "rerank_candidates", "timeouts", "limit_stops", "gpu_seconds",
             "search_s", "rerank_s", "python_s", "judge_cost", "tool_tokens", "schema_tokens", "retries", "llm_s")
METRICS = ("quality", "recall", "shown_recall", "gold_recall", "f1", "sp_em", "sp_f1", "joint_em", "joint_f1")
CALL_FIELDS = (*TOKENS, "cost", "schema_hash", "prompt_hash", "compaction", "seconds", "retry")
AXES = {"cost": "Стоимость", "tokens": "Токены входа и выхода",
        "latency_s": "Задержка, с", "operations": "Операции"}
COLORS = {"A": "#075da8", "B": "#cf5812", "C": "#007456"}


def normalize_usage(raw):
    """Совместимые с OpenAI поля. Вложенные reasoning и cached входят в родительские."""
    inputs = raw.get("prompt_tokens", raw.get("input_tokens"))
    details = raw.get("prompt_tokens_details") or raw.get("input_tokens_details") or {}
    completion = raw.get("completion_tokens_details") or raw.get("output_tokens_details") or {}
    cached = details.get("cached_tokens", raw.get("cached_tokens"))
    uncached = inputs - cached if inputs is not None and cached is not None else None
    if uncached is not None and uncached < 0:
        raise ValueError("Кэш превышает число входных токенов")
    return dict(input_tokens=inputs, cached_tokens=cached, uncached_tokens=uncached,
                cache_write_tokens=details.get("cache_write_tokens", raw.get("cache_write_tokens")),
                output_tokens=raw.get("completion_tokens", raw.get("output_tokens")),
                reasoning_tokens=completion.get("reasoning_tokens", raw.get("reasoning_tokens")),
                cost=raw.get("cost"))


def ratio(a, b):
    return a / b if b and a is not None else None


def total(rows, field):
    values = [row.get(field) for row in rows]
    return sum(values) if values and None not in values else None


def quantile(values, p):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * p
    i = int(position)
    return values[i] + (values[min(i + 1, len(values) - 1)] - values[i]) * (position - i)


def bootstrap(deltas, seed, draws):
    if len(deltas) < 2:
        return None, None
    rng = Random(seed)
    means = [sum(rng.choices(deltas, k=len(deltas))) / len(deltas) for _ in range(draws)]
    return quantile(means, .025), quantile(means, .975)


def prepare(records):
    groups = defaultdict(lambda: defaultdict(dict))
    protocols = {}
    for raw in records:
        row = dict(raw)
        row.setdefault("repeat", 0)
        row.setdefault("split", "")
        for field in ("benchmark", "model", "budget", "task_id"):
            if row.get(field) is None or not str(row[field]).strip():
                raise ValueError(f"Не задано поле {field}")
        row["task_id"] = str(row["task_id"])
        if row.get("mode") not in COLORS or row.get("status") not in ("planned", "running", "completed", "error"):
            raise ValueError("Недопустимый режим или статус")
        for field in (*RESOURCES, *METRICS, "latency_s"):
            value = row.get(field)
            if value is not None and (not isinstance(value, (int, float)) or not isfinite(value)
                                      or value < 0 or (field in METRICS and value > 1)):
                raise ValueError(f"Некорректное значение {field}")
        if row.get("input_tokens") is not None and row.get("cached_tokens") is not None:
            uncached = row["input_tokens"] - row["cached_tokens"]
            if uncached < 0 or row.get("uncached_tokens") not in (None, uncached):
                raise ValueError("Несовместимые счётчики токенов")
            row["uncached_tokens"] = uncached
        if row.get("input_tokens") is not None and row.get("output_tokens") is not None:
            row["tokens"] = row["input_tokens"] + row["output_tokens"]
        if row["status"] in ("running", "planned") or row.get("judge_error"):
            row["quality"] = None
        elif row["status"] == "error":
            row["quality"] = 0
            if row["benchmark"] == "hotpot":
                row["f1"] = 0.0
        if row["status"] in ("running", "planned"):
            for metric in METRICS:
                row[metric] = None
        if row.get("stop"):
            row.setdefault("timeouts", int("timeout" in row["stop"]))
            row.setdefault("limit_stops", int(row["stop"].startswith("max_")))
        if row.get("usage"):
            row.setdefault("llm_s", total(row["usage"], "seconds"))
            row.setdefault("retries", sum(c["retry"] > 0 for c in row["usage"]) if all(
                c.get("retry") is not None for c in row["usage"]) else None)
        row["cache_fraction"] = ratio(row.get("cached_tokens"), row.get("input_tokens"))
        group = tuple(row[k] for k in GROUP)
        protocol = row.get("protocol")
        if protocols.setdefault(group, protocol) != protocol:
            raise ValueError(f"Несовместимые прогоны {group}")
        entries = groups[group][row["mode"]]
        key = (row["task_id"], row["repeat"])
        if key in entries:
            raise ValueError(f"Повтор попытки {group} {row['mode']} {key}")
        entries[key] = row
    return groups


def summarize(labels, rows):
    counts = Counter(row["status"] for row in rows)
    ended = [r for r in rows if r["status"] in ("completed", "error")]
    scored = [r for r in ended if r.get("quality") is not None]
    result = dict(labels, planned=len(rows), started=len(rows) - counts["planned"],
                  completed=counts["completed"], errors=counts["error"], scored=len(scored),
                  questions=len({r["task_id"] for r in rows}),
                  judge_errors=sum(bool(r.get("judge_error")) for r in ended))
    for metric in METRICS:
        questions = defaultdict(list)
        for row in ended:
            if row.get(metric) is not None:
                questions[row["task_id"]].append(row[metric])
        result[metric + "_n"] = len(questions)
        result[metric] = mean(mean(v) for v in questions.values()) if questions else None
    result.update({k: total(ended, k) for k in RESOURCES})
    result["cache_fraction"] = ratio(result["cached_tokens"], result["input_tokens"])
    binary = len(scored) == len(ended) and all(r["quality"] in (0, 1) for r in scored)
    result["cost_per_success"] = ratio(result["cost"], total(scored, "quality")) if binary else None
    for field in ("latency_s", "search_s", "rerank_s", "python_s", "llm_s"):
        values = [r[field] for r in ended if r.get(field) is not None]
        result[field + "_n"] = len(values)
        result[field + "_p50"] = quantile(values, .5)
        result[field + "_p95"] = quantile(values, .95)
    for field in AXES:
        result["mean_" + field] = ratio(total(ended, field), len(ended))
    overrides = [r["overrides"] for r in ended if r.get("overrides") is not None]
    result["overridden_operations"] = sum(sum(bool(c) for c in calls) for calls in overrides) if overrides else None
    result["override_operation_fraction"] = (
        ratio(result["overridden_operations"], result["operations"]) if len(overrides) == len(ended) else None
    )
    result["override_task_fraction"] = ratio(sum(any(calls) for calls in overrides), len(overrides))
    known = [r for r in ended if r.get("shown_ids") is not None and r.get("backend_ids") is not None]
    result["known_visibility"] = len(known)
    result["backend_unique"] = sum(len(set(r["backend_ids"])) for r in known) if known else None
    result["discarded_unique"] = sum(len(set(r["backend_ids"]) - set(r["shown_ids"])) for r in known) if known else None
    result["discarded_fraction"] = ratio(result["discarded_unique"], result["backend_unique"])
    return result


def compare(group, modes, seed, draws):
    for first, second in ("AB", "BC", "AC"):
        a, b = modes.get(first, {}), modes.get(second, {})
        common = sorted(a.keys() & b.keys())
        for field in (*METRICS, *AXES):
            deltas = defaultdict(list)
            for key in common:
                if all(r["status"] in ("completed", "error") and r.get(field) is not None
                       for r in (a[key], b[key])):
                    deltas[key[0]].append(b[key][field] - a[key][field])
            values = [mean(v) for v in deltas.values()]
            low, high = bootstrap(values, seed, draws)
            yield dict(group, pair=f"{second}-{first}", metric=field, planned_union=len(a.keys() | b.keys()),
                       matched=sum(map(len, deltas.values())), questions=len(values),
                       delta=mean(values) if values else None, ci_low=low, ci_high=high)


def diagnostics(rows):
    for row in rows:
        previous = None
        for index, call in enumerate(row.get("usage") or [], 1):
            fraction = ratio(call.get("cached_tokens"), call.get("input_tokens"))
            detail = {k: row[k] for k in ID}
            detail.update({k: call.get(k) for k in CALL_FIELDS})
            detail.update(call=index, cache_fraction=fraction, drop_observed=None)
            if previous is not None and fraction is not None:
                detail["drop_observed"] = previous - fraction >= .5
            yield detail
            previous = fraction


def parameter_counts(labels, rows):
    counter = Counter()
    for row in rows:
        for overrides in row.get("overrides") or []:
            for name, value in overrides.items():
                counter[name, json.dumps(value, ensure_ascii=False, sort_keys=True)] += 1
    for (name, value), count in sorted(counter.items()):
        yield dict(labels, parameter=name, value=value, count=count)


def frontier(groups):
    """Сравнение бюджетов только по общим парам вопрос × повтор для каждой оси."""
    series = defaultdict(dict)
    for (benchmark, model, split, budget), modes in groups.items():
        for mode, rows in modes.items():
            series[benchmark, model, split][budget, mode] = rows
    for (benchmark, model, split), configs in series.items():
        for axis in AXES:
            subsets = {key: {k for k, r in rows.items() if r.get("quality") is not None
                             and r.get(axis) is not None} for key, rows in configs.items()}
            available = [s for s in subsets.values() if s]
            if not available:
                continue
            common = set.intersection(*available)
            if not common:
                continue
            points = []
            for (budget, mode), subset in subsets.items():
                if not subset:
                    continue
                rows = configs[budget, mode]
                values = defaultdict(list)
                for k in sorted(common):
                    values[k[0]].append(rows[k])
                def average(field):
                    return mean(mean(r[field] for r in repeats) for repeats in values.values())
                points.append(dict(benchmark=benchmark, model=model, split=split, budget=budget, mode=mode,
                                   axis=axis, questions=len(values), x=average(axis), quality=average("quality")))
            for p in points:
                p["pareto"] = not any(q["quality"] >= p["quality"] and q["x"] <= p["x"]
                                      and (q["quality"] > p["quality"] or q["x"] < p["x"]) for q in points)
            yield points


def svg(points):
    first = points[0]
    axis = first["axis"]
    title = escape(" · ".join(str(first[k]) for k in ("benchmark", "model", "split") if first[k]))
    width = 900
    height = max(420, 115 + len(points) * 26)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}" font-family="sans-serif" font-size="13" fill="#192d40">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="24" y="29" font-size="17" font-weight="bold">{title}</text>',
             f'<text x="24" y="54">Качество · общих вопросов {first["questions"]}</text>',
             f'<text x="300" y="400" text-anchor="middle">{AXES[axis]} на попытку</text>',
             '<text x="610" y="54">Режим · бюджет · качество · ★ Парето</text>']
    high = max(p["x"] for p in points) or 1
    for i in range(6):
        x, y = 60 + i * 100, 342 - i * 52
        parts += [f'<path d="M60 {y}H560 M{x} 82V342" stroke="#dbe4ea"/>',
                  f'<text x="49" y="{y + 4}" text-anchor="end">{i * 20}%</text>',
                  f'<text x="{x}" y="366" text-anchor="middle">{high * i / 5:.3g}</text>']
    for i, p in enumerate(points):
        color = COLORS[p["mode"]]
        x, y = 60 + p["x"] / high * 500, 342 - p["quality"] * 260
        star = " ★" if p["pareto"] else ""
        label = f'{p["mode"]} · {escape(str(p["budget"]))} · {p["quality"]:.2%}{star}'
        parts.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{color}" stroke="white">'
                     f'<title>{label}, {p["x"]:.5g}</title></circle>')
        if star:
            parts.append(f'<circle cx="{x}" cy="{y}" r="9" stroke="{color}" fill="none"/>')
        parts.append(f'<text x="610" y="{88 + i * 26}" fill="{color}">{label}</text>')
    return "".join(parts) + "</svg>\n"


def atomic(path, content):
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="", delete=False) as out:
        out.write(content)
    Path(out.name).replace(path)


def table(path, rows, empty_columns):
    from io import StringIO
    out = StringIO()
    writer = csv.DictWriter(out, list(rows[0]) if rows else empty_columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, out.getvalue())


def build_report(source, destination, seed=42, draws=2000):
    if draws < 1:
        raise ValueError("Число выборок должно быть положительным")
    data = source.read_bytes()
    groups = prepare(json.loads(line) for line in data.splitlines() if line.strip())
    if not groups:
        raise ValueError("Пустой вход")
    destination.mkdir(parents=True, exist_ok=True)
    summaries, pairs, calls, parameters, attempts = [], [], [], [], []
    for group, modes in sorted(groups.items()):
        labels = dict(zip(GROUP, group))
        pairs.extend(compare(labels, modes, seed, draws))
        for mode, keyed in sorted(modes.items()):
            rows = list(keyed.values())
            meta = dict(labels, mode=mode)
            summaries.append(summarize(meta, rows))
            calls.extend(diagnostics(rows))
            parameters.extend(parameter_counts(meta, rows))
            for row in rows:
                attempts.append({k: row.get(k) for k in (*ID, "status", "stop", "error", *METRICS, *RESOURCES,
                                                          "latency_s", "cache_fraction")})
    charts, points = [], []
    for index, panel in enumerate(frontier(groups)):
        name = f'quality_{panel[0]["axis"]}_{index:03d}.svg'
        atomic(destination / name, svg(panel))
        charts.append(name)
        points.extend(dict(p, chart=name) for p in panel)
    previous = destination / "report_manifest.json"
    if previous.is_file():
        prior_charts = json.loads(previous.read_text(encoding="utf-8")).get("charts", [])
        for name in set(prior_charts) - set(charts):
            if name == Path(name).name and name.startswith("quality_") and name.endswith(".svg"):
                (destination / name).unlink(missing_ok=True)
    table(destination / "summary.csv", summaries, [])
    table(destination / "pairs.csv", pairs, [])
    table(destination / "attempts.csv", attempts, [])
    table(destination / "calls.csv", calls, (*ID, *CALL_FIELDS,
                                            "call", "cache_fraction", "drop_observed"))
    table(destination / "parameters.csv", parameters, (*GROUP, "mode", "parameter", "value", "count"))
    table(destination / "pareto.csv", points, (*GROUP, "mode", "axis", "questions", "x", "quality", "pareto", "chart"))
    manifest = dict(input_sha256=sha256(data).hexdigest(), seed=seed, bootstrap_draws=draws, charts=charts,
                    attempts=len(attempts), bootstrap="percentile 95%, paired by task and repeat, clustered by task",
                    errors="agent error = 0, judge error = missing", cache_drop_threshold=.5)
    atomic(destination / "report_manifest.json", json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    print(json.dumps(build_report(args.source, args.destination, args.seed, args.draws), indent=2))


if __name__ == "__main__":
    main()
