"""Диагностика исполненных поисков и потерь при передаче результатов."""

from collections import Counter, defaultdict
from html import escape
from pathlib import Path

from .report import COLORS, atomic, table
from .run import load


def measures(trace):
    tools = [event for event in trace["events"] if event["kind"] == "tool"]
    ops = [event for event in trace["events"] if event["kind"] == "operation"]
    searches = [op for op in ops if op["name"] == "search_corpus"]
    errors = [str(t["error"]).lower() for t in tools if t.get("error")]
    original = defaultdict(set)
    for op in ops:
        original[op["call"]].update(row["document_id"] for row in op["rows"])
    known = [t for t in tools if t["shown_ids"] is not None]
    counts = Counter(
        tasks=1,
        searches=len(searches),
        empty_searches=sum(not s["rows"] and not s["error"] for s in searches),
        no_search=int(not searches),
        operations=len(ops),
        calls=len(tools),
        errors=len(errors),
        rejected_candidates=sum("candidate budget" in s for s in errors),
        rejected_operations=sum("operation limit" in s for s in errors),
        changed_searches=sum(bool(s["overrides"]) for s in searches),
        deeper=sum(s["params"]["candidates"] > 25 for s in searches),
        cuts=sum(t.get("truncated", False) for t in tools),
        cuts_to_empty=sum(t.get("truncated", False) and (t["observation"] == "[]" or t.get("empty_after_cut", False)) for t in tools),
        unknown_calls=len(tools) - len(known),
        fetched_known_calls=sum(len(original[t["call"]]) for t in known),
        omitted_known_calls=sum(len(original[t["call"]] - set(t["shown_ids"])) for t in known),
        backend_chars=sum(len(hit["text"]) for op in ops for hit in op["rows"]),
        returned_json_chars=sum(len(t["observation"]) for t in tools),
        program_errors=sum(bool(t.get("error")) and t["name"] == "python" for t in tools),
    )
    return counts


def summarize(rows, path):
    groups = defaultdict(Counter)
    for row in rows:
        key = row["benchmark"], row["budget"], row["mode"]
        groups[key].update(measures(load(Path(row["trace"]))["trace"]))
    output = [
        dict(benchmark=name, budget=budget, mode=mode, **groups[name, budget, mode])
        for name, budget, mode in sorted(groups)
    ]
    table(path / "behavior.csv", output, [])
    labels = [
        ("deeper", "Глубина > 25", "searches"),
        ("cuts", "Обрезано", "calls"),
        ("rejected_candidates", "Лимит кандидатов", "calls"),
        ("unknown_calls", "Неясно, что показано", "calls"),
    ]
    height = 115 + len(output) * 29
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="{height}" '
        f'viewBox="0 0 1060 {height}" font-family="sans-serif" font-size="13" fill="#153046">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="22" y="30" font-size="18" font-weight="bold">Поведение интерфейсов поиска</text>',
        '<text x="22" y="53">Первый столбец долей — среди поисков, остальные — среди вызовов инструментов</text>',
    ]
    for i, (_, label, _) in enumerate(labels):
        parts.append(f'<text x="{255 + 195 * i}" y="82" font-weight="bold">{label}</text>')
    for j, row in enumerate(output):
        y = 105 + j * 29
        color = COLORS[row["mode"]]
        text = escape(f"{row['benchmark']} · {row['budget']} · {row['mode']}  (n={row['tasks']})")
        parts.append(f'<text x="22" y="{y}" fill="{color}">{text}</text>')
        for i, (key, _, denominator) in enumerate(labels):
            x = 255 + 195 * i
            if row[denominator]:
                v = row[key] / row[denominator]
                parts.extend(
                    [
                        f'<rect x="{x}" y="{y - 11}" width="104" height="12" fill="#edf1f4"/>',
                        f'<rect x="{x}" y="{y - 11}" width="{104 * v:.3f}" height="12" fill="{color}"/>',
                        f'<text x="{x + 110}" y="{y}">{v:.1%}</text>',
                    ]
                )
    atomic(path / "behavior.svg", "".join(parts) + "</svg>\n")
    return output
