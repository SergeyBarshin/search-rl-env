"""Парное сравнение трёх поисковых конфигураций на фиксированных заданиях medium."""
import csv
from collections import defaultdict
from html import escape
import json
from pathlib import Path
from random import Random
from statistics import mean

from search_rl_env.overnight import judge, semantic
from search_rl_env.overnight.report import quantile

ROOT = Path("runs/three")
ARMS = ("bm25", "hybrid", "rerank")
LABEL = {"bm25": "BM25", "hybrid": "BM25 + Nemotron", "rerank": "BM25 + Nemotron + Qwen"}
METRICS = ("semantic", "quality", "recall", "shown_recall", "operations", "tool_errors",
           "rerank_candidates", "input_tokens", "cached_tokens", "uncached_tokens", "output_tokens",
           "reasoning_tokens", "cost", "latency_s", "search_s", "rerank_s", "llm_calls")


def key(r):
    return r["benchmark"], r["mode"], r["model"], str(r["task_id"]), r["repeat"]


def load_arm(name):
    folder = ROOT/"judge"/name
    if not (folder/"manifest.json").is_file():
        return {}
    source = (Path("runs/overnight-v4") if name=="bm25" else ROOT/name)/"matrix/rows.jsonl"
    meta = json.loads((folder/"manifest.json").read_text())
    if meta["source_sha256"] != judge.digest(source) or meta["policy"] != semantic.POLICY:
        raise ValueError(f"{name} — изменились данные или параметры судьи")
    answers = {}
    for row in judge.read(folder/"rows.jsonl"):
        if key(row) in answers:
            raise ValueError(f"{name} — повтор оценки")
        answers[key(row)] = row
    result = {}
    for r in judge.read(source):
        if r["split"] != "evaluation" or r["budget"] != "medium" or r["status"] not in ("completed", "error"):
            continue
        k = key(r)
        answer = answers.pop(k)
        if any(answer[f] != r[f] for f in ("protocol", "trace", "status")):
            raise ValueError(f"{name} — оценка другой траектории")
        r["semantic"] = answer["quality"]
        result[k] = r
    if answers:
        raise ValueError("Лишние оценки")
    return result


def summarize(group):
    out = dict(n=len(group), errors=sum(r["status"] == "error" for r in group))
    for metric in METRICS:
        values = [r[metric] for r in group if r.get(metric) is not None]
        out[metric] = mean(values) if values else None
        out[metric+"_n"] = len(values)
    out["p95"] = quantile([r["latency_s"] for r in group], .95)
    out["observed_usd"] = sum(u["cost"] for r in group for u in r["usage"] if u.get("cost") is not None)
    out["unknown_calls"] = sum(u.get("cost") is None for r in group for u in r["usage"])
    return out


def paired(a,b,metric):
    diffs = [b[k][metric]-a[k][metric] for k in sorted(a.keys() & b.keys())
             if a[k].get(metric) is not None and b[k].get(metric) is not None]
    if not diffs:
        return dict(n=0,delta=None,low=None,high=None)
    rng = Random(42)
    n = len(diffs)
    samples = sorted(sum(rng.choices(diffs,k=n))/n for _ in range(4000))
    return dict(n=n, delta=mean(diffs), low=samples[100], high=samples[3899])


def save_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def fmt(x, factor=1):
    return "—" if x is None else f"{x*factor:.1f}"


def plot(path, rows):
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="950" height="{90+len(rows)*28}" '
           'font-family="sans-serif" font-size="14" fill="#192d43">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="20" y="24" font-size="18">Качество ответа, %</text>']
    for i, arm in enumerate(ARMS):
        x = 20+i*260
        svg.append(f'<text x="{x}" y="48">{escape(LABEL[arm])}</text>')
    for i,r in enumerate(rows):
        y = 78+i*28
        color = {"bm25":"#477393", "hybrid":"#14745d", "rerank":"#b64f06"}[r["arm"]]
        svg.append(f'<text x="20" y="{y}">{r["benchmark"]} / {r["mode"]} / {r["arm"]}</text>')
        if r["semantic"] is not None:
            width = r["semantic"]*585
            svg.append(f'<rect x="215" y="{y-13}" width="{width}" height="15" fill="{color}"/>'
                       f'<text x="{225+width}" y="{y}">{fmt(r["semantic"],100)} ({r["semantic_n"]})</text>')
    path.write_text("".join(svg)+"</svg>")


def main():
    data = {a:load_arm(a) for a in ARMS}
    if not data["bm25"]:
        raise ValueError("Нет исходной панели BM25")
    subset = defaultdict(dict)
    for arm, rows in data.items():
        if rows.keys()-data["bm25"].keys():
            raise ValueError(f"В {arm} появились новые задачи или другая модель")
        for k,r in rows.items():
            subset[k[0], k[1], arm][k] = r
    dest = ROOT/"comparison"
    dest.mkdir(parents=True, exist_ok=True)
    stats, intervals = [], []
    for bench, mode in sorted({k[:2] for k in data["bm25"]}):
        for arm in ARMS:
            group = subset[bench,mode,arm]
            if group:
                stats.append(dict(benchmark=bench, mode=mode, arm=arm, **summarize(group.values())))
        for old,new in (("bm25","hybrid"),("hybrid","rerank"),("bm25","rerank")):
            for metric in ("semantic","recall","quality","shown_recall","cost","latency_s"):
                p = paired(subset[bench,mode,old], subset[bench,mode,new],metric)
                if p["n"]:
                    intervals.append(dict(benchmark=bench, mode=mode, old=old, new=new, metric=metric, **p))
    save_csv(dest/"summary.csv",stats)
    save_csv(dest/"pairs.csv",intervals)
    plot(dest/"accuracy.svg",stats)
    lines = ["# Поиск на среднем бюджете", "",
             "Число попыток по конфигурациям — " + ", ".join(f"{LABEL[a]} {len(data[a])}" for a in ARMS) + ".",
             "На Browse и TRuST качество измерено независимой моделью qwen/qwen3-32b через Eliza. "
             "Использованы одинаковые рубрики upstream, temperature 0 и отключённый thinking. "
             "Это отдельная оценка без воспроизведения настроек сэмплирования vLLM. На HotpotQA используется Answer EM. "
             "Дополнительно показан локальный EM. Ошибка агента даёт ноль, ошибка разбора судьи исключается из среднего. "
             "Recall учитывает найденные документы до фильтрации, видимая полнота отдельно приведена в CSV.",
             "", "![Качество ответа](accuracy.svg)", "",
             "| Корпус | Режим | Поиск | Оценено / N | Качество, % | EM, % | Recall, % | p95, с | Ошибок | USD известно | Запросов без цены |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in stats:
        lines.append(f'| {r["benchmark"]} | {r["mode"]} | {r["arm"]} | {r["semantic_n"]}/{r["n"]} | '
                     f'{fmt(r["semantic"],100)} | {fmt(r["quality"],100)} | {fmt(r["recall"],100)} | '
                     f'{fmt(r["p95"])} | {r["errors"]} | {r["observed_usd"]:.6f} | {r["unknown_calls"]} |')
    lines += ["", "## Изменение качества, процентные пункты", "",
              "Парный бутстрэп по совпавшим вопросам, 4000 выборок с возвращением, seed 42. "
              "Интервалы 95% без поправки на множественные сравнения. Узкие интервалы при малом N могут быть вырожденными.",
              "", "| Корпус | Режим | Поиск | Пар | Изменение | 95% ДИ |", "|---|---|---|---:|---:|---:|"]
    for p in intervals:
        if p["metric"] == "semantic":
            lines.append(f'| {p["benchmark"]} | {p["mode"]} | {p["old"]} → {p["new"]} | {p["n"]} | '
                         f'{p["delta"]*100:+.1f} | {p["low"]*100:+.1f} … {p["high"]*100:+.1f} |')
    money = semantic.accounting()
    lines += ["", "В таблице учтены известные начисления за вызовы агента. "
              f'Судья по всем сериям с пробой стоил ${money["observed_usd"]:.6f} по известным начислениям, '
              f'без цены {money["unpriced"]}, незакрытых запросов {money["unresolved"]}. '
              "Одинаковые вопрос и ответ оценивались один раз. Расходы Google Cloud учитываются отдельно.",
              "", "[Средние и покрытие](summary.csv) · [Парные сравнения](pairs.csv)", ""]
    (dest/"REPORT.md").write_text("\n".join(lines))
    print(lines[2])


if __name__ == "__main__":
    main()
