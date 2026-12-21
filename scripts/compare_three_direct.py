"""Сводка и парный бутстрэп для прямого поиска по исходному вопросу."""
import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np

ROOT = Path("runs/three/direct")
ARMS = {"bm25": "BM25", "hybrid": "+ Nemotron", "rerank": "+ Nemotron + Qwen"}
NAMES = {"browse": "BrowseComp-Plus", "trust": "TRuST", "hotpot": "HotpotQA"}
FIELDS = ("recall_10", "hit_10", "ndcg_10", "rr_10", "precision_10")


def load(base):
    manifest = json.loads((base / "manifest.json").read_text())
    rows = [json.loads(line) for line in (base / "rows.jsonl").read_text().splitlines() if line.strip()]
    ids = [r["task_id"] for r in rows]
    if ids != manifest["tasks"] or len(ids) != len(set(ids)):
        raise ValueError(f"Ошибка покрытия {base}")
    keys = ["tasks", "questions_sha256", "judgments_sha256", "defaults"]
    comparable = [manifest[k] for k in keys] + [manifest["index"][k] for k in ("corpus_id", "corpus_revision")]
    return comparable, rows


def write_csv(name, rows):
    if not rows:
        return
    with (ROOT / name).open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(name, label, left, right, arms):
    rng = np.random.default_rng(42)
    n = len(arms[left])
    samples = rng.integers(0, n, size=(5000, n))
    for metric in FIELDS:
        delta = np.asarray([float(b[label][metric])-float(a[label][metric])
                            for a,b in zip(arms[left], arms[right], strict=True)])
        lo, hi = np.quantile(delta[samples].mean(axis=1), [.025, .975])
        yield dict(benchmark=name, labels=label, left=left, right=right, metric=metric,
                   n=n, delta=delta.mean(), low=lo, high=hi,
                   wins=(delta>0).sum(), losses=(delta<0).sum(), ties=(delta==0).sum())


def report():
    summary, paired = [], []
    for name in NAMES:
        arms, reference = {}, None
        for arm in ARMS:
            base = ROOT / name / arm
            if not (base / "summary.json").exists():
                continue
            spec, rows = load(base)
            if reference is not None and reference != spec:
                raise ValueError(f"Несопоставимые серии {name}")
            reference, arms[arm] = spec, rows
        for label in (["evidence", "gold"] if name=="browse" else ["evidence"]):
            for arm, rows in arms.items():
                values = {k: mean(float(r[label][k]) for r in rows) for k in FIELDS}
                summary.append(dict(benchmark=name, labels=label, arm=arm, n=len(rows), **values,
                                    median_s=np.median([r["elapsed_s"] for r in rows])))
            for a,b in (("bm25", "hybrid"), ("hybrid","rerank"), ("bm25","rerank")):
                if a in arms and b in arms:
                    paired.extend(compare(name, label, a, b, arms))
    if not summary:
        raise ValueError("Нет завершённых серий")
    write_csv("summary.csv",summary)
    write_csv("paired.csv",paired)
    lines = ["# Прямой поиск по исходному вопросу", "",
        "На каждый вопрос выполняется один поиск с параметрами по умолчанию. "
        "Выборка совпадает с панелью medium. Результаты представлены на уровне уникальных документов. "
        "Для BrowseComp-Plus отдельно показаны разметки evidence и gold, для TRuST объединены ID фрагментов одного документа. "
        "В таблицу входят только полностью завершённые серии.",
        "", "![Полнота на десяти документах](recall.svg)", "",
        "| Корпус | Разметка | Поиск | N | Recall@10 | Hit@10 | nDCG@10 | MRR@10 | Медиана, с |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    colors = {"bm25":"#32567f", "hybrid":"#00866a", "rerank":"#bf5718"}
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="{80+34*len(summary)}" '
           'font-family="sans-serif" font-size="14" fill="#192d3e">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="20" y="30" font-size="18">Recall@10 на исходном вопросе</text>']
    for i,r in enumerate(summary):
        label = f"{NAMES[r['benchmark']]} | {r['labels']} | {ARMS[r['arm']]}"
        vals = " | ".join(f"{r[k]:.1%}" for k in FIELDS[:4])
        lines.append(f"| {label} | {r['n']} | {vals} | {r['median_s']:.2f} |")
        y = 67+i*34
        width = 460*r["recall_10"]
        svg.extend([f'<text x="20" y="{y}">{label}</text>',
                    f'<rect x="407" y="{y-15}" width="{width:.1f}" height="19" fill="{colors[r["arm"]]}"/>',
                    f'<text x="{420+width:.1f}" y="{y}">{r["recall_10"]:.1%}</text>'])
    lines.extend(["", "Во всех конфигурациях с Nemotron используется также BM25. Qwen обозначает реранкер. "
                  "Задержка включает сетевое ожидание, возможные попадания в кэш и конкурентную нагрузку. "
                  "Она не является изолированным измерением вычислений на GPU.",
                  "", "[Полная таблица](summary.csv)."])
    if paired:
        lines.extend(["", "## Изменение Recall@10", "",
            "Парный бутстрэп по вопросам, 5000 выборок, seed 42. Интервалы в процентных пунктах. "
            "[Изменения всех метрик](paired.csv).", "",
            "| Корпус | Разметка | Сравнение | Δ, п.п. | 95% ДИ |",
            "|---|---|---|---:|---:|"])
        for r in paired:
            if r["metric"] == "recall_10":
                lines.append(f'| {NAMES[r["benchmark"]]} | {r["labels"]} | {r["left"]} → {r["right"]} | '
                             f'{100*r["delta"]:+.1f} | {100*r["low"]:+.1f} … {100*r["high"]:+.1f} |')
    (ROOT/"REPORT.md").write_text("\n".join(lines)+"\n")
    (ROOT/"recall.svg").write_text("\n".join(svg+["</svg>"])+"\n")
    print(len(summary), "срезов,",len(paired),"парных сравнений метрик")


if __name__ == "__main__":
    report()
