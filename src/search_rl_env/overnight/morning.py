"""Локальный отчёт по замороженным таблицам и журналу расходов."""

from datetime import datetime
import csv
from pathlib import Path
from .diagnostic import analyze
from .behavior import summarize

from . import run
from .matrix import DEST, ROOT, records
from .report import atomic, frontier, prepare, svg, table


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def pct(s):
    return f"{float(s):.1%}" if s not in ("", None) else "—"


def num(s, n=2):
    return f"{float(s):.{n}f}" if s not in ("", None) else "—"


def recall_frontiers(data):
    values = prepare(
        dict(
            r,
            quality=r.get("recall"),
            judge_error=False,
            status="completed" if r["status"] == "error" else r["status"],
        )
        for r in data
    )
    points = []
    for i, panel in enumerate(frontier(values)):
        name = f"recall_{panel[0]['axis']}_{i:03d}.svg"
        display = svg(panel).replace("Качество", "Recall").replace("качество", "Recall")
        atomic(DEST / "report" / name, display)
        points.extend(dict(p, chart=name) for p in panel)
    if points:
        table(DEST / "report" / "recall_frontier.csv", points, [])


def render():
    report = DEST / "report"
    info = run.load(DEST / "accounting.json")
    data = list(records(DEST / "rows.jsonl"))
    recall_frontiers(data)
    analyze(DEST / "rows.jsonl", DEST / "diagnostic")
    summaries = read(report / "summary.csv")
    pairs = read(report / "pairs.csv")
    ended = [r for r in data if r["status"] in ("completed", "error")]
    summarize(ended, report)
    lines = [
        "# Утренний отчёт по A/B/C",
        "",
        f"В основной выборке завершено {len(ended)} попыток, из них {sum(r['status'] == 'completed' for r in ended)} с финальным сообщением. "
        f"Модель `qwen/qwen4-35b-a3b`, Элиза, BM25. Срез на {datetime.now():%d.%m.%Y %H:%M} МСК.",
        "",
        "|Бенчмарк|Режим|Бюджет|N завершено / план|EM|Recall|Кэш / без кэша, вход|USD|p95, с|Ошибки|",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        n = int(s["completed"]) + int(s["errors"])
        lines.append(
            f"|{s['benchmark']}|{s['mode']}|{s['budget']}|{n} / {s['planned']}|{pct(s['quality'])}|"
            f"{pct(s['recall'])}|{s['cached_tokens'] or '—'} / {s['uncached_tokens'] or '—'}|"
            f"{num(s['cost'], 5)}|{num(s['latency_s_p95'], 1)}|{s['errors']}|"
        )
    lines.extend(
        [
            "",
            "Стоимость и токены суммируются по попыткам. Recall относится к объединению документов backend. "
            "Ошибка означает эпизод без ответа. Отдельно в трассах учитываются отклонённые операции. "
            "Для BrowseComp-Plus и TRuST показано нормализованное точное совпадение полного текста. "
            "**Официальная accuracy не измерена**. Локальный vLLM с Qwen3-32B отсутствовал. "
            "Многословный ответ может получить ноль даже при наличии правильного факта. Для HotpotQA используется Answer EM.",
            "",
            "## Парные эффекты",
            "",
            "Разности Recall в процентных пунктах. 95%-е интервалы получены на общих вопросах, 2000 выборок с возвращением. "
            "Указаны только законченные тройки режимов на уровне панели и бюджета.",
            "",
            "|Панель|Бюджет|Вопросы|B−A|C−B|C−A|",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for name in sorted({s["benchmark"] for s in summaries}):
        for budget in ("small", "medium", "large"):
            subset = [s for s in summaries if s["benchmark"] == name and s["budget"] == budget]
            if len(subset) != 3 or any(
                int(s["started"]) != int(s["planned"])
                or int(s["completed"]) + int(s["errors"]) != int(s["planned"])
                for s in subset
            ):
                continue
            rows = [
                p
                for p in pairs
                if p["benchmark"] == name and p["budget"] == budget and p["metric"] == "recall"
            ]
            if len(rows) == 3 and all(p["ci_low"] for p in rows):
                scores = [
                    f"{100 * float(p['delta']):+.1f} [{100 * float(p['ci_low']):+.1f}, {100 * float(p['ci_high']):+.1f}]"
                    for p in rows
                ]
                lines.append(f"|{name}|{budget}|{rows[0]['questions']}|" + "|".join(scores) + "|")
    lines.extend(
        [
            "",
            "## Ответы HotpotQA",
            "",
            "Интервалы в предыдущей таблице относятся к поиску. Здесь показаны качество ответа и затраты на среднем бюджете.",
            "",
            "|Режим|N|EM|F1|Среднее число операций|Доля входа из кэша|USD на точный ответ|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for s in summaries:
        if s["benchmark"] == "hotpot" and s["budget"] == "medium":
            lines.append(
                f"|{s['mode']}|{s['quality_n']}|{pct(s['quality'])}|{pct(s['f1'])}|"
                f"{num(s['mean_operations'])}|{pct(s['cache_fraction'])}|{num(s['cost_per_success'], 6)}|"
            )
    lines.append("")
    for p in pairs:
        if (
            p["benchmark"] == "hotpot"
            and p["metric"] == "quality"
            and p["budget"] == "medium"
            and p["ci_low"]
        ):
            lines.append(
                f"- EM {p['pair']} на {p['questions']} вопросах — {float(p['delta']) * 100:+.1f} п.п., "
                f"95% ДИ [{100 * float(p['ci_low']):+.1f}, {100 * float(p['ci_high']):+.1f}]."
            )
    hot = {r["mode"]: r for r in summaries if r["benchmark"] == "hotpot" and r["budget"] == "medium"}
    if len(hot) == 3 and all(s["quality_n"] == "100" for s in hot.values()):
        lines.extend(
            [
                "",
                "На этой сотне B дал наибольшее число точных ответов. Все три интервала EM включают ноль. "
                "C стоил на 26,4% меньше A по usage Элизы и потребовал в среднем на 3 073 входных и выходных токена меньше "
                "на вопрос. 95% ДИ экономии — от 1 638 до 4 712 токенов. Это не доказывает равенство качества. "
                "Динамические тарифы, кэш и порядок запуска влияют на денежную оценку.",
                "",
                "### Где поиск и ответ расходятся",
                "",
            ]
        )
        for task, desc in [
            (
                "5abb2a5f5542996cc5e49fca",
                "B выполнил один поиск с глубиной 20 и нашёл один из двух документов. "
                "Только его краткий ответ совпал полностью. A и C показали оба документа, но A сократил название, C дал пояснение.",
            ),
            (
                "5adc0c2b55429947ff1738db",
                "Все три режима нашли оба документа. A и B дали развёрнутые пояснения. "
                "C за два поиска с top_k 5 вернул краткий ответ и получил EM 1. Происхождение вывода программы в C неизвестно.",
            ),
        ]:
            subset = [
                r
                for r in ended
                if r["benchmark"] == "hotpot" and r["task_id"] == task and r["budget"] == "medium"
            ]
            links = " · ".join(
                f"[{r['mode']}]({r['trace']})" for r in sorted(subset, key=lambda r: r["mode"])
            )
            lines.append(f"- **{task}**. {desc} {links}")
    lines.extend(
        [
            "",
            "## Видимость доказательств на среднем бюджете",
            "",
            "Показанный Recall усреднён только по траекториям с установленным происхождением всего вывода. "
            "Состав подвыборки в C отличается. По одному сравнению этих средних нельзя оценить потери в C.",
            "",
            "|Бенчмарк|Режим|Найдено|Показано|Известная видимость, N|Изменено настроек, доля операций|",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for s in summaries:
        if s["budget"] == "medium":
            lines.append(
                f"|{s['benchmark']}|{s['mode']}|{pct(s['recall'])}|{pct(s['shown_recall'])}|"
                f"{s['shown_recall_n']} / {s['recall_n']}|{pct(s['override_operation_fraction'])}|"
            )
    if len(ended) == 1140:
        lines.extend(["","## Выводы по полной серии", "",
            "При среднем бюджете BrowseComp-Plus дал почти одинаковый поисковый Recall у A и B. "
            "Разность B−A составила +0,5 п.п. при интервале от −5,9 до +6,8. C нашёл на 8,4 п.п. меньше, чем B. "
            "На TRuST A нашёл 35,7% доказательств, B — 25,7%, C — 22,7%. Из 272 исполненных поисков B "
            "90 использовали глубину свыше 25. Ещё 98 вызовов B отклонены по лимиту кандидатов. "
            "Установить причинную связь между глубиной и качеством по этим наблюдениям нельзя.",
            "",
            "В C происхождение всех наблюдений установлено для 21 из 50 попыток BrowseComp-Plus, 23 из 50 TRuST "
            "и 43 из 100 HotpotQA на среднем бюджете. В этих подвыборках доля уникальных документов, "
            "не попавших в контекст, составила 13,3%, 18,9% и 0,7% соответственно. "
            "Для произвольного вывода Python доля неизвестна.",
            "",
            "На малом бюджете B нашёл меньше размеченных документов, чем A, на всех трёх панелях. "
            "Это не означает снижение точности ответа. На HotpotQA при том же малом бюджете B дал "
            "23 точных ответа из 30 против 19 у A. Для статьи полезно разделить стоимость и качество ответа "
            "от способности собрать всю размеченную доказательную базу. Интервалы разведочные, без поправки на многократные сравнения.",
            "",
            "Из 20 ошибок основной серии 11 связаны с отсутствием финального ответа, 8 с пределом генерации и одна "
            "с тайм-аутами Элизы. На TRuST 817 в B при малом бюджете три запроса подряд превысили 45 с. "
            "Их цена неизвестна, поэтому групповые суммы для этой ячейки оставлены пустыми. "
            "Известные начисления за основную серию составили 1,301842 USD.",
            "",
            "В 521 переходе между запросами доля кэша снизилась не менее чем на 50 п.п. В 397 из них "
            "изменился хеш схемы при снятии инструментов на последнем ходу. В остальных 124 схема осталась прежней. "
            "Системный промпт не менялся, сжатия истории не было. Совпадение по времени не устанавливает причину.",
            "",
            "Покрытие ограничено локальными выборками. Отдельных повторов, другой модели, отключения отдельных параметров "
            "и подачи эталонных доказательств не было. Расширение ещё на 10 ID сразу на двух дорогих панелях "
            "требовало бы резерв 0,20 USD при остатке около 0,127 USD после резерва тайм-аутов. "
            "Выгрузка 660 попыток для изолированного судьи и 18 команд находятся в "
            "`runs/overnight/private/export-final/`. Повторный запуск агента для них не требуется."])
    lines.extend(
        [
            "",
            "## Что видно в пилоте BrowseComp-Plus",
            "",
            "На первых 10 ID среднего бюджета B менял параметры в 29 из 66 операций. В среднем B нашёл 48,1% размеченных документов, "
            "A — 40,9%, C — 33,8%. Интервал B−A включал ноль. В C было 39 операций против 74 у A, "
            "расход входных и выходных токенов на попытку уменьшился с 49 677 до 32 327. "
            "В четырёх траекториях C происхождение показанных документов удалось восстановить полностью. "
            "Остальные шесть нельзя считать ни пустой выдачей, ни полным показом. "
            "Ни один из 30 развёрнутых ответов не совпал целиком с эталоном. Выбрать лучший интерфейс по ответам пока нельзя.",
            "",
            "### Разбор отдельных ID среднего бюджета",
            "",
        ]
    )
    examples = {
        "645": "B нашёл и показал все доказательства, A нашёл 80%, показал 60%. C показал 80%.",
        "906": "В B найдено 43 документа, передано 24. После шести обрезок осталось 20% доказательств при 100% на стороне поиска. В C происхождение произвольного вывода неизвестно.",
        "1224": "C завершил эпизод сообщением о намерении искать. Ни одной операции не состоялось. A и B показали по 62,5% размеченных документов.",
    }
    for task, desc in examples.items():
        subset = [
            r
            for r in ended
            if r["benchmark"] == "browse" and r["task_id"] == task and r["budget"] == "medium"
        ]
        links = " · ".join(f"[{r['mode']}]({r['trace']})" for r in sorted(subset, key=lambda r: r["mode"]))
        lines.append(f"- **{task}**. {desc} {links}")
    lines.extend(
        [
            "",
            "## Поиск без агента",
            "",
            "BrowseComp-Plus, 747 отложенных вопросов. Порядок выдачи восстановлен по зафиксированному пулу. "
            "По Evidence Recall@10 Nemotron дал 18,75%, RRF — 17,60%, BM25 — 7,64%. "
            "После Qwen3-Reranker-0.6B на первых 25 чанках получили 21,59%, прирост относительно RRF 3,99 п.п. "
            "[3,21, 4,82]. Добор до 10 уникальных документов дал 0,78 п.п. [0,51, 1,09] относительно стандартного формата. "
            "В 31 вопросе улучшение, в 716 ничья. Изменение размера текста внутри найденного документа разметка не оценивает.",
            "",
            "|Панель|Профиль|N|Evidence Recall@10|nDCG@10|",
            "|---|---|---:|---:|---:|",
        ]
    )
    for name in run.PATHS:
        path = run.DATA / f"{name}-summary.csv"
        if path.exists():
            for s in read(path):
                if (
                    s["split"] == "evaluation"
                    and s["judgments"] == "evidence"
                    and s["profile"]
                    in ("bm25_10_10", "bm25_25_10", "default512", "nemotron", "rrf", "qwen25", "qwen100_full")
                ):
                    lines.append(
                        f"|{name}|{s['profile']}|{s['n']}|{pct(s['recall_10'])}|{pct(s['ndcg_10'])}|"
                    )
    lines.extend(
        [
            "",
            "## Контроль ресурсов и воспроизводимость",
            "",
            f"Всего по сохранённому usage, включая калибровку, проверки Элизы и неполные корпуса, "
            f"{info['requests']} запросов, {info['observed_usd']:.6f} USD. Попыток с неизвестной ценой — {info['unknown_cost']}. "
            f"Запросов без ответа — {info.get('unanswered', 0)}, резерв на них {info.get('reserve_usd', 0):.2f} USD, в начисления не включён. "
            "Расходы на локальный CPU и прежнее построение индексов в долларах неизвестны. Новых VM и GPU-заданий не создавали.",
            "",
            "Первая калибровка с reasoning дала 3 остановки из 6. После отключения reasoning для всех режимов "
            "получены 6 финальных сообщений. По 6 технических эпизодов TRuST и HotpotQA на неполных индексах "
            "хранятся отдельно в `runs/overnight/technical/`. Они исключены из таблиц. "
            "Источник HotpotQA — зеркало BEIR, идентичность оригинальному Stanford на уровне предложений не установлена. "
            "Supporting Facts и Joint недоступны. TRuST использует собственный BM25 вместо фиксированной цепочки организаторов.",
            "",
            "Состояние и ограничения описаны в [методике](docs/OVERNIGHT.md), "
            "[оценке поиска](docs/OVERNIGHT_RETRIEVAL.md), [оценке ответов](docs/OVERNIGHT_JUDGE.md) и "
            "[обзоре работ](docs/OVERNIGHT_RELATED.md).",
            "",
            "Код в `src/search_rl_env/overnight/`, расширения в `agent/sdk.py` и `agent/runner.py`, "
            "конфигурация в `configs/overnight.json`, версии в `configs/overnight-requirements.txt`, "
            "тесты в `tests/unit/test_overnight_*.py`. Изменён контракт в `docs/CONTRACTS.md`. "
            "Исходные локальные файлы сохранены, публикаций нет.",
            "",
            "[Итоги CSV](runs/overnight/matrix/report/summary.csv) · [Парные интервалы](runs/overnight/matrix/report/pairs.csv) · "
            "[Парето](runs/overnight/matrix/report/pareto.csv) · [Трассы JSONL](runs/overnight/matrix/traces.jsonl) · "
            "[Аудит](runs/overnight/matrix/audit.json) · [Тесты](runs/overnight/tests.log) · "
            "[Состояние очереди](runs/overnight/matrix/job.json) · [Лог](runs/overnight/queue.log)",
            "",
            "### Проверка статуса и продолжение",
            "",
            "Команда queue соблюдает денежный резерв и срок старта новых блоков. При достижении ограничений "
            "доступны пересчёт и анализ уже сохранённых ответов. [Первая матрица](runs/overnight/first10/report/summary.csv) "
            "содержит 270 попыток на одинаковых 10 ID каждого бенчмарка и трёх бюджетах. Сопоставимый [срез на 30 ID](runs/overnight/first30/report/summary.csv) содержит 810 попыток, из них 794 с финальным сообщением.",
            "",
            "```bash",
            ".venv/bin/python -m search_rl_env.overnight.matrix status",
            ".venv/bin/python -u -m search_rl_env.overnight.matrix queue --size 100 --execute --reduced",
            ".venv/bin/python -m search_rl_env.overnight.matrix collect",
            ".venv/bin/python -m search_rl_env.overnight.audit",
            ".venv/bin/python -m search_rl_env.overnight.morning",
            "```",
        ]
    )
    job = run.load(DEST / "job.json")
    tested = (ROOT / "tests.log").read_text().splitlines()[-1]
    verification = run.load(DEST / "audit.json")
    lines.extend(
        [
            "",
            "## Состояние проверки",
            "",
            f"Тесты — `{tested}`. Проверено {verification['checked']} траекторий, "
            f"расхождений в счётчиках, контекстах и хешах — {len(verification['failed'])}.",
            "",
            "В первом пилоте лексическое упоминание достаточно длинного эталона встретилось "
            "в 4 из 8 ответов A, в 2 из 8 у B и C. Упоминание само по себе не подтверждает правильность. "
            "[Диагностика](runs/overnight/matrix/diagnostic/summary.csv).",
        ]
    )
    if job.get("finished"):
        lines.append(
            f"Очередь закончила работу {job['finished']}. Активных платных заданий нет. Панелей в паузе — {len(job['blocked'])}."
        )
    else:
        args = job["args"]
        lines.append(
            f"Последняя запись очереди — PID {job['pid']}, {args['benchmark']} / {args['budget']}, "
            f"блок до {args['n']} вопросов. Статус проверяется по журналу и контрольным точкам."
        )
    lines.extend(
        [
            "",
            "## Ограничения выдачи",
            "",
            "В среднем пилоте TRuST режим B использовал глубину больше 25 в 26 из 49 поисков. "
            "После исчерпания общего бюджета кандидатов 34 вызова B и 18 вызовов C были отклонены. "
            "В A не было таких отказов, зато 28 вызовов после обрезки вернули пустой список. "
            "Сравнение фиксирует поведение моделей при выбранных ограничениях. Для вывода о причине "
            "разницы в качестве потребуется отдельная абляция.",
            "",
            "[График поведения](runs/overnight/matrix/report/behavior.svg) · "
            "[Таблица операций](runs/overnight/matrix/report/behavior.csv) · "
            "[Диагностика кэша](runs/overnight/matrix/report/calls.csv)",
            "",
            "## Графики",
            "",
        ]
    )
    for filename in ["pareto.csv", "recall_frontier.csv"]:
        plots = {}
        for pt in read(report / filename):
            plots.setdefault((pt["benchmark"], pt["axis"]), pt["chart"])
        for benchmark in sorted({k[0] for k in plots}):
            label = "EM" if filename == "pareto.csv" else "Recall"
            links = " · ".join(
                f"[{axis}]({report}/{file})" for (name, axis), file in plots.items() if name == benchmark
            )
            lines.append(f"- {benchmark}, {label} — {links}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    atomic(Path("MORNING_REPORT.md"), render())
