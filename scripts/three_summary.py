"""Среднее по трём режимам с парным бутстрэпом по вопросам."""
from collections import defaultdict, Counter
import csv
import json
from statistics import mean

from compare_three import ARMS, ROOT, load_arm, save_csv, paired
from search_rl_env.overnight import semantic


def aggregate(data):
    common = set.intersection(*(set(d) for d in data.values()))
    groups = defaultdict(list)
    for k in sorted(common):
        if all(d[k]['semantic'] is not None for d in data.values()):
            groups[k[0], k[3]].append(k)
    cells = defaultdict(dict)
    for (name, task), keys in groups.items():
        if sorted(k[1] for k in keys) != ['A','B','C']:
            continue
        for arm,d in data.items():
            cells[name,arm][task] = {
                metric:mean(d[k][metric] for k in keys) for metric in ('semantic','recall','quality')
            }
    result = []
    for name in sorted({k[0] for k in cells}):
        for metric in ('semantic','recall','quality'):
            for a,b in [('bm25','hybrid'),('hybrid','rerank'),('bm25','rerank')]:
                x,y = cells[name,a],cells[name,b]
                row = dict(benchmark=name,metric=metric,old=a,new=b,
                           old_mean=mean(v[metric] for v in x.values()),new_mean=mean(v[metric] for v in y.values()))
                result.append({**row, **paired(x,y,metric)})
    return result


def main():
    data = {a:load_arm(a) for a in ARMS}
    result = aggregate(data)
    save_csv(ROOT/'question_pairs.csv',result)
    direct = list(csv.DictReader((ROOT/'direct/summary.csv').open()))
    costs = {arm:json.loads((ROOT/arm/'matrix/accounting.json').read_text()) for arm in ARMS[1:]}
    judge = semantic.accounting()
    observed = sum(c['observed_usd'] for c in costs.values())+judge['observed_usd']
    unknown = sum(c['unanswered']+c['unpriced'] for c in costs.values())+judge['unpriced']
    (ROOT/'expense.json').write_text(json.dumps(dict(rollouts=costs,judge=judge,observed_usd=observed,
        unpriced_attempts=unknown),indent=2))
    names = dict(browse='BrowseComp-Plus',trust='TRuST',hotpot='HotpotQA')
    lines = ['# BM25, гибридный поиск и реранкер', '',
             'Попыток на среднем бюджете в порядке BM25, гибрид, гибрид с реранкером — '
             + ' / '.join(str(len(d)) for d in data.values())+'. Используется исходная матрица BM25 v4. '
             'Все новые ответы получены в независимых эпизодах без памяти.',
             '', '## Ответы агента', '',
             'На каждом вопросе сначала усредняем три режима A/B/C, затем считаем среднее по вопросам. '
             'Требуем все девять оценок на вопрос. Ошибки агента дают ноль. '
             'На BrowseComp-Plus и TRuST используем судью Qwen3-32B, на HotpotQA точное совпадение ответа. '
             'В последнем столбце разница между полной системой и BM25 с 95%-м интервалом. '
             'Парный бутстрэп по вопросам, 4000 повторов, без поправки на множественные сравнения.',
             '', '| Корпус | Вопросов | BM25 | + Nemotron | + реранкер | Δ, п.п. [95% ДИ] |',
             '|---|---:|---:|---:|---:|---:|']
    for name,title in names.items():
        rows = [r for r in result if r['metric']=='semantic' and r['benchmark']==name]
        if len(rows) == 3:
            h,rr,full=rows
            lines.append(f'| {title} | {full["n"]} | {100*h["old_mean"]:.1f}% | {100*h["new_mean"]:.1f}% | '
                         f'{100*rr["new_mean"]:.1f}% | {100*full["delta"]:+.1f} [{100*full["low"]:+.1f}, {100*full["high"]:+.1f}] |')
    lines+=['','[Все режимы и затраты](comparison/REPORT.md) · [Чувствительность к ошибкам](comparison/SENSITIVITY.md) · '
            '[Парные интервалы по вопросам](question_pairs.csv)', '', '![Ответы по режимам](comparison/accuracy.svg)',
            '', '## Прямой поиск', '', 'Recall@10 по размеченным документам для одного запроса с исходным вопросом.',
            '', '| Корпус | Вопросов | BM25 | + Nemotron | + реранкер |', '|---|---:|---:|---:|---:|']
    for name,title in names.items():
        group={r['arm']:r for r in direct if r['benchmark']==name and r['labels']=='evidence'}
        if len(group)==3:
            vals=' | '.join(f"{100*float(group[a]['recall_10']):.1f}%" for a in ARMS)
            lines.append(f'| {title} | {group["bm25"]["n"]} | {vals} |')
    lines+=['','[Hit@10, MRR, nDCG и интервалы](direct/REPORT.md) · [Этапы поиска и примеры из трасс](EVIDENCE.md)', '',
            '## Метод и ограничения', '',
            'Агент Qwen4-35B-A3B через Eliza. Одинаковый промпт, temperature 0,6, reasoning low, '
            'без дополнительного ограничения выходных токенов. A использует фиксированные параметры, '
            'B меняет параметры вызова, C программирует поиск в Monty. На эпизод до 7 ходов, 8 операций, '
            '4 чтений, 200 запрошенных кандидатов и 30 000 символов JSON.',
            '', 'В гибриде берём по 100 фрагментов SQLite BM25 и Nemotron-3-Embed-1B-NVFP4, '
            'объединяем по RRF с константой 60. В третьем варианте Qwen3-Reranker-0.6B пересортировывает '
            'первые min(25, candidates) фрагментов. По умолчанию выдаются до 10 уникальных документов. '
            'Глубина поиска внутри двух каналов превышает число кандидатов после объединения. '
            'Бюджет действий соответствует тому, что запрашивает агент, вычислительные затраты различаются.',
            '', 'Для плотного поиска использовано точное скалярное произведение float32 по полным матрицам '
            'в облаке. Локальные FAISS-индексы собраны из тех же блоков. Результаты отдельных запросов '
            'кэшируются по содержимому. Время включает GCS и конкуренцию за SQLite, конфигурации '
            'запускались в разные часы. Задержки нельзя напрямую переносить на производственный сервис.',
            '', f'Известная стоимость новых вызовов Eliza с калибровкой и судейством составляет ${observed:.5f}. '
            f'Попыток без цены — {unknown}. Повторное использование сохранённых ответов BM25 исключает '
            'повторную оплату за эти эпизоды. Счёт GCP в сумму не включён.',
            '', '[Разбивка расходов](expense.json) · [Аудит гибрида](hybrid/matrix/audit.json) · '
            '[Аудит с реранкером](rerank/matrix/audit.json)']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
