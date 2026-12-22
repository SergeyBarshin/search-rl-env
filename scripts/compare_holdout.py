"""Замороженное сравнение полнотекстового и гибридного поиска."""
from pathlib import Path
from random import Random
from statistics import mean

from compare_three import ROOT,load_arm,save_csv
from search_rl_env.overnight import run
from search_rl_env.overnight.holdout import ARMS,OLD,panel

DEST = ROOT/'holdout_comparison'


def interval(groups, repeats=10000):
    rng = Random(42)
    values = []
    for _ in range(repeats):
        draws = [sum(rng.choices(group,k=len(group)))/len(group) for group in groups]
        values.append(sum(draws)/len(draws))
    values.sort()
    return values[int(.025*repeats)], values[int(.975*repeats)]


def collect():
    arms = [load_arm(arm) for arm in ARMS]
    expected = {(name,q) for name in OLD for q in panel(name)[1]}
    if (set(arms[0])!=set(arms[1]) or len(arms[0])!=len(expected)
            or {(k[0], k[3]) for k in arms[0]}!=expected):
        raise ValueError('Нарушена парность')
    rows = []
    for k in sorted(arms[0]):
        if k[1]!='B' or k[-1]!=0:
            raise ValueError(k)
        row = dict(benchmark=k[0],task_id=k[3])
        for label,arm in zip(ARMS,arms,strict=True):
            r = arm[k]
            if r['semantic'] is None:
                raise ValueError('Неполная оценка')
            trace = run.load(Path(r['trace']))['trace']
            op = trace['events'][0]
            if op.get('origin')!='initial_search':
                raise ValueError(r['trace'])
            first = run.recall(run.PATHS[k[0]][1]/'qrel_evidence.txt',k[3],
                               [h['document_id'] for h in op['rows']])
            row[label+'_first'] = first
            row[label+'_first_error'] = op['error']
            for metric in ('semantic','recall','shown_recall','status','llm_calls','latency_s','cost','trace','error'):
                row[label+'_'+metric] = r[metric]
        rows.append(row)
    return rows


def metrics(rows):
    for name in [*OLD,'overall']:
        for metric in ('semantic','first','recall','shown_recall','llm_calls','latency_s','cost'):
            groups = []
            for corpus in (OLD if name=='overall' else [name]):
                pairs = [tuple(row[a+'_'+metric] for a in ARMS) for row in rows if row['benchmark']==corpus]
                groups.append([(a,b) for a,b in pairs if a is not None and b is not None])
            if not all(groups):
                continue
            x,y = [mean(mean(t[i] for t in group) for group in groups) for i in range(2)]
            record = dict(benchmark=name,metric=metric,n=sum(map(len,groups)),
                          bm25=x,rerank=y,delta=y-x,low=None,high=None)
            if metric=='semantic':
                record['low'],record['high'] = interval([[b-a for a,b in group] for group in groups])
            yield record


def main():
    rows = collect()
    stats = list(metrics(rows))
    DEST.mkdir(exist_ok=True)
    save_csv(DEST/'paired.csv',stats)
    save_csv(DEST/'cases.csv',rows)
    lines = ['# Перенос на новые вопросы', '',
             'Слева BM25, справа BM25 + Nemotron + RRF + Qwen3-Reranker-0.6B. '
             'Стартовый поиск по вопросу включён у обоих. Ошибка даёт ноль. '
             'Судья Qwen3-32B на TRuST, Answer EM на HotpotQA. '
             'Основная оценка взвешивает корпуса поровну. 95% интервалы получены парным бутстрэпом внутри корпусов, 10 000 повторов.',
             '', '| Корпус | Ответы | Δ п.п. [95% ДИ] | Первичный Recall | Итоговый Recall | Видимый Recall | Вызовы модели | Ошибки |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,title in [('overall','Оба корпуса'),('trust','TRuST'),('hotpot','HotpotQA')]:
        group = [r for r in rows if name=='overall' or r['benchmark']==name]
        by = {s['metric']:s for s in stats if s['benchmark']==name}
        q = by['semantic']
        cells = [title,f'{q["bm25"]:.1%} → {q["rerank"]:.1%}',
                 f'{100*q["delta"]:+.1f} [{100*q["low"]:+.1f}, {100*q["high"]:+.1f}]']
        for field in ('first','recall','shown_recall','llm_calls'):
            fmt = '.2f' if field=='llm_calls' else '.1%'
            cells.append(' → '.join(format(by[field][a],fmt) for a in ('bm25','rerank')))
        cells.append(' → '.join(str(sum(r[arm+'_status']=='error' for r in group)) for arm in ARMS))
        lines.append('| '+' | '.join(cells)+' |')
    lines += ['', 'Первичный Recall учитывает документы первой выдачи до усечения. Итоговый учитывает все найденные документы, видимый — только показанные модели. '
              'Отдельные корпуса и дополнительные показатели служат для описания эффекта.',
              '', '[Парные оценки](paired.csv) · [Случаи и трассы](cases.csv)']
    (DEST/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
