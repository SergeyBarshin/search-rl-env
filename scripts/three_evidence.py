"""Полнота первого поиска агента и последующих действий по сохранённым трассам."""
from collections import defaultdict
from pathlib import Path
import json
from statistics import mean

from compare_three import ARMS, ROOT, load_arm, save_csv
from search_rl_env.overnight import direct, run


def trace_metrics(name, row, labels, original):
    def norm(doc):
        return doc.partition('_')[0] if name=='trust' else doc
    def recall(ids):
        return len(labels.intersection(map(norm,ids)))/len(labels)
    t = json.loads(Path(row['trace']).read_text())['trace']
    searches = [op for op in t['events'] if op['kind']=='operation' and op['name']=='search_corpus']
    first = recall(r['document_id'] for r in searches[0]['rows']) if searches else 0
    final = recall(row['backend_ids'])
    direct_recall=recall(original)
    union_recall=recall(set(original).union(row['backend_ids']))
    question=json.loads(t['history'][1]['content'])['question']
    first_query=searches[0]['arguments']['query'] if searches else ''
    exact_question=bool(first_query and first_query.strip()==question.strip())
    assert abs(final-row['recall'])<1e-8 and first<=final
    return dict(first=first, final=final, original=direct_recall, union=union_recall,
                exact_question=int(exact_question), missing_original=int(union_recall>final), later=final-first, improved=int(final>first),
                known=int(row['shown_recall'] is not None), shown=row['shown_recall'],
                complete=int(final==1), wrong_full=int(final==1 and row['semantic']==0),
                searches=len(searches), empty_cuts=sum(bool(e.get('empty_after_cut')) for e in t['events']),
                correct=row['semantic'], error=row['error'], trace=row['trace'])


def main():
    data={a:load_arm(a) for a in ARMS}
    assert all(set(series)==set(data['bm25']) for series in data.values())
    records=[]
    details=defaultdict(dict)
    for name in ('browse','trust','hotpot'):
        labels=direct.labels(run.PATHS[name][1]/'qrel_evidence.txt',name)
        raw={arm:{str(r['task_id']):r['docs'] for r in map(json.loads,(ROOT/'direct'/name/arm/'rows.jsonl').read_text().splitlines())} for arm in ARMS}
        for k in sorted(data['bm25']):
            if k[0]!=name:
                continue
            for arm,series in data.items():
                m=trace_metrics(name,series[k],labels[k[3]],raw[arm][k[3]])
                records.append(dict(benchmark=name,arm=arm,mode=k[1],task_id=k[3],**m))
                details[k][arm]=m
    save_csv(ROOT/'evidence.csv',records)
    lines=['# Что дают следующие запросы агента','',
           'Каждая строка охватывает все три режима с одинаковым весом. Первый поиск — первая операция search_corpus, '
           'в том числе внутри Python. При отсутствии поиска полнота равна нулю. Последний столбец показывает '
           'число неверных ответов при полном наборе найденных документов. Принадлежность к документу '
           'не гарантирует, что найденный фрагмент содержит нужный факт или попал в контекст модели.',
           '', '| Корпус | Поиск | Попытки | Запросов в среднем | Recall первого поиска | Recall всех действий | Рост | Эпизоды с ростом | Ошибок при полном наборе |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name in ('browse','trust','hotpot'):
        for arm in ARMS:
            g=[r for r in records if r['benchmark']==name and r['arm']==arm]
            def avg(field):
                return mean(r[field] for r in g)
            lines.append(f'| {name} | {arm} | {len(g)} | {avg("searches"):.2f} | {100*avg("first"):.1f}% | '
                         f'{100*avg("final"):.1f}% | +{100*avg("later"):.1f} п.п. | {sum(r["improved"] for r in g)} | '
                         f'{sum(r["wrong_full"] for r in g)} / {sum(r["complete"] for r in g)} |')
    lines+=['','## Какие документы теряет агент','',
            'Сравниваем найденные в ходе эпизода ID с десятью документами по исходному вопросу. '
            'Последняя колонка объединяет два уже сохранённых набора вне эпизода. Это диагностика пропусков. '
            'В реальном запуске дополнительный запрос расходует ресурсы и может изменить дальнейшие действия.',
            '', '| Корпус | Поиск | Первый запрос дословно | Есть пропущенные доказательства из прямого поиска | Recall объединения |',
            '|---|---|---:|---:|---:|']
    for name in ('browse','trust','hotpot'):
        for arm in ARMS:
            g=[r for r in records if r['benchmark']==name and r['arm']==arm]
            lines.append(f'| {name} | {arm} | {sum(r["exact_question"] for r in g)} / {len(g)} | '
                         f'{sum(r["missing_original"] for r in g)} / {len(g)} | {100*mean(r["union"] for r in g):.1f}% |')
    lines+=['','## Расхождения между BM25 и полной системой','',
            'Берём первый по режиму и ID пример каждого заданного типа, где обе попытки дали ответ. '
            'Ссылки ведут к локальным трассам. Пары показывают наблюдаемое поведение. '
            'Формулировки запросов агента тоже менялись, поэтому это не изолированный эффект документа.','']
    for name in ('browse','trust','hotpot'):
        for label,check in [
            ('Выше полнота и появился верный ответ',lambda a,b:a['final']<b['final'] and a['correct']==0 and b['correct']==1),
            ('Выше полнота, оба ответа неверны',lambda a,b:a['final']<b['final'] and a['correct']==b['correct']==0),
            ('BM25 восполнил пропуск и ответил верно',lambda a,b:a['first']<b['first'] and a['final']>=b['final'] and a['correct']==1),
            ('Потерян верный ответ',lambda a,b:a['correct']==1 and b['correct']==0)]:
            for k,arms in details.items():
                a,b=arms['bm25'],arms['rerank']
                if k[0]==name and not a['error'] and not b['error'] and check(a,b):
                    lines.append(f'- {name} {k[1]} {k[3]}. {label}. '
                                 f'[BM25](../../{a["trace"]}) {a["first"]:.0%} → {a["final"]:.0%}, '
                                 f'[с реранкером](../../{b["trace"]}) {b["first"]:.0%} → {b["final"]:.0%}.')
                    break
    lines+=['','[Все попытки и доступность показанных документов](evidence.csv)']
    (ROOT/'EVIDENCE.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
