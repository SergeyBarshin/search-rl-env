"""Парная оценка правила дополнительного обращения к корпусу."""
from pathlib import Path
from statistics import mean

from compare_three import ROOT, load_arm, paired, save_csv
from search_rl_env.overnight import run
from search_rl_env.overnight.server_pair import ARMS

NAMES = {'browse': 'BrowseComp-Plus', 'trust': 'TRuST', 'hotpot': 'HotpotQA'}
DEST = ROOT / 'server_comparison'


def compare(arms=ARMS):
    free, follow = map(load_arm, arms)
    if set(free) != set(follow) or len(free) != 200:
        raise ValueError('Ожидалось 200 пар')
    rows, stats = [], []
    for key in sorted(free):
        a,b = free[key],follow[key]
        if key[1] != 'B' or None in (a['semantic'], b['semantic']):
            raise ValueError(key)
        case = dict(benchmark=key[0],task_id=key[3])
        initial = []
        for label, item in zip(arms, (a,b), strict=True):
            trace = run.load(Path(item['trace']))['trace']
            if label == 'server_plain':
                if any(e.get('origin')=='initial_search' for e in trace['events']):
                    raise ValueError('Автопоиск в контроле')
            else:
                op,tool = trace['events'][:2]
                if op['origin'] != 'initial_search' or op['error'] or not op['rows']:
                    raise ValueError(item['trace'])
                initial.append(tool['observation'])
            for metric in ('semantic','recall','shown_recall','status','llm_calls','trace','error'):
                case[f'{label}_{metric}'] = item[metric]
        if len(set(initial)) != 1:
            raise ValueError(f'Разная начальная выдача {key}')
        rows.append(case)
    for name in NAMES:
        keys = [k for k in free if k[0]==name]
        if len(keys) != (100 if name=='hotpot' else 50):
            raise ValueError(name)
        for subset in ('all','completed'):
            group = [k for k in keys if subset=='all' or free[k]['status']==follow[k]['status']=='completed']
            for metric in ('semantic','recall','shown_recall','llm_calls','operations','latency_s','cost','input_tokens'):
                valid = [k for k in group if None not in (free[k][metric], follow[k][metric])]
                if not valid:
                    continue
                x,y = ({k:arm[k] for k in valid} for arm in (free,follow))
                stats.append(dict(benchmark=name,subset=subset,metric=metric,
                                  free=mean(r[metric] for r in x.values()),follow=mean(r[metric] for r in y.values()),
                                  **paired(x,y,metric)))
    return rows,stats


def main():
    rows,stats = compare()
    DEST.mkdir(exist_ok=True)
    save_csv(DEST/'paired.csv',stats)
    save_csv(DEST/'cases.csv',rows)
    lines = ['# Дополнительная проверка перед ответом', '',
             'Слева агент вправе ответить сразу, справа требуется ещё один вызов инструмента с непустым текстом. '
             'Все 200 пар получили идентичную стартовую выдачу. Общий промпт и бюджет medium, режим B, один повтор. '
             'В основной оценке за ошибку начисляется ноль. Судья Qwen3-32B для Browse и TRuST, Answer EM для HotpotQA. '
             '95% интервалы получены парным бутстрэпом по вопросам, 4000 повторов без поправки на множественные сравнения.',
             '', '| Корпус | Качество | Δ, п.п. [95% ДИ] | Recall | Вызовы модели | Ошибки |',
             '|---|---:|---:|---:|---:|---:|']
    details = []
    for name,title in NAMES.items():
        group = [r for r in rows if r['benchmark']==name]
        def stat(metric,subset='all'):
            return next(s for s in stats if (s['benchmark'],s['metric'],s['subset'])==(name,metric,subset))
        q,rec,calls = stat('semantic'),stat('recall'),stat('llm_calls')
        e = [sum(r[f'{arm}_status']=='error' for r in group) for arm in ARMS]
        lines.append(f'| {title} | {q["free"]:.1%} → {q["follow"]:.1%} | '
                     f'{100*q["delta"]:+.1f} [{100*q["low"]:+.1f}, {100*q["high"]:+.1f}] | '
                     f'{rec["free"]:.1%} → {rec["follow"]:.1%} | {calls["free"]:.2f} → {calls["follow"]:.2f} | {e[0]} → {e[1]} |')
        valid = stat('semantic','completed')
        wins = sum(r['server_free_semantic']<r['server_follow_semantic'] for r in group)
        losses = sum(r['server_free_semantic']>r['server_follow_semantic'] for r in group)
        early = sum(r['server_free_llm_calls']==1 and r['server_free_status']=='completed' for r in group)
        details.append(f'| {title} | {wins} | {losses} | {early}/{len(group)} | {valid["n"]} | '
                       f'{valid["free"]:.1%} → {valid["follow"]:.1%} |')
    lines += ['', '| Корпус | Приобретено | Потеряно | Сразу в свободном режиме | Два ответа | Качество на них |',
              '|---|---:|---:|---:|---:|---:|', *details, '',
              'Срез с двумя ответами может смещать оценку в пользу более простых вопросов. '
              'Измеряем правило вместе с напоминанием и расходом хода. Кэш результатов влияет на время.',
              '', '[Парные интервалы](paired.csv) · [Трассы по вопросам](cases.csv)']
    (DEST/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
