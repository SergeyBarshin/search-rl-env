"""Разложение времени эпизода на ожидание модели, поиск и прочие задержки."""
import argparse
import json
from pathlib import Path
from statistics import median

from compare_three import ROOT,save_csv


def summarize(arm):
    for name in ['browse','trust','hotpot']:
        items = []
        for f in (ROOT/arm/'agent'/name).glob('*/checkpoints/*.json'):
            record = json.loads(f.read_text())
            row,trace = record['row'],record['trace']
            if row['split'] != 'evaluation':
                continue
            model = sum(call['seconds'] for call in trace['calls'])
            remote = sum(call['elapsed_s'] for call in trace['remote_calls'])
            items.append(dict(task_id=row['task_id'],error=row['error'],latency=row['latency_s'],
                              llm=model,remote=remote,other=row['latency_s']-model-remote,
                              retries=sum(c['retry']>0 for c in trace['calls']),
                              calls=len(trace['calls']), operations=row['operations']))
        for selection in ['all','rollout_timeout','model_timeout','completed']:
            group = [r for r in items if selection=='all' or (r['error'] or 'completed')==selection]
            if not group:
                continue
            total = sum(r['latency'] for r in group)
            yield dict(arm=arm,benchmark=name,selection=selection,n=len(group),
                       llm_share=sum(r['llm'] for r in group)/total,remote_share=sum(r['remote'] for r in group)/total,
                       **{k:median(r[k] for r in group) for k in ('latency','llm','remote','other','calls','operations')},
                       retries=sum(r['retries'] for r in group))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arms',nargs='+')
    rows = [r for arm in parser.parse_args().arms for r in summarize(arm)]
    folder = ROOT/'server_comparison'
    folder.mkdir(exist_ok=True)
    save_csv(folder/'latency.csv',rows)
    for r in rows:
        print(r['arm'],r['benchmark'],r['selection'],r['n'],round(r['latency'],1),
              round(r['llm_share'],3),round(r['remote_share'],3),r['retries'])
