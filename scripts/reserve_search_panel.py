"""Резервирование заданий по идентификаторам до запуска сравнения."""
import hashlib
import json
from pathlib import Path

from search_rl_env.overnight import run

ROOT = Path('runs/three')
SEED = 'search-contrast-20261222-v1'


def panel(name):
    split = run.load(run.DATA/f'{name}.json')
    evaluation = list(map(str,split['evaluation']))
    ids = set(evaluation)
    if len(ids)!=len(evaluation) or ids.intersection(map(str,split['calibration'])):
        raise ValueError('Пересечение или повтор заданий')
    used = set(evaluation[:100])
    for path in run.DATA.glob(name+'*.trec'):
        with path.open() as stream:
            used.update(line.split()[0] for line in stream if line.strip())
    for directory in [*Path('runs').glob('overnight*'), *ROOT.glob('*')]:
        if directory.name in ('held_bm25','held_rerank'):
            continue
        for path in directory.glob(f'agent/{name}/*/*/rows.jsonl'):
            with path.open() as stream:
                used.update(str(json.loads(line)['task_id']) for line in stream if line.strip())
    for path in (ROOT/'direct'/name).glob('*/manifest.json'):
        used.update(map(str,run.load(path)['tasks']))
    pool = ids-used
    if len(pool)<100:
        raise ValueError('Недостаточно свободных ID')
    def key(task):
        return hashlib.sha256(f'{SEED}/{name}/{task}'.encode()).digest(), task
    print(name,len(ids),len(ids & used),len(pool))
    return sorted(pool,key=key)[:100]


if __name__ == '__main__':
    dest = ROOT/'reserved.json'
    selection = {name:panel(name) for name in ('trust','hotpot')}
    if dest.exists() and run.load(dest)!=selection:
        raise ValueError('Состав изменился после резервирования')
    if not dest.exists():
        run.write(dest,selection)
    print(hashlib.sha256(dest.read_bytes()).hexdigest())
