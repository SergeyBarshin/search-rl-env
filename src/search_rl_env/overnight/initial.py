"""Парная проверка стартового поиска для B на полной системе и панели medium."""
import argparse
import csv
import fcntl
from pathlib import Path
from types import SimpleNamespace

from . import audit, replay, run, three

ARM = "initial"
ROOT = three.ROOT / ARM


def prepare(name, smoke, cfg):
    n = 1 if smoke else 100 if name == 'hotpot' else 50
    args = SimpleNamespace(benchmark=name, stage='smoke' if smoke else 'full', budget='medium',
                           n=n, repeat=0)
    stem = f'{args.stage}-{n}-r0'
    source, = (three.ROOT / 'rerank/agent' / name).glob(f'*/{stem}/manifest.json')
    baseline = run.load(source)
    ref = baseline['protocol']
    backend = three.make_backend(name, 'rerank')
    spec = run.protocol(name, cfg, backend, cfg['budgets']['medium'])
    queries = run.PATHS[name][1] / 'queries.tsv'
    spec.update(questions_sha256=three.sha(queries), split_sha256=three.sha(run.DATA / f'{name}.json'))
    for key in ('index','defaults','answer_format','questions_sha256','split_sha256','limits','schemas','model',
                'temperature','feedback','seed','max_step_tokens','reasoning_effort','timeout','compaction'):
        if spec[key] != ref[key]:
            raise ValueError(f'Отличие от контроля в {key}')
    if ref['prompt'] != run.SEARCH_PROMPT or spec['prompt'] != run.INITIAL_PROMPT:
        raise ValueError('Неожиданный промпт')
    for key in ('model_seed','repetition_guard','retry_empty_first_turn','token_estimator','revision'):
        spec[key] = ref[key]
    for path in (Path(__file__), Path(three.__file__), Path(__file__).with_name('hybrid_backend.py'),
                 Path('scripts/gcp/three_worker.py'), Path('src/search_rl_env/agent/repetition.py')):
        if path.name in ('hybrid_backend.py','three_worker.py') and three.sha(path) != ref['code'][str(path)]:
            raise ValueError('Изменился поиск')
        spec['code'][str(path)] = three.sha(path)
    spec.update(arm=ARM, baseline=run.digest(ref), control_arm='rerank', selection=['B'])
    rows = [r for r in run.plan(args,cfg,spec) if r['mode']=='B']
    if [r['task_id'] for r in rows] != [r['task_id'] for r in baseline['rows'] if r['mode']=='B']:
        raise ValueError('Нарушена парность')
    folder = ROOT / 'agent' / name / run.digest(spec)[:16]
    base = folder / stem
    for existing in folder.parent.glob('*/*/manifest.json'):
        if run.load(existing)['protocol'] != spec:
            raise ValueError('Смешение протоколов')
    run.write(base / 'manifest.json',dict(protocol=spec,rows=rows))
    with queries.open() as stream:
        questions = dict(csv.reader(stream, delimiter='\t'))
    jobs = []
    for row in rows:
        path = folder / 'checkpoints' / (run.digest(row)+'.json')
        row['trace'] = str(path)
        if path.exists():
            result = run.load(path)
            if audit.validate(result,spec):
                raise ValueError(path)
            row.update(result['row'])
            run.score(row)
        else:
            if path.with_suffix('.claim').exists():
                raise RuntimeError(f'Прерванный вызов {path}')
            jobs.append((backend,spec,row,questions[row['task_id']],base,rows))
    run.write(base / 'rows.jsonl','\n'.join(map(run.encode,rows)))
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark',choices=run.PATHS)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--workers',type=int,choices=range(1,13))
    args = parser.parse_args()
    cfg = dict(run.load(replay.CONF),initial_search=True)
    ROOT.mkdir(parents=True,exist_ok=True)
    with (three.ROOT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        for manifest in ROOT.glob('agent/*/*/*/manifest.json'):
            if run.load(manifest)['protocol']['code'][str(Path(__file__))] != three.sha(Path(__file__)):
                raise ValueError('Изменился код запуска. Сохраните прежнюю серию отдельно.')
        # Длинные исходные запросы Browse могут превысить тайм-аут FTS при одновременном старте.
        workers = args.workers or (2 if args.benchmark in (None, 'browse') else 5)
        jobs = []
        for name in ([args.benchmark] if args.benchmark else run.PATHS):
            jobs.extend(prepare(name,args.smoke,cfg))
        print('Осталось',len(jobs),flush=True)
        if args.execute and jobs:
            three.execute(jobs,cfg,workers)
        three.collect(ARM)


if __name__ == '__main__':
    main()
