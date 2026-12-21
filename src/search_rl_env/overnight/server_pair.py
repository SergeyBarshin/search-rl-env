"""Проверка обязательного дополнительного действия после автопоиска на сервере."""
import argparse
import csv
import fcntl
import subprocess
from pathlib import Path
from types import SimpleNamespace

from . import audit, replay, run, three

ARMS = ("server_free", "server_follow")
PROMPT = run.INITIAL_PROMPT.replace(" Answer directly if sufficient, otherwise use the available tools.", "")


def verify_parity(job, name):
    report = three.ROOT / "parity" / job / f"{name}.json"
    record = run.load(report) if report.is_file() else {}
    if (record.get("passed") is not True or record.get("job") != job or record.get("benchmark") != name
            or record.get("code_sha256") != three.sha(Path(__file__).with_name("full_remote.py"))
            or record.get("input_sha256") != three.sha(three.MANIFESTS[name])):
        raise ValueError(f"Нет подтверждения эквивалентности поиска {job} {name}")
    return three.sha(report)


def prepare(name, smoke, cfg, arm, backend, job, parity):
    n = 1 if smoke else 100 if name == 'hotpot' else 50
    args = SimpleNamespace(benchmark=name, stage='smoke' if smoke else 'full', budget='medium',
                           n=n, repeat=0)
    stem = f'{args.stage}-{n}-r0'
    source, = (three.ROOT / 'rerank/agent' / name).glob(f'*/{stem}/manifest.json')
    baseline = run.load(source)
    ref = baseline['protocol']
    spec = run.protocol(name, cfg, backend, cfg['budgets']['medium'])
    queries = run.PATHS[name][1] / 'queries.tsv'
    spec.update(questions_sha256=three.sha(queries), split_sha256=three.sha(run.DATA / f'{name}.json'))
    for key in ('index','defaults','answer_format','questions_sha256','split_sha256','limits','schemas','model',
                'temperature','feedback','seed','max_step_tokens','reasoning_effort','timeout','compaction'):
        if spec[key] != ref[key]:
            raise ValueError(f'Отличие от контроля в {key}')
    if ref['prompt'] != run.SEARCH_PROMPT or spec['prompt'] != run.INITIAL_PROMPT:
        raise ValueError('Неожиданный промпт')
    for key in ('model_seed','repetition_guard','retry_empty_first_turn','token_estimator'):
        spec[key] = ref[key]
    for path in (Path(__file__), Path(three.__file__), Path(__file__).with_name('full_remote.py'),
                 Path('scripts/gcp/full_bm25.cpp'), Path('scripts/gcp/full_worker.py'), Path('src/search_rl_env/agent/repetition.py')):
        spec['code'][str(path)] = three.sha(path)
    spec.update(arm=arm, baseline=run.digest(ref), control_arm='server_free', selection=['B'],
                job=job, parity_sha256=parity, require_followup=arm=='server_follow', prompt=PROMPT, prompt_hash=run.digest(PROMPT),
                revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip())
    rows = [r for r in run.plan(args,cfg,spec) if r['mode']=='B']
    if [r['task_id'] for r in rows] != [r['task_id'] for r in baseline['rows'] if r['mode']=='B']:
        raise ValueError('Нарушена парность')
    folder = three.ROOT / arm / 'agent' / name / run.digest(spec)[:16]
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


def paired_jobs(name, smoke, cfg):
    from .full_remote import make_backend

    job = (three.ROOT / 'active').read_text().strip()
    parity = verify_parity(job, name)
    backend = make_backend(name)
    pending = {}
    for arm in ARMS:
        for item in prepare(name, smoke, cfg, arm, backend, job, parity):
            pending.setdefault(item[2]['task_id'], []).append(item)
    # Меняем порядок первого участника пары для соседних вопросов.
    return [item for i, pair in enumerate(pending.values()) for item in pair[::1 if i%2 == 0 else -1]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=run.PATHS)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--workers', type=int, default=8, choices=range(1,13))
    args = parser.parse_args()
    cfg = dict(run.load(replay.CONF), initial_search=True)
    with (three.ROOT / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = []
        for name in ([args.benchmark] if args.benchmark else run.PATHS):
            jobs.extend(paired_jobs(name, args.smoke, cfg))
        print('Осталось', len(jobs), flush=True)
        if args.execute and jobs:
            three.execute(jobs, cfg, args.workers)
        for arm in ARMS:
            three.collect(arm)


if __name__ == '__main__':
    main()
