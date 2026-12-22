"""Возобновить неполную серию после замены сервера, сохранив протокол и журнал смены узла."""
import argparse
import csv
import fcntl
import subprocess
from pathlib import Path

from search_rl_env.overnight import audit,full_remote,replay,run,server_pair,three


def resume(name,arm,job,backend,parity,cfg):
    source, = (three.ROOT/arm/'agent'/name).glob('*/full-*-r0/manifest.json')
    spec = run.load(source)['protocol']
    prompt = server_pair.START_PROMPT
    if (spec['prompt']!=prompt or spec['arm']!=arm or spec['index']!=backend.manifest or
            bool(spec.get('initial_search'))!=(arm=='server_auto') or spec['timeout']!=300
            or spec['request_timeout_s']!=cfg['request_timeout_s'] or
            spec['config']!=run.digest(dict(cfg,initial_search=arm=='server_auto'))):
        raise ValueError('Изменились условия')
    code = {}
    for key,expected in spec['code'].items():
        code[key] = three.sha(Path(key))
        if code[key]!=expected and Path(key).name not in ('full_remote.py','three.py','full_worker.py'):
            raise ValueError(key)
    path = run.PATHS[name][1]/'queries.tsv'
    if three.sha(path)!=spec['questions_sha256'] or three.sha(run.DATA/f'{name}.json')!=spec['split_sha256']:
        raise ValueError('Другие вопросы')
    with path.open() as stream:
        questions = dict(csv.reader(stream,delimiter='\t'))
    rows = run.load(source)['rows']
    pending = {}
    for row in rows:
        checkpoint = source.parent.parent/'checkpoints'/(run.digest(row)+'.json')
        row['trace'] = str(checkpoint)
        if checkpoint.is_file():
            saved = run.load(checkpoint)
            if audit.validate(saved,spec) or saved['row']['task_id']!=row['task_id']:
                raise ValueError(checkpoint)
            row.update(saved['row'])
            run.score(row)
        elif checkpoint.with_suffix('.claim').exists():
            raise ValueError('Неясен статус попытки')
        else:
            q = row['task_id']
            pending[q] = backend,spec,row,questions[q],source.parent,rows
    if pending:
        changes = dict(previous_job=spec['job'],job=job,protocol=run.digest(spec),code=code,
                       parity_sha256=parity,task_ids=list(pending),
                       revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
        run.write(source.parent/('resume-'+run.digest(changes)[:16]+'.json'),changes)
    run.write(source.parent/'rows.jsonl','\n'.join(map(run.encode,rows)))
    return pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark',choices=run.PATHS,required=True)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    with (three.ROOT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        name = args.benchmark
        job = (three.ROOT/'active').read_text().strip()
        cfg = dict(run.load(replay.CONF),initial_search=True,request_timeout_s=90)
        parity = server_pair.verify_parity(job,name)
        backend = full_remote.make_backend(name)
        arms = server_pair.START_ARMS
        pending = {arm:resume(name,arm,job,backend,parity,cfg) for arm in arms}
        order = run.load(run.DATA/f'{name}.json')['evaluation']
        jobs = [pending[arm][q] for i,q in enumerate(order)
                for arm in (arms if i%2==0 else arms[::-1]) if q in pending[arm]]
        print('Осталось',len(jobs),flush=True)
        if args.execute and jobs:
            three.execute(jobs,cfg,8)
        for arm in arms:
            three.collect(arm)


if __name__=='__main__':
    main()
