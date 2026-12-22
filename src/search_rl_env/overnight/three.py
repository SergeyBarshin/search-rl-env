"""Парный запуск hybrid и rerank на фиксированных вопросах BM25 v4."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
from urllib.parse import urlparse

from google.cloud import storage
from google.api_core.exceptions import NotFound, PreconditionFailed

from . import audit, matrix, replay, run
from .hybrid_backend import HybridBackend

ROOT = Path('runs/three')
PROFILES = Path('configs/backend/browsecomp-qwen06b-depth25.json')
MANIFESTS = dict(browse=Path('runs/agent-search/browsecomp-full-g4-nvfp4/input.json'),
                 trust=Path('runs/nemotron-dec21/trust.json'),hotpot=Path('runs/nemotron-dec21/hotpot.json'))
ARMS = ('hybrid','rerank')
_STATE = threading.local()


class Unavailable(Exception):
    pass


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Remote:
    def __init__(self,name):
        self.name = name
        self.bucket = storage.Client(project='os-jev-ru').bucket('os-jev-ru-search-checkpoints')
        self.prefix = 'three/'+(ROOT/'active').read_text().strip()
        self.digest = sha(MANIFESTS[name])
        self.ready = self.bucket.blob(self.prefix+'/ready/'+name)

    def verify(self):
        try:
            if self.ready.download_as_text() != self.digest:
                raise ValueError('Манифест GPU не совпадает с локальным')
        except NotFound:
            raise Unavailable(self.name) from None

    def request(self,kind,query,docs=None):
        data = run.encode(dict(name=self.name,kind=kind,query=query,docs=docs)).encode()
        key = hashlib.sha256(data).hexdigest()
        out = self.bucket.blob(self.prefix+'/out/'+key)
        path = ROOT/'cache'/self.prefix.split('/')[-1]/(key+'.json')
        start = time.monotonic()
        cached = path.exists()
        if cached:
            response = run.load(path)
        else:
            try:
                self.bucket.blob(self.prefix+'/in/'+key).upload_from_string(
                    gzip.compress(data,mtime=0),if_generation_match=0,timeout=12)
            except PreconditionFailed:
                pass
            while time.monotonic()-start < 45:
                time.sleep(.15)
                try:
                    response = json.loads(out.download_as_bytes(timeout=10))
                    break
                except NotFound:
                    pass
            else:
                raise Unavailable("Не получен ответ GPU")
            if 'error' in response:
                raise Unavailable(response['error'])
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp = path.with_suffix(f'.{os.getpid()}.{threading.get_ident()}.tmp')
            tmp.write_text(run.encode(response))
            tmp.replace(path)
        if hasattr(_STATE,'requests'):
            _STATE.requests.append(dict(kind=kind, key=key, cache=cached,
                compute_s=0 if cached else response["seconds"], elapsed_s=time.monotonic()-start,
                job=self.prefix))
        return response['result']

    def call(self,*args):
        try:
            return self.request(*args)
        except Exception as exc:
            _STATE.failure = type(exc).__name__ + ' ' + str(exc)[:65]
            raise


def make_backend(name,arm):
    path = run.PATHS[name][0]
    if arm == 'bm25':
        return run.Backend(path)
    if arm not in ARMS:
        raise ValueError(arm)
    api = Remote(name)
    api.verify()
    m = run.load(MANIFESTS[name])
    profile = run.load(PROFILES)
    encoder = {k:v for k,v in profile['encoder'].items() if k != 'url'}
    reranker = {k:v for k,v in profile['reranker'].items() if k != 'url'}
    index = dict(corpus_id=m['corpus']['corpus_id'],corpus_revision=m['corpus']['corpus_revision'],
                 bm25_sha256=m['snapshot_sha256'],documents=m['corpus']['chunks'],encoder=encoder,
                 input_sha256=api.digest, retrieval='exact-float32-ip',profile='nvfp4-vllm025-b8-s128-v1')
    return HybridBackend(path,mode=arm,remote_manifest=index,encoder_manifest=encoder,
        remote_dense=lambda q:api.call('dense',q),rank=lambda q,ds:api.call('rank',q,ds),
        reranker_manifest=reranker)


def prepare(name,arm,smoke,cfg):
    backend = make_backend(name,arm)
    args = SimpleNamespace(benchmark=name,stage='smoke' if smoke else 'full',budget='medium',
                           n=1 if smoke else 100 if name=='hotpot' else 50,repeat=0)
    base = next((replay.ROOT/'agent'/name).glob(f'*/full-{100 if name=="hotpot" else 50}-r0/manifest.json'))
    baseline = run.load(base)
    ref = baseline['protocol']
    spec = run.protocol(name,cfg,backend,cfg['budgets']['medium'])
    queries = run.PATHS[name][1]/'queries.tsv'
    spec.update(questions_sha256=sha(queries),split_sha256=sha(run.DATA/f'{name}.json'))
    for k in ('prompt_hash','answer_format','questions_sha256','split_sha256','limits','schemas','model',
              'temperature','feedback','seed','max_step_tokens','reasoning_effort','timeout','defaults'):
        if spec[k] != ref[k]:
            raise ValueError('Отличие от v4: '+k)
    for k in ('index_revision','corpus_id','corpus_revision','chunks'):
        if spec['index'][k] != ref['index'][k]:
            raise ValueError('Индекс отличается: '+k)
    for p,h in ref['code'].items():
        if sha(Path(p)) != h:
            raise ValueError('Изменился исходный харнесс: '+p)
    for p in (Path(__file__),Path(__file__).with_name('hybrid_backend.py'),Path('scripts/gcp/three_worker.py')):
        spec['code'][str(p)]=sha(p)
    for k in ('model_seed','repetition_guard','retry_empty_first_turn','token_estimator','revision'):
        spec[k]=ref[k]
    spec.update(arm=arm,baseline=run.digest(ref))
    rows = list(run.plan(args,cfg,spec))
    if not smoke and [(r['task_id'],r['mode']) for r in rows] != [(r['task_id'],r['mode']) for r in baseline['rows']]:
        raise ValueError('Нарушена парность')
    folder = ROOT/arm/'agent'/name/run.digest(spec)[:16]
    base = folder/f'{args.stage}-{args.n}-r0'
    for existing in folder.parent.glob('*/*/manifest.json'):
        if run.load(existing)['protocol'] != spec:
            raise ValueError('Смешение протоколов')
    run.write(base/'manifest.json',dict(protocol=spec,rows=rows))
    with queries.open() as stream:
        questions=dict(csv.reader(stream,delimiter='\t'))
    jobs=[]
    for row in rows:
        path=folder/'checkpoints'/(run.digest(row)+'.json')
        row['trace']=str(path)
        if path.exists():
            result=run.load(path)
            if audit.validate(result,spec):
                raise ValueError(path)
            row.update(result['row'])
            run.score(row)
        else:
            if path.with_suffix('.claim').exists():
                raise RuntimeError(f'Требуется проверка прерванного вызова {path}')
            jobs.append((backend,spec,row,questions[row['task_id']],base,rows))
    run.write(base/'rows.jsonl','\n'.join(map(run.encode,rows)))
    return jobs


def execute(jobs,cfg,n):
    run.load_dotenv('.env')
    endpoint=os.environ['MODEL_API_URL']
    if (urlparse(endpoint).scheme,urlparse(endpoint).hostname)!=('https','api.eliza.yandex.net'):
        raise ValueError('Проверьте адрес Элизы')
    lock=threading.Lock()
    stop=threading.Event()
    spent=sum(c.get('raw',{}).get('cost') or 0 for arm in (*ARMS, 'initial', 'initial-pilot8', 'server_free', 'server_follow', 'server_plain', 'server_auto', 'held_bm25', 'held_rerank')
              for f in (ROOT/arm).glob('agent/*/*/checkpoints/*.json') for c in run.load(f)['trace']['calls'])
    failures=0

    async def worker():
        nonlocal spent,failures
        async with run.ChatCompletionsClient(api_key=run.load_api_key(),model=cfg['model'],endpoint=endpoint,
                    auth_scheme=os.getenv('MODEL_AUTH_SCHEME','Bearer'),temperature=cfg['temperature'],
                    reasoning_effort=cfg['reasoning_effort'],timeout_seconds=cfg.get("request_timeout_s",45)) as client, \
                    run.RolloutRunner(concurrency=1) as runner:
            while True:
                with lock:
                    if not jobs or stop.is_set() or spent>=20 or failures>=3:
                        return
                    backend,spec,row,question,base,rows=jobs.pop(0)
                path=Path(row['trace'])
                path.parent.mkdir(exist_ok=True,parents=True)
                claim=path.with_suffix('.claim')
                claim.touch(exist_ok=False)
                meter=run.Meter(client,cfg)
                _STATE.requests=[]
                _STATE.failure=None
                backend.drain_stats()
                result=await run.one(runner,meter,backend,spec,row.copy(),question)
                stats=backend.drain_stats()
                record=result['row']
                result['trace'].update(search_stats=stats,remote_calls=_STATE.requests,remote_error=_STATE.failure)
                record.update(rerank_candidates=sum(s['rerank_candidates'] for s in stats),
                              rerank_s=sum(s['rerank_s'] for s in stats),remote_s=sum(s['remote_s'] for s in stats),
                              gpu_seconds=None,remote_error=_STATE.failure)
                run.write(path,result)
                claim.unlink()
                issues=audit.validate(result,spec)
                run.score(record)
                with lock:
                    spent+=meter.spent
                    row.update(record)
                    failures=failures+1 if record['stop']=='infrastructure_error' else 0
                    run.write(base/'rows.jsonl','\n'.join(map(run.encode,rows)))
                    print(len(jobs),spec['arm'],row['benchmark'],row['mode'],row['stop'],row['error'],
                          row['operations'],row['rerank_candidates'],round(spent,6),flush=True)
                    if issues or meter.blocked or _STATE.failure:
                        stop.set()
                        raise RuntimeError((str(path),issues,meter.blocked,_STATE.failure))
    def entry():
        try:
            asyncio.run(worker())
        except BaseException:
            stop.set()
            raise
    with ThreadPoolExecutor(max_workers=n) as pool:
        futures=[pool.submit(entry) for _ in range(min(n,len(jobs)))]
        for future in futures:
            future.result()
    if jobs:
        raise RuntimeError('Остановлено по расходам или ошибкам')


def collect(arm):
    matrix.ROOT=ROOT/arm
    matrix.DEST=audit.DEST=matrix.ROOT/'matrix'
    matrix.collect()
    if audit.audit():
        raise ValueError('Ошибки аудита')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--benchmark',choices=run.PATHS)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--collect',action='store_true')
    parser.add_argument('--workers',type=int,default=9,choices=range(1,17))
    args=parser.parse_args()
    with (ROOT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not args.collect:
            cfg=run.load(replay.CONF)
            jobs=[]
            for name in ([args.benchmark] if args.benchmark else run.PATHS):
                pair=[prepare(name,arm,args.smoke,cfg) for arm in ARMS]
                from itertools import zip_longest
                for i,group in enumerate(zip_longest(*pair)):
                    jobs.extend(j for j in group[::1 if i%2==0 else -1] if j)
            print('Осталось',len(jobs),flush=True)
            if args.execute and jobs:
                execute(jobs,cfg,args.workers)
        for arm in ARMS:
            collect(arm)


if __name__=='__main__':
    main()
