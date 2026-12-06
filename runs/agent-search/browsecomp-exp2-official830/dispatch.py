import gzip, hashlib, json, os, shlex, sqlite3, subprocess, time
from pathlib import Path
p=Path(__file__).resolve().parent
os.environ['CLOUDSDK_CONFIG']=(p/'sdk-dir').read_text().strip()
def gcloud(*args, capture=False):
    return subprocess.check_output(['gcloud',*args],text=True) if capture else subprocess.run(['gcloud',*args],check=True)
import csv
source=Path('runs/handoff/dima-full-h1/inputs/browse/input/queries.tsv')
raw=source.read_bytes()
with source.open(newline='') as h: rows=[dict(queries=[q]) for _,q in csv.reader(h,delimiter='\t')]
assert len(rows)==830
worker=(p/'worker.py').read_text()
digest=hashlib.sha256(raw+(p/'pool.py').read_bytes()+worker.encode()+(p/'models.json').read_bytes()+ (p.parent/'nemotron-replay1000/quality.json').read_bytes()).hexdigest()
root='profiles/browsecomp-rerank/'+digest
bucket='os-jev-ru-search-checkpoints'
job_id='browsecomp-exp2-'+digest[:12]
template=json.loads((p.parent/'browsecomp-full-l4/job.json').read_bytes())
spec=template['taskGroups'][0]['taskSpec']
spec['runnables'][0]['container']['commands']=['-ec','python -u -c '+shlex.quote(worker)]
spec['environment']['variables']={'BUCKET':bucket,'PREFIX':root,'MODELS':(p/'models.json').read_text()}
spec['maxRunDuration']='28800s'
spec['maxRetryCount']=1
(p/'rerank-job.json').write_text(json.dumps(template,indent=2))
(p/'run.json').write_text(json.dumps(dict(job_id=job_id,bucket=bucket,prefix=root,models=json.loads((p/'models.json').read_bytes()),dataset_sha256=hashlib.sha256(raw).hexdigest(),max_attempts=2,attempt_hours=8,project_budget_usd=20),indent=2))
corpus=sqlite3.connect('file:indexes/agent-search/browsecomp-plus.sqlite?mode=ro&immutable=1',uri=True)
pool=sqlite3.connect(p/'pool.sqlite')
inputs=p/'inputs';inputs.mkdir(exist_ok=True)
for page in range(83):
    start=page*10
    batch=[]
    while len(batch)!=10:
        batch=pool.execute('SELECT i,ranks FROM pool WHERE i >= ? AND i < ? ORDER BY i',(start,start+10)).fetchall()
        if len(batch)!=10:time.sleep(5)
    packed=[]
    for i,ranking in batch:
        ids=json.loads(ranking)['rrf']
        assert len(set(ids))==len(ids)==100
        values={k:'\n'.join(filter(None,fields)) for k,*fields in corpus.execute('SELECT chunk_id,title,section,text FROM chunks WHERE chunk_id IN ('+','.join('?'*len(ids))+')',ids)}
        packed.append(dict(i=i,query=rows[i]['queries'][0],texts=[values[k] for k in ids]))
    f=inputs/f'{page:03}.json.gz'
    f.write_bytes(gzip.compress(json.dumps(packed,ensure_ascii=False).encode(),mtime=0))
    gcloud('storage','cp','--no-clobber',str(f),f'gs://{bucket}/{root}/inputs/{f.name}')
    if page==2 and not (p/'submitted.json').exists():
        response=gcloud('batch','jobs','submit',job_id,'--location','us-central1','--project','os-jev-ru','--config',str(p/'rerank-job.json'),'--format=json',capture=True)
        (p/'submitted.json').write_text(response)
