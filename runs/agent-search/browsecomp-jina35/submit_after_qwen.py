import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

root=Path(__file__).resolve().parent
glm=root.parent/'browsecomp-exp2'
official=root.parent/'browsecomp-exp2-official830'
os.environ['CLOUDSDK_CONFIG']=(glm/'sdk-dir').read_text().strip()
model='jinaai/jina-reranker-v3.5'
rev='e8a93f33f0b22108f8c2364f8484ce3422552fbc'
sources={'glm1000':(glm,100),'official830':(official,83)}
def save(name,data):
    f=root/name
    tmp=f.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2));tmp.replace(f)
def read(f):return json.loads(f.read_bytes())
def cloud(*args):
    return subprocess.check_output(['gcloud',*args],text=True)
def write_results(panel,src,pages):
    dest=root/panel;dest.mkdir(exist_ok=True)
    s=dest/'scores'/rev;s.mkdir(parents=True,exist_ok=True)
    cloud('storage','cp',f'gs://{bucket}/{output}/{panel}/*.json',str(s))
    assert len(list(s.glob('*.json')))==pages
    for name in ['pool.sqlite','inputs','score.py']:
        if name=='score.py':(dest/name).write_bytes((src/name).read_bytes())
        elif not (dest/name).exists():(dest/name).symlink_to(src/name)
    run=read(src/'run.json')
    run.update(models={model:rev},job_id=job_id,prefix=output,attempt_hours=task_seconds/3600,max_attempts=1)
    (dest/'run.json').write_text(json.dumps(run))
    subprocess.run(['.venv/bin/python',str(dest/'score.py')],check=True)
    result=read(dest/'quality.json')
    assert model in result['metrics']
    result.update(panel=panel,context_tokens=16384,input_order='RRF',qwen_comparison=read(src/'quality.json')['metrics'])
    report=Path('docs/results')/f'browsecomp-jina35-{panel}.json'
    report.write_text(json.dumps(result,indent=2)+'\n')

save('status.json',dict(state='WAITING_FOR_CURRENT_EXPERIMENTS',panels=list(sources),model=model,revision=rev))
while not all((p/'job-result.json').is_file() for p,n in sources.values()):
    time.sleep(45)
panels=[]
for name,(p,n) in sources.items():
    record=read(p/'run.json');panels.append(dict(name=name,pages=n,prefix=record['prefix']))
    assert len(list((p/'inputs').glob('*.json.gz')))==n
bucket=read(glm/'run.json')['bucket']
# Предыдущие этапы до эксперимента №2 оценены до $6. Резервируем ещё $2 на инфраструктуру.
past=6.01
for p,rate in [(glm/'job-result.json',.402748),(official/'job-result.json',.402748),(official/'embed-result.json',.25875)]:
    past+=float(read(p)['status']['runDuration'].rstrip('s'))*rate/3600
task_seconds=int(min(6*3600,(20-past-2)*3600/.45))
if task_seconds<600:
    save('status.json',dict(state='BUDGET_LIMIT',estimated_prior_usd=past));raise SystemExit(1)
worker=(root/'worker.py').read_text()
digest=hashlib.sha256((worker+json.dumps(panels)).encode()).hexdigest()
output='profiles/browsecomp-jina35/'+digest
job_id='browsecomp-jina35-'+digest[:12]
job=read(glm/'job.json')
spec=job['taskGroups'][0]['taskSpec'];spec.pop('lifecyclePolicies',None)
spec.update(maxRetryCount=0,maxRunDuration=f'{task_seconds}s')
spec['runnables'][0]['container']['commands']=['-ec','python -u -c '+shlex.quote(worker)]
spec['environment']['variables']={'BUCKET':bucket,'OUTPUT':output,'PANELS':json.dumps(panels),'CODE_SHA':hashlib.sha256((root/'modeling.py').read_bytes()).hexdigest()}
save('job.json',job)
args=['--project','os-jev-ru','--location','us-central1','--format=json']
if not (root/'submitted.json').exists():
    save('submitted.json',json.loads(cloud('batch','jobs','submit',job_id,'--config',str(root/'job.json'),*args)))
save('status.json',dict(state='SUBMITTED',job=job_id,panels=panels,max_seconds=task_seconds,estimated_prior_usd=past))
done=set()
while True:
    state=json.loads(cloud('batch','jobs','describe',job_id,*args))
    for panel,(source,n) in sources.items():
        if panel in done: continue
        marker=f'gs://{bucket}/{output}/{panel}/{n-1:03}.json'
        if subprocess.run(['gcloud','storage','ls',marker],capture_output=True).returncode==0:
            write_results(panel,source,n);done.add(panel)
    current=state['status']['state']
    if current in ('SUCCEEDED','FAILED'):
        save('job-result.json',state)
        save('status.json',dict(state=current,completed=sorted(done),job=job_id))
        if current!='SUCCEEDED' or len(done)!=2:raise RuntimeError('Incomplete run; saved GCS checkpoints')
        break
    time.sleep(50)
