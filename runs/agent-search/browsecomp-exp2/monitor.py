import os,json,sqlite3,time,subprocess
from pathlib import Path
p=Path(__file__).resolve().parent
os.environ['CLOUDSDK_CONFIG']=(p/'sdk-dir').read_text().strip()
run=json.loads((p/'run.json').read_bytes())
def score():
 subprocess.run(['.venv/bin/python',str(p/'score.py')],check=True)
while not (p/'submitted.json').exists():time.sleep(10)
pool=sqlite3.connect(p/'pool.sqlite')
scored=set()
while True:
 state=json.loads(subprocess.check_output(['gcloud','batch','jobs','describe',run['job_id'],'--project','os-jev-ru','--location','us-central1','--format=json']))
 status=state['status']['state']
 print(time.strftime('%H:%M'),status,flush=True)
 if pool.execute('SELECT count(*) FROM pool').fetchone()[0]==1000 and not (p/'quality.json').exists():score()
 for model,rev in run['models'].items():
    if model in scored:continue
    src=f"gs://{run['bucket']}/{run['prefix']}/scores/{rev}"
    marker=subprocess.run(['gcloud','storage','ls',src+'/099.json'],capture_output=True)
    if marker.returncode==0:
        local=p/'scores'/rev
        local.mkdir(parents=True,exist_ok=True)
        subprocess.run(['gcloud','storage','cp',src+'/*.json',str(local)],check=True)
        score()
        scored.add(model)
 if status in ('FAILED','SUCCEEDED'):
    (p/'job-result.json').write_text(json.dumps(state,indent=2))
    if status!='SUCCEEDED' or len(scored)!=2:raise RuntimeError('Incomplete rerank')
    break
 time.sleep(55)
