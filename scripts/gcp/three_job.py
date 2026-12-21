"""Ограниченный по времени поисковый воркер, запросы только через приватный бакет."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import time

from google.cloud import storage
from google.auth.transport.requests import AuthorizedSession
from submit_nemotron_matrix import PROJECT, URL, BUCKET, TEMPLATE, TEMPLATE_HASH

ROOT = Path("runs/three")
SOURCE = Path(__file__).with_name("three_worker.py")


def make_job(name):
    raw = TEMPLATE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == TEMPLATE_HASH
    j = json.loads(raw)
    group = j["taskGroups"][0]
    spec = group["taskSpec"]
    spec.pop("lifecyclePolicies", None)
    spec.update(maxRetryCount=0,maxRunDuration="28800s",computeResource=dict(cpuMilli=20000,memoryMib=78000))
    j["allocationPolicy"]["instances"][0]["policy"]["machineType"] = "g4-standard-24"
    paths = dict(browse=Path('runs/agent-search/browsecomp-full-g4-nvfp4/input.json'),
                 trust=Path('runs/nemotron-dec21/trust.json'),hotpot=Path('runs/nemotron-dec21/hotpot.json'))
    manifests = {k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in paths.items()}
    spec["environment"]["variables"] = dict(CHECKPOINT_BUCKET=BUCKET,PREFIX='three/'+name,
        CORPORA=json.dumps(manifests),STOP_AT_EPOCH=str(int(time.time()+28800)))
    script = spec['runnables'][0]['script']
    shell, body = script['text'].split(" -c 'set -eu\n")
    shell = shell.replace('-e INPUT_MANIFEST_SHA256','-e PREFIX -e CORPORA')
    cmd = shlex.split("'set -eu\n"+body)[0]
    before, after = cmd.split("<<'PYWORKER'\n")
    cmd = before+"<<'PYWORKER'\n"+SOURCE.read_text()+"\nPYWORKER\n"+after.split("\nPYWORKER\n")[1]
    script["text"] = shell+" -c "+shlex.quote(cmd)
    j["labels"] = {"experiment":"three-search"}
    return j


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['submit','status','stop'])
    parser.add_argument('name')
    args=parser.parse_args()
    client = storage.Client(project=PROJECT)
    session = AuthorizedSession(client._credentials)
    if args.action=='submit':
        job=make_job(args.name)
        with (ROOT/f'{args.name}-job.json').open('x') as out:
            json.dump(job,out)
        r=session.post(URL,params=dict(jobId=args.name),json=job,timeout=60)
        if not r.ok:
            print(r.json()['error']['message'][:400])
        r.raise_for_status()
        (ROOT/'active').write_text(args.name)
        print(r.json()['name'])
    elif args.action=='status':
        r=session.get(URL+'/'+args.name,timeout=20)
        r.raise_for_status()
        j=r.json()
        (ROOT/f'{args.name}-status.json').write_text(json.dumps(j["status"],indent=2))
        print(j['status']['state'],j['status'].get('runDuration'),j['status']['statusEvents'][-1]['description'][:230])
        print([b.name for b in client.list_blobs(BUCKET,prefix='three/'+args.name+'/ready/')])
    else:
        client.bucket(BUCKET).blob('three/'+args.name+'/in/stop').upload_from_string('')
if __name__=='__main__':
    main()
