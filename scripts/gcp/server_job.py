"""Сборка единого поискового сервера для Google Batch."""
import argparse
import hashlib
import json
import shlex
import subprocess
import time

from google.cloud import storage
from google.auth.transport.requests import AuthorizedSession
from three_job import make_job, ROOT, SOURCE
from submit_nemotron_matrix import PROJECT, URL


def assemble(name):
    job = make_job(name)
    spec = job['taskGroups'][0]['taskSpec']
    metadata = {k: hashlib.sha256((ROOT/f'{k}-metadata.json').read_bytes()).hexdigest()
                for k in ('browse','trust','hotpot')}
    script = spec['runnables'][0]['script']
    shell, body = script['text'].split(" -c 'set -eu\n")
    shell = shell.replace('build-essential','build-essential libsqlite3-dev')
    cpp = SOURCE.with_name('full_bm25.cpp').read_text()
    shell = shell.replace('exec docker run',f"""cat >/tmp/full_bm25.cpp <<'CPP'
{cpp}
CPP
g++ -std=c++17 -O3 -fPIC -shared /tmp/full_bm25.cpp -lsqlite3 -o /tmp/full_bm25.so
exec docker run -e METADATA -v /tmp/full_bm25.so:/tmp/full_bm25.so:ro""")
    cmd = shlex.split("'set -eu\n"+body)[0]
    before, after = cmd.split("<<'PYWORKER'\n")
    worker = '\n'.join([SOURCE.with_name('full_worker.py').read_text(),
                         SOURCE.read_text().split('def main():')[0],
                         SOURCE.with_name('full_main.py').read_text()])
    compile(worker,'worker','exec')
    cmd = before+"<<'PYWORKER'\n"+worker+"\nPYWORKER\n"+after.split("\nPYWORKER\n")[1]
    script['text'] = shell+' -c '+shlex.quote(cmd)
    subprocess.run(['bash','-n'],input=script['text'],text=True,check=True)
    spec.update(maxRunDuration='14400s')
    spec['environment']['variables'].update(STOP_AT_EPOCH=str(int(time.time()+14400)),METADATA=json.dumps(metadata))
    return job


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--submit',action='store_true')
    args = parser.parse_args()
    job = assemble(args.name)
    if not args.submit:
        print('Сборка прошла проверку')
        return
    with (ROOT/f'{args.name}-job.json').open('x') as out:
        json.dump(job,out)
    session = AuthorizedSession(storage.Client(project=PROJECT)._credentials)
    response = session.post(URL,params=dict(jobId=args.name),json=job,timeout=60)
    if not response.ok:
        print(response.json()['error']['message'][:400])
    response.raise_for_status()
    (ROOT/'active').write_text(args.name)
    print(response.json()['name'])


if __name__ == '__main__':
    main()
