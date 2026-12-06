"""Подготовить панель исходных вопросов. Метки используются только в оценщике."""
import csv,hashlib,json,gzip,sqlite3
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from search_rl_env.search.agent_search import LocalAgentSearch
p=Path(__file__).resolve().parent
src=Path('runs/handoff/dima-full-h1/inputs/browse/input')
f=src/'queries.tsv';source=json.loads((src/'source.json').read_bytes())
assert hashlib.sha256(f.read_bytes()).hexdigest()==source['questions_sha256']
with f.open(newline='') as h: rows=list(csv.reader(h,delimiter='\t'))
assert len(rows)==len(set(i for i,_ in rows))==830
records=[dict(id=i,text=q) for i,(_,q) in enumerate(rows,1)]
def save(payload,ext):
    h=hashlib.sha256(payload).hexdigest();(p/(h+ext)).write_bytes(payload);return h
d=save(gzip.compress(json.dumps(records,ensure_ascii=False).encode(),mtime=0),'.json.gz')
m=save(json.dumps({'pages':[{'start':0,'count':len(rows),'sha256':d}]}).encode(),'.manifest.json')
old=json.loads((p.parent/'nemotron-replay1000/job.json').read_bytes())
old['taskGroups'][0]['taskSpec']['environment']['variables']['INPUT_MANIFEST_SHA256']=m
(p/'job.json').write_text(json.dumps(old))
(p/'vectors-prefix').write_text(f'gs://os-jev-ru-search-checkpoints/vectors/f630128278eb245579d3ea022b4f659fbd614318/{d}/nvfp4-query-vllm025-b8-s128-v1/')
local=LocalAgentSearch('indexes/agent-search/browsecomp-plus.sqlite')
db=sqlite3.connect(p/'lexical.sqlite')
db.execute("CREATE TABLE IF NOT EXISTS lex(i INTEGER PRIMARY KEY, ids TEXT NOT NULL)")
done={i for i, in db.execute('SELECT i FROM lex')}
def lookup(i):
    return i,json.dumps([v[0] for v in local._candidates(rows[i][1],None)])
with ThreadPoolExecutor(max_workers=5) as executor:
    work=[executor.submit(lookup,i) for i in range(len(rows)) if i not in done]
    for future in as_completed(work):
        i,ids=future.result();db.execute('INSERT INTO lex VALUES (?,?)',(i,ids));db.commit()
