"""Метаданные исходных фрагментов в порядке входных страниц Nemotron."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import gzip
import json
from pathlib import Path

from google.cloud import storage

from prepare_full_input import put
from submit_nemotron_matrix import PROJECT, BUCKET
from search_rl_env.overnight.run import PATHS
from search_rl_env.search.agent_search import LocalAgentSearch


def export(name):
    source = (Path('runs/agent-search/browsecomp-full-g4-nvfp4/input.json')
              if name == 'browse' else Path(f'runs/nemotron-dec21/{name}.json'))
    manifest = json.loads(source.read_text())
    store = LocalAgentSearch(PATHS[name][0])
    if store.snapshot_digest != manifest['snapshot_sha256'] or store.manifest != dict({'default_top_k':5}, **manifest['corpus']):
        raise ValueError('Другой снимок')
    bucket = storage.Client(project=PROJECT).bucket(BUCKET)

    def upload(page):
        start, count = page['start'], page['count']
        with closing(store._connect()) as db:
            rows = db.execute("""
                SELECT chunk_id,doc_id,title,section,start_char,end_char FROM chunks
                WHERE rowid > ? AND rowid <= ? ORDER BY rowid
            """, (start,start+count)).fetchall()
        if len(rows) != count:
            raise ValueError('Пропуски в снимке')
        data = gzip.compress(json.dumps(rows,ensure_ascii=False,separators=(',',':')).encode(),
                             compresslevel=1,mtime=0)
        return dict(start=start,count=count,sha256=put(bucket,data,'json.gz'))

    with ThreadPoolExecutor(max_workers=5) as pool:
        pages = []
        for page in pool.map(upload,manifest['pages']):
            pages.append(page)
            if len(pages)%50 == 0:
                print(name,len(pages),flush=True)
    store.assert_snapshot()
    manifest['pages'] = pages
    data = json.dumps(manifest,separators=(',',':')).encode()
    digest = put(bucket,data,'manifest.json')
    Path(f'runs/three/{name}-metadata.json').write_bytes(data)
    print(name,digest,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('benchmark',choices=PATHS,nargs='+')
    for benchmark in parser.parse_args().benchmark:
        export(benchmark)
