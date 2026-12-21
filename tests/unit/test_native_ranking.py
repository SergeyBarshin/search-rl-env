"""Сверка порядка BM25 на смешанной синтетической коллекции."""
import random
import shutil
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
import importlib.util

import pytest


@pytest.mark.skipif(not shutil.which('c++'), reason='Нет C++ компилятора')
def test_bm25_ranking(tmp_path):
    root = Path(__file__).resolve().parents[2] / 'scripts/gcp'
    spec = importlib.util.spec_from_file_location('full_worker',root/'full_worker.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    library = tmp_path / 'ranking.so'
    subprocess.run(['c++','-std=c++17','-shared','-fPIC',str(root/'full_bm25.cpp'),
                    '-lsqlite3','-o',str(library)],check=True)
    words = ['green','red','Синий','rouge','世界','café','é','yellow','white','blå']
    rng = random.Random(42)
    with closing(module.Corpus(library)) as server, closing(sqlite3.connect(':memory:')) as db:
        db.execute("CREATE VIRTUAL TABLE f USING fts5(title, section, text, tokenize='unicode61')")
        for i in range(1,501):
            title, section, text = [' '.join(rng.choices(words,k=n)) for n in (1,2,rng.randint(2,80))]
            if i%7==0:
                text += ' rare'
            server.add({'text':text,'id':i},[str(i).zfill(5),str(i),title,section,0,len(text)])
            db.execute('INSERT INTO f VALUES(?,?,?)',(title,section,text))
        for _ in range(100):
            terms = list(dict.fromkeys(rng.choices(words+['rare','absent'],k=4)))
            expected = db.execute('SELECT rowid FROM f WHERE f MATCH ? ORDER BY rank,rowid LIMIT 100',
                                  (' OR '.join(terms),))
            assert server.lexical(' '.join(terms)) == [x[0] for x in expected]
