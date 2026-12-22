"""Полный сервер поиска. Публичные тексты и метаданные читаются по закреплённым хешам."""
from array import array
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import gzip
import hashlib
import json
import os
import pickle
import re
import tempfile
import time
import traceback


def fetch(bucket, digest, suffix):
    data = bucket.blob(f'inputs/{digest}.{suffix}').download_as_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('Неверный хеш блока')
    return json.loads(gzip.decompress(data) if suffix.endswith('.gz') else data)


class Corpus:
    def __init__(self, library='/tmp/full_bm25.so'):
        self.lib = lib = ct.CDLL(str(library))
        lib.create_index.restype = ct.c_void_p
        lib.drop_index.argtypes = [ct.c_void_p]
        lib.drop_index.restype = None
        lib.add.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_char_p, ct.c_int]
        lib.query.argtypes = [ct.c_void_p, ct.c_char_p, ct.c_int, ct.POINTER(ct.c_int)]
        self.index = lib.create_index()
        if not self.index:
            raise RuntimeError('unicode61 unavailable')
        self.rows = tempfile.TemporaryFile()
        self.offsets = array('Q', [0])
        self.docs = {}
        self.last = None
        self.end = 0

    def close(self):
        self.rows.close()
        if self.index:
            self.lib.drop_index(self.index)
            self.index = None

    def add(self, data, meta):
        key, doc, title, section, start, end = meta
        number = len(self.offsets)
        text = data['text'][-(end-start):]
        if data['id'] != number or not 0 < end-start == len(text):
            raise ValueError('Повреждён фрагмент')
        if self.last != doc:
            if doc in self.docs:
                raise ValueError('Порядок документов')
            self.docs[doc] = number
            self.last, self.end = doc, 0
        if start != self.end:
            raise ValueError('Пробел в документе')
        self.end = end
        body = '\n'.join((title, section, text)).encode()
        if self.lib.add(self.index, key.encode(), body, len(body)):
            raise ValueError('Ошибка токенизации')
        self.offsets.append(self.rows.tell())
        # Только локальные записи, сериализованные процессом после проверки входных JSON.
        self.rows.write(pickle.dumps((*meta, text), protocol=5))

    def row(self, number):
        self.rows.seek(self.offsets[number])
        return pickle.load(self.rows)

    def document(self, doc):
        result = []
        for i in range(self.docs[doc], len(self.offsets)):
            row = self.row(i)
            if row[1] != doc:
                break
            result.append(row[-1])
        return ''.join(result)

    def lexical(self, query):
        terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query.casefold())))[:32]
        data = ' '.join(terms).encode()
        output = (ct.c_int * 100)()
        n = self.lib.query(self.index, data, len(data), output)
        if n < 0:
            raise ValueError('Ошибка токенизации')
        return output[:n]

    def search(self, query, dense, rank, stats, *, top_k, chars, candidates):
        if not 1 <= top_k <= candidates <= 100 or chars < 1:
            raise ValueError('Размер выдачи')
        if not re.search(r'[^\W_]', query):
            return []
        start = time.monotonic()
        vector_hits = dense(query)
        stats['dense_s'] = time.monotonic()-start
        start = time.monotonic()
        scores = defaultdict(float)
        for channel in (self.lexical(query), vector_hits):
            for position, identifier in enumerate(channel, 1):
                scores[identifier] += 1/(60+position)
        rows = {i:self.row(i) for i in scores}
        order = sorted(rows, key=lambda i:(-scores[i],rows[i][0]))[:min(25,candidates)]
        stats['bm25_rrf_s'] = time.monotonic()-start
        texts = ['\n'.join(filter(None,(rows[i][2],rows[i][3],rows[i][-1]))) for i in order]
        stats['rerank_candidates'] = len(order)
        start = time.monotonic()
        logits = dict(zip(order,rank(query,texts),strict=True))
        stats['rerank_s'] = time.monotonic()-start
        order = sorted(order, key=lambda i:(-logits[i], rows[i][0]))
        return self.hits((rows[i] for i in order), top_k, chars)

    def bm25(self, query, stats, *, top_k, chars, candidates):
        if not 1 <= top_k <= candidates <= 100 or chars < 1:
            raise ValueError('Размер выдачи')
        start = time.monotonic()
        # Отсечение по фрагментам предшествует дедупликации документов, как в Backend.
        order = self.lexical(query)[:candidates]
        result = self.hits((self.row(i) for i in order), top_k, chars)
        stats['bm25_s'] = time.monotonic()-start
        return result

    @staticmethod
    def hits(rows, top_k, chars):
        result, seen = [], set()
        for key, doc, title, _, offset, _, text in rows:
            if doc not in seen:
                seen.add(doc)
                result.append(dict(chunk_id=key,document_id=doc,title=title,offset=offset,
                                   rank=len(result)+1,text=text[:chars]))
                if len(result) == top_k:
                    break
        return result

    def request(self, x, dense, rank):
        action, query, args = x['kind'], x['query'], x['docs']
        stats = dict(rerank_candidates=0, rerank_s=0., dense_s=0., bm25_rrf_s=0.)
        rows = []
        if action == 'search':
            rows = self.search(query,dense,rank,stats,**args)
        elif action == 'bm25':
            rows = self.bm25(query, stats, **args)
        elif action == 'open':
            doc, offset = args['document_id'], args['offset']
            text = self.document(doc)
            if not 0 <= offset <= len(text):
                return dict(invalid_offset=True)
            end = min(offset+args['chars'],len(text))
            rows.append(dict(document_id=doc,chunk_id=None,rank=1,offset=offset,
                             text=text[offset:end],next_offset=end if end<len(text) else None))
        elif action == 'find':
            chars = args['chars']
            if query.strip() and len(query)<=chars:
                for doc in dict.fromkeys(args['document_ids']):
                    text = self.document(doc)
                    for match in re.finditer(re.escape(query), text, flags=re.I):
                        start = max(0,match.start()-(chars-len(query))//2)
                        rows.append(dict(document_id=doc,chunk_id=None,rank=len(rows)+1,
                                         offset=start,match_offset=match.start(),text=text[start:start+chars]))
                        if len(rows) >= args['top_k']:
                            return dict(rows=rows,stats=stats)
        else:
            raise ValueError('Неизвестный метод')
        return dict(rows=rows,stats=stats)


def build(bucket, digest, metadata, name):
    manifest = fetch(bucket,digest,'manifest.json')
    extra = fetch(bucket,metadata,'manifest.json')
    for key in ('snapshot_sha256','corpus'):
        if manifest[key] != extra[key]:
            raise ValueError('Несовместимые снимки')
    corpus = Corpus()
    def get(pair):
        return [fetch(bucket,p['sha256'],'json.gz') for p in pair]
    pages = list(zip(manifest['pages'],extra['pages'],strict=True))
    with ThreadPoolExecutor(4) as pool:
        for i in range(0,len(pages),8):
            group = pages[i:i+8]
            for (p,q),(data,meta) in zip(group,pool.map(get,group),strict=True):
                if p['start'] != q['start'] or p['start'] != len(corpus.offsets)-1 or not p['count']==q['count']==len(data):
                    raise ValueError('Нарушена нумерация')
                for row,fields in zip(data,meta,strict=True):
                    corpus.add(row,fields)
            if i%40 == 0:
                print('BM25',name,i,len(pages),flush=True)
    if len(corpus.offsets)-1 != manifest['corpus']['chunks']:
        raise ValueError('Неверное число фрагментов')
    corpus.rows.flush()
    return corpus
