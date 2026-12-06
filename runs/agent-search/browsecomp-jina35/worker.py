"""Одна Spot L4 обрабатывает два неизменяемых пула кандидатов последовательно."""
import gzip
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
from google.cloud import storage
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoTokenizer

MODEL = "jinaai/jina-reranker-v3.5"
REV = "e8a93f33f0b22108f8c2364f8484ce3422552fbc"

def main():
    directory = snapshot_download(MODEL, revision=REV)
    assert hashlib.sha256((Path(directory)/'modeling.py').read_bytes()).hexdigest() == os.environ['CODE_SHA']
    model = AutoModel.from_pretrained(directory, trust_remote_code=True, dtype=torch.bfloat16,
                                      attn_implementation="sdpa").cuda().eval()
    model._tokenizer = AutoTokenizer.from_pretrained(directory, padding_side="left")
    # Штатный rerank() делит список по ёмкости контекста и объединяет оценки блоков.
    model._tokenizer.model_max_length = 16384
    bucket = storage.Client().bucket(os.environ['BUCKET'])
    for panel in json.loads(os.environ['PANELS']):
        for page in range(panel['pages']):
            target = bucket.blob(f"{os.environ['OUTPUT']}/{panel['name']}/{page:03}.json")
            if target.exists():
                continue
            raw = bucket.blob(f"{panel['prefix']}/inputs/{page:03}.json.gz").download_as_bytes()
            rows = json.loads(gzip.decompress(raw))
            results = []
            for row in rows:
                assert len(row['texts']) == 100
                start = time.monotonic()
                ranked = model.rerank(row['query'], row['texts'])
                scores = [None] * 100
                for hit in ranked:
                    pos, value = int(hit['index']), float(hit['relevance_score'])
                    assert 0 <= pos < 100 and scores[pos] is None and math.isfinite(value)
                    scores[pos] = value
                assert len(ranked)==100 and None not in scores
                results.append(dict(i=row['i'], scores=scores, seconds=time.monotonic()-start))
            target.upload_from_string(json.dumps(dict(input_sha256=hashlib.sha256(raw).hexdigest(),
                                                       results=results)),if_generation_match=0)
            print(panel['name'],page+1,panel['pages'],flush=True)
if __name__ == '__main__':
    main()
