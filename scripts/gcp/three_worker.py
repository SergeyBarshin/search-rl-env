import gc
import gzip
import hashlib
import json
import math
import os
import time

import torch
from google.cloud import storage
from transformers import AutoModelForCausalLM, AutoTokenizer

PREFIX = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
INSTRUCTION = 'Given a web search query, retrieve relevant passages that answer the query'

@torch.inference_mode()
def rank(query, docs, model, tokenizer, prefix, suffix, tokens):
    texts = [f'<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {d}' for d in docs]
    body = tokenizer(texts, add_special_tokens=False, truncation=True, max_length=8192-len(prefix)-len(suffix)).input_ids
    ids = [prefix + row + suffix for row in body]
    positions = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    scores = [None] * len(docs)
    while positions:
        width = len(ids[positions[-1]])
        n = max(1,min(32,8192//width))
        batch = positions[-n:]
        del positions[-n:]
        inputs = tokenizer.pad({'input_ids':[ids[i] for i in batch]},padding=True,return_tensors='pt').to('cuda')
        logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, tokens].float()
        values = (logits[:,1]-logits[:,0]).cpu().tolist()
        assert all(map(math.isfinite,values))
        for i,v in zip(batch,values,strict=True):
            scores[i]=v
    return scores

import io
import concurrent.futures
import numpy as np
from vllm import LLM

REV = 'f630128278eb245579d3ea022b4f659fbd614318'
RERANK = 'e61197ed45024b0ed8a2d74b80b4d909f1255473'
PROFILE = 'nvfp4-vllm025-b8-s128-v1'


def load_matrix(bucket, digest, name):
    raw = bucket.blob(f"inputs/{digest}.manifest.json").download_as_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    manifest = json.loads(raw)
    n = manifest["corpus"]["chunks"]
    mat = np.empty((n, 2048), dtype=np.float32)
    jobs = []
    pos = 0
    for page in manifest["pages"]:
        assert page["start"] == pos
        pos += page["count"]
        for offset in range(0, page["count"], 128):
            jobs.append((page, offset))
    assert n == pos

    def fetch(job):
        page, offset = job
        key = f"vectors/{REV}/{page['sha256']}/{PROFILE}/{offset:08}.npz"
        data = bucket.blob(key).download_as_bytes()
        first = page["start"] + offset
        length = min(page["count"]-offset, 128)
        with np.load(io.BytesIO(data), allow_pickle=False) as block:
            v = block['vectors']
            assert v.shape == (length, 2048)
            assert np.array_equal(block['ids'], np.arange(first+1, first+length+1))
            assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=.02)
            mat[first:first+length] = v

    with concurrent.futures.ThreadPoolExecutor(32) as pool:
        for i,_ in enumerate(pool.map(fetch, jobs)):
            if i % 2000 == 0:
                print(name, i, len(jobs), flush=True)
    return torch.from_numpy(mat)


def main():
    bucket = storage.Client().bucket(os.environ['CHECKPOINT_BUCKET'])
    root = os.environ['PREFIX']
    manifests = json.loads(os.environ['CORPORA'])
    deadline = float(os.environ['STOP_AT_EPOCH'])
    if time.time() >= deadline:
        return
    encoder = LLM(model='nvidia/Nemotron-3-Embed-1B-NVFP4', revision=REV, runner='pooling',
                  max_model_len=8192, max_num_seqs=8, gpu_memory_utilization=.16, enforce_eager=True)
    model_name = 'Qwen/Qwen3-Reranker-0.6B'
    tok = AutoTokenizer.from_pretrained(model_name,revision=RERANK,padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(model_name,revision=RERANK,dtype=torch.bfloat16,
                                                attn_implementation='sdpa').to('cuda').eval()
    pre,suf = [tok.encode(t,add_special_tokens=False) for t in (PREFIX,SUFFIX)]
    tokens = tok.convert_tokens_to_ids(['no','yes'])
    torch.set_num_threads(12)
    torch.backends.cuda.matmul.allow_tf32 = False
    matrices = {}
    pending = list(manifests)
    loader = concurrent.futures.ThreadPoolExecutor(1)
    def start_next():
        name = pending.pop(0)
        return name, loader.submit(load_matrix, bucket, manifests[name], name)
    name, future = start_next()
    stop = False
    last = time.time()
    print("Models ready",flush=True)
    while not stop and time.time() < min(deadline,last+3600):
        if future and future.done():
            mat = future.result()
            if name != "hotpot" and torch.cuda.mem_get_info()[0] > mat.numel()*4 + 7*2**30:
                mat = mat.cuda()
            matrices[name] = mat
            print("Ready", name, mat.device, flush=True)
            bucket.blob(f'{root}/ready/{name}').upload_from_string(manifests[name])
            name, future = start_next() if pending else (None,None)
            last = time.time()
        requests = list(bucket.list_blobs(prefix=root+'/in/',max_results=40))
        if not requests:
            time.sleep(.15)
            continue
        for blob in requests:
            request_id = blob.name.rsplit('/',1)[1]
            if request_id == "stop":
                stop = True
                break
            started = time.monotonic()
            try:
                payload = gzip.decompress(blob.download_as_bytes())
                assert hashlib.sha256(payload).hexdigest() == request_id
                x = json.loads(payload)
                if x['kind'] == 'rank':
                    assert 0 < len(x['docs']) <= 25
                    result = rank(x['query'],x['docs'],model,tok,pre,suf,tokens)
                else:
                    matrix = matrices[x['name']]
                    output = encoder.embed(['query: '+x['query']],use_tqdm=False)[0]
                    vector = np.array(output.outputs.embedding,dtype=np.float32)
                    assert vector.shape == (2048,) and np.isfinite(vector).all() and np.linalg.norm(vector)>0
                    q = torch.from_numpy(vector / np.linalg.norm(vector)).to(matrix.device)
                    values = torch.mv(matrix, q)
                    threshold = torch.topk(values,100).values[-1]
                    selected = torch.where(values >= threshold)[0]
                    positions = torch.argsort(values[selected],descending=True,stable=True)[:100]
                    result = (selected[positions]+1).tolist()
                reply = dict(result=result)
            except Exception as exc:
                print(type(exc).__name__, request_id,flush=True)
                reply = dict(error=type(exc).__name__)
            reply.update(seconds=time.monotonic()-started)
            bucket.blob(f'{root}/out/{request_id}').upload_from_string(json.dumps(reply))
            blob.delete()
            last = time.time()
    print("Closed",flush=True)
    os._exit(0)


if __name__ == '__main__':
    main()
