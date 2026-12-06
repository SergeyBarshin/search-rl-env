"""Реранкинг фиксированных пулов на одном L4 с сохранением каждых десяти запросов."""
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

def main():
    bucket=storage.Client().bucket(os.environ['BUCKET'])
    root=os.environ['PREFIX']
    for model_name, rev in json.loads(os.environ['MODELS']).items():
        tokenizer=AutoTokenizer.from_pretrained(model_name,revision=rev,padding_side='left')
        model=AutoModelForCausalLM.from_pretrained(model_name,revision=rev,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
        prefix,suffix=[tokenizer.encode(t,add_special_tokens=False) for t in (PREFIX,SUFFIX)]
        tokens=tokenizer.convert_tokens_to_ids(['no','yes'])
        for shard in range(100):
            target=bucket.blob(f'{root}/scores/{rev}/{shard:03}.json')
            if target.exists():
                continue
            src=bucket.blob(f'{root}/inputs/{shard:03}.json.gz')
            until=time.monotonic()+1200
            while not src.exists():
                if time.monotonic()>until: raise RuntimeError(f'Missing shard {shard}')
                time.sleep(20)
            raw=src.download_as_bytes()
            results=[]
            for row in json.loads(gzip.decompress(raw)):
                start=time.monotonic()
                scores=rank(row['query'],row['texts'],model,tokenizer,prefix,suffix,tokens)
                results.append(dict(i=row['i'],scores=scores,seconds=time.monotonic()-start))
            target.upload_from_string(json.dumps(dict(input_sha256=hashlib.sha256(raw).hexdigest(),results=results)),if_generation_match=0)
            print(model_name,shard,flush=True)
        del model,tokenizer
        gc.collect()
        torch.cuda.empty_cache()

if __name__=='__main__':
    main()
