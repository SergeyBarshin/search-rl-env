"""Точка входа сервера, собирается вместе с модулями корпуса и моделей."""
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
    corpora = {}
    metadata = json.loads(os.environ["METADATA"])
    def load(name):
        return load_matrix(bucket,manifests[name],name), build(bucket,manifests[name],metadata[name],name)
    pending = list(manifests)
    loader = concurrent.futures.ThreadPoolExecutor(1)
    def start_next():
        name = pending.pop(0)
        return name, loader.submit(load,name)
    name, future = start_next()
    stop = False
    last = time.time()
    print("Models ready",flush=True)
    while not stop and time.time() < min(deadline,last+3600):
        if future and future.done():
            mat, corpora[name] = future.result()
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
                def dense(query):
                    matrix = matrices[x['name']]
                    output = encoder.embed(['query: '+query],use_tqdm=False)[0]
                    vector = np.array(output.outputs.embedding,dtype=np.float32)
                    assert vector.shape == (2048,) and np.isfinite(vector).all() and np.linalg.norm(vector)>0
                    q = torch.from_numpy(vector / np.linalg.norm(vector)).to(matrix.device)
                    values = torch.mv(matrix, q)
                    threshold = torch.topk(values,100).values[-1]
                    selected = torch.where(values >= threshold)[0]
                    positions = torch.argsort(values[selected],descending=True,stable=True)[:100]
                    return (selected[positions]+1).tolist()
                result = corpora[x['name']].request(x,dense,lambda q,d:rank(q,d,model,tok,pre,suf,tokens))
                reply = dict(result=result)
            except Exception as exc:
                traceback.print_exc()
                reply = dict(error=type(exc).__name__)
            reply.update(seconds=time.monotonic()-started)
            bucket.blob(f'{root}/out/{request_id}').upload_from_string(json.dumps(reply))
            blob.delete()
            last = time.time()
    print("Closed",flush=True)
    os._exit(0)


if __name__ == '__main__':
    main()
