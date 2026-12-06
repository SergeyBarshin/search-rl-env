"""Сохраняет полные агрегаты каждой завершённой конфигурации для статьи."""
import json
import time
from pathlib import Path
p=Path(__file__).resolve().parent
dst=Path('docs/results/browsecomp-exp2-replay1000.json')
while True:
    if (p/'quality.json').exists():
        q=json.loads((p/'quality.json').read_text())
        q.update(mlflow_run_id=(p/'mlflow-run-id').read_text().strip(),dense_baseline='browsecomp-nemotron-replay1000.json',candidate_channels=['FTS5 BM25', 'Nemotron-3-Embed-1B-NVFP4'],rrf_k=60,candidates_per_channel=100,rerank_depth=100,max_result_chars=5000,max_snippet_chars=2000)
        q['completed_profiles']=list(q['metrics'])
        q['rerankers_pending']=[m for m in q['models'] if m not in q['metrics']]
        if (p/'job-result.json').exists():
            state=json.loads((p/'job-result.json').read_text())['status']
            q['batch_state']=state['state']
            q['batch_run_seconds']=float(state['runDuration'].rstrip('s'))
            q['compute_estimate_usd']=q['batch_run_seconds']*0.402748/3600
        updated=json.dumps(q,ensure_ascii=False,indent=2)+'\n'
        if not dst.exists() or dst.read_text()!=updated:
            tmp=dst.with_suffix('.tmp')
            tmp.write_text(updated);tmp.replace(dst)
        if 'batch_state' in q:break
    time.sleep(20)
