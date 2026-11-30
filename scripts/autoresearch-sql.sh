#!/bin/sh
# Из корня изолированной копии. Каждый новый ARM_DIR получает первые попытки.
set -eu
action=${1:?phase: preflight, bird, bird-score, browse-service, browse, browse-score}
freeze=${2:?absolute frozen directory}
arm=${3:?absolute artifact directory}
case "$freeze:$arm" in /*:/*) ;; *) exit 2 ;; esac
mkdir -p "$arm"
export PYTHONPATH="$PWD/src:$PWD/data/text-retrieval/browsecomp-plus/python-tools"
export PYTHONDONTWRITEBYTECODE=1
python=.venv/bin/python
bird="$freeze/bird500-sql"
browse="$PWD/data/text-retrieval/browsecomp-plus"
port=${AUTORESEARCH_PORT:-18095}

case "$action" in
    preflight)
        "$python" scripts/autoresearch_sql.py verify "$freeze"
        "$python" -c 'from dotenv import load_dotenv; from search_rl_env.agent.auth import load_api_key; load_dotenv(); assert load_api_key()'
        "$python" -m pip list --format=freeze > "$arm/packages.txt" 2>/dev/null ||
            "$python" -c 'from importlib.metadata import distributions; print("\n".join(sorted({f"{d.name}=={d.version}" for d in distributions()})))' > "$arm/packages.txt"
        git rev-parse HEAD > "$arm/git-commit.txt"
        git diff HEAD --binary > "$arm/working.diff"
        ;;
    bird)
        target="$arm/bird"
        mkdir -p "$target"
        for file in run.py db.py public.json; do cp "$bird/$file" "$target/$file"; done
        "$python" -u "$target/run.py" sqlite
        ;;
    bird-score)
        target="$arm/bird"
        mkdir -p "$target/private"
        cp "$bird/private/refs.json" "$target/private/refs.json"
        cp "$bird/score.py" "$target/score.py"
        # Оцениваем имеющиеся траектории без ожидания отсутствующих эпизодов.
        PYTHONPATH="$target:$PYTHONPATH" "$python" scripts/autoresearch_sql.py bird-score "$target"
        ;;
    browse-service)
        exec "$python" -u examples/serve_browsecomp_dense.py \
            --bm25-manifest "$browse/bm25.json" --bm25-index "$browse/index/bm25" \
            --snapshot "$browse/qwen-faiss" --anserini-jar "$browse/runtime/anserini-1.2.1-fatjar.jar" \
            --jvm "$browse/runtime/jdk-21.0.13+9-jre/Contents/Home/lib/server/libjvm.dylib" \
            --budget-usd 1 --embedding-concurrency 4 --port "$port" --service-manifest "$arm/browse-service.json"
        ;;
    browse)
        service_dir=${4:?absolute service artifact directory}
        curl --silent --show-error --fail "http://127.0.0.1:$port/usage" > "$arm/embedding-before.json"
        "$python" -u examples/run_text_retrieval.py run \
            --benchmark browsecomp-plus --dataset-revision 144cff8e35b5eaef7e526346aa60774a9deb941f \
            --questions "$browse/input/queries.tsv" --count 100 --concurrency 9 --seed 42 \
            --reference-url "http://127.0.0.1:$port" --reference-manifest "$service_dir/browse-service.json" \
            --model-id qwen/qwen3.6-35b-a3b --openrouter-provider akashml \
            --openrouter-max-price 0.30 1.50 --budget-usd 12 --request-reserve-usd 0.04 \
            --retrieval-policy bounded --max-steps 12 --max-tokens 2048 --search-snippet-chars 2000 \
            --output "$arm/browse"
        curl --silent --show-error --fail "http://127.0.0.1:$port/usage" > "$arm/embedding-after.json"
        ;;
    browse-score)
        "$python" examples/run_text_retrieval.py evaluate \
            --run "$arm/browse" --qrels "$browse/input/qrel_evidence.txt" --report "$arm/browse/evaluation.json"
        ;;
    *) exit 2 ;;
esac
