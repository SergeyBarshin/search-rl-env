#!/bin/bash
set -euo pipefail
R=runs/agent-search/browsecomp-exp2-official830
B=runs/agent-search/browsecomp-exp2
export CLOUDSDK_CONFIG=$(cat "$B/sdk-dir")
cp "$B/sdk-dir" "$R/sdk-dir"
gcloud storage cp --no-clobber "$R"/*.manifest.json "$R"/*.json.gz gs://os-jev-ru-search-checkpoints/inputs/
while ! test -s "$B/job-result.json"; do sleep 50; done
gcloud batch jobs submit browsecomp-official830-nvfp4 --project os-jev-ru --location us-central1 --config "$R/job.json" --format=json > "$R/embed-submitted.json"
while true; do
 if state=$(gcloud batch jobs describe browsecomp-official830-nvfp4 --project os-jev-ru --location us-central1 --format='value(status.state)'); then
 case "$state" in SUCCEEDED) break;; FAILED) exit 1;; esac
 fi
 sleep 50
done
mkdir -p "$R/vectors"
gcloud storage cp "$(cat "$R/vectors-prefix")*.npz" "$R/vectors/"
gcloud batch jobs describe browsecomp-official830-nvfp4 --project os-jev-ru --location us-central1 --format=json > "$R/embed-result.json"
.venv/bin/python "$R/prepare_pool.py"
.venv/bin/python "$R/dispatch.py" > "$R/dispatch.log" 2>&1 &
upload=$!
while ! test -s "$R/submitted.json"; do kill -0 "$upload"; sleep 5; done
/private/tmp/l4-perf-mlflow/bin/python "$R/track.py" > "$R/tracking.log" 2>&1 &
tracking=$!
.venv/bin/python "$R/publish.py" > "$R/publish.log" 2>&1 &
publish=$!
.venv/bin/python "$R/monitor.py" > "$R/monitor.log" 2>&1
wait "$upload" "$tracking" "$publish"
