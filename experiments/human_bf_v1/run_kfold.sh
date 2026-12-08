#!/bin/bash
# Train cpdino-vitb on each fold (seed 0), score the held-out images with the default settings, then run kfold_eval.py.
# About 12 min per fold on an Apple M4 Pro (60 min for 5 folds). Keep the Mac awake and close heavy apps.
#   bash experiments/human_bf_v1/run_kfold.sh <splits-dir> <runs-root> <group-dir> [<seed>]
set -euo pipefail
SPLITS=$1; RUNS=$2; DATA=$3; SEED=${4:-0}; BASEW=${5:-}   # optional 5th argument: start from these weights (e.g. pig-trained)
TAG=""; EXTRA=(); if [ -n "$BASEW" ]; then TAG="pigpre-"; EXTRA=(--base-weights "$BASEW"); fi
cd "$(dirname "$0")/../.."
for f in "$SPLITS"/human_bf_kfold*_v1_f*.json; do
  k=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['fold'])" "$f")
  echo "=== fold $k start $(date +%H:%M:%S)"
  cellpose-env/.venv/bin/python experiments/human_bf_v1/finetune_human.py --split-file "$f" --group-dir "$DATA" \
      --out-root "$RUNS/fold$k" --seed "$SEED" --label "cpdino-vitb-${TAG}ft-raw-human-kfold-f$k-s$SEED" --score-test ${EXTRA[@]+"${EXTRA[@]}"}
  echo "=== fold $k end $(date +%H:%M:%S)"
done
cellpose-env/.venv/bin/python experiments/human_bf_v1/kfold_eval.py --splits-dir "$SPLITS" --runs-root "$RUNS" --group-dir "$DATA" --out "$RUNS/eval"
echo ALL_DONE
