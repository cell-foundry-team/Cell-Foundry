#!/bin/bash
# Same 5-fold as run_kfold.sh but each train image also gets 4 colour/tone-jittered copies (finetune_human.py --color-aug-copies 4)
# and 20 epochs instead of 100, so the number of training crops stays equal (45 images x 20 = 9 x 100). Then kfold_predict_options.py
# (the same 13 options and picking rule) scores the check and held-out images, so the result compares directly with the first run.
#   bash experiments/human_bf_v1/run_kfold_coloraug.sh <splits-dir> <runs-root> <group-dir> [<seed>]
set -euo pipefail
SPLITS=$1; RUNS=$2; DATA=$3; SEED=${4:-0}
cd "$(dirname "$0")/../.."
for f in "$SPLITS"/human_bf_kfold*_v1_f*.json; do
  k=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['fold'])" "$f")
  echo "=== fold $k start $(date +%H:%M:%S)"
  cellpose-env/.venv/bin/python experiments/human_bf_v1/finetune_human.py --split-file "$f" --group-dir "$DATA" \
      --out-root "$RUNS/fold$k" --seed "$SEED" --label "cpdino-vitb-ft-coloraug-human-kfold-f$k-s$SEED" \
      --color-aug-copies 4 --n-epochs 20 --score-test
  echo "=== fold $k end $(date +%H:%M:%S)"
done
cellpose-env/.venv/bin/python experiments/human_bf_v1/kfold_predict_options.py --splits-dir "$SPLITS" --runs-root "$RUNS" --group-dir "$DATA" --out "$RUNS/eval_options"
echo ALL_DONE
