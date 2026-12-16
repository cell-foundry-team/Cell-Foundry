#!/bin/bash
# Train extra seeds of the human 5-fold (same settings as run_kfold.sh, only --seed differs), then kfold_seed_average.py.
# About 12 min per training: 2 extra seeds x 5 folds = about 2 h on an Apple M4 Pro. Seed 0 is the earlier run.
#   bash experiments/human_bf_v1/run_kfold_seeds.sh <splits-dir> <out-root> <group-dir> <seed0-runs-root> [<seed> <seed> ...]
set -euo pipefail
SPLITS=$1; OUT=$2; DATA=$3; SEED0=$4; shift 4
SEEDS=("${@:-1 2}")
[ $# -eq 0 ] && SEEDS=(1 2)
cd "$(dirname "$0")/../.."
for s in "${SEEDS[@]}"; do
  for f in "$SPLITS"/human_bf_kfold*_v1_f*.json; do
    k=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['fold'])" "$f")
    echo "=== seed $s fold $k start $(date +%H:%M:%S)"
    cellpose-env/.venv/bin/python experiments/human_bf_v1/finetune_human.py --split-file "$f" --group-dir "$DATA" \
        --out-root "$OUT/runs_seed$s/fold$k" --seed "$s" --label "cpdino-vitb-ft-raw-human-kfold-f$k-s$s" --score-test
    echo "=== seed $s fold $k end $(date +%H:%M:%S)"
  done
done
ROOTS=("$SEED0"); for s in "${SEEDS[@]}"; do ROOTS+=("$OUT/runs_seed$s"); done
cellpose-env/.venv/bin/python experiments/human_bf_v1/kfold_seed_average.py --splits-dir "$SPLITS" --runs-roots "${ROOTS[@]}" --group-dir "$DATA" --out "$OUT/eval_seed_average"
echo ALL_DONE
