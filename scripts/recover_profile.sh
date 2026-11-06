#!/usr/bin/env bash
# Non-uniform sparsity at the same parameter budget (2026-11-06): Qwen3-1.7B at 50% block 64,
# 1000 steps on FineWeb-Edu with the long runs' recipe. Sparsity rising or falling with depth,
# and the down projection pruned less or more than gate/up; then the hidden-state loss added
# to the logit distillation at two weights. The base is the block 64 row of recover_block_h100.csv.
#     bash scripts/recover_profile.sh results/recover_profile_h100.csv
set -u
OUT="${1:-results/recover_profile.csv}"
COMMON="--data fineweb-edu --train-tokens 20000000 --steps 1000 --block-size 64 --sparsity 0.5 --eval-every 250 --out $OUT"
BASE="--distill --lr 3e-4 --train-scope layers --other-lr-scale 0.33 --gradual-until 0.5"
run() {
    echo "CELL $*"
    uv run python scripts/heal.py $COMMON "$@" 2>&1 \
        | grep --line-buffered -E "^(step [0-9]+ eval|step [0-9]*(0|5)00 |ppl|teacher|pruned|healed|kept|gradual|windows|sparsity profile|\{)|Error|Traceback|out of memory" \
        | stdbuf -oL cut -c1-600
}
run $BASE --depth-span 0.4      # layer 3 at 0.3, layer 27 at 0.7
run $BASE --depth-span -0.4     # layer 3 at 0.7, layer 27 at 0.3
run $BASE --down-shift 0.2      # down_proj at 0.3, gate/up at 0.6
run $BASE --down-shift -0.2     # down_proj at 0.7, gate/up at 0.4
run $BASE --hidden-weight 1.0   # hidden-state loss beside the logit loss
run $BASE --hidden-weight 5.0
echo PROFILE_DONE
