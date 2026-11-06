#!/usr/bin/env bash
# Longer recovery runs (2026-11-06) with the screen's winners combined: distillation at
# lr 3e-4 for the MLP weights, attention and norms trainable at a third of that, block
# sparsity raised gradually over the first half of the run. 4000 steps = 33M tokens of
# FineWeb-Edu. The last cell is the fair control: Qwen3-0.6B distilled from the same
# teacher for the same number of steps.
#     bash scripts/recover_long.sh results/recover_long_h100.csv
set -u
OUT="${1:-results/recover_long.csv}"
COMMON="--data fineweb-edu --train-tokens 40000000 --steps 4000 --block-size 64 --eval-every 500 --out $OUT"
run() {
    echo "CELL $*"
    uv run python scripts/heal.py $COMMON "$@" 2>&1 \
        | grep --line-buffered -E "^(step [0-9]+ eval|step [0-9]*(0|5)00 |ppl|teacher|pruned|healed|kept|gradual|windows|\{)|Error|Traceback|out of memory" \
        | stdbuf -oL cut -c1-600
}
run --sparsity 0.5 --distill --lr 3e-4 --train-scope layers --other-lr-scale 0.33 --gradual-until 0.5
run --sparsity 0.8 --distill --lr 3e-4 --train-scope layers --other-lr-scale 0.33 --gradual-until 0.5
run --model Qwen/Qwen3-0.6B --sparsity 0 --distill --teacher Qwen/Qwen3-1.7B --lr 2e-5 --train-scope layers
echo LONG_DONE
