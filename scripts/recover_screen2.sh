#!/usr/bin/env bash
# Second recovery screen (2026-11-06): Qwen3-1.7B at 50% block 64, 1000 steps on FineWeb-Edu,
# WikiText-2 test out of domain. The base is the recipe the long runs used (distillation at
# lr 3e-4, attention and norms at a third, sparsity raised over the first half); each cell
# changes one thing about it. The base itself is the block 64 row of recover_block_h100.csv.
#     bash scripts/recover_screen2.sh results/recover_screen2_h100.csv
set -u
OUT="${1:-results/recover_screen2.csv}"
COMMON="--data fineweb-edu --train-tokens 20000000 --steps 1000 --block-size 64 --sparsity 0.5 --eval-every 250 --out $OUT"
BASE="--lr 3e-4 --train-scope layers --other-lr-scale 0.33 --gradual-until 0.5"
run() {
    echo "CELL $*"
    uv run python scripts/heal.py $COMMON "$@" 2>&1 \
        | grep --line-buffered -E "^(step [0-9]+ eval|step [0-9]*(0|5)00 |ppl|teacher|pruned|healed|kept|gradual|windows|\{)|Error|Traceback|out of memory" \
        | stdbuf -oL cut -c1-600
}
run $BASE                                   # next-token loss instead of distillation
run --distill --lr 3e-4 --train-scope layers --other-lr-scale 0.33   # one-shot prune and refit instead of gradual
run --distill $BASE --ce-weight 0.5         # distillation plus half-weight next-token loss
run --distill $BASE --kd-temp 2.0           # softer teacher
run --distill $BASE --other-lr-scale 1.0    # attention and norms at the full learning rate
run --distill --lr 5e-4 --train-scope layers --other-lr-scale 0.33 --gradual-until 0.5
run --distill --lr 1e-3 --warmup 100 --train-scope layers --other-lr-scale 0.33 --gradual-until 0.5
run --distill $BASE --criterion magnitude   # which blocks: magnitude instead of Wanda
run --distill $BASE --criterion random      # which blocks: random layouts
echo SCREEN2_DONE
