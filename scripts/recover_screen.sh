#!/usr/bin/env bash
# Screening grid for the accuracy work (2026-11-06): Qwen3-1.7B at 50% block sparsity,
# block 64, 1000 steps on FineWeb-Edu, WikiText-2 test out of domain. Each cell changes
# one thing about the recovery recipe; the last two are the fair small dense control
# (Qwen3-0.6B distilled from the same teacher).
#     bash scripts/recover_screen.sh results/recover_screen_h100.csv
set -u
OUT="${1:-results/recover_screen.csv}"
COMMON="--data fineweb-edu --train-tokens 20000000 --steps 1000 --block-size 64 --eval-every 250 --out $OUT"
run() {
    echo "CELL $*"
    uv run python scripts/heal.py $COMMON "$@" 2>&1 | grep --line-buffered -E "^(step [0-9]+ eval|step (0|500|999) |ppl|teacher|pruned|healed|kept|gradual|windows|\{)|Error|Traceback|CUDA out" | stdbuf -oL cut -c1-600
}
run --sparsity 0.5 --distill --lr 1e-4
run --sparsity 0.5 --distill --lr 2e-5
run --sparsity 0.5 --lr 2e-5
run --sparsity 0.5 --distill --lr 3e-4
run --sparsity 0.5 --distill --lr 1e-4 --train-scope layers
run --sparsity 0.5 --distill --lr 1e-4 --gradual-until 0.6
run --model Qwen/Qwen3-0.6B --sparsity 0 --distill --teacher Qwen/Qwen3-1.7B --lr 2e-5 --train-scope layers
run --model Qwen/Qwen3-0.6B --sparsity 0 --distill --teacher Qwen/Qwen3-1.7B --lr 1e-4 --train-scope layers
echo SCREEN_DONE
