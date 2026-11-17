#!/usr/bin/env bash
# The accuracy round of 2026-11-13 on one H100 80GB HBM3 (the accuracy track's card), Qwen3-1.7B
# at 50% block 64, 1000 steps of FineWeb-Edu per cell, WikiText-2 test unseen. Each stage is one
# question; the base is the long runs' recipe (docs/kernel-notes.md, 2026-11-13 entry).
#     bash scripts/accuracy_round.sh <band|regroup|profile|controls|all> [out.csv]
set -u
STAGE="${1:-all}"
OUT="${2:-results/accuracy_round_h100.csv}"
COMMON="--data fineweb-edu --train-tokens 20000000 --block-size 64 --sparsity 0.5 --out $OUT"
RECIPE="--distill --ce-weight 0.5 --lr 3e-4 --train-scope layers --other-lr-scale 0.33"
BASE="$RECIPE --steps 1000 --eval-every 250 --gradual-until 0.5 --depth-span -0.4"
run() {
    echo "CELL $*"
    uv run python scripts/heal.py $COMMON "$@" 2>&1 \
        | grep --line-buffered -E "^(step [0-9]+ eval|step [0-9]*(0|5)00 |ppl|teacher|pruned|healed|kept|gradual|windows|sparsity profile|regrouped|saved|\{)|Error|Traceback|out of memory" \
        | stdbuf -oL cut -c1-600
}
band() {     # how far apart are two runs of the same recipe? three seeds of the base
    run $BASE --seed 0
    run $BASE --seed 1
    run $BASE --seed 2
}
regroup() {  # does regrouping the intermediate neurons help, before and after recovery?
    run --steps 0                              # one-shot prune and refit, no training
    run --steps 0 --regroup-neurons
    run $RECIPE --steps 1000 --eval-every 250                      # one-shot layout, trained
    run $RECIPE --steps 1000 --eval-every 250 --regroup-neurons
    run $BASE --regroup-neurons                # the base with regrouping (against band's seed 0)
}
profile() {  # how steep should sparsity fall with depth, and do the first layers need to be dense?
    run $BASE --depth-span -0.6                    # replaces -0.4: layer 3 at 0.8, layer 27 at 0.2
    run $BASE --depth-span -0.8                    # 0.9 to 0.1
    run $BASE --skip-layers 1                      # only layer 0 dense, 0.7 at layer 1
}
controls() { # the same parameters removed in forms that need no new kernel, same recipe.
             # Written to its own file: heal.py gained a column after the first three stages ran.
    OUT="${OUT/accuracy_round/accuracy_controls}"
    COMMON="--data fineweb-edu --train-tokens 20000000 --block-size 64 --sparsity 0.5 --out $OUT"
    run $RECIPE --steps 1000 --eval-every 250 --structure neurons    # against regroup's one-shot block cell
    run $RECIPE --steps 1000 --eval-every 250 --structure two-four
    run $BASE --structure neurons                                    # against band's seed 0
}
case "$STAGE" in
    band) band ;;
    regroup) regroup ;;
    profile) profile ;;
    controls) controls ;;
    all) regroup; band; profile ;;   # regroup first: its two no-training cells fail fast
    *) echo "unknown stage $STAGE"; exit 2 ;;
esac
echo "ACCURACY_ROUND_${STAGE}_DONE"
