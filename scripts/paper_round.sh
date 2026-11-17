#!/usr/bin/env bash
# The paper's frozen run (docs/gpu-session-checklist.md, Session 3), one stage per call:
#   scripts/paper_round.sh <gpu tag: a100|h100> <stage>
# Stages, in the order to run them:
#   versions tests budget blocks step step_trials decode decode_trials two_four ladder
#   same_model (H100 only) significance
# Every stage writes results/paper_<stage>*_<tag>.csv and prints a <STAGE>_DONE marker.
# Rules the stages keep: one sparsity per process, trials are separate processes with the
# cells interleaved and dense first and last, checkpoints deleted between training runs.
# TRIALS (default 5) is the number of runs per headline cell, the stage-`step`/`decode`
# run counting as trial 0. Not yet run on a GPU: written on the laptop on 2026-11-16.
set -u
tag=$1; stage=$2
mkdir -p results  # a fresh pod has none: the sync leaves results/ out
TRIALS=${TRIALS:-5}
M8B=Qwen/Qwen3-8B
SAVED=results/checkpoints/base_sp50
filt() { grep --line-buffered -vE '^\s*$|it/s\]|s/it\]' | stdbuf -oL cut -c1-260; }
rowfilt() { grep --line-buffered -E '^\{|round trip|tokens_match|capture failed|Error|Traceback' | stdbuf -oL cut -c1-420; }

# One training-step run; arguments after the output file go to train_timing.py.
step() {
  local out=$1; shift
  rm -rf results/checkpoints/*.pt
  uv run python scripts/train_timing.py --out "$out" "$@" 2>&1 | rowfilt
}
# One decode run on the CUDA-graph path.
decode() {
  local out=$1; shift
  uv run python scripts/decode_bench.py --cuda-graph --out "$out" "$@" 2>&1 | rowfilt
}
ALL_OFF="SPARTAN_V2_PREFETCH=0 SPARTAN_V2_PAIR=0 SPARTAN_V2_TUNE_BY_DENSITY=0 SPARTAN_V2_FUSED_DECODE=0 SPARTAN_V2_DECODE_EVICT=0"
# Run a shell function with kernel switches set: with "<VAR=0 ...>" <function> <args>.
with() { local vars=$1; shift; ( export $vars; "$@" ); }

case $stage in
versions)
  out=results/paper_versions_${tag}.csv
  echo "commit,torch,triton,gpu" > $out
  uv run python -c 'import subprocess, torch, triton
c = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "no-git-on-pod"
print(",".join([c, torch.__version__, triton.__version__, torch.cuda.get_device_name(0)]))' | tee -a $out
  ;;
tests)
  # pinned tiles: two minutes, catches a broken build. The autotuned suite is 55 minutes
  # and is run on the A100 only (TESTS=autotuned).
  if [ "${TESTS:-pinned}" = autotuned ]; then
    uv run pytest tests/gpu -q -x -k "not cuda" --ignore tests/gpu/test_blocksparse_cuda.py 2>&1 | tail -25
  else
    SPARTAN_V2_CONFIG=TILE_M=64,TILE_N=16,TILE_K=64,SPLIT_K=1,GROUP_M=8,num_warps=4,num_stages=3 \
      uv run pytest tests/gpu/test_blocksparse_v2.py tests/gpu/test_linear_equivalence.py -q -k "not cuda" \
        --deselect tests/gpu/test_blocksparse_v2.py::test_density_keyed_autotune_tunes_each_sparsity 2>&1 | tail -25
    # deselected: it counts autotuner cache entries, and a pinned single config is never cached
  fi
  ;;
budget)
  # nine products and the reduced-width control, one sparsity per process
  for sp in 0.5 0.65 0.8 0.9; do
    uv run python scripts/mlp_budget.py --sparsity $sp --layers 28 --reduced-width \
      --out results/paper_budget_1p7b_sp${sp#0.}_${tag}.csv 2>&1 | filt | tail -60
  done
  for sp in 0.5 0.8; do
    uv run python scripts/mlp_budget.py --sparsity $sp --hidden 4096 --inter 12288 \
      --reduced-width --out results/paper_budget_8b_sp${sp#0.}_${tag}.csv 2>&1 | filt | tail -60
  done
  ;;
blocks)
  for sp in 0.5 0.8; do
    uv run python scripts/kernel_probe.py --regime train --autotuned-only --blocks 16 32 64 128 \
      --sparsity $sp --out results/paper_blocks_train_${tag}.csv 2>&1 | filt
    uv run python scripts/kernel_probe.py --regime decode --autotuned-only --hidden 4096 --inter 12288 \
      --m 1 16 --blocks 16 32 64 128 --sparsity $sp --out results/paper_blocks_decode_${tag}.csv 2>&1 | filt
  done
  ;;
step)
  out=results/paper_step_${tag}.csv
  step $out --impl dense
  step $out --impl triton_dense
  step $out --impl masked --sparsity 0.5 --block-size 64
  step $out --impl io_aware --kernel tillet --sparsity 0.5 --block-size 64
  for sp in 0.5 0.65 0.8 0.9; do for bs in 64 128; do
    step $out --impl io_aware --kernel v2 --sparsity $sp --block-size $bs
  done; done
  for bs in 16 32; do
    step $out --impl io_aware --kernel v2 --sparsity 0.5 --block-size $bs
  done
  for sp in 0.5 0.8; do
    step $out --impl dense --structure neurons --sparsity $sp
  done
  ;;
step_trials)
  # trials 1 .. TRIALS-1 of the headline cells (trial 0 is the `step` stage), interleaved,
  # with one more dense run at the very end so pod drift shows in the dense spread
  out=results/paper_step_${tag}.csv
  for t in $(seq 1 $((TRIALS - 1))); do
    step $out --trial $t --impl dense
    for sp in 0.5 0.8; do for bs in 64 128; do
      step $out --trial $t --impl io_aware --kernel v2 --sparsity $sp --block-size $bs
    done; done
    step $out --trial $t --impl dense --structure neurons --sparsity 0.5
  done
  step $out --trial $TRIALS --impl dense
  ;;
decode)
  out=results/paper_decode_${tag}.csv
  B="--batch-sizes 1 4 16 32 64"
  decode $out --model $M8B --impl dense $B
  decode $out --model $M8B --impl masked --sparsity 0.5 --block-size 64 --batch-sizes 1 16
  for sp in 0.5 0.8; do
    decode $out --model $M8B --impl io_aware --kernel v2 --sparsity $sp --block-size 64 $B
    decode $out --model $M8B --impl io_aware --kernel v2 --sparsity $sp --block-size 128 --batch-sizes 1 16
    decode $out --model $M8B --impl dense --structure neurons --sparsity $sp $B
  done
  out=results/paper_decode_1p7b_${tag}.csv
  decode $out --impl dense --batch-sizes 1 4 16
  for sp in 0.5 0.8; do
    decode $out --impl io_aware --kernel v2 --sparsity $sp --block-size 64 --batch-sizes 1 4 16
  done
  ;;
decode_trials)
  out=results/paper_decode_${tag}.csv
  for t in $(seq 1 $((TRIALS - 1))); do
    decode $out --trial $t --model $M8B --impl dense --batch-sizes 1
    for sp in 0.5 0.8; do
      decode $out --trial $t --model $M8B --impl io_aware --kernel v2 --sparsity $sp --block-size 64 --batch-sizes 1
    done
  done
  decode $out --trial $TRIALS --model $M8B --impl dense --batch-sizes 1
  ;;
two_four)
  uv run python scripts/two_four_baseline.py --regime train --m 8192 --alg-sweep \
    --out results/paper_two_four_train_${tag}.csv 2>&1 | filt
  uv run python scripts/two_four_baseline.py --regime decode --hidden 4096 --inter 12288 --m 1 64 \
    --alg-sweep --out results/paper_two_four_decode_${tag}.csv 2>&1 | filt
  ;;
ladder)
  # Each rung adds one component to the one before, at 50%. The last rung of each list is
  # the default kernel, already measured by the budget, step and decode stages.
  # Nine products (the pair and the decode switches do not reach isolated products):
  env SPARTAN_V2_PREFETCH=0 SPARTAN_V2_TUNE_BY_DENSITY=0 uv run python scripts/mlp_budget.py \
    --sparsity 0.5 --out results/paper_ladder_budget_noprefetch_${tag}.csv 2>&1 | filt | tail -40
  # Training step: Tillet's kernel is in the `step` stage; then ours with everything off,
  # then the prefetch, then (default, `step` stage) the pair.
  for bs in 64 128; do
    with "$ALL_OFF" step results/paper_ladder_step_alloff_${tag}.csv --impl io_aware --kernel v2 --sparsity 0.5 --block-size $bs
    with "SPARTAN_V2_PAIR=0 SPARTAN_V2_TUNE_BY_DENSITY=0" step results/paper_ladder_step_prefetch_${tag}.csv \
      --impl io_aware --kernel v2 --sparsity 0.5 --block-size $bs
  done
  # Dense and the default kernel again in this stage, so the rungs are compared with runs
  # on the same pod even when the `step` stage ran on another one.
  step results/paper_ladder_step_dense_${tag}.csv --impl dense
  for bs in 64 128; do
    step results/paper_ladder_step_final_${tag}.csv --impl io_aware --kernel v2 --sparsity 0.5 --block-size $bs
  done
  step results/paper_ladder_step_tillet_${tag}.csv --impl io_aware --kernel tillet --sparsity 0.5 --block-size 64
  # Decode, 8B, batch 1 and 16: everything off, + prefetch, + fused launch, then (default) + eviction hint.
  D="--model $M8B --impl io_aware --kernel v2 --sparsity 0.5 --block-size 64 --batch-sizes 1 16"
  decode results/paper_ladder_decode_dense_${tag}.csv --model $M8B --impl dense --batch-sizes 1 16
  with "$ALL_OFF" decode results/paper_ladder_decode_alloff_${tag}.csv $D
  with "SPARTAN_V2_FUSED_DECODE=0 SPARTAN_V2_DECODE_EVICT=0" decode results/paper_ladder_decode_prefetch_${tag}.csv $D
  with "SPARTAN_V2_DECODE_EVICT=0" decode results/paper_ladder_decode_fused_${tag}.csv $D
  decode results/paper_ladder_decode_final_${tag}.csv $D
  # The sparsity key only matters when one process holds several sparsities.
  for on in 0 1; do
    SPARTAN_V2_TUNE_BY_DENSITY=$on uv run python scripts/kernel_probe.py --regime train --blocks 64 \
      --sparsity 0.5 0.8 0.9 --autotuned-only --out results/paper_ladder_density${on}_${tag}.csv 2>&1 | filt
  done
  ;;
same_model)
  # Speed for the model whose perplexity is quoted. On the H100: recover 1000 steps of the
  # base recipe and save it (the layout is fixed once gradual pruning ends at step 500).
  # On the A100: copy $SAVED/spartan_layouts.pt there first; only the timing rows run.
  if [ ! -f $SAVED/spartan_layouts.pt ]; then
    [ "$tag" = h100 ] || { echo "copy $SAVED/spartan_layouts.pt to this pod first"; exit 3; }
    uv run python scripts/heal.py --data fineweb-edu --train-tokens 20000000 --block-size 64 \
      --sparsity 0.5 --distill --ce-weight 0.5 --lr 3e-4 --train-scope layers --other-lr-scale 0.33 \
      --steps 1000 --eval-every 250 --gradual-until 0.5 --depth-span -0.4 --save $SAVED \
      --out results/paper_same_model_recovery_${tag}.csv 2>&1 \
      | grep --line-buffered -E "^(step [0-9]+ eval|ppl|teacher|pruned|healed|saved|\{)|Error|Traceback|out of memory" \
      | stdbuf -oL cut -c1-600
  fi
  # the layouts file is kept through the checkpoint cleanup: `step` deletes only *.pt one level up
  step results/paper_same_model_step_${tag}.csv --impl dense
  step results/paper_same_model_step_${tag}.csv --impl io_aware --kernel v2 --block-size 64 --layouts $SAVED
  step results/paper_same_model_step_${tag}.csv --impl io_aware --kernel v2 --block-size 64 --sparsity 0.5
  decode results/paper_same_model_decode_${tag}.csv --impl dense --batch-sizes 1 16
  decode results/paper_same_model_decode_${tag}.csv --impl io_aware --kernel v2 --block-size 64 --layouts $SAVED --batch-sizes 1 16
  if [ "$tag" = h100 ] && [ -f $SAVED/config.json ]; then
    uv run python scripts/task_eval.py --model Qwen/Qwen3-1.7B --model $SAVED \
      --out results/paper_same_model_tasks_${tag}.csv 2>&1 | filt | tail -30
  fi
  ;;
significance)
  uv run python scripts/significance.py results/paper_step_${tag}.csv --out results/paper_step_sig_${tag}.csv
  uv run python scripts/significance.py results/paper_decode_${tag}.csv --out results/paper_decode_sig_${tag}.csv
  ;;
*) echo "unknown stage $stage"; exit 2;;
esac
echo "$(echo $stage | tr a-z A-Z)_DONE"
