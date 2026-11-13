#!/usr/bin/env bash
# The 2026-11-12 Triton round (docs/kernel-notes.md, same date), one stage per call:
#   scripts/triton_speed_round.sh <gpu tag: a100|h100> <stage>
# Stages: tests, budget, pair_probe, pair_step, loops, evict, density, decode
# Every stage appends to results/*_<tag>_t39*.csv and prints a <STAGE>_DONE marker.
set -u
tag=$1; stage=$2
filt() { grep --line-buffered -vE '^\s*$|it/s\]|s/it\]' | stdbuf -oL cut -c1-260; }
case $stage in
tests_new)
  uv run pytest tests/gpu/test_blocksparse_v2.py -q -x -k "pair or switches or density or fused" 2>&1 | tail -25
  ;;
tests)
  uv run python -c 'import torch, triton; print("versions", torch.__version__, triton.__version__, torch.cuda.get_device_name(0))'
  # the CUDA extension is the unchanged control and takes minutes to build: left out
  uv run pytest tests/gpu -q -x -k "not cuda" --ignore tests/gpu/test_blocksparse_cuda.py 2>&1 | tail -25
  ;;
budget)
  for sp in 0.5 0.8; do
    uv run python scripts/mlp_budget.py --sparsity $sp --layers 28 \
      --out results/mlp_budget_${tag}_1p7b_sp${sp#0.}0_t39.csv 2>&1 | filt | tail -45
  done
  ;;
pair_probe)
  for sp in 0.5 0.8; do
    uv run python scripts/kernel_probe.py --regime train --pair --autotuned-only --shapes gate_up \
      --sparsity $sp --out results/probe_pair_${tag}_t39.csv 2>&1 | filt
  done
  ;;
pair_step)
  uv run python scripts/train_timing.py --impl dense --out results/train_timing_${tag}_t39_pair0.csv 2>&1 \
    | grep --line-buffered -E '^\{|Error|Traceback' | stdbuf -oL cut -c1-420
  # pair 2 = the pair with its input gradient left as two products (SPARTAN_V2_PAIR_SUM=0)
  for sp in 0.5 0.8; do for bs in 64 128; do for pair in 0 1 2; do
    rm -rf results/checkpoints
    SPARTAN_V2_PAIR=$(( pair > 0 )) SPARTAN_V2_PAIR_SUM=$(( pair < 2 )) uv run python scripts/train_timing.py --impl io_aware --sparsity $sp \
      --block-size $bs --kernel v2 --out results/train_timing_${tag}_t39_pair${pair}.csv 2>&1 \
      | grep --line-buffered -E '^\{|round trip|Error|Traceback' | stdbuf -oL cut -c1-420
  done; done; done
  rm -rf results/checkpoints
  ;;
loops)
  uv run python scripts/kernel_probe.py --regime train --blocks 64 --sparsity 0.5 --top 8 \
    --dxs-grid "TILE_M=256,512;TILE_N=64;TILE_K=64;TRANS_DOT=0,1;num_warps=8;num_stages=3;LOOP_STAGES=none,3,4;LOOP_UNROLL=none,2" \
    --sdd-grid "TILE_M=64;TILE_I=64;TILE_J=128,256;num_warps=4,8;num_stages=3;LOOP_STAGES=none,3,4;LOOP_UNROLL=none,2" \
    --out results/probe_loops_${tag}_t39.csv 2>&1 | filt
  ;;
evict)
  uv run python scripts/kernel_probe.py --regime decode --hidden 4096 --inter 12288 --m 1 16 \
    --blocks 64 --sparsity 0.5 --decode-modes direct --top 8 \
    --dxs-grid "TILE_N=32,64;TILE_K=64,128;SPLIT_K=1;num_stages=3;EVICT_S=,evict_first;EVICT_A=,evict_last" \
    --out results/probe_evict_${tag}_t39.csv 2>&1 | filt
  ;;
density)
  for on in 0 1; do
    SPARTAN_V2_TUNE_BY_DENSITY=$on uv run python scripts/kernel_probe.py --regime train --blocks 64 \
      --sparsity 0.5 0.8 0.9 --autotuned-only --out results/probe_density${on}_${tag}_t39.csv 2>&1 | filt
  done
  ;;
decode)
  m=Qwen/Qwen3-8B
  uv run python scripts/decode_bench.py --model $m --impl dense --cuda-graph --batch-sizes 1 16 \
    --out results/decode_graph_8b_${tag}_t39_fused1.csv 2>&1 | grep --line-buffered -E '^\{|Error|Traceback' | stdbuf -oL cut -c1-420
  for sp in 0.5 0.8; do for fused in 0 1; do
    SPARTAN_V2_FUSED_DECODE=$fused uv run python scripts/decode_bench.py --model $m --impl io_aware \
      --kernel v2 --block-size 64 --sparsity $sp --cuda-graph --batch-sizes 1 16 \
      --out results/decode_graph_8b_${tag}_t39_fused${fused}.csv 2>&1 \
      | grep --line-buffered -E '^\{|Error|Traceback' | stdbuf -oL cut -c1-420
  done; done
  ;;
*) echo "unknown stage $stage"; exit 2;;
esac
echo "$(echo $stage | tr a-z A-Z)_DONE"
