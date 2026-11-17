"""Zero-shot task accuracy for a model directory or hub name, one CSV row per (model, task).

Perplexity on two text sets is not enough for an accuracy claim about a pruned model:
the pruning literature has models that hold perplexity at 50% sparsity and lose on
tasks. This scores multiple-choice tasks through the LM Evaluation Harness, the suite
Minitron and Sparse Llama report, so the teacher, the small dense control and the
pruned models sit in one table:

    uv pip install lm-eval          # not in the lock; pods install it for this script
    uv run python scripts/task_eval.py --model Qwen/Qwen3-1.7B --model Qwen/Qwen3-0.6B \\
        --model results/checkpoints/blocks50 --out results/task_eval_h100.csv

A directory written by `heal.py --save` loads as an ordinary dense model whose dropped
blocks are zero, so the score is the pruned model's; no sparse kernel is involved.
`--limit N` scores the first N documents of each task (the standard error column says
what that costs).
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

FIELDS = ["model", "task", "metric", "value", "stderr", "limit", "seconds", "gpu"]
DEFAULT_TASKS = "arc_easy,arc_challenge,hellaswag,piqa,winogrande,boolq"


def rows_from_results(model: str, results: dict, limit, seconds: float, gpu: str) -> list[dict]:
    """One row per task from the harness's `results` dict: the accuracy metric (keys look
    like "acc,none") and its standard error ("acc_stderr,none")."""
    rows = []
    for task, metrics in sorted(results.items()):
        for key, value in metrics.items():
            name = key.split(",")[0]
            if name != "acc" or not isinstance(value, (int, float)):
                continue
            stderr = metrics.get(key.replace("acc", "acc_stderr", 1), "")
            rows.append(dict(model=model, task=task, metric=name, value=round(float(value), 4),
                             stderr=round(float(stderr), 4) if isinstance(stderr, (int, float)) else "",
                             limit=limit if limit else "", seconds=round(seconds, 1), gpu=gpu))
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="append", required=True, help="hub name or heal.py --save directory")
    p.add_argument("--tasks", default=DEFAULT_TASKS)
    p.add_argument("--limit", type=int, default=0, help="documents per task (0: all)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out", default="results/task_eval.csv")
    args = p.parse_args()

    import torch
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for name in args.model:
        t0 = time.time()
        lm = HFLM(pretrained=name, dtype="bfloat16", batch_size=args.batch_size)
        res = simple_evaluate(model=lm, tasks=args.tasks.split(","), limit=args.limit or None)
        rows = rows_from_results(name, res["results"], args.limit, time.time() - t0, gpu)
        new_file = not out.exists()
        with out.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new_file:
                w.writeheader()
            w.writerows(rows)
        for r in rows:
            print(f"{name} {r['task']} acc {r['value']} +- {r['stderr']}", flush=True)
        del lm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"appended to {out}")


if __name__ == "__main__":
    main()
