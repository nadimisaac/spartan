"""Repeated trials of a timing cell against the dense trials of the same GPU.

Reads CSVs written by train_timing.py or decode_bench.py with a `trial` column (one
process per trial), groups the rows into cells, and for every cell prints the number of
trials, the median and range of the metric, the gain over the dense cell's median, and a
two-sided Mann-Whitney U test of the cell's trials against the dense trials.

    uv run python scripts/significance.py results/paper_step_h100.csv
    uv run python scripts/significance.py results/paper_decode_h100.csv --out results/paper_decode_sig_h100.csv

The unit is a run, not a step inside a run: steps of one process share its clock state,
its allocator and its autotuner picks, so they are not independent. The test is exact
(the null distribution of the rank sum is enumerated, ties included through midranks), so
it needs no scipy and is right for five trials a side, where the smallest two-sided p is
2 / C(10, 5) = 0.0079. With fewer than four trials a side no result can reach 0.05.

The metric is chosen by the columns present: ms_per_step (training; lower is better,
gain = 1 - cell / dense) or tokens_per_sec (decode; higher is better, gain =
cell / dense - 1, and cells are also split by batch size and mode).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import statistics
from pathlib import Path

OUT_FIELDS = ["gpu", "cell", "metric", "n", "median", "min", "max", "dense_n", "dense_median",
              "gain_pct", "u", "p_two_sided", "min_possible_p"]
EXACT_LIMIT = 200_000  # largest number of splits enumerated; C(20, 10) = 184756


def midranks(values: list[float]) -> list[float]:
    """Ranks from 1, ties sharing the mean of the ranks they span."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def mann_whitney_u(a: list[float], b: list[float]) -> tuple[float, float]:
    """(U of sample a, exact two-sided p) for the hypothesis that a and b come from one
    distribution. U counts the pairs (x in a, y in b) with x > y, ties as a half.

    The p-value is the share of the C(n, len(a)) ways of labelling the pooled ranks whose
    rank sum is at least as far from its expectation as the observed one.
    """
    n1, n2 = len(a), len(b)
    if not n1 or not n2:
        raise ValueError("both samples need at least one value")
    if math.comb(n1 + n2, n1) > EXACT_LIMIT:
        raise ValueError(f"{n1} + {n2} trials: too many for the exact test (meant for small samples)")
    ranks = midranks(list(a) + list(b))
    observed = sum(ranks[:n1])
    expected = n1 * (n1 + n2 + 1) / 2
    dev = abs(observed - expected) - 1e-9
    total = extreme = 0
    for combo in itertools.combinations(ranks, n1):
        total += 1
        extreme += abs(sum(combo) - expected) >= dev
    return observed - n1 * (n1 + 1) / 2, extreme / total


def min_two_sided_p(n1: int, n2: int) -> float:
    """The smallest p the exact test can return for these sample sizes (no ties)."""
    return min(1.0, 2 / math.comb(n1 + n2, n1))


def _is_dense(r: dict) -> bool:
    return r["impl"] == "dense" and r.get("structure", "blocks") in ("", "blocks")


def cell_key(r: dict) -> str:
    """What makes two rows repeats of one cell (everything but the trial index)."""
    parts = [r["model"].split("/")[-1]]
    if "batch_size" in r and "tokens_per_sec" in r:
        parts += [f"batch{r['batch_size']}", r.get("mode", "")]
    if _is_dense(r):
        parts.append("dense")
    else:
        structure = r.get("structure") or "blocks"
        parts += [r["impl"], r.get("kernel", ""), structure, f"sp{r['sparsity']}"]
        if structure != "neurons":
            parts.append(f"b{r['block_size']}")
        if r.get("criterion") not in (None, "", "random"):
            parts.append(r["criterion"])
    return " ".join(p for p in parts if p)


def baseline_key(r: dict) -> str:
    return cell_key({**r, "impl": "dense", "structure": "blocks"})


def analyse(rows: list[dict]) -> list[dict]:
    """One output row per (gpu, cell), cells in first-seen order."""
    if not rows:
        return []
    metric = "ms_per_step" if "ms_per_step" in rows[0] else "tokens_per_sec"
    lower_is_better = metric == "ms_per_step"
    cells: dict[tuple[str, str], list[float]] = {}
    base_of: dict[tuple[str, str], tuple[str, str]] = {}
    for r in rows:
        if r[metric] in ("", None):
            continue  # a decode cell whose graph capture failed
        key = (r["gpu"], cell_key(r))
        cells.setdefault(key, []).append(float(r[metric]))
        base_of[key] = (r["gpu"], baseline_key(r))
    out = []
    for key, vals in cells.items():
        dense = cells.get(base_of[key], [])
        row = dict(gpu=key[0], cell=key[1], metric=metric, n=len(vals),
                   median=statistics.median(vals), min=min(vals), max=max(vals),
                   dense_n=len(dense), dense_median="", gain_pct="", u="", p_two_sided="",
                   min_possible_p="")
        if dense:
            dm = statistics.median(dense)
            ratio = row["median"] / dm
            row["dense_median"] = dm
            row["gain_pct"] = 100 * ((1 - ratio) if lower_is_better else (ratio - 1))
            if base_of[key] != key:
                row["u"], row["p_two_sided"] = mann_whitney_u(vals, dense)
                row["min_possible_p"] = min_two_sided_p(len(vals), len(dense))
        out.append(row)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="+", help="train_timing.py or decode_bench.py CSVs of one kind")
    p.add_argument("--out", default="", help="also write the table to this CSV")
    args = p.parse_args()

    rows = []
    for path in args.csv:
        with open(path, newline="") as f:
            rows += list(csv.DictReader(f))
    table = analyse(rows)
    for r in table:
        stat = ""
        if r["dense_median"] != "":
            stat = f"  gain {r['gain_pct']:+6.2f}%"
        if r["p_two_sided"] != "":
            stat += (f"  U={r['u']:g}  p={r['p_two_sided']:.4f} "
                     f"(smallest possible {r['min_possible_p']:.4f}, {r['n']} against {r['dense_n']})")
        print(f"{r['gpu']:24s} {r['cell']:58s} n={r['n']}  median {r['median']:10.3f} "
              f"[{r['min']:.3f}, {r['max']:.3f}]{stat}")
    if any(r["n"] < 4 or (r["dense_n"] and r["dense_n"] < 4) for r in table):
        print("note: with fewer than four trials a side no difference can reach p < 0.05")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=OUT_FIELDS)
            w.writeheader()
            w.writerows(table)


if __name__ == "__main__":
    main()
