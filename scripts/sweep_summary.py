"""Print a kernel sweep CSV as speed-relative-to-cuBLAS tables.

    uv run python scripts/sweep_summary.py results/kernel_sweep_a100.csv [--dtype bf16] [--ops blocksparse_v2 tillet_dds]

One table per (shape, sparsity): rows are M, columns block size, each cell is
ms(op) / ms(torch_dense) for every requested op, so < 1 means faster than cuBLAS.
"""

from __future__ import annotations

import argparse
import csv


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--ops", nargs="+", default=["blocksparse_v2", "tillet_dds"])
    p.add_argument("--sparsity", nargs="+", type=float, default=[0.5, 0.8])
    a = p.parse_args()

    ms: dict[tuple, float] = {}
    shapes, ms_values, blocks = set(), set(), set()
    for r in csv.DictReader(open(a.csv)):
        if r["dtype"] != a.dtype or r["error"] or not r["ms"]:
            continue
        key = (r["shape_name"], int(r["M"]), float(r["sparsity"]), int(r["block_size"]))
        ms[key + (r["op"],)] = float(r["ms"])
        shapes.add(r["shape_name"])
        ms_values.add(int(r["M"]))
        blocks.add(int(r["block_size"]))

    width = 8 * len(a.ops) + 2
    print(f"cells: {' / '.join(a.ops)} as a multiple of torch_dense time ({a.dtype}); < 1 beats cuBLAS")
    for shape in sorted(shapes):
        for sp in a.sparsity:
            print(f"\n{shape}  sparsity {sp}")
            print(f"{'M':>6}" + "".join(f"{f'block {bs}':>{width}}" for bs in sorted(blocks)))
            for m in sorted(ms_values):
                cells = []
                for bs in sorted(blocks):
                    dense = ms.get((shape, m, sp, bs, "torch_dense"))
                    parts = []
                    for op in a.ops:
                        v = ms.get((shape, m, sp, bs, op))
                        parts.append(f"{v / dense:7.2f}" if dense and v else f"{'n/a':>7}")
                    cells.append(" ".join(parts))
                print(f"{m:>6}" + "".join(f"{c:>{width}}" for c in cells))


if __name__ == "__main__":
    main()
