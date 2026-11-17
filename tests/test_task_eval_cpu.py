"""CPU spec for scripts/task_eval.py's row extraction (the harness itself runs on a pod)."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "task_eval", Path(__file__).resolve().parent.parent / "scripts" / "task_eval.py")
task_eval = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(task_eval)


def test_rows_keep_the_accuracy_and_its_standard_error_per_task():
    results = {
        "piqa": {"alias": "piqa", "acc,none": 0.71234, "acc_stderr,none": 0.01055, "acc_norm,none": 0.7},
        "arc_easy": {"acc,none": 0.6, "acc_stderr,none": "N/A"},
    }
    rows = task_eval.rows_from_results("m", results, 0, 12.34, "cpu")
    assert [r["task"] for r in rows] == ["arc_easy", "piqa"]
    assert rows[1] == dict(model="m", task="piqa", metric="acc", value=0.7123, stderr=0.0106,
                           limit="", seconds=12.3, gpu="cpu")
    assert rows[0]["stderr"] == ""
    assert list(rows[0]) == task_eval.FIELDS
