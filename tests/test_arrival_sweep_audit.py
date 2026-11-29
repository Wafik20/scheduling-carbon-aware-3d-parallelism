"""Check exported audit artifacts independently of the exporter."""
import csv
import hashlib
import json
import math
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[1] / "runs/arrival_policies"
pytestmark = pytest.mark.skipif(
    not all((BASE / name).exists() for name in ("rows.csv", "rows_corrected.csv", "rows_correction_audit.json", "saved_results_audit.json", "inventory.json")),
    reason="Historical arrival-sweep audit artifacts are not available",
)

@pytest.fixture(scope="module")
def artifacts():
    with (BASE / "rows.csv").open() as f:
        original = list(csv.DictReader(f))
    with (BASE / "rows_corrected.csv").open() as f:
        corrected = list(csv.DictReader(f))
    audit = json.loads((BASE / "rows_correction_audit.json").read_text())
    return original, corrected, audit


def test_denominators_and_source_preservation(artifacts):
    original, corrected, audit = artifacts
    assert len(original) == len(corrected)
    assert hashlib.sha256((BASE / "rows.csv").read_bytes()).hexdigest() == audit["source_sha256"]
    changed = 0
    for old, row in zip(original, corrected):
        a, b, c, d = (float(row[f"{p}_carbon_g"]) for p in "ABCD")
        assert float(row["switch_after_shift_pct"]) == pytest.approx(100 * (b-d) / b, abs=1e-10)
        assert row["switch_after_shift_pct_A_relative"] == old["switch_after_shift_pct"]
        assert float(row["interaction_pct"]) == pytest.approx(100*((b-d)-(a-c))/a, abs=1e-10)
        assert float(row["D_switch_after_shift_ceiling_pct"]) == pytest.approx(float(old["D_switch_after_shift_ceiling_pct"])*a/b)
        for key in old:
            if key not in {"switch_after_shift_pct", "D_switch_after_shift_ceiling_pct"}:
                assert row[key] == old[key]
        changed += not math.isclose(float(old["switch_after_shift_pct"]), float(row["switch_after_shift_pct"]), rel_tol=0, abs_tol=1e-12)
    assert changed == audit["changed_switch_after_shift_pct_rows"]


def test_absolute_times(artifacts):
    _, rows, _ = artifacts
    for row in rows:
        arrival = float(row["arrival_h"])
        assert float(row["deadline_absolute_h"]) == arrival + float(row["deadline_h"])
        for policy in "ABCD":
            start = float(row[f"{policy}_start_absolute_h"])
            end = float(row[f"{policy}_completion_absolute_h"])
            assert start == arrival + float(row[f"{policy}_delay_h"])
            assert end == arrival + float(row[f"{policy}_completion_h"])
            assert end-start == pytest.approx(float(row[f"{policy}_training_h"]), abs=1e-8)


def test_incomplete_coverage_is_reported(artifacts):
    _, rows, audit = artifacts
    inventory = json.loads((BASE / "inventory.json").read_text())
    expected = inventory["counts"]["full_workload_arrival_rows"]
    keys = {(r["model"], r["trace_id"], r["arrival_h"]) for r in rows}
    assert audit["inventory_expected_rows"] == expected
    assert audit["rows"] == len(rows)
    assert audit["missing_rows"] == expected - len(keys)
    assert audit["full_sweep_complete"] == (len(keys) == expected)
    assert audit["coverage_pct"] == pytest.approx(100*len(keys)/expected)
    results = audit["result_json_inventory"]
    assert results["files"] == len(list((BASE / "results").glob("*.json")))
    assert results["files"] == results["unique_keys"] + results["duplicate_keys"]
    assert results["missing_from_inventory"] == expected - results["unique_keys"]
    assert results["unique_keys"] - results["keys_not_in_rows_csv"] == len(keys) - results["rows_csv_keys_without_result_json"]


def test_saved_results_replay_invariants():
    audit = json.loads((BASE / "saved_results_audit.json").read_text())
    assert not audit["failures"], audit["failure_examples"]
    assert audit["policies_checked"] == 4*audit["result_files"]
    assert audit["ledger_intervals_checked"] > 0
    assert audit["duplicate_keys"] == 0
    assert audit["json_keys_not_in_csv"] == audit["csv_keys_without_json"] == 0
    assert audit["missing_results"] == audit["expected_inventory_rows"]-audit["unique_result_keys"]
    assert audit["full_sweep_complete"] == (audit["missing_results"] == 0)
