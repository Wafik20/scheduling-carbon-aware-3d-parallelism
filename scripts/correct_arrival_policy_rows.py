"""Export corrected percentages and explicit times without changing source results."""
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

base = Path(__file__).resolve().parents[1] / "runs/arrival_policies"
source = base / "rows.csv"
source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
manifest = json.loads((base / "manifest.json").read_text())
inventory = json.loads((base / "inventory.json").read_text())
starts = {t["trace_id"]: datetime.fromisoformat(t["start"]) for t in manifest["traces"]}
with source.open(newline="") as f:
    reader = csv.DictReader(f)
    fields = reader.fieldnames
    rows = list(reader)
extra = ["switch_after_shift_pct_A_relative", "switch_after_shift_pct_B_relative",
         "D_switch_after_shift_ceiling_pct_A_relative", "D_switch_after_shift_ceiling_pct_B_relative",
         "arrival_timestamp", "deadline_absolute_h", "deadline_timestamp"]
for policy in "ABCD":
    extra += [f"{policy}_start_absolute_h", f"{policy}_completion_absolute_h",
              f"{policy}_start_timestamp", f"{policy}_completion_timestamp"]
changed = ceiling_changed = 0
for row in rows:
    a, b, c, d = (float(row[f"{p}_carbon_g"]) for p in "ABCD")
    assert a > 0 and b > 0
    old = float(row["switch_after_shift_pct"])
    value = 100 * (b - d) / b
    assert math.isclose(old, 100 * (b - d) / a, abs_tol=1e-10)
    assert math.isclose(float(row["interaction_pct"]), 100 * ((b-d)-(a-c)) / a, abs_tol=1e-10)
    changed += not math.isclose(old, value, rel_tol=0, abs_tol=1e-12)
    row["switch_after_shift_pct_A_relative"] = row["switch_after_shift_pct"]
    row["switch_after_shift_pct"] = value
    row["switch_after_shift_pct_B_relative"] = value
    old_ceiling = float(row["D_switch_after_shift_ceiling_pct"])
    ceiling = old_ceiling * a / b
    ceiling_changed += not math.isclose(old_ceiling, ceiling, rel_tol=0, abs_tol=1e-12)
    row["D_switch_after_shift_ceiling_pct_A_relative"] = row["D_switch_after_shift_ceiling_pct"]
    row["D_switch_after_shift_ceiling_pct_B_relative"] = ceiling
    row["D_switch_after_shift_ceiling_pct"] = ceiling
    arrival = float(row["arrival_h"])
    origin = starts[row["trace_id"]]
    def stamp(hours):
        return (origin + timedelta(hours=hours)).isoformat()
    row["arrival_timestamp"] = stamp(arrival)
    row["deadline_absolute_h"] = arrival + float(row["deadline_h"])
    row["deadline_timestamp"] = stamp(row["deadline_absolute_h"])
    for policy in "ABCD":
        start = arrival + float(row[f"{policy}_delay_h"])
        end = arrival + float(row[f"{policy}_completion_h"])
        assert math.isclose(end-start, float(row[f"{policy}_training_h"]), abs_tol=1e-8)
        row[f"{policy}_start_absolute_h"] = start
        row[f"{policy}_completion_absolute_h"] = end
        row[f"{policy}_start_timestamp"] = stamp(start)
        row[f"{policy}_completion_timestamp"] = stamp(end)
output = base / "rows_corrected.csv"
with output.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields + extra)
    writer.writeheader()
    writer.writerows(rows)
assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
expected = inventory["counts"]["full_workload_arrival_rows"]
keys = {(r["model"], r["trace_id"], r["arrival_h"]) for r in rows}
audit = {
    "source": str(source.relative_to(base.parent.parent)), "source_sha256": source_hash,
    "output": str(output.relative_to(base.parent.parent)),
    "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    "rows": len(rows), "unique_workload_trace_arrivals": len(keys),
    "inventory_expected_rows": expected, "missing_rows": expected - len(keys),
    "coverage_pct": 100 * len(keys) / expected, "full_sweep_complete": len(keys) == expected,
    "changed_switch_after_shift_pct_rows": changed,
    "changed_D_switch_after_shift_ceiling_pct_rows": ceiling_changed,
    "changed_numeric_cells_total": changed + ceiling_changed,
    "changed_count_absolute_tolerance": 1e-12,
    "rows_by_model": dict(Counter(r["model"] for r in rows)),
    "formulas": {"switch_after_shift_pct": "100*(B-D)/B", "interaction_pct": "100*((B-D)-(A-C))/A (unchanged)",
                 "D_switch_after_shift_ceiling_pct": "original A-relative ceiling * A/B"},
    "notes": ["Original rows.csv and manifest.json preserved unchanged; original percentages copied to explicit A_relative columns.",
              "Only percentages and derived times corrected; no solver rerun or missing rows reconstructed.",
              "absolute_h fields are hours from trace start, without modulo wrapping.",
              "completion_h and deadline_h are arrival-relative; delay_h is waiting duration.",
              "Timestamps use manifest trace start; timezone is unspecified, not assumed UTC.",
              "Source trace geographic provenance remains unverified."]}
result_paths = list((base / "results").glob("*.json"))
result_keys = set()
for path in result_paths:
    record = json.loads(path.read_text())
    model, trace, arrival = record["key"]
    result_keys.add((model, trace, str(arrival)))
audit["result_json_inventory"] = {
    "files": len(result_paths), "unique_keys": len(result_keys),
    "duplicate_keys": len(result_paths) - len(result_keys),
    "keys_not_in_rows_csv": len(result_keys - keys),
    "rows_csv_keys_without_result_json": len(keys - result_keys),
    "missing_from_inventory": expected - len(result_keys),
}
(base / "rows_correction_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps(audit, indent=2))
