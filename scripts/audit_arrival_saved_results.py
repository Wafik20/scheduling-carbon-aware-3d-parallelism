"""Independently check every saved arrival result against raw profiles and traces."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "runs/arrival_policies"
manifest = json.loads((BASE / "manifest.json").read_text())
workloads = {w["model"]: w for w in manifest["workloads"]}
traces = {t["trace_id"]: t for t in manifest["traces"]}
profiles = {}
carbon = {}
failures = Counter()
examples = defaultdict(list)
max_errors = defaultdict(float)
checks = Counter()
context = "inputs"

def check(name, condition, details=None):
    checks[name] += 1
    if not condition:
        failures[name] += 1
        if len(examples[name]) < 5:
            examples[name].append({"context": context, "details": details})

def close(name, actual, expected, atol=1e-7, rtol=1e-9):
    max_errors[name] = max(max_errors[name], abs(actual-expected))
    check(name, math.isclose(actual, expected, abs_tol=atol, rel_tol=rtol), [actual, expected])

for model, w in workloads.items():
    path = Path(w["profile"])
    check("profile_hash", hashlib.sha256(path.read_bytes()).hexdigest() == w["profile_sha256"], model)
    profiles[model] = list(csv.DictReader(path.open()))
    check("profile_action_count", len(profiles[model]) == w["action_count"], model)
    for p in profiles[model]:
        check("profile_hardware", int(p["n_gpus"]) == w["n_gpus"], model)
        check("profile_model", p["model"] == model, model)
        check("profile_zero_save_overhead", float(p["save_s"]) == 0, model)
for tid, t in traces.items():
    path = Path(t["path"])
    check("trace_hash", hashlib.sha256(path.read_bytes()).hexdigest() == t["sha256"], tid)
    carbon[tid] = [float(r["carbon"]) for r in csv.DictReader(path.open())]
    check("trace_length", len(carbon[tid]) == t["hours"], tid)
with (BASE / "rows.csv").open() as f:
    rows = {(r["model"], r["trace_id"], int(r["arrival_h"])): r for r in csv.DictReader(f)}
seen = Counter()
policies_checked = ledger_intervals = results_checked = 0
for path in (BASE / "results").glob("*.json"):
    record = json.loads(path.read_text())
    key = tuple(record["key"])
    seen[key] += 1
    results_checked += 1
    context = list(key)
    result = record["result"]
    row = result["row"]
    w = workloads[row["model"]]
    trace = traces[row["trace_id"]]
    ci = carbon[row["trace_id"]]
    prof = profiles[row["model"]]
    check("result_key", key == (row["model"], row["trace_id"], row["arrival_h"]))
    check("row_present", key in rows)
    if key in rows:
        for field, value in row.items():
            check("csv_json_row_equal", str(value) == rows[key][field], field)
    for field in ("tokens", "n_gpus", "deadline_h", "token_quantum", "action_count"):
        check("workload_identity_"+field, row[field] == w[field])
    check("trace_identity", row["trace_sha256"] == trace["sha256"] and row["trace_hours"] == trace["hours"])
    emissions = {}
    for name, p in result["policies"].items():
        context = list(key) + [name]
        policies_checked += 1
        actions = p["actions"]
        ledger = p["ledger"]
        check("nonempty_actions", bool(actions))
        check("actions_match_ledger", actions == [s["action"] for s in ledger])
        check("no_waiting_energy", p["waiting_energy_j"] == p["waiting_carbon_g"] == 0)
        check("delay_feasible", 0 <= p["delay_h"] <= row["deadline_h"])
        check("deadline_feasible", p["completion_h"] <= row["deadline_h"] + 1e-7)
        if name in "AC":
            check("immediate_start", p["delay_h"] == 0)
        if name in "AB":
            check("fixed_action", len(set(actions)) == 1)
        for field in ("carbon_g", "completion_h", "delay_h", "switches", "training_h"):
            close("policy_row_"+field, p[field], row[f"{name}_{field}"])
        close("completion_duration", p["completion_h"], p["delay_h"] + p["training_h"])
        check("switch_count", p["switches"] == sum(a != b for a, b in zip(actions, actions[1:])))
        elapsed = total_carbon = total_tokens = 0.0
        for i, segment in enumerate(ledger):
            ledger_intervals += 1
            action = segment["action"]
            check("valid_action", 0 <= action < len(prof))
            if not 0 <= action < len(prof):
                continue
            config = prof[action]
            duration = float(segment["duration_h"])
            close("ledger_contiguous_hour", segment["hour"], elapsed)
            close("ledger_arrival_hour", segment["arrival_hour"], elapsed+p["delay_h"])
            # Integrate all crossed raw trace hours, including a fractional final interval.
            start = row["arrival_h"] + p["delay_h"] + elapsed
            end = start + duration
            cursor = start
            integral = 0.0
            while cursor < end - 1e-10:
                hour = math.floor(cursor + 1e-10)
                stop = min(end, hour+1)
                integral += (stop-cursor)*ci[hour % len(ci)]
                cursor = stop
            expected_carbon = float(config["power_w"]) / 1000 * integral
            close("ledger_ci", segment["ci"], ci[math.floor(start+1e-10) % len(ci)])
            close("ledger_carbon", segment["carbon_g"], expected_carbon, atol=1e-6)
            check("ledger_duration", duration > 0 and duration <= 1+1e-8)
            if i < len(ledger)-1:
                close("nonterminal_hour_duration", duration, 1)
            total_tokens += duration*3600*float(config["throughput_tok_s"])
            total_carbon += expected_carbon
            elapsed += duration
        close("replayed_training_h", elapsed, p["training_h"])
        close("replayed_tokens", total_tokens, row["tokens"], atol=1, rtol=1e-8)
        close("replayed_carbon_g", total_carbon, p["carbon_g"], atol=1e-5)
        emissions[name] = total_carbon
    context = list(key)
    a, b, c, d = (emissions[p] for p in "ABCD")
    for metric, value in {"shift": a-b, "switch": a-c, "switch_after_shift": b-d, "interaction": (b-d)-(a-c)}.items():
        close("recomputed_"+metric+"_g", row[metric+"_g"], value, atol=2e-5)
        close("recomputed_original_"+metric+"_pct", row[metric+"_pct"], 100*value/a, atol=1e-7)
    check("baseline_dominance", b <= a+1e-5 and c <= a+1e-5 and d <= min(b,c)+1e-5)
    if results_checked % 10000 == 0:
        print("Checked", results_checked, "results", flush=True)
expected = json.loads((BASE / "inventory.json").read_text())["counts"]["full_workload_arrival_rows"]
summary = {"result_files": sum(seen.values()), "unique_result_keys": len(seen),
    "duplicate_keys": sum(v-1 for v in seen.values()), "csv_rows": len(rows),
    "json_keys_not_in_csv": len(seen.keys()-rows.keys()), "csv_keys_without_json": len(rows.keys()-seen.keys()),
    "expected_inventory_rows": expected, "missing_results": expected-len(seen),
    "full_sweep_complete": len(seen) == expected, "policies_checked": policies_checked,
    "ledger_intervals_checked": ledger_intervals, "checks": dict(checks), "failures": dict(failures),
    "failure_examples": dict(examples), "max_absolute_errors": dict(max_errors),
    "limitations": ["No missing jobs recomputed; incomplete sweep is not a full sweep.",
      "Analytic replay uses stored actions and measured throughput/power, zero modeled overhead, cyclic raw CI trace.",
      "Baseline equality means JSON-policy/CSV/replayed emissions agree; fixed-policy global optimality was not independently re-solved.",
      "Input hash cannot reconstruct absent original sweep source; raw profile/trace hashes and row identity checked directly.",
      "Geographic source provenance remains unverified."]}
(BASE / "saved_results_audit.json").write_text(json.dumps(summary, indent=2)+"\n")
print(json.dumps(summary, indent=2))
