"""Prepare/resume the measured May ABCD sweep; only --execute computes policies.

Historical candidates are NOT completed rows: execution checks their manifest,
content hashes and exact replay before reuse. A/C-only caches are never ABCD.
Original results are read-only. Stale native output is refused, not overwritten.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REGIONS = ("us-west-1", "us-west-2", "us-east-2")
FIELDS = ("model", "tokens", "deadline_h", "token_quantum", "n_gpus",
          "global_batch_size", "seq_length", "action_count", "profile_sha256")
SEMANTICS = {
    "version": "abcd-may-v2", "trace": "cyclic", "decision_hours": 1,
    "costs": "zero startup/warmup/save/reshard/build/switch/cache; nonzero profile overhead rejected",
    "waiting": "no GPU allocation, energy or carbon", "pauses": False,
    "deadline": "arrival-relative; delay consumes deadline", "delays": "integer hours",
    "policies": {"A": "immediate fixed", "B": "delayed fixed",
                 "C": "immediate dynamic", "D": "delayed dynamic"},
    "switch_after_shift_pct": "100*(B-D)/B", "interaction_pct": "100*((B-D)-(A-C))/A",
    "dynamic": "quantized feasible schedule, exact replay; not global optimality",
}


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def object_hash(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".pending-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def arrivals_arg(text):
    """Comma-separated hours or half-open ranges, e.g. 0,12,100:110."""
    values = set()
    try:
        for part in text.split(","):
            if ":" in part:
                start, stop = map(int, part.split(":"))
                if start >= stop:
                    raise ValueError
                values.update(range(start, stop))
            else:
                values.add(int(part))
        if not values or min(values) < 0 or max(values) >= 744:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("arrivals must be hours 0..743 or half-open ranges") from None
    return sorted(values)


def identities(workload):
    return {key: workload[key] for key in FIELDS}


def load_inputs(path):
    source = read_json(path)
    workloads = source["workloads"]
    if len({w["model"] for w in workloads}) != len(workloads):
        raise ValueError("Duplicate workload model")
    for w in workloads:
        identities(w)
        if file_hash(w["profile"]) != w["profile_sha256"]:
            raise ValueError(f"Changed measured profile: {w['model']}")
    traces = {}
    for region in REGIONS:
        name = f"carbon_2024_05_hourly_aws_{region}.csv"
        matches = [t for t in source["traces"] if Path(t["path"]).name == name
                   and Path(t["path"]).parent.name == "recovered_workshop_may2024"]
        if len(matches) != 1:
            raise ValueError(f"Expected one recovered May trace for {region}")
        trace = matches[0]
        if trace["hours"] != 744 or file_hash(trace["path"]) != trace["sha256"]:
            raise ValueError(f"Changed/non-May trace: {region}")
        traces[region] = trace
    return workloads, traces


def fingerprint(workloads, traces):
    code_paths = [Path(__file__), ROOT / "scripts/arrival_policies.py",
                  ROOT / "evaluate_carbon_policy.py", ROOT / "src/carbon_aware_3d/carbon_aware_env.py"]
    return {"semantics": SEMANTICS, "workloads": [identities(w) for w in workloads],
            "traces": {region: {k: t[k] for k in ("trace_id", "sha256", "hours", "start")}
                       for region, t in traces.items()},
            "code_sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in code_paths}}


def legacy_index(base, workloads, traces):
    """Read the small CSV once; derive filenames instead of scanning result JSONs."""
    if base is None or not (base / "manifest.json").exists() or not (base / "rows.csv").exists():
        return {}, None
    manifest = read_json(base / "manifest.json")
    old_work = {w["model"]: w for w in manifest.get("workloads", [])}
    old_traces = {t["trace_id"]: t for t in manifest.get("traces", [])}
    compatible_models = {w["model"] for w in workloads if w["model"] in old_work
                         and identities(w) == identities(old_work[w["model"]])}
    compatible_traces = {t["trace_id"] for t in traces.values()
                         if t["trace_id"] in old_traces and all(
                             t[k] == old_traces[t["trace_id"]][k] for k in ("sha256", "hours", "start"))}
    # Only this known legacy experiment has the documented zero-cost ABCD contract.
    if manifest.get("experiment") != "arrival-policies-v1" or manifest.get("mode") != "sweep":
        return {}, None
    index = {}
    with (base / "rows.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] not in compatible_models or row["trace_id"] not in compatible_traces:
                continue
            if not all(f"{p}_carbon_g" in row for p in "ABCD"):
                continue
            key = (row["model"], row["trace_id"], int(row["arrival_h"]))
            path = base / "results" / (object_hash(list(key)) + ".json")
            if key in index:
                raise ValueError(f"Duplicate historical CSV key: {key}")
            if path.exists():
                index[key] = str(path)
    return index, object_hash(manifest)


def checkpoint_path(out, key):
    return Path(out) / "results" / (object_hash(list(key)) + ".json")


def checked_record(path, key, input_hash):
    record = read_json(path)
    if record.get("key") != list(key) or record.get("input_sha256") != input_hash:
        raise ValueError(f"Stale/mismatched checkpoint: {path}")
    if object_hash(record["result"]) != record.get("result_sha256"):
        raise ValueError(f"Corrupt checkpoint: {path}")
    if set(record["result"].get("policies", {})) != set("ABCD"):
        raise ValueError(f"Incomplete ABCD checkpoint: {path}")
    return record


def worker_init():
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"


def run_one(task):
    from scripts.arrival_policies import evaluate, validate_saved_result
    w, trace, arrival, out, input_hash, legacy_path, legacy_hash = task
    key = (w["model"], trace["trace_id"], arrival)
    dest = checkpoint_path(out, key)
    if dest.exists():
        record = checked_record(dest, key, input_hash)
        rebuilt = validate_saved_result(w, trace["path"], arrival, record["result"])
        record["result"] = rebuilt
        record["result_sha256"] = object_hash(rebuilt)
        atomic_json(dest, record)
        return "resumed"
    rejection = None
    if legacy_path:
        try:
            old = checked_record(legacy_path, key, legacy_hash)
            result = validate_saved_result(w, trace["path"], arrival, old["result"])
            provenance = {"kind": "legacy-replayed", "path": legacy_path,
                          "input_sha256": legacy_hash, "result_sha256": old["result_sha256"]}
        except (ValueError, KeyError, TypeError) as exc:
            rejection = str(exc)
            result = None
    else:
        result = None
    if result is None:
        result = evaluate(w, trace["path"], arrival)
        provenance = {"kind": "computed"}
        if rejection:
            provenance["legacy_rejected"] = rejection
    atomic_json(dest, {"key": list(key), "input_sha256": input_hash,
                      "result_sha256": object_hash(result), "result": result,
                      "provenance": provenance})
    return provenance["kind"]


def bounded_run(tasks, workers):
    if workers == 1:
        worker_init()
        for task in tasks:
            yield run_one(task)
        return
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_init) as pool:
        tasks = iter(tasks)
        active = set()
        for _ in range(workers):
            task = next(tasks, None)
            if task is not None:
                active.add(pool.submit(run_one, task))
        while active:
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
                task = next(tasks, None)
                if task is not None:
                    active.add(pool.submit(run_one, task))


def atomic_csv(path, rows, fields):
    fd, temp = tempfile.mkstemp(prefix=".rows-", dir=Path(path).parent)
    try:
        with os.fdopen(fd, "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def export_rows(out, tasks, input_hash):
    rows, policy_rows = [], []
    for w, trace, arrival, *_ in tasks:
        key = (w["model"], trace["trace_id"], arrival)
        result = checked_record(checkpoint_path(out, key), key, input_hash)["result"]
        rows.append(result["row"])
        region = next((r for r in REGIONS if r in Path(trace["path"]).stem), "")
        for name in "ABCD":
            policy = result["policies"][name]
            policy_rows.append(dict(
                model=w["model"], region=region, trace_id=trace["trace_id"],
                policy=name, arrival_h=arrival,
                start_absolute_h=policy["start_absolute_h"],
                deadline_absolute_h=policy["deadline_absolute_h"],
                finish_absolute_h=policy["finish_absolute_h"],
                switches=policy["switches"], carbon_g=policy["carbon_g"],
                carbon_kg=policy["carbon_g"] / 1000,
                saved_vs_A_pct=policy["saved_vs_A_pct"]))
    atomic_csv(Path(out) / "rows.csv", rows, sorted({k for row in rows for k in row}))
    fields = ["model", "region", "trace_id", "policy", "arrival_h", "start_absolute_h",
              "deadline_absolute_h", "finish_absolute_h", "switches", "carbon_g",
              "carbon_kg", "saved_vs_A_pct"]
    atomic_csv(Path(out) / "policy_rows.csv", policy_rows, fields)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=ROOT / "runs/arrival_policies/manifest.json")
    p.add_argument("--models", nargs="+", help="model names (default all nine measured workloads)")
    p.add_argument("--regions", nargs="+", choices=REGIONS, default=list(REGIONS))
    p.add_argument("--arrivals", type=arrivals_arg, default=list(range(744)), help="0,12,100:110; default 0:744; ranges exclude stop")
    p.add_argument("--workers", type=int, default=1, help="bounded CPU processes; default 1")
    p.add_argument("--memory-budget-gib", type=float, default=8, help="estimate cap including 2 GiB coordinator; default 8")
    p.add_argument("--out", type=Path, default=ROOT / "runs/arrival_policies_three_regions")
    p.add_argument("--reuse-from", type=Path, default=ROOT / "runs/arrival_policies", help="historical read-only directory; replay checked only with --execute")
    p.add_argument("--execute", action="store_true", help="explicitly compute/replay pending rows; default prepares plan only")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.workers < 1 or not math.isfinite(args.memory_budget_gib) or args.memory_budget_gib <= 0:
        raise ValueError("Workers and memory budget must be positive")
    if args.workers > len(os.sched_getaffinity(0)):
        raise ValueError("Workers exceed available CPU affinity")
    out = args.out.resolve()
    reuse = args.reuse_from.resolve()
    if out == reuse or out == args.manifest.resolve().parent:
        raise ValueError("Output must not overwrite source/historical directory")
    workloads, traces = load_inputs(args.manifest)
    all_models = {w["model"] for w in workloads}
    selected = set(args.models or all_models)
    if not selected <= all_models:
        raise ValueError(f"Unknown models: {sorted(selected - all_models)}")
    chosen = [w for w in workloads if w["model"] in selected]
    estimated = 2 * 2**30 + args.workers * max(
        max(w.get("estimated_worker_bytes", 0), 2**30 +
            16 * (int(w["deadline_h"]) + 1) * (math.ceil(w["tokens"] / w["token_quantum"]) + 1))
        for w in chosen)
    if estimated > args.memory_budget_gib * 2**30:
        raise ValueError(f"Estimated {estimated / 2**30:.2f} GiB exceeds memory budget; reduce workers or explicitly increase budget")
    snapshot = fingerprint(workloads, traces)
    input_hash = object_hash(snapshot)
    existing = out / "manifest.json"
    if existing.exists() and read_json(existing) != snapshot:
        raise ValueError("Stale output input/code/cost semantics; choose a new --out")
    if out.exists() and not existing.exists() and any(out.iterdir()):
        raise ValueError("Nonempty output lacks manifest; choose a new --out")
    index, legacy_hash = legacy_index(reuse, chosen, traces)
    tasks = [(w, traces[r], a, str(out), input_hash,
              index.get((w["model"], traces[r]["trace_id"], a)), legacy_hash)
             for w in chosen for r in dict.fromkeys(args.regions) for a in args.arrivals]
    resumed = sum(checkpoint_path(out, (w["model"], t["trace_id"], a)).exists() for w, t, a, *_ in tasks)
    candidates = sum(task[5] is not None for task in tasks)
    plan = {"target_rows": len(tasks), "checkpoint_candidates": resumed,
            "historical_candidates": candidates, "historical_reused_validated": 0,
            "candidate_note": "Candidates are not validated until execution; no optimizer or replay in plan mode",
            "workers": args.workers, "estimated_memory_gib": estimated / 2**30,
            "execute": args.execute, "input_sha256": input_hash,
            "models": [w["model"] for w in chosen], "regions": args.regions,
            "arrivals": args.arrivals}
    out.mkdir(parents=True, exist_ok=True)
    # Advisory lock prevents simultaneous coordinators from overwriting checkpoints/exports.
    import fcntl
    with (out / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if existing.exists() and read_json(existing) != snapshot:
            raise ValueError("Stale output input/code/cost semantics; choose a new --out")
        if not existing.exists() and any(p.name != ".lock" for p in out.iterdir()):
            raise ValueError("Nonempty output lacks manifest; choose a new --out")
        atomic_json(existing, snapshot)
        atomic_json(out / "plan.json", plan)
        print(json.dumps({k: v for k, v in plan.items() if k != "arrivals"}, indent=2), flush=True)
        if not args.execute:
            return plan
        counts = {}
        for status in bounded_run(tasks, args.workers):
            counts[status] = counts.get(status, 0) + 1
            if sum(counts.values()) % 100 == 0:
                print(f"Completed {sum(counts.values())}/{len(tasks)}: {counts}", flush=True)
        export_rows(out, tasks, input_hash)
        atomic_json(out / "status.json", {"status": "completed", "selected_rows": len(tasks),
                                         "selected_policy_rows": 4 * len(tasks), "counts": counts,
                                         "note": "rows.csv and policy_rows.csv cover this invocation selection only; checkpoints retain other selections"})
        print(json.dumps(counts), flush=True)
    return plan


if __name__ == "__main__":
    main()
