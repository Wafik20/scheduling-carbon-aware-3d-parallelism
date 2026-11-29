"""Replay the main four-policy comparison and the separate arrival-12 example.

Run from the repository: .venv/bin/python scripts/audit_arrival_main.py
No optimizer incumbent or historical artifact is changed.
"""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_carbon_policy import load_strategy_profile
from carbon_aware_3d.carbon_aware_env import CarbonSim, SimConfig, load_carbon_trace
from independent_bounds_hourly import hull

TOL_G = 1e-5
SOURCE = ROOT / "runs/arrival_policies_checks"
OUT = ROOT / "runs/arrival_policy_audit/main.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def terminal_certificates(rates, powers, ci, target):
    """Relax each full hour to an action mixture; allow partial final hour.

    Rates are million tokens/hour; powers are kW. A feasible schedule is in
    this relaxation, so the minimum over terminal hours is a lower bound.
    Store a dual multiplier for independent verification of every bound.
    """
    full = hull(zip(rates, powers))
    final = hull([(0., 0.), *zip(rates, powers)])
    widths = np.diff(full[:, 0])
    slopes = np.diff(full[:, 1]) / widths
    last_widths = np.diff(final[:, 0])
    last_slopes = np.diff(final[:, 1]) / last_widths
    records = []
    for h in range(max(0, math.ceil(target / max(rates)) - 1), len(ci)):
        remaining = target - h * full[0, 0]
        if remaining < -1e-8:
            continue
        marginal = np.concatenate([(ci[:h, None] * slopes).ravel(), ci[h] * last_slopes])
        capacity = np.concatenate([np.tile(widths, h), last_widths])
        order = np.argsort(marginal, kind="stable")
        marginal, capacity = marginal[order], capacity[order]
        cumulative = np.cumsum(capacity)
        if remaining > cumulative[-1] + 1e-8:
            continue
        k = min(int(np.searchsorted(cumulative, remaining)), len(capacity) - 1)
        before = cumulative[k - 1] if k else 0.
        primal = (sum(ci[:h]) * full[0, 1] + np.dot(marginal[:k], capacity[:k])
                  + (remaining - before) * marginal[k])
        lam = marginal[k]
        dual = (lam * target + np.min(ci[:h, None] * powers - lam * rates, axis=1).sum()
                + min(0., np.min(ci[h] * powers - lam * rates)))
        assert abs(primal - dual) < TOL_G
        records.append(dict(terminal_hour=h, lower_bound_g=float(dual),
                            dual_lambda_g_per_million_tokens=float(lam),
                            primal_dual_residual_g=float(primal - dual)))
    return records


def main():
    saved = json.loads((SOURCE / "regression.json").read_text())
    workloads = json.loads((SOURCE / "workloads.json").read_text())
    w = next(x for x in workloads if x["model"] == "pythia_410m")
    profile = pd.read_csv(w["profile"])
    assert digest(w["trace"]) == w["trace_sha256"]
    assert w["tokens"] == 20 * w["parameters"] == 8106680320
    assert len(profile) == w["action_count"] == 40
    for item in w["parameter_sources"]:
        assert digest(item["path"]) == item["sha256"]
    assert (profile[["save_s", "warmup_wall_s", "warmup_iters", "reshard_wall_time_s"]].to_numpy() == 0).all()
    assert (profile[["n_gpus", "nodes", "gpus_per_node"]].to_numpy() == [8, 2, 4]).all()
    mappings = [json.loads(x) for x in profile.rank_mapping]
    assert all(len(m) == 8 for m in mappings)
    assert {r["gpu_name"] for m in mappings for r in m} == {"NVIDIA A100-PCIE-40GB"}
    cfg = SimConfig(strategies=load_strategy_profile(w["profile"]),
                    pretraining_tokens=w["tokens"], tokens_per_iter=w["global_batch_size"] * w["seq_length"],
                    n_gpus=8)
    trace_t, trace_ci, _ = load_carbon_trace(w["trace"])
    rates = profile.throughput_tok_s.to_numpy() * 3600 / 1e6
    powers = profile.power_w.to_numpy() / 1000
    target = w["tokens"] / 1e6

    def replay(arrival, delay, actions):
        sim = CarbonSim(cfg, trace_t, trace_ci, wrap_trace=True)
        sim.reset((arrival + delay) * 3600, initial_strategy_idx=actions[0])
        for action in actions:
            assert not sim.done()
            sim.step(action)
        assert sim.done()
        return sim

    cases = []
    for result in saved["results"]:
        row = result["row"]
        for key in ("tokens", "n_gpus", "action_count", "trace_sha256"):
            assert row[key] == w[key]
        assert row["deadline_h"] == w["deadline_h"]
        arrival, deadline = row["arrival_h"], row["deadline_h"]
        fixed, bounds = [], []
        max_delay = math.floor(deadline - target / max(rates))
        for delay in range(max_delay + 1):
            for action, rate in enumerate(rates):
                duration = target / rate
                if delay + duration > deadline + 1e-9:
                    continue
                sim = replay(arrival, delay, [action] * math.ceil(duration))
                fixed.append(dict(delay_h=delay, action=action, carbon_g=sim.total_carbon_g,
                                  completion_h=delay + sim.cursor_s / 3600))
            ci = trace_ci[(np.arange(deadline - delay) + arrival + delay) % len(trace_ci)]
            certificates = terminal_certificates(rates, powers, ci, target)
            lower = min(x["lower_bound_g"] for x in certificates)
            bounds.append(dict(delay_h=delay, lower_bound_g=lower, terminal_certificates=certificates))
        policies = {}
        for name, policy in result["policies"].items():
            delay, actions = policy["delay_h"], policy["actions"]
            if name in ("A", "C"):
                assert delay == 0
            if name in ("A", "B"):
                assert len(set(actions)) == 1 and policy["switches"] == 0
            sim = replay(arrival, delay, actions)
            assert abs(sim.total_carbon_g - policy["carbon_g"]) < TOL_G
            assert abs(delay + sim.cursor_s / 3600 - policy["completion_h"]) < 1e-9
            assert sim.reshard_count == policy["switches"]
            assert delay + sim.cursor_s / 3600 <= deadline + 1e-9
            lower = (min(x["carbon_g"] for x in fixed if x["delay_h"] == 0) if name == "A" else
                     min(x["carbon_g"] for x in fixed) if name == "B" else
                     bounds[0]["lower_bound_g"] if name == "C" else
                     min(x["lower_bound_g"] for x in bounds))
            policies[name] = dict(carbon_g=sim.total_carbon_g, carbon_kg=sim.total_carbon_g / 1000,
                                  delay_h=delay, start_absolute_h=arrival + delay,
                                  training_h=sim.cursor_s / 3600,
                                  finish_absolute_h=arrival + delay + sim.cursor_s / 3600,
                                  switches=sim.reshard_count, actions=actions,
                                  tokens_completed=sim.tokens_completed, energy_j=sim.total_energy_j,
                                  feasible=True, lower_bound_g=lower,
                                  gap_g=sim.total_carbon_g - lower,
                                  certified_optimal_within_tolerance=abs(sim.total_carbon_g - lower) < TOL_G,
                                  replay_history=[asdict(x) for x in sim.history])
        A, B, C, D = [policies[k]["carbon_g"] for k in "ABCD"]
        for policy in policies.values():
            policy["saved_vs_A_pct"] = 100 * (A - policy["carbon_g"]) / A
        effects = {"shifting": A - B, "switching": A - C,
                   "switching_after_shifting": B - D, "interaction": (B - D) - (A - C)}
        cases.append(dict(role="main" if arrival == 0 else "separate_arrival12_example",
                          arrival_h=arrival, deadline_relative_h=deadline,
                          deadline_absolute_h=arrival + deadline, policies=policies,
                          effects={k: dict(grams=v, percent_of_A=100*v/A,
                                           **({"percent_of_B": 100*v/B} if k == "switching_after_shifting" else {}))
                                   for k, v in effects.items()},
                          fixed_candidates=fixed, delay_bounds=bounds))
    inputs = [SOURCE / "regression.json", SOURCE / "rows.csv", SOURCE / "workloads.json",
              Path(w["profile"]), Path(w["trace"]), Path(__file__),
              ROOT / "scripts/independent_bounds_hourly.py",
              ROOT / "src/carbon_aware_3d/carbon_aware_env.py", ROOT / "evaluate_carbon_policy.py"]
    report = dict(passed=True, numerical_tolerance_g=TOL_G,
                  provenance={str(p.relative_to(ROOT)): digest(p) for p in inputs},
                  workload={k: w[k] for k in ("model", "parameters", "tokens", "n_gpus", "global_batch_size",
                                            "seq_length", "action_count", "profile", "trace", "parameter_sources")},
                  hardware=dict(gpu="NVIDIA A100-PCIE-40GB", nodes=2, gpus_per_node=4,
                                hosts=sorted({r["hostname"] for m in mappings for r in m})),
                  assumptions=["Stationary measured throughput and GPU power; perfect trace forecast.",
                               "Zero GPU allocation, energy and carbon before start; no pauses after start.",
                               "All startup, build, warmup, reshard, cache and save costs zero in these inputs.",
                               "All 40 measured configurations retained in source order; integer-hour delays.",
                               "Trace wrapping enabled, unused in these two short windows.",
                               "Hosts, network and cooling excluded; historical trace source-zone provenance unverified.",
                               "Certificates apply to this hourly zero-overhead model, not measured real-world savings."],
                  cases=cases)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": True, "output": str(OUT), "cases": [
        {"arrival_h": c["arrival_h"], "carbon_g": {k: p["carbon_g"] for k, p in c["policies"].items()},
         "gaps_g": {k: p["gap_g"] for k, p in c["policies"].items()}} for c in cases]}, indent=2))


if __name__ == "__main__":
    main()
