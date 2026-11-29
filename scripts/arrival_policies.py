"""Arrival-aware measured-menu policies with replay and conservative certificates.

No waiting energy; zero overheads; hourly actions and integer starts. C/D use a
conservative token-bin DP, not a claim of continuous-work optimality.
"""
import hashlib
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_carbon_policy import load_strategy_profile
from carbon_aware_3d.carbon_aware_env import (
    CarbonSim, SimConfig, load_carbon_trace, rollout_oracle_zero_overhead,
)

TOL_G = 1e-5


def _inputs(w, trace_path, arrival):
    if isinstance(arrival, bool) or int(arrival) != arrival or arrival < 0:
        raise ValueError("arrival_h must be a nonnegative integer")
    deadline = float(w["deadline_h"])
    if not math.isfinite(deadline) or deadline <= 0:
        raise ValueError("deadline_h must be positive")
    if not math.isfinite(w["token_quantum"]) or w["token_quantum"] <= 0:
        raise ValueError("token_quantum must be positive")
    strategies = load_strategy_profile(w["profile"])
    for s in strategies:
        if any(s.get(k, 0) != 0 for k in
               ("warmup_wall_s", "warmup_iters", "save_s", "reshard_wall_time_s")):
            raise ValueError("arrival policies require zero overheads")
        if not math.isfinite(s["throughput_tok_s"]) or s["throughput_tok_s"] <= 0 or not math.isfinite(s["power_w"]) or s["power_w"] < 0:
            raise ValueError("invalid measured throughput/power")
    if not strategies or not math.isfinite(w["tokens"]) or w["tokens"] <= 0:
        raise ValueError("positive work and nonempty action menu required")
    cfg = SimConfig(strategies=strategies, pretraining_tokens=w["tokens"],
                    tokens_per_iter=w["global_batch_size"] * w["seq_length"], n_gpus=w["n_gpus"])
    t, ci, _ = load_carbon_trace(trace_path)
    if not len(ci) or not np.isfinite(ci).all() or (ci < 0).any():
        raise ValueError("carbon intensities must be finite and nonnegative")
    return cfg, t, ci, deadline


def _replay(cfg, t, ci, arrival, deadline, delay, actions, source):
    if isinstance(delay, bool) or int(delay) != delay or delay < 0 or delay >= deadline:
        raise ValueError("invalid start delay")
    if not actions or any(isinstance(a, bool) or int(a) != a or not 0 <= a < len(cfg.strategies) for a in actions):
        raise ValueError("invalid action sequence")
    sim = CarbonSim(cfg, t, ci, wrap_trace=True)
    sim.reset((arrival + delay) * 3600, initial_strategy_idx=int(actions[0]))
    for action in actions:
        if sim.done():
            raise ValueError("actions continue after completion")
        sim.step(int(action))
    if not sim.done() or delay + sim.cursor_s / 3600 > deadline + 1e-9:
        raise ValueError("schedule misses shared deadline or is incomplete")
    previous = 0.0
    ledger = []
    for r in sim.history:
        ledger.append(dict(action=r.strategy_idx, hour=r.t_start_s / 3600,
                           absolute_hour=arrival + delay + r.t_start_s / 3600,
                           arrival_hour=delay + r.t_start_s / 3600,
                           duration_h=(r.t_end_s-r.t_start_s)/3600,
                           ci=r.ci_at_step_start, carbon_g=r.carbon_g-previous))
        previous = r.carbon_g
    duration = sim.cursor_s / 3600
    return dict(actions=[int(a) for a in actions], delay_h=int(delay),
                carbon_g=sim.total_carbon_g, energy_j=sim.total_energy_j,
                training_h=duration, completion_h=delay+duration,
                start_absolute_h=arrival+delay, finish_absolute_h=arrival+delay+duration,
                deadline_absolute_h=arrival+deadline, switches=sim.reshard_count,
                waiting_carbon_g=0.0, waiting_energy_j=0.0, ledger=ledger, source=source)


def _fixed(cfg, ci, arrival, deadline):
    rates = np.array([s["throughput_tok_s"]*3600 for s in cfg.strategies])
    powers = np.array([s["power_w"]/1000 for s in cfg.strategies])
    durations = cfg.pretraining_tokens/rates
    max_delay = math.floor(deadline-min(durations)+1e-10)
    if max_delay < 0:
        raise ValueError("workload infeasible even with fastest measured action")
    values = ci[(arrival+np.arange(math.ceil(deadline))).astype(int) % len(ci)]
    integral = np.r_[0., np.cumsum(values)]
    fixed = []
    for delay in range(max_delay+1):
        end = np.minimum(delay+durations, deadline)
        costs = powers*(np.interp(end, np.arange(len(integral)), integral)-integral[delay])
        costs[delay+durations > deadline+1e-9] = np.inf
        action = int(np.argmin(costs))
        fixed.append(dict(delay_h=delay, action=action, carbon_g=float(costs[action]),
                          actions=[action]*max(1, math.ceil((cfg.pretraining_tokens-1e-6)/rates[action]))))
    return fixed, values


def delay_lower_bounds(cfg, values, deadline, count):
    """Safe no-pause terminal-prefix dual, shared over all integer delays.

    For each multiplier lambda, each complete hour contributes min_a(c-lambda*r).
    The terminal hour contributes min(0,min_a(c-lambda*r)), relaxing its duration.
    Minimum over terminal hours then maximum over sampled multipliers is a lower
    bound. Prefix/suffix scans compute all starts together, O(L H A), not O(H^2
    per delay). Fractional last deadlines are relaxed to a complete hour.
    """
    rates = np.array([s["throughput_tok_s"]*3600/1e6 for s in cfg.strategies])
    powers = np.array([s["power_w"]/1000 for s in cfg.strategies])
    target = cfg.pretraining_tokens/1e6
    ratios = powers/rates
    knots = (values[:, None]*ratios).ravel()
    multipliers = np.unique(np.r_[0., np.quantile(knots, np.linspace(0, 1, 129)),
                                    np.unique(values)*min(ratios)])
    bounds = np.zeros(count)
    witnesses = np.zeros(count)
    for lam in multipliers:
        reduced = np.min(values[:, None]*powers-lam*rates, axis=1)
        prefix = np.r_[0., np.cumsum(reduced)]
        terminal = prefix[:-1]+np.minimum(0., reduced)
        suffix = np.minimum.accumulate(terminal[::-1])[::-1]
        dual = lam*target + suffix[:count]-prefix[:count]
        improved = dual > bounds
        bounds[improved] = dual[improved]
        witnesses[improved] = lam
    # Numerical safety margin, far below replay reporting precision.
    bounds = np.maximum(0., bounds - 1e-10*np.maximum(1., np.abs(bounds)))
    return [dict(delay_h=i, lower_bound_g=float(b), dual_lambda_g_per_million_tokens=float(witnesses[i]),
                 bound_method="terminal_prefix_dual", searched=False) for i,b in enumerate(bounds)]


def _assemble(w, trace_path, arrival, cfg, ci, policies, bounds):
    row = {k:w[k] for k in ("model", "tokens", "n_gpus", "deadline_h", "token_quantum")}
    sha = hashlib.sha256(Path(trace_path).read_bytes()).hexdigest()
    row.update(arrival_h=arrival, deadline_absolute_h=arrival+w["deadline_h"],
               trace_sha256=sha, trace_id="trace_"+sha[:16], trace_hours=len(ci),
               action_count=len(cfg.strategies), feasible_delays=len(bounds),
               searched_delays=sum(b["searched"] for b in bounds))
    for name,p in policies.items():
        for key in ("carbon_g", "completion_h", "training_h", "delay_h", "switches", "start_absolute_h", "finish_absolute_h"):
            row[name+"_"+key] = p[key]
    a,b,c,d = [policies[k]["carbon_g"] for k in "ABCD"]
    pct = lambda x, denominator: 100*x/denominator if denominator else 0.0
    for name, policy in policies.items():
        policy["saved_vs_A_pct"] = pct(a-policy["carbon_g"],a)
        row[name+"_saved_vs_A_pct"] = policy["saved_vs_A_pct"]
    for name,value,denominator in (("shift",a-b,a),("switch",a-c,a),
                                   ("switch_after_shift",b-d,b),("interaction",b+c-a-d,a)):
        row[name+"_g"] = value
        row[name+"_pct"] = pct(value,denominator)
    for name,baseline,lower in (("C",a,bounds[0]["lower_bound_g"]),
                                ("D",b,min(x["lower_bound_g"] for x in bounds))):
        cost = policies[name]["carbon_g"]
        if lower > cost + TOL_G:
            raise ValueError("lower bound exceeds feasible replay")
        lower = min(lower,cost)
        gap = cost-lower
        status = "certified_zero" if abs(baseline-cost)<=TOL_G and baseline-lower<=TOL_G else (
            "certified_optimal" if gap<=TOL_G else "uncertified")
        row.update({name+"_lower_bound_g":lower,name+"_gap_g":gap,name+"_status":status})
        row[name+("_savings_ceiling_pct" if name=="C" else "_switch_after_shift_ceiling_pct")] = pct(max(0.,baseline-lower),baseline)
    return dict(row=row, policies=policies, delay_bounds=bounds)


def evaluate(workload, trace_path, arrival_h):
    """Optimize four policy families; every returned incumbent is exact-replayed."""
    w = workload
    cfg,t,ci,deadline = _inputs(w,trace_path,arrival_h)
    fixed,values = _fixed(cfg,ci,arrival_h,deadline)
    bounds = delay_lower_bounds(cfg,values,deadline,len(fixed))
    def replay(f,source):
        return _replay(cfg,t,ci,arrival_h,deadline,f["delay_h"],f["actions"],source)
    a = replay(fixed[0],"exact_fixed")
    b = replay(min(fixed,key=lambda f:f["carbon_g"]),"exact_fixed_delay")
    c = a.copy()
    if bounds[0]["lower_bound_g"] < a["carbon_g"]-TOL_G:
        sim = rollout_oracle_zero_overhead(cfg,t,ci,trace_offset_s=arrival_h*3600,
            max_hours=deadline,token_quantum=w["token_quantum"],wrap_trace=True)
        candidate = replay(dict(delay_h=0,actions=[r.strategy_idx for r in sim.history]),"token_bin_dp")
        c = min((a,candidate),key=lambda p:p["carbon_g"])
        bounds[0]["searched"] = True
    d = min((b,c),key=lambda p:p["carbon_g"])
    for bound in sorted(bounds[1:],key=lambda x:x["lower_bound_g"]):
        if bound["lower_bound_g"] >= d["carbon_g"]-TOL_G:
            continue
        delay = bound["delay_h"]
        sim = rollout_oracle_zero_overhead(cfg,t,ci,trace_offset_s=(arrival_h+delay)*3600,
            max_hours=deadline-delay,token_quantum=w["token_quantum"],wrap_trace=True)
        candidate = replay(dict(delay_h=delay,actions=[r.strategy_idx for r in sim.history]),"token_bin_dp_delay")
        d = min((d,candidate),key=lambda p:p["carbon_g"])
        bound["searched"] = True
    return _assemble(w,trace_path,arrival_h,cfg,ci,dict(A=a,B=b,C=c,D=d),bounds)


def validate_saved_result(workload, trace_path, arrival_h, result):
    """Validate cached schedules and fixed optima; rebuild bounds and all metrics.

    Identity/fingerprint matching is the runner's responsibility. Never trust a
    cached certification or derived percentage; replay raw actions instead.
    """
    cfg,t,ci,deadline = _inputs(workload,trace_path,arrival_h)
    fixed,values = _fixed(cfg,ci,arrival_h,deadline)
    policies = {}
    for name in "ABCD":
        old = result["policies"][name]
        if name in "AC" and old["delay_h"] != 0:
            raise ValueError("immediate policy delayed")
        if name in "AB" and len(set(old["actions"])) != 1:
            raise ValueError("fixed policy switches")
        p = _replay(cfg,t,ci,arrival_h,deadline,old["delay_h"],old["actions"],"validated_cached_incumbent")
        for key in ("carbon_g", "training_h", "completion_h", "switches"):
            if key in old and not math.isclose(p[key],old[key],rel_tol=1e-10,abs_tol=1e-5 if key=="carbon_g" else 1e-8):
                raise ValueError("cached replay mismatch: "+name+" "+key)
        policies[name] = p
    for name,optimum in (("A",fixed[0]["carbon_g"]),("B",min(f["carbon_g"] for f in fixed))):
        if abs(policies[name]["carbon_g"]-optimum)>TOL_G:
            raise ValueError("cached fixed baseline is not optimal: "+name)
    if policies["C"]["carbon_g"] > policies["A"]["carbon_g"]+TOL_G or policies["D"]["carbon_g"] > min(policies[k]["carbon_g"] for k in "BC")+TOL_G:
        raise ValueError("cached incumbent violates policy containment")
    bounds = delay_lower_bounds(cfg,values,deadline,len(fixed))
    return _assemble(workload,trace_path,arrival_h,cfg,ci,policies,bounds)
