"""Small independently enumerable checks of the arrival policy families."""
import copy
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from arrival_policies import evaluate, validate_saved_result, _inputs, _replay


def inputs(tmp_path, target=5, deadline=4):
    profile = tmp_path / "profile.json"
    profile.write_text(json.dumps([dict(tp=1,pp=1,dp=8,throughput_tok_s=rate/3600,power_w=power,
                      warmup_wall_s=0,warmup_iters=0,save_s=0,reshard_wall_time_s=0)
                  for rate,power in [(1,1000),(2,2500)]]))
    trace = tmp_path / "trace.csv"
    pd.DataFrame(dict(year=[2025]*4,month=[5]*4,day=[1]*4,
                      time=["00:00:00","01:00:00","02:00:00","03:00:00"],
                      carbon=[900,100,600,50])).to_csv(trace,index=False)
    w = dict(model="toy",profile=str(profile),tokens=target,deadline_h=deadline,
             n_gpus=8,global_batch_size=1,seq_length=1,token_quantum=1)
    return w,str(trace)


@pytest.mark.parametrize("arrival", [0,3,9])
def test_exact_small_enumeration_wrap_and_delay(tmp_path, arrival):
    w,path = inputs(tmp_path)
    result = evaluate(w,path,arrival)
    cfg,t,ci,deadline = _inputs(w,path,arrival)
    brute = {name:math.inf for name in "ABCD"}
    for delay in range(math.floor(deadline-2.5)+1):
        for length in range(1,math.ceil(deadline-delay)+1):
            for actions in product(range(2),repeat=length):
                try:
                    p = _replay(cfg,t,ci,arrival,deadline,delay,actions,"brute")
                except ValueError:
                    continue
                names = ["D"] + (["C"] if delay==0 else [])
                if len(set(actions))==1:
                    names += ["B"]+(["A"] if delay==0 else [])
                for name in names:
                    brute[name] = min(brute[name],p["carbon_g"])
    for name in "ABCD":
        p = result["policies"][name]
        assert p["carbon_g"] == pytest.approx(brute[name])
        assert p["finish_absolute_h"] <= arrival+deadline+1e-9
        assert sum(r["carbon_g"] for r in p["ledger"]) == pytest.approx(p["carbon_g"])
    assert result["row"]["C_lower_bound_g"] <= brute["C"]+1e-5
    assert result["row"]["D_lower_bound_g"] <= brute["D"]+1e-5
    row = result["row"]
    assert row["switch_after_shift_pct"] == pytest.approx(100*(brute["B"]-brute["D"])/brute["B"])
    assert row["interaction_pct"] == pytest.approx(100*(brute["B"]+brute["C"]-brute["A"]-brute["D"])/brute["A"])
    restored = validate_saved_result(w,path,arrival,result)
    assert restored["row"]["D_carbon_g"] == row["D_carbon_g"]


def test_reject_bad_cache_and_overhead(tmp_path):
    w,path = inputs(tmp_path)
    result = evaluate(w,path,0)
    bad = copy.deepcopy(result)
    bad["policies"]["A"]["carbon_g"] += 1
    with pytest.raises(ValueError,match="mismatch"):
        validate_saved_result(w,path,0,bad)
    bad = copy.deepcopy(result)
    bad["policies"]["C"]["delay_h"] = 1
    with pytest.raises(ValueError,match="immediate"):
        validate_saved_result(w,path,0,bad)
    profile = json.loads(Path(w["profile"]).read_text())
    profile[0]["save_s"] = 1
    Path(w["profile"]).write_text(json.dumps(profile))
    with pytest.raises(ValueError,match="zero overhead"):
        evaluate(w,path,0)


def test_infeasible_and_fractional_deadline(tmp_path):
    w,path = inputs(tmp_path,target=10,deadline=4)
    with pytest.raises(ValueError,match="infeasible"):
        evaluate(w,path,0)
    w["tokens"],w["deadline_h"] = 5,2.5
    result = evaluate(w,path,0)
    assert result["row"]["feasible_delays"] == 1
    assert result["policies"]["D"]["completion_h"] <= 2.5+1e-9
    assert result["row"]["D_lower_bound_g"] <= result["row"]["D_carbon_g"]+1e-5


def test_constant_trace_zero_certificate(tmp_path):
    w,path = inputs(tmp_path,target=4,deadline=5)
    trace = pd.read_csv(path)
    trace["carbon"] = 100
    trace.to_csv(path,index=False)
    result = evaluate(w,path,0)
    assert result["row"]["C_status"] == "certified_zero"
    assert result["row"]["D_status"] == "certified_zero"
    assert result["row"]["searched_delays"] == 0


@pytest.mark.parametrize("quantum", [0, -1, float("nan")])
def test_invalid_quantum_even_if_bounds_would_prune(tmp_path, quantum):
    w,path = inputs(tmp_path,target=4,deadline=5)
    trace = pd.read_csv(path)
    trace["carbon"] = 100
    trace.to_csv(path,index=False)
    w["token_quantum"] = quantum
    with pytest.raises(ValueError,match="token_quantum"):
        evaluate(w,path,0)
