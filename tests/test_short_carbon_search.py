import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

spec=importlib.util.spec_from_file_location('short_search',Path(__file__).parents[1]/'scripts/search_short_carbon.py')
s=importlib.util.module_from_spec(spec); spec.loader.exec_module(s)

def test_integral_boundaries_and_no_wrap():
    ci=np.array([100.,200.])
    np.testing.assert_allclose(s.integral(ci,np.array([0,1800,3600,5400,7200])),[0,180000,360000,720000,1080000])
    with pytest.raises(ValueError): s.integral(ci,7201)

def menu():
    return dict(menu_id='synthetic',model='synthetic',num_gpus=2,batch_tokens=100,actions=[dict(throughput_tokens_per_s=100,power_w=100),dict(throughput_tokens_per_s=200,power_w=300)])

def test_exact_replay_charges_overhead_and_work():
    e=s.evaluate(menu(),np.full(10,100.),0,1000000,3000,0,1,120,60)
    assert e['dynamic_duration_s']==pytest.approx(6680)
    assert e['dynamic_carbon_g']==pytest.approx((180*300+3000*100+3500*300)*100/3.6e6)
    np.testing.assert_allclose(e['fixed_duration_s'],[10120,5120])

def test_constant_trace_cannot_beat_efficient_feasible_fixed():
    args=SimpleNamespace(startup_s=120,switch_s=60,headroom_s=120,deadlines=[4],fractions=[.55])
    m=menu(); m['actions'][0]['power_w']=150
    assert s.search(m,np.full(10,100.),'synthetic',args)==[]

def test_search_replays_and_retains_every_fixed_action():
    args=SimpleNamespace(startup_s=120,switch_s=60,headroom_s=120,deadlines=[3,4],fractions=[.65,.75,.85])
    m=menu(); ci=np.array([500.,500.,10.,10.]*8)
    rows=s.search(m,ci,'synthetic',args)
    assert rows
    for r in rows:
        d=s.details(r,m,ci,args)
        e=s.evaluate(m,ci,r['arrival_hour']*3600,r['tokens'],r['first_steps'],r['first'],r['second'],120,60)
        assert r['dynamic_carbon_g']==pytest.approx(e['dynamic_carbon_g'])
        assert len(d['fixed_enumeration'])==len(m['actions'])
        assert 7200<=r['dynamic_duration_s']<=r['deadline_h']*3600-120
        assert 7200<=r['fixed_duration_s']<=r['deadline_h']*3600-120
        costs=np.where(e['fixed_duration_s']<=r['deadline_h']*3600,e['fixed_carbon_g'],np.inf)
        assert r['fixed_carbon_g']==pytest.approx(min(costs))


def test_slowdown_preserves_wall_clock_trigger_not_segment_steps():
    e=s.evaluate(menu(),np.full(10,100.),0,1000000,3480,0,1,120,120,.9,trigger_s=3600)
    assert 3600<=e['switch_start_s']<3600+100/90
    frozen=s.evaluate(menu(),np.full(10,100.),0,1000000,3480,0,1,120,120,.9)
    assert frozen['switch_start_s']>3900
