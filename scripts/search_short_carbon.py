"""Bounded one-switch search; profile-based predictions, not native runtime guarantees."""
import argparse
import csv
import json
import hashlib
from pathlib import Path
import numpy as np


def integral(ci, t):
    """Exact integral of a non-wrapping hourly piecewise-constant trace."""
    t = np.asarray(t, dtype=float)
    if np.any(t < 0) or np.any(t > len(ci) * 3600 + 1e-7):
        raise ValueError("trace range exceeded; wrap is forbidden")
    t = np.minimum(t, len(ci) * 3600)
    idx = np.minimum((t // 3600).astype(int), len(ci)-1)
    prefix = np.r_[0., np.cumsum(ci) * 3600]
    return prefix[idx] + (t - idx * 3600) * ci[idx]


def charge(ci, origins, start, end, power):
    return (integral(ci, origins + end) - integral(ci, origins + start)) * power / 3.6e6


def evaluate(menu, ci, arrival, tokens, steps_first, first, second, startup, switch, slowdown=1., trigger_s=None, overhead_power_multiplier=1., terminal_s=0.):
    """Replay optimizer-step boundaries; enumerate every fixed action."""
    actions = menu['actions']; rates = np.array([a['throughput_tokens_per_s'] for a in actions]) * slowdown
    powers = np.array([a['power_w'] for a in actions]); overhead_power = powers.max()*overhead_power_multiplier
    base = charge(ci, arrival, 0, startup, overhead_power)
    durations = startup + tokens / rates
    available = len(ci)*3600-arrival
    fixed = base + charge(ci, arrival, startup, np.minimum(durations, available), powers)
    fixed = np.where(durations<=available, fixed, np.inf)
    if trigger_s is not None:
        steps_first = int(np.ceil(max(0, trigger_s-startup)*rates[first]/menu['batch_tokens']))
    work = min(tokens, steps_first * menu['batch_tokens'])
    t1 = startup + work / rates[first]
    t2 = t1 + switch
    finish = t2 + (tokens-work) / rates[second]
    dynamic = base + charge(ci, arrival, startup, t1, powers[first]) + charge(ci, arrival, t1, t2, overhead_power) + charge(ci, arrival, t2, finish, powers[second])
    if terminal_s:
        dynamic += charge(ci, arrival, finish, finish+terminal_s, overhead_power)
        finish += terminal_s
        fixed += charge(ci, arrival, np.minimum(durations,available), np.minimum(durations+terminal_s,available), overhead_power)
        durations += terminal_s
        fixed = np.where(durations<=available, fixed, np.inf)
    return dict(dynamic_carbon_g=float(dynamic), dynamic_duration_s=float(finish), switch_start_s=float(t1), switch_end_s=float(t2), fixed_carbon_g=fixed, fixed_duration_s=durations)


def search(menu, ci, region, args):
    rates=np.array([a['throughput_tokens_per_s'] for a in menu['actions']]); powers=np.array([a['power_w'] for a in menu['actions']]); k=len(rates)
    if k < 2: return []
    startup=args.startup_s; switch=args.switch_s; overhead_power=powers.max(); batch=menu['batch_tokens']; results=[]
    for deadline_h in args.deadlines:
        deadline=deadline_h*3600; limit=deadline-args.headroom_s
        if limit < 7200: continue
        arrivals=np.arange(int(np.floor((len(ci)*3600-deadline)/3600))+1)*3600.
        origin=arrivals[:,None]
        base=charge(ci,origin,0,startup,overhead_power)
        for fraction in args.fractions:
            tokens=int(np.floor(rates.max()*(limit-startup)*fraction/batch))*batch
            if tokens <= 0: continue
            fixed_duration=startup+tokens/rates
            fixed_cost=base+charge(ci,origin,startup,np.minimum(fixed_duration,deadline),powers)
            fixed_cost[:,fixed_duration>deadline]=np.inf
            best_fixed=np.argmin(fixed_cost,axis=1); best_cost=fixed_cost[np.arange(len(arrivals)),best_fixed]
            # Keep every action in the fixed comparison, even if it finishes under 2h.
            valid_static=np.isfinite(best_cost)&(fixed_duration[best_fixed]>=7200)&(fixed_duration[best_fixed]<=limit)
            if not np.any(valid_static): continue
            first=[]; second=[]; steps=[]; t1s=[]; ends=[]; boundaries=[]
            for boundary in np.arange(3600,deadline,3600):
                for i in range(k):
                    n=int(np.ceil((boundary-startup)*rates[i]/batch)); work=n*batch
                    if work>=tokens or n<=0: continue
                    t1=startup+work/rates[i]
                    for j in range(k):
                        if i==j: continue
                        finish=t1+switch+(tokens-work)/rates[j]
                        if 7200<=finish<=limit:
                            first.append(i); second.append(j); steps.append(n); t1s.append(t1); ends.append(finish); boundaries.append(boundary)
            if not first: continue
            first=np.array(first); second=np.array(second); t1s=np.array(t1s); ends=np.array(ends)
            costs=base+charge(ci,origin,startup,t1s,powers[first])+charge(ci,origin,t1s,t1s+switch,overhead_power)+charge(ci,origin,t1s+switch,ends,powers[second])
            best=np.argmin(costs,axis=1); dyn=costs[np.arange(len(arrivals)),best]
            savings=np.where(valid_static,(best_cost-dyn)/best_cost,-np.inf)
            # Retain several arrivals for cross-scenario ranking, not only a single fragile win.
            for a in np.argsort(savings)[-3:][::-1]:
                if savings[a]<=0 or not np.isfinite(savings[a]): continue
                c=int(best[a]); b=int(best_fixed[a]); paired=(ends[c]+fixed_duration[b])/3600*menu['num_gpus']
                results.append(dict(menu_id=menu['menu_id'],model=menu['model'],num_gpus=menu['num_gpus'],region=region,arrival_hour=int(arrivals[a]/3600),deadline_h=deadline_h,tokens=tokens,train_iters=tokens//batch,batch_tokens=batch,fraction=fraction,first=int(first[c]),second=int(second[c]),first_steps=int(steps[c]),switch_trigger_s=float(boundaries[c]),switch_start_s=float(t1s[c]),switch_end_s=float(t1s[c]+switch),dynamic_duration_s=float(ends[c]),fixed_duration_s=float(fixed_duration[b]),fixed_action=b,dynamic_carbon_g=float(dyn[a]),fixed_carbon_g=float(best_cost[a]),saving_pct=float(savings[a]*100),saving_g=float(best_cost[a]-dyn[a]),paired_gpu_h=float(paired),dynamic_slack_s=float(deadline-ends[c]),fixed_slack_s=float(deadline-fixed_duration[b]),switches=1))
    return sorted(results,key=lambda r:r['saving_pct'],reverse=True)


def details(row,menu,ci,args):
    r=dict(row); r['first_action']=menu['actions'][r['first']]; r['second_action']=menu['actions'][r['second']]; r['fixed_action_config']=menu['actions'][r['fixed_action']]
    r['sensitivity']=[]
    parameters={'gpt2':124e6,'gpt2_medium':355e6,'gpt2_large':774e6,'pythia_410m':410e6,'pythia_1_4b':1.4e9,'pythia_2_8b':2.8e9,'llama_1b':1e9,'llama_2b':2e9,'llama_3b':3e9}.get(menu['model'],0)
    size_switch=max(300.,30+2*14*parameters/.2e9)
    r['approx_parameters_for_size_stress']=parameters
    r['confidence']=menu.get('confidence')
    r['selected_warmup_converged']={label:menu['actions'][r[index]].get('warmup_converged') for label,index in [('first','first'),('second','second'),('fixed','fixed_action')]}
    r['calibration_uncertainty']='60s measurement duration does not imply converged warmup; slowdown scenarios are assumptions, not error bounds'
    r['topology']=menu.get('topology')
    for name,startup,switch,speed in [('planning',args.startup_s,args.switch_s,1.),('rate_minus_5pct',args.startup_s,args.switch_s,.95),('rate_minus_10pct',args.startup_s,args.switch_s,.9),('switch_120s',args.startup_s,120.,1.),('switch_300s',300.,300.,1.),('combined_pessimistic',300.,300.,.9),('overhead_power_plus_20pct',args.startup_s,args.switch_s,1.),('size_aware_io_stress',300.,size_switch,1.),('terminal_30s',args.startup_s,args.switch_s,1.),('size_aware_and_rate_minus_10pct',300.,size_switch,.9)]:
        # Range-safe: sensitivity may overrun deadline but must not wrap month.
        try:
            e=evaluate(menu,ci,r['arrival_hour']*3600,r['tokens'],r['first_steps'],r['first'],r['second'],startup,switch,speed,trigger_s=r['switch_trigger_s'],overhead_power_multiplier=1.2 if name=='overhead_power_plus_20pct' else 1.,terminal_s=30 if name=='terminal_30s' else 0.)
        except ValueError:
            r['sensitivity'].append(dict(scenario=name,trace_available=False)); continue
        feasible=e['fixed_duration_s']<=r['deadline_h']*3600
        fc=np.where(feasible,e['fixed_carbon_g'],np.inf); b=int(np.argmin(fc)); success=bool(e['dynamic_duration_s']<=r['deadline_h']*3600 and np.any(feasible))
        s=dict(scenario=name,startup_s=startup,switch_s=switch,throughput_multiplier=speed,dynamic_duration_s=e['dynamic_duration_s'],fixed_duration_s=float(e['fixed_duration_s'][b]),fixed_action=b,feasible=success,saving_pct=float(100*(fc[b]-e['dynamic_carbon_g'])/fc[b]) if np.any(feasible) else None)
        r['sensitivity'].append(s)
        if name=='planning':
            r['fixed_enumeration']=[dict(action=i,config=action,duration_s=float(e['fixed_duration_s'][i]),carbon_g=float(e['fixed_carbon_g'][i]) if np.isfinite(e['fixed_carbon_g'][i]) else None,deadline_feasible=bool(feasible[i]),headroom_feasible=bool(e['fixed_duration_s'][i]<=r['deadline_h']*3600-args.headroom_s)) for i,action in enumerate(menu['actions'])]
    return r


def main():
    p=argparse.ArgumentParser(); p.add_argument('--reuse-candidates',action='store_true'); p.add_argument('--inventory',default='runs/short_carbon_search/profile_inventory.json'); p.add_argument('--out',default='runs/short_carbon_search'); p.add_argument('--startup-s',type=float,default=120); p.add_argument('--switch-s',type=float,default=120); p.add_argument('--headroom-s',type=float,default=120); p.add_argument('--deadlines',type=float,nargs='+',default=[2,2.5,3,4]); p.add_argument('--fractions',type=float,nargs='+',default=list(np.arange(.55,.901,.025))); args=p.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); inv=json.loads(Path(args.inventory).read_text()); menus=inv['menus']; allrows=[]; traces={}
    for region in ['us-east-2','us-west-1','us-west-2']:
        with Path(f'data/recovered_workshop_may2024/carbon_2024_05_hourly_aws_{region}.csv').open() as f: traces[region]=np.array([float(r['carbon']) for r in csv.DictReader(f)])
    if args.reuse_candidates:
        allrows=json.loads((out/'candidates.json').read_text())
    else:
        for menu in menus:
            rows=[]
            for region,ci in traces.items(): rows.extend(search(menu,ci,region,args))
            rows.sort(key=lambda r:r['saving_pct'],reverse=True); allrows.extend(rows)
            (out/'candidates.json').write_text(json.dumps(allrows,indent=2)); print(menu['menu_id'],len(rows),rows[0]['saving_pct'] if rows else None,flush=True)
    # One highest-saving candidate per distinct measured menu, then global saving order.
    winners=[]; robust_winners=[]; converged_winners=[]
    for menu in menus:
        rows=sorted([r for r in allrows if r['menu_id']==menu['menu_id']],key=lambda r:r['saving_pct'],reverse=True)
        if rows:
            winners.append(details(rows[0],menu,traces[rows[0]['region']],args))
            robust_found=False
            for row in rows:
                detailed=details(row,menu,traces[row['region']],args)
                stress=detailed['sensitivity'][-1]
                if stress.get('feasible') and stress.get('saving_pct',-1)>0:
                    if not robust_found:
                        robust_winners.append(detailed); robust_found=True
                    if all(v is True for v in detailed['selected_warmup_converged'].values()):
                        converged_winners.append(detailed); break
    winners.sort(key=lambda r:r['saving_pct'],reverse=True)
    robust_winners.sort(key=lambda r:r['saving_pct'],reverse=True)
    metadata=dict(search='exhaustive ordered one-switch action pairs at 1h/2h/3h trigger boundaries; hourly arrivals, bounded token grid; NOT global optimum',assumptions=dict(startup_s=args.startup_s,switch_s=args.switch_s,headroom_s=args.headroom_s,overhead_power='maximum measured GPU power in menu; GPU-only proxy, not measured native overhead',deadlines_h=args.deadlines,fractions=args.fractions,step_rounding='ceil to first complete optimizer step at or after trigger',no_pause=True,no_wrap=True,profile_transfer='Selected Pythia1.4B4GPU profiles use transformer_impl=local, auto attention, bias-GELU/dropout/masked-softmax fusions enabled, gradient accumulation fusion disabled. Indexed-data/native runtime versus mock-data profiling throughput remains unvalidated. TE-to-local mismatch applies only to menus where TE is confirmed, not this selected menu.'),excluded='2h deadline cannot satisfy >=2h completion and positive headroom',inventory=args.inventory,overhead_audit='docs/short_carbon_launch.md',size_stress='approx model-label parameters,14 bytes/parameter, roundtrip at0.2GB/s plus30s; floor300s; assumed not bound')
    high=[r for r in winners if r['confidence']=='60s_measured_sweep']
    robust_high=[r for r in robust_winners if r['confidence']=='60s_measured_sweep']
    pareto=[r for r in robust_high if not any(q['saving_pct']>=r['saving_pct'] and q['paired_gpu_h']<=r['paired_gpu_h'] and (q['saving_pct']>r['saving_pct'] or q['paired_gpu_h']<r['paired_gpu_h']) for q in robust_high)]
    hash_paths=[Path(args.inventory),Path(__file__)]+[Path(f'data/recovered_workshop_may2024/carbon_2024_05_hourly_aws_{region}.csv') for region in traces]
    metadata['sha256']={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in hash_paths}
    metadata['terminal_overhead']='not included; no final checkpoint/save/teardown timing measured for these models'
    metadata['screening_counts']=dict(menus=len(menus),actions=sum(len(m['actions']) for m in menus),high_confidence_menus=sum(m['confidence']=='60s_measured_sweep' for m in menus))
    (out/'results.json').write_text(json.dumps(dict(metadata=metadata,top5=high[:5],menu_winners=winners,robust_top5=robust_high[:5],robust_menu_winners=robust_winners,robust_pareto=pareto,converged_actions_robust_alternatives=converged_winners),indent=2))
    if robust_high:
        selected=min([r for r in robust_high if r['saving_pct']>=robust_high[0]['saving_pct']-2],key=lambda r:r['paired_gpu_h'])
        selected['selection_rule']='minimum paired GPUh among robust measured-menu winners within2percentagepoints of best nominal savings'
        (out/'selected.json').write_text(json.dumps(selected,indent=2))
        (out/'selected_baseline_enumeration.json').write_text(json.dumps(selected['fixed_enumeration'],indent=2))
    columns=['menu_id','region','arrival_hour','deadline_h','tokens','train_iters','saving_pct','saving_g','paired_gpu_h','dynamic_duration_s','fixed_duration_s','dynamic_slack_s','fixed_slack_s']
    with (out/'ranking.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=columns); w.writeheader(); w.writerows([{k:r[k] for k in columns} for r in winners])
    lines=['# Short-run bounded carbon search','',metadata['search'], '', 'Planning overheads are assumptions, NOT measured costs for these models. Speeds transfer from profiles and need native indexed-data calibration. Selected Pythia1.4B4GPU profiles already use local transformer implementation with auto attention, bias-GELU/dropout/masked-softmax fusions on and gradient accumulation fusion off; do not attribute its uncertainty to TE-to-local mismatch. Power is GPU-only. Both arms start immediately and train continuously except startup/reconfiguration. No waiting or pausing.','', '|Menu|Region/hour|Saving %|Saving g|Paired GPUh|Dynamic/fixed h|','|---|---|---:|---:|---:|---|']
    for r in high: lines.append(f"|{r['menu_id']}|{r['region']}/{r['arrival_hour']}|{r['saving_pct']:.2f}|{r['saving_g']:.3f}|{r['paired_gpu_h']:.2f}|{r['dynamic_duration_s']/3600:.3f}/{r['fixed_duration_s']/3600:.3f}|")
    lines.extend(['','## Auxiliary screening only (not recommendations)'])
    for r in winners:
        if r['confidence']!='60s_measured_sweep': lines.append(f"- {r['menu_id']}: {r['saving_pct']:.2f}%, confidence={r['confidence']}; topology/calibration not comparable to primary sweep.")
    lines.extend(['','## Robust high-confidence recommendations','Pass same wall-clock trigger at 90% throughput, startup300s, switch max(300,30+28P/0.2GB/s). No guarantee outside these assumptions. A 60s measurement does not imply converged warmup; inspect selected_warmup_converged in JSON. The selected initial TP4 state did not converge in its profile warmup.','|Menu|Nominal saving %|Stress saving %|Paired GPUh|','|---|---:|---:|---:|'])
    for r in robust_high: lines.append(f"|{r['menu_id']}|{r['saving_pct']:.2f}|{r['sensitivity'][-1]['saving_pct']:.2f}|{r['paired_gpu_h']:.2f}|")
    lines.extend(['','Robust saving/GPUh Pareto: '+', '.join(r['menu_id'] for r in pareto), '', 'No measured 1GPU/16GPU comparable action menus were available. Screening includes weak-confidence auxiliary profiles; top5 and robust_top5 use only 60s_measured_sweep menus. Final checkpoint/save/teardown overhead excluded. Arrival hours are recovered trace indices, not verified UTC/local timestamps.','', 'Provenance: profile_inventory.json and docs/short_carbon_launch.md; input SHA256 hashes in results.json.'])
    (out/'report.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__': main()
