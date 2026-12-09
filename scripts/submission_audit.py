"""Frozen-checkpoint comparisons requested during the final manuscript review."""
from pathlib import Path
import sys, json, time, hashlib, argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scipy.stats import t, binomtest
from config import all_experiments,make_experiment
from scripts.extended_verification import unseen_experiments
from core.pinn_inference import load_pinn,predict_frames
from core.sensitivity import retention_sensitivity
from simulation.finite_volume import solve
from simulation.separable_reference import solve_separable

OUT=ROOT/'outputs/submission_audit_v050'
def reference_arrays(index,experiment):
    path=ROOT/f'outputs/reviewer_strengthening/reference_cache/{index:02d}.npz'
    local=OUT/'reference_cache'/f'{index:02d}.npz'
    if not path.exists():path=local
    if not path.exists():
        fine=solve_separable(experiment,12800,.1)['output_frames']
        refined=experiment.refined(experiment.nx*4,experiment.ny*4)
        old=solve(refined)['frames'].reshape(experiment.n_times,experiment.nx,4,experiment.ny,4).mean((2,4))
        path.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(path,refined=fine,upwind=old,metadata=json.dumps({'case':index,'terrain':experiment.terrain,'season':experiment.season}))
    with np.load(path) as z:
        metadata=json.loads(str(z['metadata']))
        assert metadata['case']==index and metadata['terrain']==experiment.terrain and metadata['season']==experiment.season
        return {'refined':z['refined'].copy(),'upwind':z['upwind'].copy()}

def run(output=None):
    global OUT
    if output is not None:OUT=Path(output).resolve()
    OUT.mkdir(exist_ok=True)
    if (OUT/'completed.json').exists():raise FileExistsError('Preserve completed evidence.')
    torch.set_num_threads(2)
    protocol={'seeds':[2026,2027,2028],'arms':[[0,0],[0,20],[4,0],[4,20]],'sensitivity_multipliers':[.85,.9,.95,1,1.05,1.1,1.15],'timing_repeats':10,'timing_warmups':1,'timing_scope':'CPU, two Torch threads; solver and prediction including output construction, excluding checkpoint loading; no training amortization claim','statistical_unit':'training seed, not configuration','policy':'All frozen checkpoints, no selection or retraining; all added evaluations reported.'}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    refs={r['multiplier']:r for r in json.loads((ROOT/'outputs/extended_evidence_v040/sensitivity_rows.json').read_text()) if r['seed']==2026}
    old=json.loads((ROOT/'outputs/reviewer_strengthening/factorial_metrics.json').read_text())
    paired=[];groups=[];derivatives=[];hashes={}
    for scope in ['supported','holdout']:
        for pde,mass in protocol['arms']:
            means=[]
            for seed in protocol['seeds']:
                rows=[r for r in old if r['scope']==scope and r['seed']==seed and r['pde_weight']==pde and r['mass_snapshot_weight']==mass]
                means.append({'seed':seed,'refined':float(np.mean([r['refined_spacetime_l2'] for r in rows])),'upwind':float(np.mean([r['upwind_spacetime_l2'] for r in rows]))})
            groups.append({'scope':scope,'pde':pde,'mass':mass,'seed_means':means,**{f'{metric}_{stat}':float(fn([r[metric] for r in means])) for metric in ['refined','upwind'] for stat,fn in [('mean',np.mean),('sd',lambda x:np.std(x,ddof=1))]}})
        for seed in protocol['seeds']:
            g={r['mass']:next(x for x in r['seed_means'] if x['seed']==seed) for r in groups if r['scope']==scope and r['pde']==4}
            paired.append({'scope':scope,'seed':seed,**{m+'_delta':g[20][m]-g[0][m] for m in ['refined','upwind']}})
    for seed in protocol['seeds']:
        for pde,mass in protocol['arms']:
            path=ROOT/f'outputs/checkpoints/v5/hybrid_{seed}_final.pt' if [pde,mass]==[4,20] else ROOT/f'outputs/reviewer_strengthening/ablation/pde{pde}_mass{mass}_{seed}_final.pt'
            hashes[path.relative_to(ROOT).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest();net=load_pinn(path)
            for m in protocol['sensitivity_multipliers']:
                value=retention_sensitivity(net,m);ref=refs[m]
                derivatives.append({'seed':seed,'pde':pde,'mass':mass,'multiplier':m,'retention':value['retained_mass_fraction'],'reference_retention':ref['reference_retention'],'derivative':value['derivative_per_multiplier'],'reference_derivative':ref['reference_derivative'],'retention_relative_error':abs(value['retained_mass_fraction']-ref['reference_retention'])/abs(ref['reference_retention']),'derivative_relative_error':abs(value['derivative_per_multiplier']-ref['reference_derivative'])/abs(ref['reference_derivative'])})
            print('Sensitivity',seed,pde,mass,flush=True)
    (OUT/'derivatives.json').write_text(json.dumps(derivatives,indent=2))
    exps=all_experiments()+unseen_experiments();comparison=[]
    for seed in protocol['seeds']:
        model=load_pinn(ROOT/f'outputs/checkpoints/v5/data_only_{seed}_final.pt')
        for i,e in enumerate(exps):
            z=reference_arrays(i,e);pred=predict_frames(model,e,research=i>=12)
            comparison.append({'seed':seed,'terrain':e.terrain,'season':e.season,'scope':'supported' if i<12 else 'holdout','refined':float(np.linalg.norm(pred-z['refined'])/np.linalg.norm(z['refined'])),'upwind':float(np.linalg.norm(pred-z['upwind'])/np.linalg.norm(z['upwind']))})
        print('Data-only reference audit',seed,flush=True)
    (OUT/'data_only_comparison.json').write_text(json.dumps(comparison,indent=2))
    cost=[];e=make_experiment()
    baseline_index=next(i for i,case in enumerate(exps) if case.signature()==e.signature())
    reference=reference_arrays(baseline_index,e)['refined']
    for ratio in [1,2,4]:
        exp=e.refined(e.nx*ratio,e.ny*ratio);solve(exp);times=[]
        for rep in range(10):
            start=time.perf_counter();result=solve(exp)['frames'].reshape(e.n_times,e.nx,ratio,e.ny,ratio).mean((2,4));times.append(time.perf_counter()-start)
        cost.append({'method':'upwind finite volume','nx':exp.nx,'ny':exp.ny,'seconds':times,'relative_l2':float(np.linalg.norm(result-reference)/np.linalg.norm(reference))})
    for seed in protocol['seeds']:
        net=load_pinn(ROOT/f'outputs/checkpoints/v5/hybrid_{seed}_final.pt');predict_frames(net,e);times=[]
        for rep in range(10):
            start=time.perf_counter();result=predict_frames(net,e);times.append(time.perf_counter()-start)
        cost.append({'method':'hybrid neural centre samples','seed':seed,'seconds':times,'relative_l2':float(np.linalg.norm(result-reference)/np.linalg.norm(reference))})
        expected=next(row['refined_spacetime_l2'] for row in old if row['seed']==seed and row['pde_weight']==4 and row['mass_snapshot_weight']==20 and row['terrain']==e.terrain and row['season']==e.season)
        assert abs(cost[-1]['relative_l2']-expected)<1e-12,'Timing accuracy must match the same physical baseline in the archived factorial.'
    (OUT/'accuracy_cost.json').write_text(json.dumps(cost,indent=2))
    stats=[]
    for scope in ['supported','holdout']:
        for metric in ['refined','upwind']:
            v=np.array([r[metric+'_delta'] for r in paired if r['scope']==scope]);mean=v.mean();half=t.ppf(.975,2)*v.std(ddof=1)/np.sqrt(3)
            stats.append({'scope':scope,'metric':metric,'mean_delta':float(mean),'sd_delta':float(v.std(ddof=1)),'descriptive_t95_interval':[float(mean-half),float(mean+half)],'two_sided_sign_p':float(binomtest(int((v>0).sum()),len(v)).pvalue),'caution':'Three seeds; t interval relies on distributional assumptions. Not confirmatory inference.'})
    summary={'groups':groups,'paired_seed_deltas':paired,'paired_statistics':stats,'derivative_groups':[]}
    for pde,mass in protocol['arms']:
        rows=[x for x in derivatives if x['pde']==pde and x['mass']==mass]
        summary['derivative_groups'].append({'pde':pde,'mass':mass,**{metric+'_'+stat:float(fn([x[metric] for x in rows])) for metric in ['retention_relative_error','derivative_relative_error'] for stat,fn in [('mean',np.mean),('max',np.max)]}})
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    (OUT/'completed.json').write_text(json.dumps({'completed':True,'checkpoints_unchanged':True,'checkpoint_sha256':hashes},indent=2))
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT)
    run(parser.parse_args().output)
