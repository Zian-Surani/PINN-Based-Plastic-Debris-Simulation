"""Frozen-model evidence: seven-point three-seed derivatives and structural checks."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import sys,json,hashlib,time,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scipy.optimize import brentq
from config import make_experiment,all_experiments
from core.pinn_inference import load_pinn
from core.sensitivity import retention_sensitivity
from simulation.separable_reference import longitudinal

OUT=ROOT/'outputs/extended_evidence_v040'
SEEDS=[2026,2027,2028];MULTS=[.85,.90,.95,1.,1.05,1.10,1.15]

def reference(m):
    e=make_experiment();e=replace(e,u=e.u*m**.4,diffusion=e.diffusion*m)
    r=longitudinal(e,12800,.1,times=[0,e.horizon])
    return {'multiplier':m,'retained_fraction':float(r['mass'][-1]/r['mass'][0]),'relative_budget':r['relative_balance'],'minimum':r['minimum']}

def run(output=None):
    global OUT
    if output is not None:OUT=Path(output).resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'completed.json').exists():raise FileExistsError('Completed evidence exists; preserve it and use a new output version.')
    checkpoints={str(s):hashlib.sha256((ROOT/f'outputs/checkpoints/v5/hybrid_{s}_final.pt').read_bytes()).hexdigest() for s in SEEDS}
    protocol={'seeds':SEEDS,'discharge_multipliers':MULTS,'reference_grid':12800,'reference_dt_max_s':.1,'finite_difference_steps':[.0025,.00125],'model_policy':'Frozen original full hybrid, no retraining or selection. Include all 21 model/setting results.','structural_sample_seed':20261124,'structural_interior_points_per_case':1024,'structural_points_per_boundary':256,'structural_precisions':['float32','float64'],'scope':'Plain terrain, fixed pulse and 300 s for sensitivities; twelve supported configurations for structural checks. Three training seeds are replication units; 21 rows are not 21 independent models.','reference_solver_eigenmode':'u=0.2, D=0.5, L=10, T=2; nx=50,100,200,400, dt<=0.001; exact cell-average comparison.','checkpoints_sha256':checkpoints}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    started=time.perf_counter();torch.set_num_threads(2)
    jobs=sorted(set(round(m+h,8) for m in MULTS for h in [0,-.0025,.0025,-.00125,.00125]))
    refs={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for row in pool.map(reference,jobs):
            refs[row['multiplier']]=row;print('Reference',row['multiplier'],flush=True)
    (OUT/'reference_values.json').write_text(json.dumps(list(refs.values()),indent=2))
    rows=[]
    for seed in SEEDS:
        net=load_pinn(ROOT/f'outputs/checkpoints/v5/hybrid_{seed}_final.pt')
        for m in MULTS:
            n=retention_sensitivity(net,m)
            fd={str(h):(refs[round(m+h,8)]['retained_fraction']-refs[round(m-h,8)]['retained_fraction'])/(2*h) for h in [.0025,.00125]}
            truth=fd['0.00125'];r=refs[m]['retained_fraction']
            rows.append({'seed':seed,'multiplier':m,'discharge_m3_s':1200*m,'neural_retention':n['retained_mass_fraction'],'reference_retention':r,'neural_derivative':n['derivative_per_multiplier'],'reference_derivative':truth,'derivative_relative_error':abs(n['derivative_per_multiplier']-truth)/abs(truth),'retention_absolute_error':abs(n['retained_mass_fraction']-r),'reference_step_relative_change':abs(fd['0.0025']-truth)/abs(truth),'reference_fd':fd})
    (OUT/'sensitivity_rows.json').write_text(json.dumps(rows,indent=2))
    structural=[]
    for seed in SEEDS:
        for dtype in [torch.float32,torch.float64]:
            net=load_pinn(ROOT/f'outputs/checkpoints/v5/hybrid_{seed}_final.pt').to(dtype=dtype).eval()
            rng=np.random.default_rng(20261124)
            for exp in all_experiments():
                z=np.column_stack([rng.random((1024,3)),np.tile(exp.coefficients,(1024,1))])
                with torch.no_grad():minimum=float(net(torch.tensor(z,dtype=dtype)).min())
                bounds={}
                for label,axis,value in [('inlet',0,0),('outlet',0,1),('wall0',1,0),('wall1',1,1)]:
                    points=z[:256].copy();points[:,axis]=value
                    tensor=torch.tensor(points,dtype=dtype,requires_grad=True);q=net(tensor)
                    g=torch.autograd.grad(q.sum(),tensor)[0]
                    bounds[label]=float((q if label=='inlet' else g[:,axis]).abs().max().detach())
                structural.append({'seed':seed,'precision':str(dtype),'terrain':exp.terrain,'season':exp.season,'minimum_normalized_density':minimum,'boundary_maxima':bounds})
    (OUT/'structural_checks.json').write_text(json.dumps(structural,indent=2))
    e=make_experiment(length=10,width=5,u=.2,diffusion=.5,horizon=2,n_times=2)
    alpha=e.u/(2*e.diffusion)
    k=brentq(lambda k:k*np.cos(k*e.length)+alpha*np.sin(k*e.length),np.pi/(2*e.length),np.pi/e.length)
    initial=lambda x:np.exp(alpha*x)*np.sin(k*x)
    eigen=[]
    for nx in [50,100,200,400]:
        r=longitudinal(e,nx,.001,initial_function=initial);q,w=np.polynomial.legendre.leggauss(6);dx=e.length/nx
        exact=initial(r['x'][:,None]+q*dx/2)@(w/2)*np.exp(-(e.diffusion*k*k+e.u**2/(4*e.diffusion))*e.horizon)
        error=float(np.linalg.norm(r['frames'][-1]-exact)/np.linalg.norm(exact))
        eigen.append({'nx':nx,'dt_max':.001,'relative_l2':error,'observed_order':float(np.log2(eigen[-1]['relative_l2']/error)) if eigen else None,'relative_budget':r['relative_balance']})
    (OUT/'eigenmode.json').write_text(json.dumps({'alpha':alpha,'wavenumber':k,'rows':eigen},indent=2))
    summary={'sensitivity':{'rows':len(rows),'min_relative_derivative_error':min(r['derivative_relative_error'] for r in rows),'max_relative_derivative_error':max(r['derivative_relative_error'] for r in rows),'mean_relative_derivative_error':float(np.mean([r['derivative_relative_error'] for r in rows])),'max_retention_absolute_error':max(r['retention_absolute_error'] for r in rows),'max_reference_step_relative_change':max(r['reference_step_relative_change'] for r in rows)},'by_seed':[],'structure':{},'eigenmode':eigen,'elapsed_s':time.perf_counter()-started}
    for seed in SEEDS:
        rr=[r for r in rows if r['seed']==seed];summary['by_seed'].append({'seed':seed,'mean_derivative_error':float(np.mean([r['derivative_relative_error'] for r in rr])),'max_derivative_error':max(r['derivative_relative_error'] for r in rr),'max_retention_error':max(r['retention_absolute_error'] for r in rr)})
    for dtype in ['torch.float32','torch.float64']:
        rr=[r for r in structural if r['precision']==dtype]
        summary['structure'][dtype]={'cases':len(rr),'minimum_q':min(r['minimum_normalized_density'] for r in rr),'boundary_maxima':{b:max(r['boundary_maxima'][b] for r in rr) for b in ['inlet','outlet','wall0','wall1']}}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    (OUT/'completed.json').write_text(json.dumps({'completed':True,'checkpoint_hashes_unchanged':all(hashlib.sha256((ROOT/f'outputs/checkpoints/v5/hybrid_{s}_final.pt').read_bytes()).hexdigest()==checkpoints[str(s)] for s in SEEDS)},indent=2))
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=OUT)
    run(parser.parse_args().output)
