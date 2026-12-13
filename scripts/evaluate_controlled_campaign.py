"""Evaluate every prespecified arm; seed-level comparisons, no checkpoint selection."""
from pathlib import Path
import sys,json,hashlib,argparse,re
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scipy.stats import t,binomtest
from config import all_experiments
from core.pinn_inference import load_pinn,predict_frames
from core.controlled_training import teacher_result
from core.sensitivity import retention_sensitivity
from simulation.validation_suite import boundary_flux,compute_mass_metrics
from scripts.extended_verification import unseen_experiments
from scripts.submission_audit import reference_arrays
import scripts.submission_audit as reference_cache_module
from scripts.controlled_campaign import specs,OUT

def overlap(source_count,target_count):
    """Conservative averaging matrix on a common unit interval."""
    a=np.arange(source_count)/source_count;b=np.arange(target_count)/target_count
    return np.maximum(0,np.minimum(b[:,None]+1/target_count,a[None,:]+1/source_count)-np.maximum(b[:,None],a[None,:]))*target_count

def statistics(values):
    x=np.asarray(values,float);n=len(x);m=float(x.mean());s=float(x.std(ddof=1)) if n>1 else None
    half=float(t.ppf(.975,n-1)*s/np.sqrt(n)) if n>1 else None
    return {'n':n,'mean':m,'sd':s,'descriptive_t95_interval':[m-half,m+half] if half is not None else None}

def bootstrap_interval(values):
    x=np.asarray(values,float);rng=np.random.default_rng(60101)
    means=x[rng.integers(0,len(x),size=(20000,len(x)))].mean(1)
    return [float(v) for v in np.quantile(means,[.025,.975])]

def evaluate():
    if not (OUT/'CAMPAIGN_COMPLETE.json').exists():raise RuntimeError('Complete all training arms before the final analysis')
    torch.set_num_threads(2)
    dest=OUT/'evaluation';dest.mkdir(exist_ok=True)
    reference_cache_module.OUT=OUT
    provenance={'source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ['scripts/evaluate_controlled_campaign.py','core/pinn_inference.py','core/sensitivity.py','simulation/validation_suite.py','simulation/separable_reference.py','config.py']},'training_protocol_sha256':hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest()}
    audit=dest/'provenance.json'
    if audit.exists():assert json.loads(audit.read_text())==provenance,'Evaluation source drift; preserve results and create a new version'
    else:audit.write_text(json.dumps(provenance,indent=2))
    experiments=all_experiments()+unseen_experiments()
    refs=[reference_arrays(i,e) for i,e in enumerate(experiments)]
    records=[];derivatives=[]
    derivative_refs={r['multiplier']:r for r in json.loads((ROOT/'outputs/extended_evidence_v040/sensitivity_rows.json').read_text()) if r['seed']==2026}
    for job in specs():
        complete=json.loads((OUT/'runs'/job['id']/'completed.json').read_text())
        for arm in complete['results']:
            checkpoint=ROOT/arm['checkpoint']
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==arm['sha256']
            path=dest/(job['id']+f"_mass{arm['mass']}_budget{arm['budget']}.json")
            if path.exists():
                data=json.loads(path.read_text());assert data['checkpoint_sha256']==arm['sha256']
            else:
                model=load_pinn(checkpoint);rows=[]
                assert model.metadata['seed']==arm['seed']
                assert model.metadata['weights']['pde']==arm['pde']
                assert model.metadata.get('teacher_source','upwind')==arm['teacher']
                refinement=model.metadata['refinement']
                stored_mass=refinement.get('mass_snapshot_weight')
                if stored_mass is None:
                    legacy_weight=re.search(r'weight ([0-9.]+)',refinement['mass_snapshot_supervision'])
                    assert legacy_weight,'Legacy mass supervision must be explicit'
                    stored_mass=float(legacy_weight.group(1))
                assert stored_mass==arm['mass']
                assert refinement['max_iterations']==arm['budget']
                for i,e in enumerate(experiments):
                    pred=predict_frames(model,e,research=i>=12)
                    if not np.isfinite(pred).all():raise ValueError(f'Nonfinite prediction {checkpoint}')
                    flux,_,_=boundary_flux(model,e,e.times(),research=i>=12)
                    budget=compute_mass_metrics(pred,e,e.times(),flux)
                    rows.append({'case':i,'terrain':e.terrain,'season':e.season,'scope':'supported' if i<12 else 'holdout','minimum':float(pred.min()),'max_relative_mass_budget':budget['max_relative_balance_error'],'relative_initial_mass_error':budget['relative_initial_mass_error'],'maximum_mass_increase_relative':budget['maximum_mass_increase_relative'],**{metric:float(np.linalg.norm(pred-ref)/np.linalg.norm(ref)) for metric,ref in refs[i].items()}})
                data={'checkpoint_sha256':arm['sha256'],'arm':arm,'rows':rows};path.write_text(json.dumps(data,indent=2))
            records.append(data)
            if arm['budget']==300 and arm['mass'] in [0,20] and arm['teacher']!='none':
                derivative_path=path.with_suffix('.derivatives.json')
                if derivative_path.exists():derivative_rows=json.loads(derivative_path.read_text())
                else:
                    model=load_pinn(checkpoint);derivative_rows=[]
                    for multiplier,ref in derivative_refs.items():
                        value=retention_sensitivity(model,multiplier)
                        derivative_rows.append({k:arm[k] for k in ['teacher','pde','mass','seed']}|{'multiplier':multiplier,'retention':value['retained_mass_fraction'],'derivative':value['derivative_per_multiplier'],'retention_relative_error':abs(value['retained_mass_fraction']-ref['reference_retention'])/abs(ref['reference_retention']),'derivative_relative_error':abs(value['derivative_per_multiplier']-ref['reference_derivative'])/abs(ref['reference_derivative'])})
                    derivative_path.write_text(json.dumps(derivative_rows,indent=2))
                derivatives.extend(derivative_rows)
        print('Evaluated',job['id'],flush=True)
    groups=[];seed_rows=[]
    for item in records:
        arm=item['arm']
        for scope in ['supported','holdout']:
            rows=[r for r in item['rows'] if r['scope']==scope]
            seed_rows.append({k:arm[k] for k in ['teacher','pde','seed','mass','budget']}|{'scope':scope,**{metric:float(np.mean([r[metric] for r in rows])) for metric in ['refined','upwind']}})
    keys=['teacher','pde','mass','budget','scope']
    identities=sorted(set(tuple(r[k] for k in keys) for r in seed_rows))
    for ident in identities:
        rows=[r for r in seed_rows if tuple(r[k] for k in keys)==ident]
        assert len(rows)==10 and sorted(r['seed'] for r in rows)==list(range(2026,2036))
        groups.append(dict(zip(keys,ident))|{metric:statistics([r[metric] for r in rows]) for metric in ['refined','upwind']})
    contrasts=[]
    for teacher in ['upwind','refined']:
        for scope in ['supported','holdout']:
            for kind,left,right in [('PDE effect at mass=0',(0,0),(4,0)),('PDE effect at mass=20',(0,20),(4,20)),('Mass-label effect at PDE=0',(0,0),(0,20)),('Mass-label effect at PDE=4',(4,0),(4,20))]:
                for metric in ['refined','upwind']:
                    delta=[]
                    for seed in range(2026,2036):
                        a=[r for r in seed_rows if r['teacher']==teacher and r['scope']==scope and r['seed']==seed and r['budget']==300]
                        lo=next(r for r in a if (r['pde'],r['mass'])==left);hi=next(r for r in a if (r['pde'],r['mass'])==right)
                        delta.append(hi[metric]-lo[metric])
                    nonzero=np.asarray(delta)[np.asarray(delta)!=0]
                    contrasts.append({'teacher':teacher,'scope':scope,'contrast':kind,'metric':metric,'direction':'right minus left; negative favors added term','seed_deltas':delta,**statistics(delta),'paired_bootstrap95_interval':bootstrap_interval(delta),'bootstrap_seed':60101,'bootstrap_replicates':20000,'two_sided_sign_p':float(binomtest(int((nonzero>0).sum()),len(nonzero)).pvalue) if len(nonzero) else 1.})
    teacher_path=dest/'teacher_accuracy.json'
    if not teacher_path.exists():
        teachers=[]
        for source in ['upwind','refined']:
            for i,e in enumerate(experiments[:12]):
                fields=teacher_result(e,source)['frames']
                # Training transverse grid is 48, not the historical cost-table grid of 46.
                fields=np.einsum('ax,txy,by->tab',overlap(400,e.nx),fields,overlap(48,e.ny),optimize=True)
                teachers.append({'teacher':source,'case':i,'terrain':e.terrain,'season':e.season,'training_label_grid':[400,48],'output_grid':[e.nx,e.ny],**{metric:float(np.linalg.norm(fields-ref)/np.linalg.norm(ref)) for metric,ref in refs[i].items()}})
        teacher_path.write_text(json.dumps(teachers,indent=2))
    teacher_contrasts=[]
    for scope in ['supported','holdout']:
        for pde,mass in [(0,0),(0,20),(4,0),(4,20)]:
            for metric in ['refined','upwind']:
                delta=[]
                for seed in range(2026,2036):
                    rows=[r for r in seed_rows if r['scope']==scope and r['pde']==pde and r['mass']==mass and r['budget']==300 and r['seed']==seed]
                    delta.append(next(r[metric] for r in rows if r['teacher']=='refined')-next(r[metric] for r in rows if r['teacher']=='upwind'))
                teacher_contrasts.append({'scope':scope,'pde':pde,'mass':mass,'metric':metric,'direction':'refined-label minus upwind-label model','seed_deltas':delta,**statistics(delta),'paired_bootstrap95_interval':bootstrap_interval(delta)})
    interactions=[]
    for scope in ['supported','holdout']:
        for mass in [0,20]:
            rows=[r for r in teacher_contrasts if r['scope']==scope and r['mass']==mass and r['metric']=='refined']
            delta=np.array(next(r['seed_deltas'] for r in rows if r['pde']==4))-np.array(next(r['seed_deltas'] for r in rows if r['pde']==0))
            interactions.append({'scope':scope,'mass':mass,'direction':'PDE effect under refined labels minus PDE effect under upwind labels','seed_deltas':delta.tolist(),**statistics(delta),'paired_bootstrap95_interval':bootstrap_interval(delta)})
    (dest/'derivatives.json').write_text(json.dumps(derivatives,indent=2))
    summary={'groups':groups,'seed_means':seed_rows,'paired_contrasts':contrasts,'teacher_contrasts':teacher_contrasts,'teacher_pde_interactions':interactions,'caution':'Seed is the replication unit; intervals are descriptive, not multiplicity-adjusted. All settings reported. Centre predictions are compared with common-grid cell averages; this observation-operator discrepancy is retained consistently across arms.'}
    (dest/'summary.json').write_text(json.dumps(summary,indent=2))
    (dest/'COMPLETE.json').write_text(json.dumps({'groups':len(groups),'checkpoints':len(records),'field_evaluations':sum(len(r['rows']) for r in records)},indent=2))

if __name__=='__main__':evaluate()
