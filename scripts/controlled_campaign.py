"""Resumable, fixed-protocol ten-seed teacher and loss-control campaign."""
from pathlib import Path
import sys,json,hashlib,subprocess,time,argparse,os
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
OUT=ROOT/'outputs/controlled_study_v060'

def specs():
    jobs=[]
    for seed in range(2026,2036):
        for teacher in ['upwind','refined']:
            for pde in [0,4]:
                settings=[(0,300),(20,300)] if pde==0 else [(0,300),(5,300),(20,300),(20,150),(20,600)]
                jobs.append({'id':f'{teacher}_pde{pde}_s{seed}','teacher':teacher,'pde':pde,'seed':seed,'label_free':False,'settings':settings})
        jobs.append({'id':f'label_free_s{seed}','teacher':'none','pde':4,'seed':seed,'label_free':True,'settings':[(0,300)]})
    return jobs

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    from core.controlled_training import build_labels
    OUT.mkdir(exist_ok=True)
    path=OUT/'protocol.json'
    protocol={'seeds':list(range(2026,2036)),'adam_iterations':6000,'teachers':['400x48 upwind','6400-cell centered CN dt<=0.1, averaged onto 400x48'],'primary_factorial':{'pde_weights':[0,4],'mass_label_weights':[0,20],'lbfgs_budget':300},'secondary_sweeps':{'pde_weight':4,'mass_label_weights':[0,5,20],'mass_sweep_budget':300,'budget_sweep':[150,300,600],'budget_sweep_mass_weight':20,'teachers':['upwind','refined']},'label_free':'PDE weight 4, IC 20, BC 1; no numerical labels, no physical integral penalty, no numerical mass snapshots; same positive/boundary architecture','matching':'Same initialized seed, training-point coordinates, collocation draws and nominal optimizer settings. Numerical mass labels only enter refinement. Each refinement budget restarts from the identical Adam checkpoint.','inference':'No checkpoint selection; report every completed arm and seed, including poor results. Seed is replication unit; paired t intervals and bootstrap/sign diagnostics are descriptive with multiplicity acknowledged.','timing':'Training times recorded under concurrent CPU jobs, not used for runtime superiority; solver comparison measured separately without training workers.','registration':'Locally recorded execution protocol, not public preregistration.','jobs':specs(),'source_sha256':{n:sha(ROOT/n) for n in ['core/controlled_training.py','core/pinn_model.py','config.py','scripts/controlled_campaign.py','simulation/separable_reference.py','simulation/finite_volume.py']}}
    if path.exists():
        previous=json.loads(path.read_text());assert previous==protocol,'Protocol or source drift; create a new study version.'
    else:path.write_text(json.dumps(protocol,indent=2))
    build_labels('upwind');build_labels('refined')
    print('Prepared',len(protocol['jobs']),'Adam groups and',sum(len(j['settings']) for j in protocol['jobs']),'refinement arms',flush=True)

def work(job):
    from core.controlled_training import train,refine
    folder=OUT/'runs'/job['id'];folder.mkdir(parents=True,exist_ok=True)
    complete=folder/'completed.json'
    if complete.exists():return
    source=folder/'adam.pt';legacy=None
    if job['teacher']=='upwind' and job['seed'] in [2026,2027,2028]:
        legacy=ROOT/f"outputs/checkpoints/v5/hybrid_{job['seed']}.pt" if job['pde']==4 else ROOT/f"outputs/reviewer_strengthening/ablation/pde0_{job['seed']}_adam.pt"
    if legacy is not None and legacy.exists():source=legacy
    elif not source.exists():train(source,job['seed'],teacher=job['teacher'],pde_weight=job['pde'],label_free=job['label_free'])
    results=[]
    for mass,budget in job['settings']:
        target=folder/f'mass{mass}_budget{budget}.pt';reuse=None
        if job['teacher']=='upwind' and job['seed'] in [2026,2027,2028] and mass in [0,20] and budget==300:
            reuse=ROOT/f"outputs/checkpoints/v5/hybrid_{job['seed']}_final.pt" if job['pde']==4 and mass==20 else ROOT/f"outputs/reviewer_strengthening/ablation/pde{job['pde']}_mass{mass}_{job['seed']}_final.pt"
        if reuse is not None and reuse.exists():target=reuse
        elif not target.exists():refine(source,target,mass_weight=mass,budget=budget)
        row={**job,'mass':mass,'budget':budget,'checkpoint':target.relative_to(ROOT).as_posix(),'sha256':sha(target),'reused_legacy':reuse is not None and target==reuse};row.pop('settings');results.append(row)
        (folder/'progress.json').write_text(json.dumps({'adam':source.relative_to(ROOT).as_posix(),'completed_refinements':results},indent=2))
    complete.write_text(json.dumps({'job':job,'adam_checkpoint':source.relative_to(ROOT).as_posix(),'adam_sha256':sha(source),'results':results},indent=2))

def run(workers):
    prepare();logs=OUT/'logs';logs.mkdir(exist_ok=True)
    jobs=[j for j in specs() if not (OUT/'runs'/j['id']/'completed.json').exists()]
    active={};failed=[];started=time.time()
    while jobs or active:
        while jobs and len(active)<workers:
            j=jobs.pop(0);log=(logs/(j['id']+'.log')).open('a',encoding='utf-8')
            p=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--job',j['id']],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            active[p.pid]=(p,j,log);print('START',j['id'],p.pid,flush=True)
        for pid,(p,j,log) in list(active.items()):
            if p.poll() is not None:
                log.close();active.pop(pid)
                if p.returncode:failed.append(j['id'])
                print('END',j['id'],'code',p.returncode,flush=True)
        completed=len(list((OUT/'runs').glob('*/completed.json')))
        state={'started_unix':started,'elapsed_s':time.time()-started,'total_groups':len(specs()),'completed_groups':completed,'active':[j['id'] for p,j,log in active.values()],'queued':len(jobs),'failed':failed}
        temp=OUT/'status.tmp.json';temp.write_text(json.dumps(state,indent=2));temp.replace(OUT/'status.json')
        time.sleep(3)
    if failed:raise RuntimeError(f'Failed groups: {failed}')
    (OUT/'CAMPAIGN_COMPLETE.json').write_text(json.dumps(state,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job');p.add_argument('--prepare',action='store_true');p.add_argument('--workers',type=int,default=3);a=p.parse_args()
    if a.job:work(next(j for j in specs() if j['id']==a.job))
    elif a.prepare:prepare()
    else:
        if not 1<=a.workers<=3:raise ValueError('At most three workers on this 16 GB machine')
        run(a.workers)
