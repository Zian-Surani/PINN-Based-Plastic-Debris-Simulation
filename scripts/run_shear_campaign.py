"""Run disjoint shear-control checkpoints with bounded CPU concurrency."""
from pathlib import Path
import sys,argparse,subprocess,json,time,os
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.nonseparable_control import OUT,prepare,train,evaluate

def atomic_status(path,value):
    temporary=path.with_suffix('.tmp.json');temporary.write_text(json.dumps(value,indent=2))
    for attempt in range(100):
        try:temporary.replace(path);return
        except PermissionError:
            if attempt==99:raise
            time.sleep(.2)

def run(workers):
    prepare();logs=OUT/'logs';logs.mkdir(exist_ok=True)
    jobs=[(seed,pde) for seed in range(2026,2036) for pde in [0,4] if not (OUT/f'seed{seed}_pde{pde}.pt').exists()]
    active={};failed=[]
    while jobs or active:
        while jobs and len(active)<workers:
            seed,pde=jobs.pop(0);log=(logs/f'seed{seed}_pde{pde}.log').open('a',encoding='utf-8')
            process=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--seed',str(seed),'--pde',str(pde)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            active[process.pid]=(process,seed,pde,log)
        for pid,(process,seed,pde,log) in list(active.items()):
            if process.poll() is not None:
                active.pop(pid);log.close()
                if process.returncode:failed.append([seed,pde])
        atomic_status(OUT/'training_status.json',{'completed':len(list(OUT.glob('seed*_pde*.pt'))),'total':20,'active':[[seed,pde] for process,seed,pde,log in active.values()],'queued':len(jobs),'failed':failed})
        time.sleep(3)
    if failed:raise RuntimeError(f'Failed shear jobs: {failed}')
    evaluate()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=3);p.add_argument('--seed',type=int);p.add_argument('--pde',type=int,choices=[0,4]);a=p.parse_args()
    if a.seed is not None:train(a.seed,a.pde)
    else:
        if not 1<=a.workers<=3:raise ValueError('Use one to three workers')
        run(a.workers)
