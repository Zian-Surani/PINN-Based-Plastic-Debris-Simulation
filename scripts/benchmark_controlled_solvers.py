"""One matched accuracy/cost table including centered second-order CN.

Run only after training finishes: concurrent training invalidates cost timing.
The CN implementation exploits the prescribed problem's separability, an
advantage explicitly reported rather than excluded from the comparison.
"""
from pathlib import Path
import sys,json,time,platform,subprocess,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from config import make_experiment
from core.pinn_inference import load_pinn,predict_frames
from simulation.finite_volume import solve
from simulation.separable_reference import solve_separable
from scripts.evaluate_controlled_campaign import overlap
from scripts.controlled_campaign import OUT

def run():
    if not (OUT/'CAMPAIGN_COMPLETE.json').exists():raise RuntimeError('Finish CPU training before measuring runtime')
    dest=OUT/'solver_benchmark';dest.mkdir(exist_ok=True)
    if (dest/'COMPLETE.json').exists():raise FileExistsError('Preserve completed timings')
    torch.set_num_threads(2);e=make_experiment()
    reference=solve_separable(e,25600,.025)['output_frames']
    previous=solve_separable(e,12800,.1)['output_frames']
    reference_change=float(np.linalg.norm(previous-reference)/np.linalg.norm(reference))
    rows=[]
    def measure(name,fn,**metadata):
        fn();times=[]
        for _ in range(10):
            started=time.perf_counter();pred=fn();times.append(time.perf_counter()-started)
        row={'method':name,**metadata,'seconds':times,'median_seconds':float(np.median(times)),'relative_spacetime_l2':float(np.linalg.norm(pred-reference)/np.linalg.norm(reference)),'minimum':float(pred.min())}
        rows.append(row);print(name,metadata,row['relative_spacetime_l2'],row['median_seconds'],flush=True)
        (dest/'accuracy_cost.json').write_text(json.dumps(rows,indent=2))
    for nx,ny in [(200,23),(400,48),(800,92)]:
        grid=e.refined(nx,ny);wy=overlap(ny,e.ny)
        def finite_volume(grid=grid,wy=wy):
            raw=solve(grid)['frames']
            if grid.nx==e.nx and grid.ny==e.ny:return raw
            if grid.ny%e.ny==0:return raw.reshape(e.n_times,e.nx,grid.nx//e.nx,e.ny,grid.ny//e.ny).mean((2,4))
            coarse_x=raw.reshape(e.n_times,e.nx,grid.nx//e.nx,grid.ny).mean(2)
            return coarse_x@wy.T
        measure('First-order upwind finite volume',finite_volume,nx=nx,ny=ny)
    for nx,dt in [(3200,1.),(6400,.5),(12800,.1)]:
        measure('Centered conservative Crank-Nicolson with analytic transverse mode',lambda nx=nx,dt=dt:solve_separable(e,nx,dt)['output_frames'],longitudinal_cells=nx,dt_max_seconds=dt)
    # Prespecified PDE-only and full mass-labelled arms, all seeds; no fastest/best selection.
    for teacher in ['upwind','refined']:
        for seed in range(2026,2036):
            complete=json.loads((OUT/'runs'/f'{teacher}_pde4_s{seed}'/'completed.json').read_text())
            for mass in [0,20]:
                arm=next(r for r in complete['results'] if r['mass']==mass and r['budget']==300)
                model=load_pinn(ROOT/arm['checkpoint'])
                measure('Neural centre samples',lambda model=model:predict_frames(model,e),teacher=teacher,seed=seed,mass_weight=mass,checkpoint_sha256=arm['sha256'])
    cpu=subprocess.check_output(['powershell','-NoProfile','-Command','(Get-CimInstance Win32_Processor).Name'],text=True).strip()
    protocol={'repeats':10,'warmups':1,'cpu':cpu,'torch_threads':2,'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'timing_scope':'Complete solve or neural prediction plus common-grid output construction; excludes checkpoint loading and training. Reference construction excluded. No training processes from this campaign remain.','reference':{'nx':25600,'dt_max':.025,'relative_change_from_12800_dt_0_1':reference_change},'comparison_limits':'The second-order solver exploits separability; neural centre samples are compared against cell averages. No generic solver or amortized speed advantage is inferred.','source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (dest/'COMPLETE.json').write_text(json.dumps(protocol,indent=2))

if __name__=='__main__':run()
