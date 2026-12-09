"""Additional centered-reference eigenmode test spanning cell Peclet 0.25--2."""
from pathlib import Path
import sys,json,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.optimize import brentq
from config import make_experiment
from simulation.separable_reference import longitudinal
parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'outputs/submission_audit_v050/advection_eigenmode.json')
OUT=parser.parse_args().output.resolve();OUT.parent.mkdir(parents=True,exist_ok=True)
if OUT.exists():raise FileExistsError('Preserve the recorded eigenmode audit.')
e=make_experiment(length=1,width=1,u=1,diffusion=.02,horizon=.02,n_times=2)
alpha=e.u/(2*e.diffusion);k=brentq(lambda k:k*np.cos(k*e.length)+alpha*np.sin(k*e.length),np.pi/(2*e.length),np.pi/e.length)
initial=lambda x:np.exp(alpha*(x-e.length))*np.sin(k*x)
rows=[]
for nx in [25,50,100,200]:
    result=longitudinal(e,nx,1e-5,initial_function=initial);q,w=np.polynomial.legendre.leggauss(6);dx=e.length/nx
    exact=initial(result['x'][:,None]+q*dx/2)@(w/2)*np.exp(-(e.diffusion*k*k+e.u**2/(4*e.diffusion))*e.horizon)
    error=float(np.linalg.norm(result['frames'][-1]-exact)/np.linalg.norm(exact))
    rows.append({'nx':nx,'cell_peclet':e.u*dx/e.diffusion,'relative_l2':error,'order':float(np.log2(rows[-1]['relative_l2']/error)) if rows else None,'relative_budget':result['relative_balance'],'minimum':result['minimum']})
OUT.write_text(json.dumps({'u':e.u,'D':e.diffusion,'L':e.length,'T':e.horizon,'dt_max':1e-5,'alpha':alpha,'wavenumber':k,'initial_scaling':'exp(alpha*(x-L))*sin(k*x), an exact eigenmode with fixed normalization','exact_cell_average_evaluation':'six-point Gauss quadrature','rows':rows},indent=2))
print(OUT.read_text())
