"""Separate, explicitly retrained shear-flow stress test; no zero-shot claim."""
from pathlib import Path
import sys,json,time,hashlib,argparse
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from config import make_experiment,initial_normalized
from simulation.shear_reference import solve_shear
from core.pinn_model import PINN,derivative
from core.training import inputs,sample
from core.controlled_training import point_loss,setup
OUT=ROOT/'outputs/controlled_study_v060/nonseparable';DELTA=.3

def prepare():
    OUT.mkdir(exist_ok=True)
    protocol={'seeds':list(range(2026,2036)),'pde_weights':[0,4],'delta':DELTA,'velocity':'u(y)=u0*(1+delta*cos(2*pi*y/W)); v=0','experiment':'plain/normal, 300 s, same IC and boundaries; separately retrained models','adam_iterations':6000,'adam_lr':'0.001 cosine decay to 0.00015','lbfgs_budget':300,'weights':{'data':10,'initial':20,'boundary':1,'mass_snapshot':0,'integral_mass':0},'teacher':[3200,46,.5],'reference':[6400,92,.25],'space_check':[12800,184,.25],'time_check':[6400,92,.125],'label_sampling_seed':71713,'label_count':60000,'output_grid':[400,46],'interpretation':'Exploratory single-case retraining check, separate from the 12-configuration factorial. No zero-shot transfer or universal nonseparable accuracy claim.','source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ['scripts/nonseparable_control.py','simulation/shear_reference.py']}}
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol,'Protocol drift'
    else:path.write_text(json.dumps(protocol,indent=2))
    e=make_experiment(nx=400,ny=46)
    for name in ['teacher','reference','space_check','time_check']:
        path=OUT/f'{name}.npz'
        if path.exists():continue
        nx,ny,dt=protocol[name];started=time.perf_counter();result=solve_shear(e,nx,ny,dt,DELTA)
        np.savez_compressed(path,**result)
        print('Reference',name,'seconds',time.perf_counter()-started,'balance',result['relative_balance'],'rank defect',result['rank_one_relative_defect_final'],flush=True)

def physics(model,z,ic,bc):
    z=z.detach().requires_grad_(True);q=model(z);g=derivative(q,z)
    xx=derivative(g[:,0:1],z)[:,0:1];yy=derivative(g[:,1:2],z)[:,1:2]
    residual=g[:,2:3]+z[:,3:4]*(1+DELTA*torch.cos(2*torch.pi*z[:,1:2]))*g[:,0:1]-z[:,4:5]*xx-z[:,5:6]*yy
    target=torch.from_numpy(initial_normalized(ic[:,0].numpy(),ic[:,1].numpy()).astype('float32')).reshape(-1,1)
    initial=(model(ic)-target).square().mean()
    bc=bc.detach().requires_grad_(True);c=model(bc);dg=derivative(c,bc);n=len(bc)//2
    boundary=c[:n].square().mean()+dg[n:,0:1].square().mean()
    return residual.square().mean(),initial,boundary

def train(seed,pde_weight):
    out=OUT/f'seed{seed}_pde{pde_weight}.pt'
    if out.exists():return
    setup(seed);e=make_experiment(nx=400,ny=46);rng=np.random.default_rng(seed)
    with np.load(OUT/'teacher.npz') as data:fields=data['output_frames'].copy()
    selected=np.random.default_rng(71713).choice(fields.size,60000,replace=False)
    it,ix,iy=np.unravel_index(selected,fields.shape);x,y=e.grid()
    X=inputs(x[ix],y[iy],e.times()[it],e);Y=(fields[it,ix,iy]/e.initial_density).astype('float32').reshape(-1,1)
    model=PINN();opt=torch.optim.Adam(model.parameters(),lr=.001);history=[];started=time.perf_counter()
    def points(n,ni,nb):
        z=sample(rng,n,[e]);ic=sample(rng,ni,[e]);ic[:,2]=0
        bc=sample(rng,nb,[e]);bc[:nb//2,0]=0;bc[nb//2:,0]=1
        return [torch.from_numpy(a) for a in [z,ic,bc]]
    for step in range(1,6001):
        ids=rng.choice(len(X),2048,replace=True);tensors=points(512,512,256)
        opt.zero_grad(set_to_none=True);data=point_loss(model,torch.from_numpy(X[ids]),torch.from_numpy(Y[ids]));p,i,b=physics(model,*tensors)
        ramp=min(1.,max(0.,(step-200)/500));loss=10*data+20*i+ramp*(pde_weight*p+b)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10.);opt.step()
        for group in opt.param_groups:group['lr']=.001*(.15+.85*.5*(1+np.cos(np.pi*step/6000)))
        if step%500==0:history.append({'step':step,'loss':float(loss.detach())});print(seed,pde_weight,step,history[-1]['loss'],flush=True)
    rng=np.random.default_rng(seed+400000);ids=rng.choice(len(X),8192,replace=False);tensors=points(4096,2048,512)
    xd,yd=torch.from_numpy(X[ids]),torch.from_numpy(Y[ids]);calls=[]
    opt=torch.optim.LBFGS(model.parameters(),lr=1,max_iter=300,history_size=30,line_search_fn='strong_wolfe',tolerance_grad=1e-9,tolerance_change=1e-12)
    def closure():
        opt.zero_grad(set_to_none=True);p,i,b=physics(model,*tensors);loss=10*point_loss(model,xd,yd)+20*i+pde_weight*p+b
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite LBFGS loss')
        loss.backward();calls.append(float(loss.detach()));return loss
    opt.step(closure)
    meta={'schema':'nonseparable_shear_v1','seed':seed,'pde_weight':pde_weight,'delta':DELTA,'width':64,'seconds':time.perf_counter()-started,'history':history,'lbfgs_loss':calls,'protocol_sha256':hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest()}
    torch.save({'state_dict':model.state_dict(),'metadata':meta},out);out.with_suffix('.json').write_text(json.dumps(meta,indent=2))

def evaluate():
    e=make_experiment(nx=400,ny=46);torch.set_num_threads(2)
    arrays={name:np.load(OUT/f'{name}.npz')['output_frames'] for name in ['teacher','reference','space_check','time_check']}
    ref=arrays['space_check'];reference_check={name:float(np.linalg.norm(a-ref)/np.linalg.norm(ref)) for name,a in arrays.items() if name!='space_check'}
    x,y=e.grid();tt,xx,yy=np.meshgrid(e.times(),x,y,indexing='ij');X=inputs(xx,yy,tt,e);rows=[]
    for seed in range(2026,2036):
        for weight in [0,4]:
            path=OUT/f'seed{seed}_pde{weight}.pt';payload=torch.load(path,weights_only=True,map_location='cpu');model=PINN();model.load_state_dict(payload['state_dict']);model.eval()
            with torch.no_grad():pred=np.concatenate([model(torch.from_numpy(part)).numpy().ravel() for part in np.array_split(X,int(np.ceil(len(X)/8192)))]).reshape(ref.shape)*e.initial_density
            rows.append({'seed':seed,'pde_weight':weight,'relative_spacetime_l2':float(np.linalg.norm(pred-ref)/np.linalg.norm(ref)),'minimum':float(pred.min()),'relative_final_mass_error':float(abs(pred[-1].sum()-ref[-1].sum())/ref[-1].sum()),'checkpoint_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    with np.load(OUT/'space_check.npz') as z:diagnostics={k:float(z[k]) for k in ['minimum','relative_balance','rank_one_relative_defect_final','advective_transit_fraction']}
    (OUT/'results.json').write_text(json.dumps({'reference_checks':reference_check,'reference_diagnostics':diagnostics,'rows':rows,'caution':'Single shear configuration; all models explicitly retrained. Field error uses centre predictions against reference cell averages.'},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--train',action='store_true');parser.add_argument('--evaluate',action='store_true');a=parser.parse_args()
    if a.prepare:prepare()
    if a.train:
        for seed in range(2026,2036):
            for weight in [0,4]:train(seed,weight)
    if a.evaluate:evaluate()
