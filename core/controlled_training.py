"""Matched training controls with explicit numerical-teacher provenance.

Historical training functions/checkpoints remain unchanged. Refined labels use
6400 longitudinal cells, dt<=0.1 s and analytical transverse cell averages.
The label-free arm never requests numerical point labels or numerical mass.
"""
from pathlib import Path
from dataclasses import asdict
import hashlib,json,random,time,platform
import numpy as np
import torch
from config import all_experiments,initial_normalized,SCHEMA_VERSION
from core.pinn_model import PINN,residual,derivative
from core.training import inputs,sample,physics_losses
from core.pinn_inference import load_pinn
from simulation.finite_volume import solve
from simulation.separable_reference import solve_separable

ROOT=Path(__file__).resolve().parents[1]
CACHE=ROOT/'outputs/controlled_study_v060/labels'

def teacher_result(exp,source):
    grid=exp.refined(400,48)
    if source=='upwind':return solve(grid)
    if source!='refined':raise ValueError('Numerical teacher must be upwind or refined')
    result=solve_separable(grid,6400,.1)
    frames=result['output_frames']
    # Tiny roundoff negatives, if any, are retained: no clipping of supervision.
    return {'frames':frames,'mass_kg':frames.sum((1,2))*grid.dx*grid.dy}

def build_labels(source,cache=CACHE):
    if source not in ('upwind','refined'):raise ValueError('Label-free models must not build labels')
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True);path=cache/f'{source}.npz'
    exps=all_experiments();signatures=[e.signature() for e in exps]
    if path.exists():
        with np.load(path) as z:
            assert json.loads(str(z['signatures']))==signatures
            return z['X'].copy(),z['Y'].copy(),z['mass'].copy()
    xs=[];ys=[];mass=[];rng=np.random.default_rng(71713)
    for e in exps:
        grid=e.refined(400,48);result=teacher_result(e,source);x,y=grid.grid()
        flat=rng.choice(result['frames'].size,60000,replace=False)
        it,ix,iy=np.unravel_index(flat,result['frames'].shape)
        xs.append(inputs(x[ix],y[iy],grid.times()[it],grid))
        ys.append((result['frames'][it,ix,iy]/e.initial_density).reshape(-1,1).astype('float32'))
        mass.append(result['mass_kg'][[0,12,24,36,48,60]]/(e.length*e.width*e.initial_density))
    X,Y,M=np.concatenate(xs),np.concatenate(ys),np.array(mass,dtype='float32')
    np.savez_compressed(path,X=X,Y=Y,mass=M,signatures=json.dumps(signatures))
    path.with_suffix('.json').write_text(json.dumps({'source':source,'grid':[400,48],'refined_longitudinal_cells':6400 if source=='refined' else None,'refined_dt_max':.1 if source=='refined' else None,'sampling_seed':71713,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()},indent=2))
    return X,Y,M

def basic_physics(model,z,ic,bc):
    p=residual(model,z).square().mean()
    target=torch.tensor(initial_normalized(ic[:,0].numpy(),ic[:,1].numpy()),dtype=torch.float32).reshape(-1,1)
    i=(model(ic)-target).square().mean();bc=bc.detach().requires_grad_(True)
    c=model(bc);g=derivative(c,bc);n=len(bc)//2
    b=c[:n].square().mean()+g[n:,0:1].square().mean()
    return p,i,b,torch.tensor(0.)

def point_loss(model,x,y):
    pred=model(x)
    return (pred-y).square().mean()+.0001*(torch.log(pred+1e-4)-torch.log(y+1e-4)).square().mean()

def setup(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)

def save(model,path,meta,history=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():raise FileExistsError(path)
    torch.save({'state_dict':model.state_dict(),'metadata':meta},path)
    meta={**meta,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    path.with_suffix('.json').write_text(json.dumps(meta,indent=2))
    if history is not None:path.with_suffix('.history.json').write_text(json.dumps(history,indent=2))
    return meta

def train(output,seed,teacher='upwind',pde_weight=4.,iterations=6000,label_free=False):
    if not np.isfinite(pde_weight) or pde_weight<0:raise ValueError('Invalid PDE weight')
    if label_free and teacher!='none':raise ValueError('Label-free arm requires teacher=none')
    if Path(output).exists():raise FileExistsError(output)
    setup(seed);rng=np.random.default_rng(seed);exps=all_experiments()
    X,Y,_=build_labels(teacher) if not label_free else (None,None,None)
    # Keep random index draws identical across matched arms; no values are read in the label-free arm.
    order=np.random.default_rng(seed+100000).permutation(720000)
    ids_train=order[:648000];ids_val=order[648000:648000+8192]
    model=PINN();opt=torch.optim.Adam(model.parameters(),lr=.001);history=[]
    qx,qy=np.meshgrid((np.arange(64)+.5)/64,(np.arange(16)+.5)/16,indexing='ij')
    started=time.perf_counter()
    for step in range(1,iterations+1):
        ids=rng.choice(ids_train,2048,replace=True)
        z=sample(rng,512,exps);ic=sample(rng,512,exps);ic[:,2]=0
        bc=sample(rng,256,exps);bc[:128,0]=0;bc[128:,0]=1
        pairs=sample(rng,4,exps);quad=np.repeat(pairs,1024,axis=0)
        quad[:,0]=np.tile(qx.ravel(),4);quad[:,1]=np.tile(qy.ravel(),4)
        opt.zero_grad(set_to_none=True)
        data=point_loss(model,torch.from_numpy(X[ids]),torch.from_numpy(Y[ids])) if not label_free else torch.tensor(0.)
        tensors=[torch.from_numpy(a) for a in (z,ic,bc,quad)]
        p,i,b,m=basic_physics(model,*tensors[:3]) if label_free else physics_losses(model,*tensors)
        ramp=min(1.,max(0.,(step-200)/500))
        loss=10*data+20*i+ramp*(pde_weight*p+b+(0 if label_free else 20)*m)
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite Adam loss')
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),10.);opt.step()
        for group in opt.param_groups:group['lr']=.001*(.15+.85*.5*(1+np.cos(np.pi*step/iterations)))
        if step%100==0 or step==iterations:
            with torch.no_grad():val=None if label_free else float((model(torch.from_numpy(X[ids_val]))-torch.from_numpy(Y[ids_val])).square().mean())
            row={'step':step,'total':float(loss.detach()),'data':float(data.detach()),'pde':float(p.detach()),'ic':float(i.detach()),'bc':float(b.detach()),'mass':float(m.detach()),'validation_mse':val,'physics_ramp':ramp};history.append(row)
            print(teacher,seed,pde_weight,step,row['total'],flush=True)
    meta={'schema':SCHEMA_VERSION,'variant':'label_free' if label_free else 'hybrid','teacher_source':teacher,'seed':seed,'iterations':iterations,'selected_step':iterations,'selection':'Final fixed-budget iterate, no evaluation-based selection','training_seconds':time.perf_counter()-started,'optimizer':'Adam','learning_rate':.001,'lr_schedule':'cosine to 0.00015','weights':{'data':0. if label_free else 10.,'ic':20.,'pde':pde_weight,'bc':1.,'mass':0. if label_free else 20.},'signatures':[e.signature() for e in exps],'experiments':[asdict(e) for e in exps],'width':64,'device':'cpu','threads':2,'torch':str(torch.__version__),'python':platform.python_version(),'numpy':np.__version__,'counts_per_iteration':{'data':0 if label_free else 2048,'interior':512,'initial':512,'boundary':256,'mass_quadrature':0 if label_free else 4096},'label_cache_sha256':None if label_free else hashlib.sha256((CACHE/f'{teacher}.npz').read_bytes()).hexdigest()}
    return save(model,output,meta,history)

def refine(source,output,mass_weight=20.,budget=300):
    if not np.isfinite(mass_weight) or mass_weight<0:raise ValueError('Invalid mass-label weight')
    if Path(output).exists():raise FileExistsError(output)
    model=load_pinn(source);meta=dict(model.metadata);seed=meta['seed'];setup(seed)
    free=meta['variant']=='label_free';teacher=meta.get('teacher_source','upwind')
    if free and mass_weight!=0:raise ValueError('No numerical mass labels in label-free arm')
    X,Y,M=build_labels(teacher) if not free else (None,None,None)
    rng=np.random.default_rng(seed+400000);exps=all_experiments();order=np.random.default_rng(seed+100000).permutation(720000)
    ids=rng.choice(order[:648000],8192,replace=False)
    z=sample(rng,4096,exps);ic=sample(rng,2048,exps);ic[:,2]=0
    bc=sample(rng,512,exps);bc[:256,0]=0;bc[256:,0]=1
    pairs=np.array([[0,0,t,*e.coefficients] for e in exps for t in [0,.2,.4,.6,.8,1]],dtype='float32')
    qx,qy=np.meshgrid((np.arange(64)+.5)/64,(np.arange(16)+.5)/16,indexing='ij')
    quad=np.repeat(pairs,1024,axis=0);quad[:,0]=np.tile(qx.ravel(),len(pairs));quad[:,1]=np.tile(qy.ravel(),len(pairs))
    tensors=[torch.from_numpy(a) for a in (z,ic,bc,quad)]
    if not free:
        xd,yd=torch.from_numpy(X[ids]),torch.from_numpy(Y[ids])
        targets=torch.tensor(M.ravel());scale=torch.tensor(np.repeat(M[:,0],6))
    opt=torch.optim.LBFGS(model.parameters(),lr=1.,max_iter=budget,history_size=30,line_search_fn='strong_wolfe',tolerance_grad=1e-9,tolerance_change=1e-12)
    history=[];started=time.perf_counter();pde_weight=meta['weights']['pde']
    def closure():
        opt.zero_grad(set_to_none=True)
        data=point_loss(model,xd,yd) if not free else torch.tensor(0.)
        p,i,b,m=basic_physics(model,*tensors[:3]) if free else physics_losses(model,*tensors)
        mass_data=((model(tensors[-1]).reshape(len(pairs),1024).mean(1)-targets)/scale).square().mean() if not free else torch.tensor(0.)
        loss=10*data+20*i+pde_weight*p+b+(0 if free else 20)*m+mass_weight*mass_data
        if not torch.isfinite(loss):raise FloatingPointError('Nonfinite refinement loss')
        loss.backward();history.append(float(loss.detach()))
        if len(history)%50==0:print('Refine',teacher,seed,pde_weight,mass_weight,budget,len(history),history[-1],flush=True)
        return loss
    opt.step(closure)
    meta.update(teacher_source=teacher,parent_checkpoint_sha256=hashlib.sha256(Path(source).read_bytes()).hexdigest())
    meta['refinement']={'optimizer':'LBFGS','max_iterations':budget,'closure_evaluations':len(history),'history_size':30,'line_search':'strong_wolfe','sampling_seed':seed+400000,'pde_weight':pde_weight,'mass_snapshot_weight':mass_weight,'seconds':time.perf_counter()-started,'loss_history':history,'fixed_counts':{'data':0 if free else 8192,'interior':4096,'initial':2048,'boundary':512,'mass_quadrature':0 if free else len(quad)},'teacher_source':teacher}
    return save(model,output,meta)
