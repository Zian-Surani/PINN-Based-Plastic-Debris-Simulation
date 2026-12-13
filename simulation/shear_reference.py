"""Non-separable shear-transport control with conservative Strang splitting.

u(y)=u0[1+delta*cos(2*pi*y/W)], v=0; all other physics and boundary
conditions match the baseline. Longitudinal centered FV/CN is coupled to
the exact exponential of the transverse discrete Neumann Laplacian.
No clipping or renormalization is applied. Grid/time convergence is required.
"""
import numpy as np
from scipy.sparse import block_diag,diags,eye
from scipy.sparse.linalg import splu
from scipy.fft import dct,idct

def solve_shear(exp,nx=3200,ny=46,dt_max=.5,delta=.3):
    if not (np.isfinite(delta) and abs(delta)<1):raise ValueError('Require finite |delta|<1')
    if nx%exp.nx or ny%exp.ny:raise ValueError('Internal grid must subdivide output cells')
    if not np.isfinite(dt_max) or dt_max<=0:raise ValueError('Positive timestep required')
    dx=exp.length/nx;dy=exp.width/ny;D=exp.diffusion
    y=(np.arange(ny)+.5)*dy
    u=exp.u*(1+delta*np.cos(2*np.pi*y/exp.width))
    if np.max(u)*dx>2*D+1e-14:raise ValueError('Refine longitudinal grid to cell Peclet <=2')
    q,w=np.polynomial.legendre.leggauss(6)
    x=(np.arange(nx)[:,None]+.5+.5*q)*dx/exp.length
    r=(x-.25)/.15;inside=abs(r)<1
    a=np.where(inside,np.exp(1-1/np.where(inside,1-r*r,1)),0)@(w/2)
    c=(1+.3*np.cos(2*np.pi*y/exp.width)*np.sinc(1/ny))[:,None]*a[None,:]
    blocks=[]
    for velocity in u:
        lower=np.full(nx-1,D/dx**2+velocity/(2*dx));upper=np.full(nx-1,D/dx**2-velocity/(2*dx))
        mid=np.full(nx,-2*D/dx**2);mid[0]=-3*D/dx**2-velocity/(2*dx);mid[-1]=-D/dx**2-velocity/(2*dx)
        blocks.append(diags([lower,mid,upper],[-1,0,1],format='csc'))
    A=block_diag(blocks,format='csc');I=eye(nx*ny,format='csc')
    eigenvalues=-4*D/dy**2*np.sin(np.pi*np.arange(ny)/(2*ny))**2
    cache={};frames=[];mass=[];export=[0.];total=0.;minimum=float(c.min())
    def record():
        frames.append(c.reshape(exp.ny,ny//exp.ny,exp.nx,nx//exp.nx).mean((1,3)).T.copy()*exp.initial_density)
        mass.append(float(c.sum()*dx*dy*exp.initial_density))
    def flux(field):return float(np.sum(u*field[:,-1]+2*D*field[:,0]/dx)*dy*exp.initial_density)
    record()
    for interval in np.diff(exp.times()):
        steps=int(np.ceil(interval/dt_max));dt=float(interval/steps)
        if dt not in cache:cache[dt]=(splu(I-.5*dt*A),I+.5*dt*A,np.exp(eigenvalues*dt/2)[:,None])
        factor,right,decay=cache[dt]
        for _ in range(steps):
            c=idct(dct(c,type=2,norm='ortho',axis=0)*decay,type=2,norm='ortho',axis=0)
            before=flux(c);new=factor.solve(right@c.ravel()).reshape(ny,nx)
            total+=.5*dt*(before+flux(new))
            c=idct(dct(new,type=2,norm='ortho',axis=0)*decay,type=2,norm='ortho',axis=0)
            minimum=min(minimum,float(c.min()))
        record();export.append(total)
    mass=np.array(mass);export=np.array(export)
    fields=np.array(frames)
    # Rank-one defect at the final time demonstrates coupling rather than merely 2D plotting.
    singular=np.linalg.svd(fields[-1],compute_uv=False)
    return {'output_frames':fields,'mass_kg':mass,'export_kg':export,'relative_balance':float(np.max(abs(mass+export-mass[0]))/mass[0]),'minimum':minimum*exp.initial_density,'rank_one_relative_defect_final':float(np.sqrt(np.sum(singular[1:]**2)/np.sum(singular**2))),'nx':nx,'ny':ny,'dt_max':dt_max,'delta':delta,'advective_transit_fraction':exp.u*exp.horizon/exp.length}
