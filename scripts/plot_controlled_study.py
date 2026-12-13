"""Publication figures generated exclusively from recorded campaign evidence."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.controlled_campaign import OUT

def run():
    dest=OUT/'figures';dest.mkdir(exist_ok=True)
    summary=json.loads((OUT/'evaluation/summary.json').read_text());groups=summary['groups']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.spines.top':False,'axes.spines.right':False})
    def finish(fig,name):
        fig.tight_layout();fig.savefig(dest/name,dpi=240,bbox_inches='tight');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),sharey=True)
    for ax,teacher in zip(axes,['upwind','refined']):
        rows=[next(r for r in groups if r['teacher']==teacher and r['scope']=='supported' and r['budget']==300 and r['pde']==p and r['mass']==m) for p,m in [(0,0),(0,20),(4,0),(4,20)]]
        ax.bar(range(4),[100*r['refined']['mean'] for r in rows],yerr=[100*r['refined']['sd'] for r in rows],color=['#999999','#c0c0c0','#2171b5','#6baed6'],capsize=3)
        for j,row in enumerate(rows):
            values=[r['refined']*100 for r in summary['seed_means'] if all(r[k]==row[k] for k in ['teacher','pde','mass','budget','scope'])]
            ax.scatter(np.linspace(j-.12,j+.12,len(values)),values,color='black',s=9,zorder=3)
        ax.set_xticks(range(4),['0 / 0','0 / 20','4 / 0','4 / 20']);ax.set_xlabel('PDE weight / mass-label weight');ax.set_title(teacher.capitalize()+' labels')
    axes[0].set_ylabel(r'Refined-reference relative $L^2$ (%)')
    finish(fig,'Fig_05_ten_seed_factorial.png')
    cost=json.loads((OUT/'solver_benchmark/accuracy_cost.json').read_text())
    fig,ax=plt.subplots(figsize=(8,4.3))
    for row in cost:
        neural=row['method'].startswith('Neural');centered=row['method'].startswith('Centered')
        label=None
        if not neural:label=f"CN {row['longitudinal_cells']}" if centered else f"Upwind {row['nx']} × {row['ny']}"
        color='#238b45' if centered else ('#2171b5' if neural else '#cb181d')
        ax.scatter(np.mean(row['seconds']),100*row['relative_spacetime_l2'],c=color,s=22 if neural else 50,marker='o' if neural else ('s' if centered else '^'),alpha=.6 if neural else 1)
        if label:ax.annotate(label,(np.mean(row['seconds']),100*row['relative_spacetime_l2']),xytext=(5,5),textcoords='offset points',fontsize=10.5)
    ax.set(xscale='log',yscale='log',xlabel='CPU rollout time (s)',ylabel=r'Relative $L^2$ against finer CN reference (%)')
    ax.text(.02,.03,'Blue: all 40 measured neural checkpoints\nGreen: centered CN; red: first-order upwind',transform=ax.transAxes,fontsize=10.5)
    finish(fig,'Fig_08_matched_accuracy_cost.png')
    derivatives=json.loads((OUT/'evaluation/derivatives.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(10,3.7))
    for ax,teacher in zip(axes,['upwind','refined']):
        for p,m in [(0,0),(0,20),(4,0),(4,20)]:
            selected=[r for r in derivatives if r['teacher']==teacher and r['pde']==p and r['mass']==m];mult=sorted(set(r['multiplier'] for r in selected))
            ax.plot(mult,[100*np.mean([r['derivative_relative_error'] for r in selected if r['multiplier']==x]) for x in mult],marker='o',label=f'{p} / {m}')
        ax.set(title=teacher.capitalize()+' labels',xlabel='Discharge multiplier',ylabel='Mean relative derivative error (%)');ax.legend(title='PDE / mass',fontsize=12)
    finish(fig,'Fig_11_derivative_consistency.png')
    fig,axes=plt.subplots(1,2,figsize=(10,3.7))
    for teacher,color in [('upwind','#cb181d'),('refined','#2171b5')]:
        for ax,xkey,fixed,xvalues in [(axes[0],'mass',{'budget':300},[0,5,20]),(axes[1],'budget',{'mass':20},[150,300,600])]:
            rows=[next(r for r in groups if r['teacher']==teacher and r['scope']=='supported' and r['pde']==4 and r[xkey]==x and all(r[k]==v for k,v in fixed.items())) for x in xvalues]
            ax.errorbar(xvalues,[100*r['refined']['mean'] for r in rows],yerr=[100*r['refined']['sd'] for r in rows],marker='o',capsize=3,color=color,label=teacher)
            ax.set_ylabel(r'Refined-reference relative $L^2$ (%)');ax.legend()
    axes[0].set_xlabel('Mass-label weight (300-iteration maximum)');axes[1].set_xlabel('L-BFGS iteration maximum (mass weight 20)')
    finish(fig,'Fig_12_weight_budget_sweeps.png')
    shear=json.loads((OUT/'nonseparable/results.json').read_text())
    with np.load(OUT/'nonseparable/space_check.npz') as z:fields=z['output_frames'].copy()
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),gridspec_kw={'width_ratios':[1.6,1]})
    im=axes[0].imshow(fields[-1].T,origin='lower',extent=[0,1000,0,118.8],aspect='auto',cmap='viridis');axes[0].set(xlabel='Longitudinal distance (m)',ylabel='Transverse distance (m)',title='Shear-flow reference at 300 s');fig.colorbar(im,ax=axes[0],label='Density (kg/m²)')
    for index,pde in enumerate([0,4]):
        values=[100*r['relative_spacetime_l2'] for r in shear['rows'] if r['pde_weight']==pde]
        axes[1].scatter(np.linspace(index-.1,index+.1,10),values,color='#2171b5');axes[1].errorbar(index,np.mean(values),yerr=np.std(values,ddof=1),fmt='ks',capsize=5)
    axes[1].axhline(100*shear['reference_checks']['teacher'],color='#238b45',linestyle='--',label='Numerical teacher')
    axes[1].legend(fontsize=12)
    axes[1].set(xticks=[0,1],xticklabels=['PDE 0','PDE 4'],ylabel=r'Relative space–time $L^2$ (%)',title='Ten separately\nretrained seeds')
    finish(fig,'Fig_13_nonseparable_shear.png')

if __name__=='__main__':run()
