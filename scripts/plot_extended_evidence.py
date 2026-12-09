"""Plot the new, fully reported evaluations without altering scientific records."""
from pathlib import Path
import json,argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,default=ROOT/'outputs/extended_evidence_v040');args=parser.parse_args()
OUT=args.input.resolve();FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
summary=json.loads((OUT/'summary.json').read_text());rows=json.loads((OUT/'sensitivity_rows.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained');fig.suptitle('Fig. 9. Seven-setting, three-seed discharge-sensitivity audit',fontweight='bold')
for seed in [2026,2027,2028]:
    rr=[r for r in rows if r['seed']==seed];q=[r['discharge_m3_s'] for r in rr]
    axes[0].plot(q,[100*r['derivative_relative_error'] for r in rr],'o-',label=str(seed))
    axes[1].plot(q,[100*(r['neural_retention']-r['reference_retention']) for r in rr],'o-',label=str(seed))
axes[0].set(xlabel='Discharge (m³/s)',ylabel='Relative derivative error (%)',ylim=(0,5));axes[0].legend(title='Training seed')
axes[1].set(xlabel='Discharge (m³/s)',ylabel='Retained-fraction bias (percentage points)');axes[1].axhline(0,color='gray',lw=.8)
for ax in axes:ax.grid(alpha=.2)
for suffix in ['png','pdf']:fig.savefig(FIG/f'Fig_29_extended_sensitivity.{suffix}',dpi=300)
plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained');fig.suptitle('Fig. 10. Analytical reference and finite-precision checks',fontweight='bold')
rr=summary['eigenmode'];n=np.array([r['nx'] for r in rr]);err=np.array([r['relative_l2'] for r in rr]);axes[0].loglog(n,err,'o-',label='Measured error');axes[0].loglog(n,err[0]*(n[0]/n)**2,'--',label='Second-order guide');axes[0].set(xlabel='Longitudinal cells',ylabel='Relative L2 error',xticks=n);axes[0].set_xticklabels(n);axes[0].legend()
val=[max(v['boundary_maxima'].values()) for v in summary['structure'].values()];axes[1].bar(['float32','float64'],val,color=['#D46B28','#176B96']);axes[1].set(yscale='log',ylabel='Maximum sampled boundary residual',title='Normalized density / derivatives')
for i,v in enumerate(val):axes[1].text(i,v*1.3,f'{v:.2e}',ha='center',fontsize=9)
axes[1].set_ylim(1e-16,1e-5)
for suffix in ['png','pdf']:fig.savefig(FIG/f'Fig_30_structural_reference_checks.{suffix}',dpi=300)
plt.close(fig)
print('Created two evidence figures from saved evaluation records.')
