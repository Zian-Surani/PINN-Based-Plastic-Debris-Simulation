"""Publication plots from the complete frozen-checkpoint submission audit."""
from pathlib import Path
import json,argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,default=ROOT/'outputs/submission_audit_v050')
OUT=parser.parse_args().input.resolve();FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
rows=json.loads((OUT/'accuracy_cost.json').read_text())
fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
for r in rows:
    neural='seed' in r
    label=f"Hybrid seed {r['seed']}" if neural else f"FVM {r['nx']} × {r['ny']}"
    ax.errorbar(np.mean(r['seconds']),100*r['relative_l2'],xerr=np.std(r['seconds'],ddof=1),fmt='o' if neural else 's',capsize=3,label=label)
ax.set(xscale='log',xlabel='Rollout time (s): mean ± sample SD, 10 repetitions',ylabel='Space–time relative L2 error (%)',title='Fig. 12. Accuracy and evaluation cost against one refined reference')
ax.legend(ncols=2,fontsize=8);ax.grid(alpha=.2)
for ext in ['png','pdf']:fig.savefig(FIG/f'Fig_12_accuracy_cost.{ext}',dpi=300)
plt.close(fig)
rows=json.loads((OUT/'derivatives.json').read_text())
fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for pde,mass in [(0,0),(0,20),(4,0),(4,20)]:
    label=f'PDE {pde}; mass {mass}';mult=[.85,.9,.95,1,1.05,1.1,1.15]
    for ax,metric in zip(axes,['retention_relative_error','derivative_relative_error']):
        means=[100*np.mean([r[metric] for r in rows if r['pde']==pde and r['mass']==mass and r['multiplier']==m]) for m in mult]
        ax.plot(mult,means,'o-',label=label);ax.set(xlabel='Discharge multiplier',ylabel='Relative error (%)');ax.grid(alpha=.2)
axes[0].set_title('Retained fraction');axes[1].set_title('Discharge derivative');axes[0].legend(fontsize=8)
fig.suptitle('Fig. 11. All four training variants: mean errors across three seeds',fontweight='bold')
for ext in ['png','pdf']:fig.savefig(FIG/f'Fig_11_all_arm_sensitivity.{ext}',dpi=300)
plt.close(fig)
print('Plotted audited accuracy-cost and all-arm derivative results.')
