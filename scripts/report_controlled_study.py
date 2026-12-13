"""Generate a concise evidence report after the complete controlled analysis."""
from pathlib import Path
import json,sys,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.controlled_campaign import OUT

def run():
    if not (OUT/'ANALYSIS_COMPLETE.json').exists():raise RuntimeError('Analysis incomplete')
    summary=json.loads((OUT/'evaluation/summary.json').read_text())
    teacher=json.loads((OUT/'evaluation/teacher_accuracy.json').read_text())
    shear=json.loads((OUT/'nonseparable/results.json').read_text())
    lines=['# Ten-seed controlled verification results','',
    'All 150 main checkpoints and 20 separately retrained shear checkpoints are reported. Seed, rather than a scenario row, is the replication unit. The main campaign has 3,000 field evaluations. Source hashes, fixed settings, per-seed results, training histories and raw runtime repetitions accompany this summary.','',
    '## Primary comparisons','',
    'Errors below are configuration-averaged space–time relative L2, evaluated against the independently finer reference. Mean ± sample SD is computed over ten seed means.','',
    '| Teacher | PDE weight | Mass-label weight | Supported error (%) | Interpolation error (%) |',
    '|---|---:|---:|---:|---:|']
    for source in ['upwind','refined','none']:
        settings=[(4,0)] if source=='none' else [(0,0),(0,20),(4,0),(4,20)]
        for pde,mass in settings:
            values=[]
            for scope in ['supported','holdout']:
                g=next(r for r in summary['groups'] if (r['teacher'],r['pde'],r['mass'],r['budget'],r['scope'])==(source,pde,mass,300,scope))['refined']
                values.append(f"{100*g['mean']:.4f} ± {100*g['sd']:.4f}")
            lines.append(f'| {source} | {pde} | {mass} | {values[0]} | {values[1]} |')
    lines+=['','The `none` row is a label-free PDE/initial/boundary formulation. It has no numerical concentration or mass labels and no integral penalty. The supervised PDE-weight-zero arms retain physical integral, initial and boundary penalties.','',
    '## Actual teacher errors','',
    'The training grid is 400 × 48 for both numerical teachers. Conservative overlap weights map its transverse averages to 23 output cells; this is not a substituted 400 × 46 timing grid.','']
    for source in ['upwind','refined']:
        errors=[r['refined'] for r in teacher if r['teacher']==source]
        lines.append(f'- {source}: {100*np.mean(errors):.5f}% mean supported error against the finer reference.')
    lines+=['','## Paired mass-label effects at PDE weight 4','',
    'Changes are mass weight 20 minus weight 0, in percentage points. Negative means a lower error. Intervals are descriptive Student-t intervals across ten paired seeds and are not multiplicity-adjusted; bootstrap intervals and sign tests are in the JSON records.','',
    '| Teacher | Reference | Supported mean change (pp) | Descriptive 95% interval (pp) |',
    '|---|---|---:|---:|']
    for source in ['upwind','refined']:
        for metric in ['upwind','refined']:
            r=next(r for r in summary['paired_contrasts'] if r['teacher']==source and r['metric']==metric and r['scope']=='supported' and r['contrast']=='Mass-label effect at PDE=4')
            a,b=r['descriptive_t95_interval'];lines.append(f"| {source} | {metric} | {100*r['mean']:+.4f} | [{100*a:+.4f}, {100*b:+.4f}] |")
    lines+=['','## Non-separable shear case','',
    'The velocity varies across the channel and every model is separately retrained. Ten seeds per local PDE setting use the full 300-second horizon. This is one non-separable case, not evidence of universal transfer.','']
    for pde in [0,4]:
        x=[r['relative_spacetime_l2'] for r in shear['rows'] if r['pde_weight']==pde]
        lines.append(f'- PDE weight {pde}: {100*np.mean(x):.4f} ± {100*np.std(x,ddof=1):.4f}% space–time error.')
    cost=json.loads((OUT/'solver_benchmark/accuracy_cost.json').read_text())
    cn=next(r for r in cost if r.get('longitudinal_cells')==6400)
    neural=[r for r in cost if r['method'].startswith('Neural')]
    assert all(cn['relative_spacetime_l2']<r['relative_spacetime_l2'] and np.mean(cn['seconds'])<np.mean(r['seconds']) for r in neural)
    lines+=['','## Matched accuracy and cost','',
    f"The 6,400-cell centered-CN solver has {100*cn['relative_spacetime_l2']:.5f}% baseline error and a ten-repeat mean time of {np.mean(cn['seconds']):.5f} s. It is more accurate and faster than all {len(neural)} measured neural checkpoints. The solver exploits separability; the result applies to this baseline workload, not arbitrary flows.",
    '', 'The refined-label and label-free controls outperform the coarse-label hybrid. At the matched 300-iteration refinement maximum, mass labels worsen fine-reference field error under both numerical teachers, so their effect cannot be attributed solely to upwind bias. The 600-iteration sweep includes mass weight 20 only; it does not show a matched-budget reversal relative to mass weight zero.',
    '', '## Interpretation limits','',
    '- Numerical supervision and prescribed hydraulics remain distinct from measured tracer observations.',
    '- Neural centre samples are compared with numerical cell averages consistently across arms; the archived baseline separately audits that observation difference.',
    '- Neural mass conservation is approximate. Positivity/boundary construction is not a proof of accurate dynamics.',
    '- The unified cost table includes a centered second-order solver and all prespecified neural timing checkpoints. Training is excluded; no universal or end-to-end neural acceleration is claimed.',
    '- Sweeps cover mass weights 0/5/20 and refinement maxima 150/300/600. These finite settings do not establish an optimal weight or an optimization convergence theorem.',
    '- The protocol is locally recorded execution provenance, not public preregistration.','',
    '![Ten-seed factorial](figures/Fig_05_ten_seed_factorial.png)',
    '![Matched cost comparison](figures/Fig_08_matched_accuracy_cost.png)',
    '![Weight and budget controls](figures/Fig_12_weight_budget_sweeps.png)',
    '![Non-separable control](figures/Fig_13_nonseparable_shear.png)','']
    (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    figures={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (OUT/'figures').glob('*.png')}
    (OUT/'figures/manifest.json').write_text(json.dumps({'generator':'scripts/plot_controlled_study.py','source_records':['evaluation/summary.json','evaluation/derivatives.json','solver_benchmark/accuracy_cost.json','nonseparable/results.json','nonseparable/space_check.npz'],'sha256':figures},indent=2))

if __name__=='__main__':run()
