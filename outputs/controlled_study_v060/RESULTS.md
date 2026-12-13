# Ten-seed controlled verification results

All 150 main checkpoints and 20 separately retrained shear checkpoints are reported. Seed, rather than a scenario row, is the replication unit. The main campaign has 3,000 field evaluations. Source hashes, fixed settings, per-seed results, training histories and raw runtime repetitions accompany this summary.

## Primary comparisons

Errors below are configuration-averaged space–time relative L2, evaluated against the independently finer reference. Mean ± sample SD is computed over ten seed means.

| Teacher | PDE weight | Mass-label weight | Supported error (%) | Interpolation error (%) |
|---|---:|---:|---:|---:|
| upwind | 0 | 0 | 5.0613 ± 0.0429 | 5.0539 ± 0.0428 |
| upwind | 0 | 20 | 5.2056 ± 0.0608 | 5.1974 ± 0.0623 |
| upwind | 4 | 0 | 2.5744 ± 0.0847 | 2.5473 ± 0.0852 |
| upwind | 4 | 20 | 2.9057 ± 0.0817 | 2.8806 ± 0.0819 |
| refined | 0 | 0 | 0.9886 ± 0.0379 | 0.9097 ± 0.0365 |
| refined | 0 | 20 | 1.1329 ± 0.0680 | 1.0609 ± 0.0694 |
| refined | 4 | 0 | 0.7814 ± 0.0284 | 0.7090 ± 0.0267 |
| refined | 4 | 20 | 0.8457 ± 0.0265 | 0.7705 ± 0.0305 |
| none | 4 | 0 | 0.8883 ± 0.0253 | 0.8145 ± 0.0286 |

The `none` row is a label-free PDE/initial/boundary formulation. It has no numerical concentration or mass labels and no integral penalty. The supervised PDE-weight-zero arms retain physical integral, initial and boundary penalties.

## Actual teacher errors

The training grid is 400 × 48 for both numerical teachers. Conservative overlap weights map its transverse averages to 23 output cells; this is not a substituted 400 × 46 timing grid.

- upwind: 5.04329% mean supported error against the finer reference.
- refined: 0.03347% mean supported error against the finer reference.

## Paired mass-label effects at PDE weight 4

Changes are mass weight 20 minus weight 0, in percentage points. Negative means a lower error. Intervals are descriptive Student-t intervals across ten paired seeds and are not multiplicity-adjusted; bootstrap intervals and sign tests are in the JSON records.

| Teacher | Reference | Supported mean change (pp) | Descriptive 95% interval (pp) |
|---|---|---:|---:|
| upwind | upwind | -0.1263 | [-0.1605, -0.0921] |
| upwind | refined | +0.3313 | [+0.2938, +0.3688] |
| refined | upwind | +0.0100 | [-0.0170, +0.0370] |
| refined | refined | +0.0643 | [+0.0527, +0.0759] |

## Non-separable shear case

The velocity varies across the channel and every model is separately retrained. Ten seeds per local PDE setting use the full 300-second horizon. This is one non-separable case, not evidence of universal transfer.

- PDE weight 0: 1.9487 ± 0.4370% space–time error.
- PDE weight 4: 0.8241 ± 0.1396% space–time error.

## Matched accuracy and cost

The 6,400-cell centered-CN solver has 0.05747% baseline error and a ten-repeat mean time of 0.06224 s. It is more accurate and faster than all 40 measured neural checkpoints. The solver exploits separability; the result applies to this baseline workload, not arbitrary flows.

The refined-label and label-free controls outperform the coarse-label hybrid. At the matched 300-iteration refinement maximum, mass labels worsen fine-reference field error under both numerical teachers, so their effect cannot be attributed solely to upwind bias. The 600-iteration sweep includes mass weight 20 only; it does not show a matched-budget reversal relative to mass weight zero.

## Interpretation limits

- Numerical supervision and prescribed hydraulics remain distinct from measured tracer observations.
- Neural centre samples are compared with numerical cell averages consistently across arms; the archived baseline separately audits that observation difference.
- Neural mass conservation is approximate. Positivity/boundary construction is not a proof of accurate dynamics.
- The unified cost table includes a centered second-order solver and all prespecified neural timing checkpoints. Training is excluded; no universal or end-to-end neural acceleration is claimed.
- Sweeps cover mass weights 0/5/20 and refinement maxima 150/300/600. These finite settings do not establish an optimal weight or an optimization convergence theorem.
- The protocol is locally recorded execution provenance, not public preregistration.

![Ten-seed factorial](figures/Fig_05_ten_seed_factorial.png)
![Matched cost comparison](figures/Fig_08_matched_accuracy_cost.png)
![Weight and budget controls](figures/Fig_12_weight_budget_sweeps.png)
![Non-separable control](figures/Fig_13_nonseparable_shear.png)
