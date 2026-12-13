# Controlled verification study

This extension addresses numerical-teacher confounding. The numerical model remains a prescribed passive tracer. It does not add site calibration or plastic-particle physics.

## Reproduction

Use the pinned scientific environment and run from the repository root:

```powershell
python -B -m unittest discover -s tests -v
python -B scripts/resume_controlled_campaign.py
python -B scripts/run_shear_campaign.py --workers 3
python -B scripts/evaluate_controlled_campaign.py
python -B scripts/benchmark_controlled_solvers.py
python -B scripts/plot_controlled_study.py
```

Complete training before measuring runtime. `finish_controlled_analysis.py` waits for the two campaigns and executes the final analysis in that order. Training and evaluation are resumable. The output directory is `outputs/controlled_study_v060`; a completed checkpoint is never silently overwritten. The analysis-complete marker, not the existence of a log or partially filled folder, establishes completion.

## Main design

- Seeds: 2026–2035, used as paired replication units.
- Teachers: upwind finite volume on 400 × 48 cells; centered conservative Crank–Nicolson on 6,400 longitudinal cells, timestep at most 0.1 s, analytically evolved transverse mode, averaged to 400 × 48 cells.
- Shared sampling: label seed 71713, 60,000 coordinates per configuration, twelve prescribed configurations. Identical coordinates are used for both teachers.
- Primary factorial: both teachers × local PDE weights 0/4 × numerical mass-snapshot weights 0/20 × ten seeds, giving 80 checkpoints.
- Label-free control: ten checkpoints with PDE/analytic-IC/boundary penalties only; no numerical concentration or mass labels, and no integral-balance penalty. The test suite verifies that the label loader is never called.
- Secondary mass sweep: 0/5/20 at refinement maximum 300, PDE weight 4, both teachers.
- Secondary budget sweep: maxima 150/300/600 at mass weight 20, PDE weight 4, both teachers. Each refinement restarts from its own matched Adam parent.
- Including overlapping primary/sweep settings once gives 150 checkpoints from 50 Adam groups. Each checkpoint is evaluated on twelve supported and eight hydraulic-interpolation configurations, giving 3,000 field comparisons.
- Adam: 6,000 iterations; the original architecture, collocation sizes, physical weights and scheduling are retained. Optimizer iterations and L-BFGS closure evaluations are distinct.
- The original upwind checkpoints for seeds 2026–2028 are reused. Exact short-run training/refinement parity is tested against the historical implementation. Other arms are actually trained; no metrics are imputed.

The supervised PDE-weight-zero arm still has initial, boundary and physical integral-balance penalties. It is not a physics-free neural network. The label-free arm is a different formulation, not a single-loss-term intervention. Budget maxima are not equal wall-clock budgets.

## Numerical comparisons

The main independent evaluation reference has 12,800 longitudinal cells and a timestep at most 0.1 s. Both reported reference errors are retained. The actual training teacher is compared on the same output grid, using conservative restriction, including the noninteger 48-to-23 transverse mapping.

The separate timing audit uses a finer 25,600-cell, 0.025-second reference. It includes first-order upwind, centered second-order CN and all 40 prespecified PDE-weight-4 neural checkpoints. Every implementation has one warm-up and ten timed repetitions. Solver execution and output construction are included; training and model loading are excluded. The second-order method deliberately retains its separability advantage. No generic neural speedup or training amortization is inferred.

Neural centre predictions and numerical cell averages are different observation operators. The primary campaign retains that distinction consistently to match the historical factorial. The archived baseline Gauss-average comparison quantifies it for one declared checkpoint; it is not silently corrected for selected arms.

## Non-separable control

The added flow is `u(y)=u0*(1+0.3*cos(2*pi*y/W))`, with zero lateral velocity. It uses the plain/normal geometry, pulse, diffusion, boundaries and full 300-second horizon. It is a separate retraining experiment; production checkpoints are not claimed to generalize to this changed equation.

The reference uses centered conservative longitudinal CN and a Strang split with the exact exponential of the discrete Neumann transverse diffusion operator. Grid/time refinements, minimum density, mass budget and final rank-one defect are recorded. Ten seeds compare local PDE weights 0 and 4, using numerical labels and analytic initial/boundary losses. Integral and numerical mass penalties are absent. Its checkpoint schema is intentionally incompatible with the production loader.

## Inference and provenance

Seed-level means, sample SDs, paired t intervals and sign tests are descriptive. Multiple scenarios from a model are not independent training replications. Intervals are not multiplicity-adjusted; all tested settings are retained. The protocol is a local execution record with source hashes, not public preregistration.

Current execution completion is recorded in the output markers and logs. No result is established by this protocol document alone. Final numerical claims must come from `evaluation/summary.json`, `solver_benchmark/accuracy_cost.json`, and `nonseparable/results.json` after all stages complete.

Use `resume_controlled_campaign.py` as the main campaign entry point. It canonicalizes tuple/list settings when comparing the saved JSON protocol and retries atomic status replacement when a Windows reader briefly blocks it. Optional `--wait-pids ...` waits for already-running workers before resuming missing groups. These are orchestration fixes only; the frozen numerical code and scientific settings are unchanged.
