# Frozen-checkpoint submission audit

This extension uses the existing three seeds (2026, 2027, 2028) and all four PDE/mass-label variants. It does not introduce retraining, model selection, refined-label training, a label-free model, or a non-separable transport problem.

- All-arm derivatives: 84 setting/seed/arm rows across seven discharge multipliers. Mean relative derivative errors for PDE/mass (0/0, 0/20, 4/0, 4/20) are 4.88%, 5.67%, 2.24%, and 3.23%. The ordering matches the refined-field ranking; no ranking divergence is demonstrated.
- Full-hybrid maximum relative retained-fraction error: 9.65%. Absolute percentage-point errors and relative errors measure different quantities.
- With PDE weight 4, adding numerical mass labels changes supported-case mean upwind error by -0.081 percentage points and refined-reference error by +0.289 percentage points. Both directions occur in all three seeds. The two-sided sign-test p-value is 0.25. Descriptive t intervals rely on distributional assumptions; no population-level general effect is claimed.
- Both references are reported for the pointwise-data-only comparator. Reference arrays are regenerated when the optional cache is absent; the baseline comparison uses configuration identity rather than a fixed cache index and asserts agreement with the archived factorial.
- Accuracy/cost compares three upwind grids and three frozen full-hybrid seeds against one refined reference. Each timing has one warm-up and ten repetitions on an AMD Ryzen 9 8940HX CPU, using two PyTorch threads. Training and model loading are excluded. The measured points do not establish general end-to-end acceleration.
- An additional analytical eigenmode spans cell Peclet 2, 1, 0.5 and 0.25. Relative errors decrease from 4.81% to 0.0945%; observed orders approach 1.987. The test does not establish unconditional Crank-Nicolson positivity.

The diffusivity D=0.08*u*h is a prescribed isotropic benchmark coefficient, not a calibrated river dispersion law. Widths are modelling abstractions informed by global GRWL statistics. Environmental scope remains passive-tracer verification.

## Reproduce into fresh output paths

```powershell
python -B scripts/submission_audit.py --output outputs/new_submission_audit
python -B scripts/audit_advection_eigenmode.py --output outputs/new_submission_audit/advection_eigenmode.json
python -B scripts/plot_submission_audit.py --input outputs/new_submission_audit
```

The audit refuses to overwrite a completed output directory. Timing values can vary between runs; compare accuracy and derivative arrays independently of runtime. Saved checkpoints are not modified.
