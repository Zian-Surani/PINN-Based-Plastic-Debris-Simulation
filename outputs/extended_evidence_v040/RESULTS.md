# Extended evidence: frozen models and mathematical properties

The original full-hybrid checkpoints remain unchanged. The protocol was written before evaluating seven plain-terrain discharge multipliers (0.85–1.15 in steps of 0.05) and all three training seeds. All 21 rows are retained; the replication unit is the training seed.

| Seed | Mean derivative error (%) | Maximum derivative error (%) | Maximum retained-fraction error (percentage points) |
|---|---:|---:|---:|
| 2026 | 3.5711 | 3.9565 | 1.2859 |
| 2027 | 2.9289 | 3.2647 | 1.2253 |
| 2028 | 3.1943 | 3.5158 | 1.1529 |

Across all rows, relative derivative error is 1.6065–3.9565%, with a mean of 3.2314%. Reference derivatives use 12,800 longitudinal cells and dt <= 0.1 s. Halving the multiplier finite-difference step from 0.0025 to 0.00125 changes the derivative by at most 0.0009274%.

The centered reference's analytical eigenmode error decreases from 1.042661e-4 at 50 cells to 1.631588e-6 at 400 cells. Grid-doubling orders are 1.9984, 1.9996 and 1.9999 at dt <= 0.001 s. The maximum relative flux-budget residual is approximately 3.55e-13.

Structural checks cover 12 supported configurations and three seeds in each precision. The minimum sampled normalized interior density is positive. Maximum constrained-boundary residuals are 9.54e-7 in float32 and 1.78e-15 in float64. These sampled observations support implementation checks; the exact-arithmetic positivity and boundary identities are derived in docs/MATHEMATICAL_PROPERTIES.md. They do not imply exact neural conservation or establish a continuum accuracy certificate.

## Files and reproduction

- protocol.json: declared settings and checkpoint hashes.
- sensitivity_rows.json / reference_values.json: all derivative evaluations and reference solves.
- structural_checks.json: all configuration/seed/precision checks.
- eigenmode.json: analytical-reference convergence records.
- summary.json / completed.json: aggregate results and checkpoint-integrity check.
- executed_evaluation_source.py / execution_provenance.json: executed evaluator and numerical-core hashes.

Use a fresh output directory:

```powershell
python -m scripts.extended_evidence --output outputs/new_extended_evidence
python -m scripts.plot_extended_evidence --input outputs/new_extended_evidence
python -B -m unittest discover -s tests -v
```

Training is not repeated. Sensitivity remains restricted to the fixed pulse, plain-terrain hydraulic path and 300-second horizon. The additional points and seeds do not establish field validation or a speed advantage.
