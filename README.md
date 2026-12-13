# Physics-informed transport: controlled numerical verification

**Authors:** [Vaishnavi Soni](https://github.com/Vaishnavi-Soni-12) and [Zian Rajeshkumar Surani](https://github.com/Zian-Surani). [Attribution](CONTRIBUTORS.md).

## Version 0.6.0

The controlled study compares two numerical teachers, pointwise PDE and numerical mass penalties, a genuinely label-free formulation, and loss-weight/refinement-budget controls across **ten seeds (2026–2035)**. It contains 150 main checkpoints and 3,000 configuration evaluations. A separate, explicitly retrained non-separable shear-flow control adds 20 checkpoints. [Executed results](outputs/controlled_study_v060/RESULTS.md) and the [complete protocol](docs/CONTROLLED_STUDY_V060.md) define the claims and limitations.

The model solves a prescribed passive-tracer equation. It is a numerical verification study, not a calibrated plastic-particle forecast. Existing PINN components are used; no general architectural novelty or universal solver superiority is asserted. Numerical mass labels are a distinct quantity from the physical integral-balance penalty.

## Actual experimental figures

All plots below are generated from recorded numerical fields and trained checkpoints. [Figure sources and hashes](outputs/controlled_study_v060/figures/manifest.json) accompany them.

![Ten-seed teacher and loss controls](outputs/controlled_study_v060/figures/Fig_05_ten_seed_factorial.png)

![Accuracy and cost including second-order CN](outputs/controlled_study_v060/figures/Fig_08_matched_accuracy_cost.png)

![Mass-weight and refinement-budget controls](outputs/controlled_study_v060/figures/Fig_12_weight_budget_sweeps.png)

![Separately retrained non-separable shear control](outputs/controlled_study_v060/figures/Fig_13_nonseparable_shear.png)

## Install and run

Tested on Windows with Python 3.11, an AMD Ryzen 9 8940HX CPU, and two PyTorch threads per neural process. The pinned environment is `requirements-lock.txt`.

```powershell
python -m pip install -r requirements-lock.txt
python -m pip check
python -B -m unittest discover -s tests -v
python -m streamlit run app.py
```

The scientific test suite has 42 tests, including conservative flux accounting, analytical convergence, structural positivity/boundaries, inference guards, training parity, label-free isolation, conservative noninteger grid restriction, the shear residual/reference, and restart protection. The app retains the original declared production checkpoint; no best-performing experimental model is silently substituted.

## Reproduce the new study

```powershell
python -B scripts/resume_controlled_campaign.py
python -B scripts/run_shear_campaign.py --workers 3
python -B scripts/evaluate_controlled_campaign.py
python -B scripts/benchmark_controlled_solvers.py
python -B scripts/plot_controlled_study.py
```

Completed training/evaluation records are preserved and compatible work resumes. The timing script refuses to overwrite completed timing evidence. For a genuinely fresh retraining, use a separate checkout and retain the released output folder as an archive before creating a fresh `outputs/controlled_study_v060`. Historical upwind checkpoints for seeds 2026–2028 are reused by design after optimizer parity testing; inspect the recorded reuse flags when distinguishing retraining from reevaluation.

Run runtime measurements only after training finishes. The [protocol guide](docs/CONTROLLED_STUDY_V060.md) explains all settings, output markers and Windows status-file recovery. Ten optimizer seeds do not imply ten independent sets of field observations.

## Physical and data scope

`config.py` defines the 1,000 m reach, terrain-dependent width, 300-second horizon and 200 × 23 reporting grid with 61 output times. Its three development seeds describe the historical app study; the controlled campaign explicitly specifies ten seeds in its own frozen protocol. Different numerical grids are deliberate training, convergence and evaluation controls, not inconsistent domain definitions.

GRWL global statistics inform the prescribed widths. CHIRPS and HydroSHEDS resources are available locally but do not provide the active discharge, slope or tracer observations; ERA5 ingestion is not implemented. The hydraulic classes, roughness, slopes and discharge factors are modelling assumptions. [Dataset provenance](docs/DATA_PROVENANCE.md) records derivations, input hashes and source licences.

The primary numerical reference exploits separability. The additional shear case uses a two-dimensional conservative split solver and separately retrained networks; its incompatible checkpoint schema prevents production inference from treating it as the constant-velocity model. Neural mass conservation remains approximate. Settling, buoyancy, deposition, fragmentation, measured transport validation, broad flow generalization and neural horizons beyond 300 seconds are outside the demonstrated scope.

## Historical evidence

The [v0.5.0 audit](outputs/submission_audit_v050/RESULTS.md), [three-seed factorial](outputs/reviewer_strengthening/RESULTS.md), [extended sensitivity checks](outputs/extended_evidence_v040/RESULTS.md), and [mathematical properties](docs/MATHEMATICAL_PROPERTIES.md) remain available. Their numbers retain their original seeds, grids, checkpoints and timing sessions. The current accuracy–cost table uses a single new matched audit and includes a second-order solver; earlier timing sessions are not mixed into it.

## Availability and attribution

Code and generated numerical evidence use the MIT licence. Third-party datasets retain their original licences. Raw geospatial inputs, private manuscripts and Python environments are excluded from the release. `RELEASE_MANIFEST_SHA256.json` identifies curated release bytes. Both contributor identities and the repository history are preserved.

An archival DOI remains pending. No DOI or journal-acceptance status is claimed. See [CITATION.cff](CITATION.cff) for software citation metadata.
