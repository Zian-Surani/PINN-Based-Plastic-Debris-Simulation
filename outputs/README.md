# Scientific outputs

The manuscript uses the following retained numerical records:

- `checkpoints/v5/`: frozen model checkpoints, optimizer histories and training metadata.
- `verification_v5/` and `extended_verification_v5/`: original baseline and scenario evaluations.
- `reviewer_strengthening/`: independent reference checks, controlled ablations and sensitivity comparisons.
- `final_audit_v031/`: final configuration, runtime and consistency checks.
- `data_provenance/`: input inventory and provenance audit; raw third-party datasets remain local.
- `extended_evidence_v040/`: three-seed sensitivity, structural boundary checks, analytical eigenmode convergence and reproduction audit.

Selected results and checkpoints are deliberately versioned in the curated public release; they are not all transient runtime files. `RELEASE_MANIFEST_SHA256.json` records the released bytes. Execution-time provenance remains attached to the corresponding original runs.

Local `images/`, `animations/` and `tables/` contain older application exports. Superseded manuscript and duplicate figure packages are preserved in the local `archive/` directory. The current manuscript is `docx/FINAL_v0.4.0/`; manuscripts and raw geodata are excluded from the public release.

Regenerate new evaluations into a fresh output directory so archived results remain unchanged:

```powershell
python -B scripts/extended_evidence.py --output outputs/new_extended_audit
python -B scripts/plot_extended_evidence.py --input outputs/new_extended_audit
```
