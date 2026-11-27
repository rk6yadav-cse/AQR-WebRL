# Result Bundle

This v4 repository includes compact, paper-relevant result artifacts:

- `aqr/<suite>/tables`: regenerated CSV tables used for analysis.
- `aqr/<suite>/figures`: generated paper figures where available.
- `aqr/<suite>/suite.json` and `environment.json`: suite metadata and reproducibility context.
- `aqr/grounding_audit`: grounding audit CSVs.
- `paper_runs/v1_repro_seed0`: v1 reproduction metadata, tables, and reproduction check.

Large generated artifacts are intentionally omitted from Git:

- per-run raw `runs/`
- per-run browser logs
- checkpoint tensors
- old exploratory `paper_artifacts`

Those large artifacts should be archived separately as supplementary data if needed.
