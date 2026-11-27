# HVQQN v4 GitHub Release Notes

This directory is prepared as the code release for the AQR-WebRL / HVQQN v4 research snapshot.

## Included

- `src/aqr_webrl`: AQR-WebRL 2.0 implementation.
- `src/hvqqn`: original HVQQN / VQ-WebRL implementation.
- `configs`: reproducible experiment configurations.
- `scripts`: PowerShell runners for Stage 1, Stage 2, Stage 4, Stage 5, smoke tests, and table generation.
- `tests`: unit and regression tests.
- `docs`: task selection and AQR-WebRL design notes.
- `archive/vq_webrl_1.0`: frozen v1 source archive metadata.
- `MiniWoB-plusplus`: vendored MiniWoB++ environment snapshot used by the experiments.
- `results/aqr`: compact paper-result bundle with suite metadata, tables, figures, and audit CSVs.
- `results/paper_runs/v1_repro_seed0`: v1 reproduction evidence.
- `requirements.txt` and `requirements-lock.txt`: portable dependency files without local absolute paths.

## Excluded From Git

Generated or machine-local artifacts are intentionally excluded by `.gitignore`:

- `.venv`
- `checkpoints`
- raw per-run result directories
- raw logs
- caches, logs, and local planning notes

Full checkpoints and raw browser-interaction logs should be archived separately as release assets or supplementary material, not committed directly to GitHub.

## Quick Verification

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
python -m pytest -q
```

## Main Experiment Entry Points

```powershell
.\scripts\aqr\stage2_controls.ps1 -Shards 4 -Device cuda
.\scripts\aqr\stage4_main.ps1 -Shards 4 -Device cuda
.\scripts\aqr\stage5_mechanism.ps1 -Study all -Shards 4 -Device cuda
```

Every suite can be rerun to resume completed work.
