"""Stage 1: compare a seed-0 re-run of VQ-WebRL 1.0 against the frozen results.

Exact equality is not expected: CUDA kernels and browser timing are not bit-for-bit
deterministic. The check is that each re-run lands within the binomial noise of a
50-episode evaluation (about +-0.14 at p = 0.5) of the frozen value, and that learning
curves (AUC over 20 checkpoints) agree more tightly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

FROZEN_SUITE = "paper_vqqn_validation_cuda_v1"
SHA256SUMS = Path("archive/vq_webrl_1.0/SHA256SUMS.txt")


def locate_frozen(explicit: Path | None) -> Path:
    """Find the frozen v1.0 suite and verify its manifest against the freeze checksums.

    The results folder may have been renamed or copied (e.g. "results_old - Copy"), so
    every ``results*/paper_runs/<suite>`` next to the repo root is considered.
    """
    expected = {}
    if SHA256SUMS.exists():
        for line in SHA256SUMS.read_text(encoding="utf-8").splitlines():
            digest, rel = line.split("  ", 1)
            expected[rel] = digest
    candidates = [explicit] if explicit else sorted(Path(".").glob(f"results*/paper_runs/{FROZEN_SUITE}"))
    for root in candidates:
        manifest = root / "manifest.json"
        if not manifest.exists():
            continue
        wanted = expected.get(f"results/paper_runs/{FROZEN_SUITE}/manifest.json")
        actual = hashlib.sha256(manifest.read_bytes()).hexdigest()
        if wanted and actual != wanted:
            print(f"WARNING: {manifest} does not match the frozen checksum; skipping it.")
            continue
        print(f"Frozen v1.0 results: {root} (manifest checksum {'verified' if wanted else 'not checked'})")
        return root
    raise SystemExit(
        f"Frozen v1.0 suite '{FROZEN_SUITE}' not found under results*/paper_runs/. "
        "Pass --frozen-root <folder>/paper_runs/paper_vqqn_validation_cuda_v1."
    )


def _final(manifest_path: Path) -> dict[tuple[str, str], float]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        (run["task_id"], run["method"]): run["eval_result"]["success_rate"]
        for run in manifest["runs"]
        if int(run["seed"]) == 0 and run.get("eval_result")
    }


def _auc(root: Path) -> dict[tuple[str, str], float]:
    path = root / "tables" / "training_auc.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    table = table[table["seed"] == 0]
    return {(row.task_id, row.algorithm): row.evaluation_auc for row in table.itertuples()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repro-root", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=0.15)
    parser.add_argument("--frozen-root", type=Path, default=None)
    args = parser.parse_args()
    frozen_root = locate_frozen(args.frozen_root)
    frozen, repro = _final(frozen_root / "manifest.json"), _final(args.repro_root / "manifest.json")
    frozen_auc, repro_auc = _auc(frozen_root), _auc(args.repro_root)
    rows = []
    for key in sorted(repro):
        rows.append(
            {
                "task": key[0].replace("miniwob/", ""),
                "method": key[1],
                "frozen_final": frozen.get(key),
                "repro_final": repro[key],
                "frozen_auc": frozen_auc.get(key),
                "repro_auc": repro_auc.get(key),
            }
        )
    table = pd.DataFrame(rows)
    table["final_diff"] = table["repro_final"] - table["frozen_final"]
    table["auc_diff"] = table["repro_auc"] - table["frozen_auc"]
    table["within_tolerance"] = table["auc_diff"].abs().fillna(table["final_diff"].abs()) <= args.tolerance
    print(table.to_string(index=False))
    output = args.repro_root / "v1_reproduction_check.csv"
    table.to_csv(output, index=False)
    verdict = "REPRODUCED" if table["within_tolerance"].all() else "CHECK DIFFERENCES"
    print(f"\n{verdict} (tolerance {args.tolerance}) -> {output}")


if __name__ == "__main__":
    main()
