"""Re-evaluate trained checkpoints of a finished suite under extra conditions.

Stage 5 needs noise, finite-shot, gate-budget and perturbation evaluations of the
Stage-4 policies, usually on a subset of tasks and seeds. This tool loads the frozen
checkpoints and runs only the requested evaluation stages, replacing any earlier rows
for those stages, so no model is retrained::

    python -m aqr_webrl.evaluate_suite --suite-root results/aqr/stage4_main \\
        --eval-config configs/aqr/stage5/noise_eval.yaml --stages noise --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from aqr_webrl.config import load_config
from aqr_webrl.env.pool import EnvPool, suppress_known_env_warnings
from aqr_webrl.results.writer import RunWriter, _filter_csv
from aqr_webrl.run import build_runs
from aqr_webrl.training.train import ALL_STAGES, _final_evaluations, load_trained_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite-root", type=Path, required=True)
    parser.add_argument(
        "--eval-config",
        type=Path,
        default=None,
        help="Config whose evaluation settings (noise_eval, perturbation_eval, ...) to apply.",
    )
    parser.add_argument("--stages", nargs="+", required=True, choices=sorted(ALL_STAGES - {"final"}))
    parser.add_argument("--methods", nargs="*", default=None)
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints/aqr"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--simulator-device", default="cpu")
    args = parser.parse_args()
    suppress_known_env_warnings()

    manifest = json.loads((args.suite_root / "suite.json").read_text(encoding="utf-8"))
    config = load_config(manifest["config"])
    if args.eval_config:
        overlay = load_config(args.eval_config)
        config = replace(
            config,
            noise_eval=overlay.noise_eval,
            noise_eval_episodes=overlay.noise_eval_episodes,
            noise_conditions=overlay.noise_conditions,
            perturbation_eval=overlay.perturbation_eval,
            perturbation_eval_episodes=overlay.perturbation_eval_episodes,
            gate_budget_eval=overlay.gate_budget_eval,
            gate_eval_episodes=overlay.gate_eval_episodes,
            shortlist_recall_eval=overlay.shortlist_recall_eval,
        )
    runs = build_runs(
        config,
        suite_id=args.suite_root.name,
        suite_root=args.suite_root,
        checkpoint_root=args.checkpoint_root / args.suite_root.name,
        device=torch.device(args.device),
        simulator_device=args.simulator_device,
    )
    selected = [
        run
        for run in runs
        if (not args.methods or run.method.name in args.methods or run.method.base_method in args.methods)
        and (not args.tasks or set(run.train_tasks) & set(args.tasks))
        and (not args.seeds or run.seed in args.seeds)
        and (run.run_dir / "run.json").exists()
        and json.loads((run.run_dir / "run.json").read_text(encoding="utf-8")).get("status") == "complete"
    ]
    stages = frozenset(args.stages)
    print(f"Re-evaluating {len(selected)} completed runs for stages {sorted(stages)}")
    for number, run in enumerate(selected, start=1):
        writer = RunWriter(run.run_dir)
        _filter_csv(writer.paths["evaluation"], lambda row: row.get("evaluation_condition") not in stages)
        with EnvPool(config.render_mode) as pool:
            if run.method.base_method == "random":
                model, calibration = None, None
            else:
                model, calibration = load_trained_model(run.checkpoint_path, run.device, run.simulator_device)
            summaries = _final_evaluations(run, writer, pool, model=model, calibration=calibration, stages=stages)
        print(f"[{number}/{len(selected)}] {run.run_id}: {len(summaries)} condition summaries", flush=True)
    from aqr_webrl.analysis.tables import build_tables

    build_tables(args.suite_root, config)
    print(f"Tables refreshed under {args.suite_root / 'tables'}")


if __name__ == "__main__":
    main()
