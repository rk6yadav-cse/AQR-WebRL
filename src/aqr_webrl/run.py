"""Run an AQR-WebRL experiment suite.

Examples (PowerShell, from C:\\Codes\\HVQQN)::

    .\\.venv\\Scripts\\python.exe -m aqr_webrl.run --config configs\\aqr\\smoke.yaml --suite-id smoke
    .\\.venv\\Scripts\\python.exe -m aqr_webrl.run --config configs\\aqr\\stage2_decisive.yaml --dry-run
    # four parallel shards (one per terminal), then build the tables once:
    .\\.venv\\Scripts\\python.exe -m aqr_webrl.run --config ... --suite-id X --shard 0 --num-shards 4
    .\\.venv\\Scripts\\python.exe -m aqr_webrl.run --config ... --suite-id X --finalize-only

Completed runs are always skipped, so re-running the same command resumes a suite.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

import torch

from aqr_webrl.config import ExperimentConfig, load_config, resolve_methods, resolved_to_dict
from aqr_webrl.env.pool import suppress_known_env_warnings
from aqr_webrl.results.writer import environment_info
from aqr_webrl.tasks import task_slug
from aqr_webrl.training.train import RunContext, describe, execute_run

ROOT = Path(__file__).resolve().parents[2]


def build_runs(
    config: ExperimentConfig,
    *,
    suite_id: str,
    suite_root: Path,
    checkpoint_root: Path,
    device: torch.device,
    simulator_device: str,
    allow_missing_hparams: bool = False,
) -> list[RunContext]:
    config_name = Path(config.source_path or config.name).stem
    methods = resolve_methods(config, allow_missing_hparams=allow_missing_hparams)
    task_sets: list[tuple[tuple[str, ...], tuple[str, ...]]]
    if config.training_mode == "multi_task":
        task_sets = [(tuple(config.tasks), tuple(config.heldout_tasks))]
    else:
        task_sets = [((task,), ()) for task in config.tasks]
    runs = []
    for seed in config.seeds:
        for train_tasks, heldout in task_sets:
            label = task_slug(train_tasks[0]) if len(train_tasks) == 1 else "multitask"
            for method in methods:
                safe_method = method.name.replace("@", "_at_")
                run_id = f"{safe_method}__{label}__s{seed}"
                runs.append(
                    RunContext(
                        run_id=run_id,
                        suite_id=suite_id,
                        config_name=config_name,
                        config=config,
                        method=method,
                        seed=int(seed),
                        train_tasks=train_tasks,
                        heldout_tasks=heldout,
                        run_dir=suite_root / "runs" / run_id,
                        checkpoint_path=checkpoint_root / f"{run_id}.pt",
                        recovery_path=checkpoint_root / f"{run_id}_recovery.pt",
                        device=device,
                        simulator_device=simulator_device,
                    )
                )
    return runs


def run_status(run: RunContext) -> str:
    meta_path = run.run_dir / "run.json"
    if not meta_path.exists():
        return "pending"
    try:
        return json.loads(meta_path.read_text(encoding="utf-8")).get("status", "pending")
    except json.JSONDecodeError:
        return "pending"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--suite-id", default=None, help="Defaults to the config file name.")
    parser.add_argument("--results-root", type=Path, default=Path("results/aqr"))
    parser.add_argument("--checkpoint-root", type=Path, default=Path("checkpoints/aqr"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--simulator-device",
        default="cpu",
        help="Device for the quantum simulator (CPU is faster for 4-6 qubits; see README).",
    )
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--methods", nargs="*", default=None, help="Only run these method names.")
    parser.add_argument("--tasks", nargs="*", default=None, help="Only run these task ids.")
    parser.add_argument("--seeds", nargs="*", type=int, default=None, help="Only run these seeds.")
    parser.add_argument("--max-runs", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true", help="List runs and estimate compute.")
    parser.add_argument(
        "--calibrate-from",
        type=Path,
        default=None,
        help="Completed suite whose measured timings calibrate the --dry-run estimate.",
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=None,
        help="Limit PyTorch CPU threads (set when running several shards in parallel).",
    )
    parser.add_argument("--finalize-only", action="store_true", help="Only rebuild tables.")
    parser.add_argument("--no-tables", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    suppress_known_env_warnings()
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    config = load_config(args.config)
    suite_id = args.suite_id or args.config.stem
    suite_root = args.results_root / suite_id
    checkpoint_root = args.checkpoint_root / suite_id
    device = torch.device(args.device)
    runs = build_runs(
        config,
        suite_id=suite_id,
        suite_root=suite_root,
        checkpoint_root=checkpoint_root,
        device=device,
        simulator_device=args.simulator_device,
        allow_missing_hparams=args.dry_run,
    )
    runs = _filter(runs, args)
    if args.dry_run:
        from aqr_webrl.analysis.estimate import print_estimate

        print_estimate(runs, config, calibrate_from=args.calibrate_from, num_shards=args.num_shards)
        return
    if args.finalize_only:
        _finalize(suite_root, config)
        return

    suite_root.mkdir(parents=True, exist_ok=True)
    (suite_root / "configs").mkdir(exist_ok=True)
    target_config = suite_root / "configs" / args.config.name
    if not target_config.exists():
        shutil.copy2(args.config, target_config)
    info_path = suite_root / "environment.json"
    if not info_path.exists():
        info_path.write_text(json.dumps(environment_info(ROOT), indent=2), encoding="utf-8")
    _write_suite_manifest(suite_root, config, runs, args)

    mine = [run for index, run in enumerate(runs) if index % args.num_shards == args.shard]
    pending = [run for run in mine if run_status(run) != "complete"]
    if args.max_runs is not None:
        pending = pending[: args.max_runs]
    print(f"Suite {suite_id}: {len(runs)} runs, shard {args.shard}/{args.num_shards} owns {len(mine)}, "
          f"{len(pending)} to do. Results: {suite_root}")
    failures = []
    for number, run in enumerate(pending, start=1):
        started = time.perf_counter()
        print(f"[{number}/{len(pending)}] {describe(run)} ...", flush=True)
        try:
            meta = execute_run(run)
            final = {
                key.split(":")[-1].replace("miniwob/", ""): round(value["success_rate"], 3)
                for key, value in (meta.get("final_evaluation") or {}).items()
                if key.startswith("final:")
            }
            print(f"    done in {time.perf_counter() - started:.0f}s; final success {final}", flush=True)
        except KeyboardInterrupt:
            print("Interrupted; re-run the same command to resume.")
            raise
        except Exception as exc:  # keep going so one broken run does not stall a suite
            failures.append((run.run_id, repr(exc)))
            traceback.print_exc()
            _record_failure(run, exc)
            if args.fail_fast:
                break
    if args.num_shards == 1 and not args.no_tables:
        _finalize(suite_root, config)
    if failures:
        print(f"{len(failures)} run(s) failed:")
        for run_id, message in failures:
            print(f"  {run_id}: {message}")
        sys.exit(1)


def _filter(runs: list[RunContext], args: argparse.Namespace) -> list[RunContext]:
    if args.methods:
        runs = [r for r in runs if r.method.name in args.methods or r.method.base_method in args.methods]
    if args.tasks:
        runs = [r for r in runs if set(r.train_tasks) & set(args.tasks)]
    if args.seeds:
        runs = [r for r in runs if r.seed in args.seeds]
    return runs


def _finalize(suite_root: Path, config: ExperimentConfig) -> None:
    from aqr_webrl.analysis.tables import build_tables

    outputs = build_tables(suite_root, config)
    print(f"Tables written to {suite_root / 'tables'} ({len(outputs)} files)")


def _write_suite_manifest(suite_root: Path, config: ExperimentConfig, runs, args) -> None:
    path = suite_root / "suite.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    manifest.setdefault("created_at", time.strftime("%Y-%m-%d %H:%M:%S"))
    manifest.update(
        {
            "suite_id": suite_root.name,
            "config": str(args.config),
            "training_mode": config.training_mode,
            "tasks": config.tasks,
            "heldout_tasks": config.heldout_tasks,
            "seeds": config.seeds,
            "methods": {run.method.name: resolved_to_dict(run.method) for run in runs},
            "run_ids": [run.run_id for run in runs],
            "primary_contrast": config.primary_contrast.__dict__ if config.primary_contrast else None,
            "secondary_contrasts": [c.__dict__ for c in config.secondary_contrasts],
        }
    )
    manifest.setdefault("invocations", []).append(
        {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "argv": sys.argv[1:], "device": args.device}
    )
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


def _record_failure(run: RunContext, exc: Exception) -> None:
    meta_path = run.run_dir / "run.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.setdefault("failures", []).append(
        {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "error": repr(exc), "traceback": traceback.format_exc()}
    )
    run.run_dir.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
