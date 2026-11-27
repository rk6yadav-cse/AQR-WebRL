from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import torch

from hvqqn.config import load_experiment_config
from hvqqn.results.paper_tables import build_paper_tables
from hvqqn.results.writer import PaperResultWriter, make_run_id
from hvqqn.tasks import DEFAULT_MAX_STEPS, task_slug
from hvqqn.training.evaluate import evaluate_checkpoint
from hvqqn.training.noise_eval import NOISE_CONDITIONS
from hvqqn.training.random_baseline import run_task as run_random_task, summarize
from hvqqn.training.train_dqn import train_task


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one or more HVQQN experiment configurations."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Single config path. Kept for backward compatibility.",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        type=Path,
        default=None,
        help="One or more config files to execute sequentially.",
    )
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--run-noise-eval", action="store_true")
    parser.add_argument(
        "--noise-only-configs",
        nargs="*",
        default=None,
        help="Optional config stems to receive noise evaluation when --run-noise-eval is set.",
    )
    parser.add_argument(
        "--skip-tables",
        action="store_true",
        help="Do not generate paper table CSVs after execution.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse an existing paper root, skip completed runs, and resume recovery checkpoints.",
    )
    parser.add_argument(
        "--finalize-only",
        action="store_true",
        help="Build tables/manifest metadata from existing raw CSVs without executing runs.",
    )
    parser.add_argument(
        "--no-partial-tables",
        action="store_true",
        help="Do not build partial tables when execution is interrupted or fails.",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=None,
        help="Override recovery checkpoint interval in interactions. Defaults to config checkpoint_interval or eval_interval.",
    )
    parser.add_argument("--suite-id", default=None)
    parser.add_argument(
        "--paper-root",
        type=Path,
        default=None,
        help="Root folder for canonical paper CSVs/tables. Defaults to results/paper_runs/<suite-id>.",
    )
    parser.add_argument(
        "--isolate-artifacts",
        action="store_true",
        help="Store JSON logs/checkpoints under <base>/<suite-id>/<config-name> even for a single config.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--show-env-warnings",
        action="store_true",
        help="Show verbose MiniWoB warnings such as actions on already-done instances.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.show_env_warnings:
        _suppress_known_env_warnings()
    config_paths = _resolve_config_paths(args)
    suite_id = args.suite_id or time.strftime("suite_%Y%m%d_%H%M%S")
    paper_root = args.paper_root or Path("results") / "paper_runs" / suite_id
    writer = PaperResultWriter(paper_root)
    writer.write_environment_info()
    device = torch.device(args.device)

    manifest = _initial_manifest(
        paper_root=paper_root,
        suite_id=suite_id,
        device=device,
        config_paths=config_paths,
        isolate_artifacts=len(config_paths) > 1 or args.isolate_artifacts,
        resume=args.resume or args.finalize_only,
    )
    noise_config_filter = set(args.noise_only_configs or [])

    if args.finalize_only:
        _finalize_manifest_tables(
            manifest=manifest,
            writer=writer,
            paper_root=paper_root,
            timestamp_key="partial_finalized_at",
            skip_tables=args.skip_tables,
        )
        print(f"Paper results finalized under: {paper_root}")
        return

    try:
        completed_runs = _completed_run_lookup(manifest, skip_eval=args.skip_eval)
        for config_index, config_path in enumerate(config_paths):
            config = load_experiment_config(config_path)
            config_name = config_path.stem
            run_output_dir = config.output_dir
            run_checkpoint_dir = config.checkpoint_dir
            if len(config_paths) > 1 or args.isolate_artifacts:
                run_output_dir = run_output_dir / suite_id / config_name
                run_checkpoint_dir = run_checkpoint_dir / suite_id / config_name
            writer.copy_config(config_path, label=f"{config_index:02d}_{config_name}")
            print(f"=== Running config {config_name}: {config_path} ===")
            for seed in config.seeds:
                for task_id in config.tasks:
                    max_steps = config.max_steps.get(
                        task_id, DEFAULT_MAX_STEPS.get(task_id, 10)
                    )
                    for method in config.methods:
                        run_id = make_run_id(
                            suite_id=suite_id,
                            config_name=config_name,
                            task_id=task_id,
                            algorithm=method,
                            seed=seed,
                        )
                        run_key = (config_name, task_id, method, int(seed))
                        if args.resume and run_key in completed_runs:
                            print(
                                f"Skipping completed run: {task_id} {method} seed={seed}"
                            )
                            continue
                        if method == "random":
                            eval_seed = config.eval_seed_base + seed * 1000
                            output = (
                                run_output_dir
                                / method
                                / f"{task_slug(task_id)}_seed{seed}_eval.jsonl"
                            )
                            results = run_random_task(
                                task_id,
                                episodes=config.eval_episodes,
                                base_seed=eval_seed,
                                max_steps=max_steps,
                                render_mode=config.render_mode,
                                output_path=output,
                                paper_writer=writer,
                                run_id=run_id,
                                config_name=config_name,
                                seed_label=seed,
                                evaluation_condition="eval",
                            )
                            summary = summarize(results)
                            print(task_id, method, seed, summary)
                            manifest["runs"].append(
                                {
                                    "run_id": run_id,
                                    "config_name": config_name,
                                    "task_id": task_id,
                                    "method": method,
                                    "seed": seed,
                                    "output_dir": str(run_output_dir),
                                    "checkpoint_dir": str(run_checkpoint_dir),
                                    "summary": summary,
                                }
                            )
                            completed_runs[run_key] = manifest["runs"][-1]
                            writer.write_manifest(manifest)
                            continue

                        resume_from = None
                        recovery_path = _recovery_checkpoint_path(
                            checkpoint_dir=run_checkpoint_dir,
                            method=method,
                            task_id=task_id,
                            seed=seed,
                        )
                        if args.resume and recovery_path.exists():
                            resume_from = recovery_path
                            print(f"Resuming from recovery checkpoint: {resume_from}")
                        elif args.resume and writer.has_run_rows(run_id):
                            removed = writer.prune_run_rows(run_id)
                            print(
                                "Archived stale partial rows before restart: "
                                f"{task_id} {method} seed={seed} {removed}"
                            )

                        checkpoint_interval = (
                            args.checkpoint_interval
                            if args.checkpoint_interval is not None
                            else config.checkpoint_interval or config.eval_interval
                        )
                        train_result = train_task(
                            task_id=task_id,
                            method=method,
                            seed=seed,
                            train_interactions=config.train_interactions,
                            max_steps=max_steps,
                            render_mode=config.render_mode,
                            dqn_config=config.dqn,
                            model_config=config.model,
                            output_dir=run_output_dir,
                            checkpoint_dir=run_checkpoint_dir,
                            device=device,
                            paper_writer=writer,
                            run_id=run_id,
                            config_name=config_name,
                            eval_interval=config.eval_interval,
                            checkpoint_eval_episodes=config.checkpoint_eval_episodes,
                            eval_seed_base=config.eval_seed_base,
                            checkpoint_interval=checkpoint_interval,
                            resume_from=resume_from,
                        )
                        print(train_result)
                        run_record = {
                            "run_id": run_id,
                            "config_name": config_name,
                            "task_id": task_id,
                            "method": method,
                            "seed": seed,
                            "output_dir": str(run_output_dir),
                            "checkpoint_dir": str(run_checkpoint_dir),
                            "train_result": train_result.__dict__,
                        }
                        if not args.skip_eval:
                            eval_result = evaluate_checkpoint(
                                checkpoint_path=Path(train_result.checkpoint_path),
                                episodes=config.eval_episodes,
                                max_steps=max_steps,
                                render_mode=config.render_mode,
                                output_dir=run_output_dir,
                                device=device,
                                eval_seed=config.eval_seed_base + seed * 1000,
                                paper_writer=writer,
                                run_id=run_id,
                                config_name=config_name,
                            )
                            print(eval_result)
                            run_record["eval_result"] = eval_result.__dict__
                        if (
                            args.run_noise_eval
                            and method in {"vqqn_dqn", "residual_vqqn_dqn"}
                            and (
                                not noise_config_filter
                                or config_name in noise_config_filter
                            )
                        ):
                            noise_records = []
                            for condition, overrides in NOISE_CONDITIONS.items():
                                noise_result = evaluate_checkpoint(
                                    checkpoint_path=Path(train_result.checkpoint_path),
                                    episodes=config.eval_episodes,
                                    max_steps=max_steps,
                                    render_mode=config.render_mode,
                                    output_dir=run_output_dir / "noise",
                                    device=device,
                                    eval_seed=200000 + seed * 1000,
                                    model_overrides=overrides,
                                    label=f"noise_{condition}",
                                    paper_writer=writer,
                                    run_id=f"{run_id}_noise_{condition}",
                                    config_name=config_name,
                                )
                                print(condition, noise_result)
                                noise_records.append(
                                    {"condition": condition, **noise_result.__dict__}
                                )
                            run_record["noise_eval"] = noise_records
                        manifest["runs"].append(run_record)
                        completed_runs[run_key] = run_record
                        writer.write_manifest(manifest)
    except BaseException as exc:
        manifest["interrupted_at" if isinstance(exc, KeyboardInterrupt) else "failed_at"] = (
            time.strftime("%Y-%m-%d %H:%M:%S")
        )
        manifest["failure_type"] = type(exc).__name__
        manifest["failure_message"] = str(exc)
        if not args.no_partial_tables:
            _finalize_manifest_tables(
                manifest=manifest,
                writer=writer,
                paper_root=paper_root,
                timestamp_key="partial_finalized_at",
                skip_tables=args.skip_tables,
            )
        else:
            writer.write_manifest(manifest)
        raise

    manifest["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if "failed_at" in manifest:
        manifest.pop("failed_at", None)
        manifest.pop("failure_type", None)
        manifest.pop("failure_message", None)
    if not args.skip_tables:
        manifest["tables"] = {
            name: str(path) for name, path in build_paper_tables(paper_root).items()
        }
    writer.write_manifest(manifest)
    print(f"Paper results saved under: {paper_root}")


def _resolve_config_paths(args: argparse.Namespace) -> list[Path]:
    if args.configs:
        return args.configs
    if args.config:
        return [args.config]
    return [Path("configs/base.yaml")]


def _initial_manifest(
    *,
    paper_root: Path,
    suite_id: str,
    device: torch.device,
    config_paths: list[Path],
    isolate_artifacts: bool,
    resume: bool,
) -> dict[str, Any]:
    manifest_path = paper_root / "manifest.json"
    if resume and manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
        manifest.setdefault("runs", [])
        manifest["suite_id"] = suite_id
        manifest["paper_root"] = str(paper_root)
        manifest["device"] = str(device)
        manifest["config_paths"] = [str(path) for path in config_paths]
        manifest["artifact_isolation"] = isolate_artifacts
        manifest.setdefault("resume_events", []).append(
            {"resumed_at": time.strftime("%Y-%m-%d %H:%M:%S")}
        )
        return manifest
    return {
        "suite_id": suite_id,
        "paper_root": str(paper_root),
        "device": str(device),
        "config_paths": [str(path) for path in config_paths],
        "artifact_isolation": isolate_artifacts,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "runs": [],
    }


def _completed_run_lookup(
    manifest: dict[str, Any],
    *,
    skip_eval: bool,
) -> dict[tuple[str, str, str, int], dict[str, Any]]:
    completed: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for record in manifest.get("runs", []):
        if not _record_is_complete(record, skip_eval=skip_eval):
            continue
        completed[
            (
                str(record.get("config_name", "")),
                str(record.get("task_id", "")),
                str(record.get("method", "")),
                int(record.get("seed", 0)),
            )
        ] = record
    return completed


def _record_is_complete(record: dict[str, Any], *, skip_eval: bool) -> bool:
    if record.get("method") == "random":
        return bool(record.get("summary"))
    train_result = record.get("train_result") or {}
    if not train_result:
        return False
    checkpoint = train_result.get("checkpoint_path")
    if checkpoint and not Path(checkpoint).exists():
        return False
    if skip_eval:
        return True
    return bool(record.get("eval_result"))


def _recovery_checkpoint_path(
    *,
    checkpoint_dir: Path,
    method: str,
    task_id: str,
    seed: int,
) -> Path:
    return checkpoint_dir / method / f"{task_slug(task_id)}_seed{seed}_latest.pt"


def _finalize_manifest_tables(
    *,
    manifest: dict[str, Any],
    writer: PaperResultWriter,
    paper_root: Path,
    timestamp_key: str,
    skip_tables: bool,
) -> None:
    manifest[timestamp_key] = time.strftime("%Y-%m-%d %H:%M:%S")
    if not skip_tables:
        manifest["tables"] = {
            name: str(path) for name, path in build_paper_tables(paper_root).items()
        }
    writer.write_manifest(manifest)


def _suppress_known_env_warnings() -> None:
    class _MiniwobDoneFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            return "which is already done" not in record.getMessage()

    warning_filter = _MiniwobDoneFilter()
    root = logging.getLogger()
    root.addFilter(warning_filter)
    for handler in root.handlers:
        handler.addFilter(warning_filter)


if __name__ == "__main__":
    main()
