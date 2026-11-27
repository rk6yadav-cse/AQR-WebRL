"""Rebuild tables and figures for a suite: ``python -m aqr_webrl.tables --suite-root ...``."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from aqr_webrl.analysis.tables import build_tables
from aqr_webrl.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None, help="Defaults to the config copied into the suite.")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    config_path = args.config
    if config_path is None:
        manifest = args.suite_root / "suite.json"
        if manifest.exists():
            config_path = Path(json.loads(manifest.read_text(encoding="utf-8"))["config"])
    config = load_config(config_path) if config_path and config_path.exists() else None
    outputs = build_tables(args.suite_root, config, plots=not args.no_plots)
    for name, path in sorted(outputs.items()):
        print(f"{name:24s} {path}")


if __name__ == "__main__":
    main()
