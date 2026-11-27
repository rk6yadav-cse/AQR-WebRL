"""Quarantine corrupted VQ-WebRL 1.0 recovery checkpoints before a resumed run.

v1.0 writes ``*_latest.pt`` in place (not atomically), and on Ctrl+C it pickles the whole
replay buffer (up to ~2.4 GB). If that save is interrupted, a truncated file remains and
``--resume`` crashes with "PytorchStreamReader failed locating file data.pkl". A valid
torch checkpoint is a zip archive containing ``<name>/data.pkl``; files without it are
moved (never deleted) to ``checkpoints/quarantine/<timestamp>/`` so the run restarts
cleanly from scratch.
"""
from __future__ import annotations

import argparse
import shutil
import time
import zipfile
from pathlib import Path


def is_valid_torch_checkpoint(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as archive:
            return any(name.endswith("/data.pkl") for name in archive.namelist())
    except (zipfile.BadZipFile, OSError):
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--quarantine-root", type=Path, default=Path("checkpoints/quarantine"))
    args = parser.parse_args()
    if not args.root.exists():
        print(f"No checkpoints under {args.root}; nothing to check.")
        return
    target = args.quarantine_root / time.strftime("%Y%m%d_%H%M%S")
    moved = 0
    for path in sorted(args.root.rglob("*_latest.pt")):
        if is_valid_torch_checkpoint(path):
            print(f"ok          {path} ({path.stat().st_size / 1e6:.1f} MB)")
            continue
        size = path.stat().st_size
        destination = target / path.relative_to(args.root.parent)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(destination))
        moved += 1
        print(f"CORRUPTED   {path} ({size} bytes) -> {destination}")
    print(f"{moved} corrupted recovery checkpoint(s) quarantined." if moved else "All recovery checkpoints are valid.")


if __name__ == "__main__":
    main()
