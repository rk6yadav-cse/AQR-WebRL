"""Freeze VQ-WebRL 1.0 before the AQR-WebRL 2.0 upgrade (plan Stage 1).

Creates ``archive/vq_webrl_1.0/``:

- ``vq_webrl_1.0_source.zip``: the v1.0 package, configs, scripts, tests and plan docs.
- ``SHA256SUMS.txt``: hashes for every archived source file, every v1.0 result file
  and every final (non-recovery) checkpoint, so later tampering is detectable.
- ``FREEZE.json``: timestamp, file counts and the source-tree hash.

The v1.0 code in ``src/hvqqn`` is not modified by AQR-WebRL 2.0; this archive is an
extra safeguard because the folder is not under version control.
"""
from __future__ import annotations

import hashlib
import json
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "archive" / "vq_webrl_1.0"

SOURCE_ITEMS = [
    "src/hvqqn",
    "configs",
    "scripts",
    "tests",
    "README.md",
    "pyproject.toml",
    "requirements.txt",
    "requirements-lock.txt",
    "smoke_test.py",
    ".gitignore",
    "lead.txt",
    "upgrade 3.txt",
    "results save plan.txt",
    "weak points of research.txt",
    "Logs.txt",
    "AQR-WebRL 2.0 upgrade plan.pdf",
]
RESULT_DIRS = ["results/paper_runs", "results/paper_artifacts", "results/rule_based_sanity"]
EXCLUDED_PARTS = {"__pycache__", "aqr"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _iter_files(item: Path):
    if item.is_file():
        yield item
        return
    for path in sorted(item.rglob("*")):
        if path.is_file() and not (EXCLUDED_PARTS & set(path.relative_to(ROOT).parts)):
            yield path


def main() -> None:
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    zip_path = ARCHIVE / "vq_webrl_1.0_source.zip"
    if zip_path.exists():
        raise SystemExit(f"Refusing to overwrite an existing freeze: {zip_path}")

    source_files = [
        path
        for name in SOURCE_ITEMS
        if (ROOT / name).exists()
        for path in _iter_files(ROOT / name)
    ]
    lines: list[str] = []
    tree_digest = hashlib.sha256()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in source_files:
            rel = path.relative_to(ROOT).as_posix()
            archive.write(path, rel)
            file_hash = _sha256(path)
            lines.append(f"{file_hash}  {rel}")
            tree_digest.update(f"{rel}:{file_hash}\n".encode("utf-8"))

    result_count = 0
    for name in RESULT_DIRS:
        for path in _iter_files(ROOT / name) if (ROOT / name).exists() else ():
            lines.append(f"{_sha256(path)}  {path.relative_to(ROOT).as_posix()}")
            result_count += 1

    checkpoint_count = 0
    for path in sorted((ROOT / "checkpoints").rglob("*.pt")):
        if path.name.endswith("_latest.pt"):
            continue  # multi-GB recovery snapshots; not part of the frozen result set
        lines.append(f"{_sha256(path)}  {path.relative_to(ROOT).as_posix()}")
        checkpoint_count += 1

    (ARCHIVE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ARCHIVE / "FREEZE.json").write_text(
        json.dumps(
            {
                "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "source_tree_sha256": tree_digest.hexdigest(),
                "source_files": len(source_files),
                "result_files": result_count,
                "final_checkpoints": checkpoint_count,
                "note": "VQ-WebRL 1.0 snapshot taken before the AQR-WebRL 2.0 upgrade.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Frozen {len(source_files)} source files, {result_count} result files, "
          f"{checkpoint_count} checkpoints -> {ARCHIVE}")


if __name__ == "__main__":
    main()
