"""Frozen AQR-WebRL task suites.

Task IDs are fixed before the primary study starts (plan section 3). Every task below
exists in the installed MiniWoB++ checkout; run the grounding audit
(``python -m aqr_webrl.audit``) before freezing a suite for a final study.
"""
from __future__ import annotations

import zlib

# Plan section 3, "Suggested MiniWoB++ task design": one task per family. The plan's
# form-sequence (slider drag) and click-scroll-list (Ctrl-click multi-select) need actions
# outside the declared CLICK_ELEMENT / FOCUS_ELEMENT_AND_TYPE_FIELD space; the pre-study
# grounding audit (docs/aqr_task_selection.md) replaced them with same-purpose tasks.
MAIN_TASKS = (
    "miniwob/click-button-v1",  # basic interaction / grounding correctness
    "miniwob/enter-text-v1",  # text entry / action-value learning
    "miniwob/click-button-sequence-v1",  # multi-step clicking
    "miniwob/form-sequence-2-v1",  # form completion / action dependencies
    "miniwob/click-checkboxes-v1",  # multiple valid candidates
    "miniwob/click-option-v1",  # option (radio) selection
    "miniwob/navigate-tree-v1",  # hierarchical DOM complexity (replaces click-scroll-list)
    "miniwob/click-link-v1",  # navigation / semantic grounding
)

# Held-out tasks from families absent from MAIN_TASKS (used for RQ4 zero-shot transfer).
# choose-list (options invisible in a closed <select>) and click-dialog (one candidate,
# random = 100%) failed the audit and were replaced before any model was trained.
HELDOUT_TASKS = (
    "miniwob/click-tab-2-v1",  # tabbed navigation
    "miniwob/use-autocomplete-nodelay-v1",  # dynamic suggestions
    "miniwob/login-user-v1",  # multi-field semantic text entry
    "miniwob/click-dialog-2-v1",  # dialog interaction
)

# Audited and rejected under the declared action space (kept for documentation).
UNSUPPORTED_TASKS = {
    "miniwob/form-sequence-v1": "slider drag required",
    "miniwob/click-scroll-list-v1": "Ctrl-click multi-select required",
    "miniwob/choose-list-v1": "options of a closed <select> are not in the DOM observation",
    "miniwob/click-dialog-v1": "single candidate, random policy succeeds 100%",
    "miniwob/click-collapsible-2-v1": "no visible candidates at reset",
    "miniwob/click-menu-2-v1": "hover-opened menu; single candidate",
    "miniwob/use-spinner-v1": "no success by rule or random agents",
    "miniwob/click-checkboxes-soft-v1": "no success by rule or random agents",
}

# Development tasks for the decisive Stage-2 experiment and hyperparameter tuning.
DECISIVE_TASKS = (
    "miniwob/click-button-v1",
    "miniwob/enter-text-v1",
    "miniwob/click-checkboxes-v1",
)

DEFAULT_MAX_STEPS = {
    "miniwob/click-button-v1": 8,
    "miniwob/enter-text-v1": 12,
    "miniwob/click-button-sequence-v1": 10,
    "miniwob/form-sequence-v1": 20,
    "miniwob/click-checkboxes-v1": 10,
    "miniwob/click-option-v1": 10,
    "miniwob/click-scroll-list-v1": 12,
    "miniwob/click-link-v1": 8,
    "miniwob/choose-list-v1": 10,
    "miniwob/use-autocomplete-nodelay-v1": 12,
    "miniwob/login-user-v1": 12,
    "miniwob/click-dialog-v1": 8,
    "miniwob/click-menu-2-v1": 20,
    "miniwob/form-sequence-2-v1": 12,
    "miniwob/navigate-tree-v1": 12,
    "miniwob/click-tab-2-v1": 10,
    "miniwob/click-dialog-2-v1": 8,
    "miniwob/enter-password-v1": 12,
}

# Disjoint seed ranges keep training, validation (learning curves), test (final
# evaluation) and tuning instances from ever overlapping. Evaluation instances are
# shared by every method and training seed, so comparisons are paired.
TRAIN_SEED_BASE = 1_000_000
VALIDATION_SEED_BASE = 20_000_000
TEST_SEED_BASE = 30_000_000
TUNING_TEST_SEED_BASE = 40_000_000
AUDIT_SEED_BASE = 50_000_000


def task_slug(task_id: str) -> str:
    return task_id.replace("miniwob/", "").replace("/", "_").replace("-", "_")


def task_offset(task_id: str) -> int:
    """Stable per-task offset so instance seeds never depend on suite composition."""
    return (zlib.crc32(task_id.encode("utf-8")) % 1000) * 10_000


def train_instance_seed(seed: int, episode: int) -> int:
    return TRAIN_SEED_BASE + seed * 100_000 + episode


def eval_instance_seed(base: int, task_id: str, episode: int) -> int:
    return base + task_offset(task_id) + episode


def max_steps_for(task_id: str, overrides: dict[str, int] | None = None) -> int:
    if overrides and task_id in overrides:
        return int(overrides[task_id])
    return int(DEFAULT_MAX_STEPS.get(task_id, 10))
