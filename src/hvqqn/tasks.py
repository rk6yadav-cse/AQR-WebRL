from __future__ import annotations


FINAL_TASKS = (
    "miniwob/click-button-v1",
    "miniwob/click-checkboxes-v1",
    "miniwob/click-option-v1",
    "miniwob/choose-list-v1",
    "miniwob/enter-text-v1",
    "miniwob/use-autocomplete-nodelay-v1",
    "miniwob/click-menu-2-v1",
    "miniwob/form-sequence-v1",
)

DEVELOPMENT_TASKS = (
    "miniwob/click-button-v1",
    "miniwob/click-checkboxes-v1",
    "miniwob/enter-text-v1",
    "miniwob/choose-list-v1",
)

DEFAULT_MAX_STEPS = {
    "miniwob/click-button-v1": 8,
    "miniwob/click-checkboxes-v1": 10,
    "miniwob/click-option-v1": 10,
    "miniwob/choose-list-v1": 10,
    "miniwob/enter-text-v1": 12,
    "miniwob/use-autocomplete-nodelay-v1": 12,
    "miniwob/click-menu-2-v1": 20,
    "miniwob/form-sequence-v1": 20,
}


def task_slug(task_id: str) -> str:
    return task_id.replace("miniwob/", "").replace("/", "_").replace("-", "_")
