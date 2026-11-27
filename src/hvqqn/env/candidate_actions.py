from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from miniwob.action import ActionTypes

from hvqqn.env.grounding import (
    CHECKBOX_TAGS,
    EDITABLE_TAGS,
    OPTION_TAGS,
    BUTTON_TAGS,
    element_text,
    instruction_overlap_for_element,
    tokens,
)


Observation = dict[str, Any]
DomElement = dict[str, Any]

STRONG_CLICKABLE_TAGS = {
    "a",
    "button",
    "label",
    "option",
    "select",
    "input_button",
    "input_checkbox",
    "input_radio",
    "input_reset",
    "input_submit",
}

GENERIC_CLICKABLE_TAGS = {"div", "span", "li", "td"}

NON_CLICKABLE_TAGS = {
    "body",
    "html",
    "script",
    "style",
    "t",
}

NON_TEXT_INPUT_TAGS = {
    "input_button",
    "input_checkbox",
    "input_hidden",
    "input_radio",
    "input_reset",
    "input_submit",
}


@dataclass(frozen=True)
class CandidateAction:
    """A DOM-grounded MiniWoB candidate action."""

    action_type: ActionTypes
    ref: int
    tag: str
    text: str
    value: str
    left: float
    top: float
    width: float
    height: float
    depth: int
    field_index: int | None = None
    field_key: str | None = None
    field_value: str | None = None

    def to_env_action(self, env):
        """Convert the candidate to a MiniWoB action object for env.step."""
        if self.action_type is ActionTypes.CLICK_ELEMENT:
            return env.unwrapped.create_action(self.action_type, ref=self.ref)
        if self.action_type is ActionTypes.FOCUS_ELEMENT_AND_TYPE_FIELD:
            if self.field_index is None:
                raise ValueError("Typing candidates require a field_index.")
            return env.unwrapped.create_action(
                self.action_type,
                ref=self.ref,
                field=self.field_index,
            )
        raise ValueError(f"Unsupported candidate action type: {self.action_type}")

    def to_record(self) -> dict[str, Any]:
        """Return a JSON-serializable record for logging and audits."""
        return {
            "action_type": self.action_type.value,
            "ref": self.ref,
            "tag": self.tag,
            "text": self.text,
            "value": self.value,
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
            "depth": self.depth,
            "field_index": self.field_index,
            "field_key": self.field_key,
            "field_value": self.field_value,
        }


def generate_candidates(observation: Observation) -> list[CandidateAction]:
    """Generate all DOM-grounded click and focus-type candidates for a state."""
    elements = tuple(observation.get("dom_elements", ()))
    fields = tuple(observation.get("fields", ()))
    depths = _compute_depths(elements)
    children = _children_by_parent(elements)
    by_ref = {_int(element.get("ref")): element for element in elements}

    candidates: list[CandidateAction] = []
    for element in elements:
        if not _is_visible_positive_ref(element):
            continue
        if _is_clickable(observation, element, children, by_ref):
            candidates.append(
                _candidate(
                    ActionTypes.CLICK_ELEMENT,
                    element,
                    depths,
                )
            )
        if fields and _is_editable(element):
            for field_index, (field_key, field_value) in enumerate(fields):
                candidates.append(
                    _candidate(
                        ActionTypes.FOCUS_ELEMENT_AND_TYPE_FIELD,
                        element,
                        depths,
                        field_index=field_index,
                        field_key=str(field_key),
                        field_value=str(field_value),
                    )
                )
    return candidates


def observation_signature(observation: Observation) -> tuple[Any, ...]:
    """Build a compact signature for no-op detection in baseline audits."""
    rows = []
    for element in observation.get("dom_elements", ()):
        rows.append(
            (
                _int(element.get("ref")),
                _int(element.get("parent")),
                str(element.get("tag", "")),
                str(element.get("text", "")),
                str(element.get("value", "")),
                tuple(_iter_flags(element.get("flags", ()))),
            )
        )
    return tuple(rows)


def _candidate(
    action_type: ActionTypes,
    element: DomElement,
    depths: dict[int, int],
    *,
    field_index: int | None = None,
    field_key: str | None = None,
    field_value: str | None = None,
) -> CandidateAction:
    ref = _int(element.get("ref"))
    return CandidateAction(
        action_type=action_type,
        ref=ref,
        tag=str(element.get("tag", "")),
        text=str(element.get("text", "")),
        value=str(element.get("value", "")),
        left=_float(element.get("left")),
        top=_float(element.get("top")),
        width=_float(element.get("width")),
        height=_float(element.get("height")),
        depth=depths.get(ref, 0),
        field_index=field_index,
        field_key=field_key,
        field_value=field_value,
    )


def _is_visible_positive_ref(element: DomElement) -> bool:
    return (
        _int(element.get("ref")) > 0
        and _float(element.get("width")) > 0.0
        and _float(element.get("height")) > 0.0
    )


def _is_clickable(
    observation: Observation,
    element: DomElement,
    children: dict[int, list[int]],
    by_ref: dict[int, DomElement],
) -> bool:
    tag = str(element.get("tag", ""))
    if tag in NON_CLICKABLE_TAGS:
        return False
    if tag in STRONG_CLICKABLE_TAGS | BUTTON_TAGS | OPTION_TAGS | CHECKBOX_TAGS:
        return True
    if _is_editable(element):
        return True
    if tag.startswith("input_") and tag not in {"input_hidden"}:
        return True
    if tag not in GENERIC_CLICKABLE_TAGS:
        return False

    visible_text = bool(str(element.get("text", "")).strip())
    overlap = instruction_overlap_for_element(observation, element)
    leaf = not children.get(_int(element.get("ref")))
    parent = by_ref.get(_int(element.get("parent")), {})
    listish = _is_listish(element) or _is_listish(parent)
    return bool(visible_text and (leaf or overlap > 0.0 or listish))


def _is_editable(element: DomElement) -> bool:
    tag = str(element.get("tag", ""))
    if tag in NON_TEXT_INPUT_TAGS:
        return False
    return tag in EDITABLE_TAGS or (
        tag.startswith("input_") and tag not in NON_TEXT_INPUT_TAGS
    )


def _compute_depths(elements: Iterable[DomElement]) -> dict[int, int]:
    parents = {
        _int(element.get("ref")): _int(element.get("parent"))
        for element in elements
        if _int(element.get("ref")) > 0
    }
    depths: dict[int, int] = {}

    def depth(ref: int, seen: set[int]) -> int:
        if ref in depths:
            return depths[ref]
        parent = parents.get(ref, 0)
        if parent <= 0 or parent in seen:
            depths[ref] = 0
        else:
            depths[ref] = 1 + depth(parent, seen | {ref})
        return depths[ref]

    for ref in parents:
        depth(ref, set())
    return depths


def _children_by_parent(elements: Iterable[DomElement]) -> dict[int, list[int]]:
    children: dict[int, list[int]] = {}
    for element in elements:
        ref = _int(element.get("ref"))
        parent = _int(element.get("parent"))
        if ref > 0:
            children.setdefault(parent, []).append(ref)
    return children


def _is_listish(element: DomElement) -> bool:
    tag = str(element.get("tag", "")).lower()
    text = element_text(element).lower()
    class_tokens = tokens(str(element.get("classes", "")))
    id_tokens = tokens(str(element.get("id", "")))
    list_tokens = {
        "autocomplete",
        "dropdown",
        "list",
        "menu",
        "option",
        "result",
        "select",
        "suggestion",
    }
    return (
        tag in {"li", "option", "select"}
        or bool((class_tokens | id_tokens) & list_tokens)
        or any(token in text for token in list_tokens)
    )


def _float(value: Any) -> float:
    if value is None:
        return 0.0
    if hasattr(value, "item"):
        return float(value.item())
    if isinstance(value, (list, tuple)) and value:
        return _float(value[0])
    return float(value)


def _int(value: Any) -> int:
    if value is None:
        return 0
    if hasattr(value, "item"):
        return int(value.item())
    return int(value)


def _iter_flags(value: Any):
    if hasattr(value, "tolist"):
        value = value.tolist()
    for item in value:
        yield int(item)
