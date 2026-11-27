"""Instruction-action matching features (v2).

Identical to ``hvqqn.env.grounding.match_features`` except for the v1.0 flags bug:
v1.0 computed ``selected_or_tampered = max(flags)`` over all four MiniWoB flags
``[focused, tampered, targeted, is_leaf]``, so the feature fired for every leaf node
and also read ``targeted`` (a demonstration-recording flag). v2 uses only
``focused`` and ``tampered``.
"""
from __future__ import annotations

from typing import Any

from hvqqn.env.grounding import (
    BUTTON_TAGS,
    CHECKBOX_TAGS,
    EDITABLE_TAGS,
    MATCH_FEATURE_DIM,
    OPTION_TAGS,
    SUBMIT_TOKENS,
    candidate_text,
    field_key_tokens,
    field_value_tokens,
    field_values,
    jaccard,
    normalized_text,
    observation_tokens,
    token_overlap,
    tokens,
)

FLAG_FOCUSED = 0
FLAG_TAMPERED = 1
FLAG_TARGETED = 2  # recorded-demonstration flag; never used as an input feature
FLAG_IS_LEAF = 3

__all__ = ["MATCH_FEATURE_DIM", "match_features", "element_flags"]


def element_flags(element: dict[str, Any] | None) -> tuple[float, float, float]:
    """Return (focused, tampered, is_leaf); the ``targeted`` flag is dropped."""
    if not element:
        return 0.0, 0.0, 0.0
    value = element.get("flags", ())
    if hasattr(value, "tolist"):
        value = value.tolist()
    value = list(value) + [0, 0, 0, 0]
    return float(value[FLAG_FOCUSED]), float(value[FLAG_TAMPERED]), float(value[FLAG_IS_LEAF])


def match_features(
    observation: dict[str, Any],
    candidate: Any,
    element: dict[str, Any] | None = None,
) -> list[float]:
    instruction_norm = normalized_text(str(observation.get("utterance", "")))
    instruction_tokens = observation_tokens(observation)
    key_tokens = field_key_tokens(observation)
    value_tokens = field_value_tokens(observation)
    values = set(field_values(observation))

    cand_text = normalized_text(getattr(candidate, "text", ""))
    cand_value = normalized_text(getattr(candidate, "value", ""))
    cand_field_key = normalized_text(getattr(candidate, "field_key", "") or "")
    cand_field_value = normalized_text(getattr(candidate, "field_value", "") or "")
    cand_tokens = tokens(normalized_text(candidate_text(candidate)))
    tag = str(getattr(candidate, "tag", "")).lower()
    focused, tampered, _ = element_flags(element)

    return [
        float(bool(cand_text and cand_text in values)),
        float(bool(cand_text and cand_text in instruction_norm)),
        token_overlap(instruction_tokens, cand_tokens),
        jaccard(instruction_tokens, cand_tokens),
        float(bool(cand_value and cand_value in values)),
        token_overlap(key_tokens, cand_tokens | tokens(cand_field_key)),
        token_overlap(value_tokens, cand_tokens),
        float(tag in EDITABLE_TAGS),
        float(bool(cand_tokens & SUBMIT_TOKENS) or tag == "input_submit"),
        float(tag in BUTTON_TAGS),
        float(tag in OPTION_TAGS),
        float(tag in CHECKBOX_TAGS),
        float(max(focused, tampered) > 0.0),
        float(bool(cand_field_value and cand_field_value in values)),
        min(1.0, len(cand_text) / 32.0),
        min(1.0, len(cand_value or cand_field_value) / 32.0),
    ]
