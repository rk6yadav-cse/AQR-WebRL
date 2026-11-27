from __future__ import annotations

import re
from typing import Any


TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
MATCH_FEATURE_DIM = 16

SUBMIT_TOKENS = {"submit", "ok", "done", "go", "search", "send", "next"}
BUTTON_TAGS = {"button", "input_button", "input_submit", "input_reset", "a"}
OPTION_TAGS = {"option", "select"}
CHECKBOX_TAGS = {"input_checkbox", "input_radio"}
EDITABLE_TAGS = {
    "input_email",
    "input_number",
    "input_password",
    "input_search",
    "input_tel",
    "input_text",
    "input_url",
    "textarea",
}


def tokens(text: str) -> set[str]:
    return set(TOKEN_RE.findall(str(text).lower()))


def normalized_text(text: str) -> str:
    return " ".join(TOKEN_RE.findall(str(text).lower()))


def observation_tokens(observation: dict[str, Any]) -> set[str]:
    utterance = str(observation.get("utterance", ""))
    field_text = " ".join(
        f"{key} {value}" for key, value in observation.get("fields", ())
    )
    return tokens(f"{utterance} {field_text}")


def field_key_tokens(observation: dict[str, Any]) -> set[str]:
    return tokens(" ".join(str(key) for key, _ in observation.get("fields", ())))


def field_value_tokens(observation: dict[str, Any]) -> set[str]:
    return tokens(" ".join(str(value) for _, value in observation.get("fields", ())))


def field_values(observation: dict[str, Any]) -> list[str]:
    return [normalized_text(str(value)) for _, value in observation.get("fields", ())]


def element_text(element: dict[str, Any]) -> str:
    parts = [
        element.get("text", ""),
        element.get("value", ""),
        element.get("id", ""),
        element.get("classes", ""),
        element.get("input_type", ""),
        element.get("type", ""),
        element.get("title", ""),
        element.get("aria_label", ""),
        element.get("placeholder", ""),
    ]
    return " ".join(str(part) for part in parts if str(part))


def candidate_text(candidate: Any) -> str:
    parts = [
        getattr(candidate, "text", ""),
        getattr(candidate, "value", ""),
        getattr(candidate, "tag", ""),
        getattr(candidate, "field_key", "") or "",
        getattr(candidate, "field_value", "") or "",
    ]
    return " ".join(str(part) for part in parts if str(part))


def token_overlap(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / max(1, len(right))


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 0.0
    return len(left & right) / max(1, len(left | right))


def instruction_overlap_for_element(
    observation: dict[str, Any], element: dict[str, Any]
) -> float:
    return token_overlap(observation_tokens(observation), tokens(element_text(element)))


def match_features(
    observation: dict[str, Any],
    candidate: Any,
    element: dict[str, Any] | None = None,
) -> list[float]:
    instruction = str(observation.get("utterance", ""))
    instruction_norm = normalized_text(instruction)
    instruction_tokens = observation_tokens(observation)
    key_tokens = field_key_tokens(observation)
    value_tokens = field_value_tokens(observation)
    values = set(field_values(observation))

    cand_text = normalized_text(getattr(candidate, "text", ""))
    cand_value = normalized_text(getattr(candidate, "value", ""))
    cand_field_key = normalized_text(getattr(candidate, "field_key", "") or "")
    cand_field_value = normalized_text(getattr(candidate, "field_value", "") or "")
    combined_text = normalized_text(candidate_text(candidate))
    cand_tokens = tokens(combined_text)
    tag = str(getattr(candidate, "tag", "")).lower()
    flags = _flags(element.get("flags", ())) if element else [0.0, 0.0, 0.0, 0.0]

    exact_text_match = float(bool(cand_text and cand_text in values))
    text_in_instruction = float(bool(cand_text and cand_text in instruction_norm))
    candidate_value_match = float(bool(cand_value and cand_value in values))
    field_value_overlap = token_overlap(value_tokens, cand_tokens)
    field_key_overlap = token_overlap(key_tokens, cand_tokens | tokens(cand_field_key))
    instruction_token_overlap = token_overlap(instruction_tokens, cand_tokens)
    jaccard_similarity = jaccard(instruction_tokens, cand_tokens)
    editable = float(tag in EDITABLE_TAGS)
    submit_like = float(bool(cand_tokens & SUBMIT_TOKENS) or tag == "input_submit")
    button_like = float(tag in BUTTON_TAGS)
    option_like = float(tag in OPTION_TAGS)
    checkbox_like = float(tag in CHECKBOX_TAGS)
    selected_or_tampered = float(max(flags) > 0.0)
    field_value_exact = float(bool(cand_field_value and cand_field_value in values))

    return [
        exact_text_match,
        text_in_instruction,
        instruction_token_overlap,
        jaccard_similarity,
        candidate_value_match,
        field_key_overlap,
        field_value_overlap,
        editable,
        submit_like,
        button_like,
        option_like,
        checkbox_like,
        selected_or_tampered,
        field_value_exact,
        min(1.0, len(cand_text) / 32.0),
        min(1.0, len(cand_value or cand_field_value) / 32.0),
    ]


def action_alignment_score(
    observation: dict[str, Any],
    candidate: Any,
    element: dict[str, Any] | None = None,
) -> float:
    features = match_features(observation, candidate, element)
    weighted = (
        1.5 * features[0]
        + 1.0 * features[1]
        + 1.0 * features[2]
        + 0.75 * features[3]
        + 1.25 * features[4]
        + 0.75 * features[5]
        + 1.25 * features[6]
        + 0.35 * features[7]
        + 0.35 * features[8]
        + 0.20 * features[9]
        + 0.20 * features[10]
        + 0.20 * features[11]
        + 1.0 * features[13]
    )
    return min(1.0, weighted / 3.0)


def _flags(value: Any) -> list[float]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not value:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(item) for item in list(value)[:4]]
