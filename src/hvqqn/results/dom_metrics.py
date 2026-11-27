from __future__ import annotations

import hashlib
import json
from typing import Any


def dom_state_hash(observation: dict[str, Any]) -> str:
    """Hash a normalized DOM state for exploration and no-op metrics."""
    normalized = []
    for element in observation.get("dom_elements", ()):
        normalized.append(
            {
                "ref": _int(element.get("ref")),
                "parent": _int(element.get("parent")),
                "tag": str(element.get("tag", "")),
                "text": str(element.get("text", "")),
                "value": str(element.get("value", "")),
                "flags": _flags(element.get("flags", ())),
            }
        )
    payload = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def state_revisit_ratio(state_hashes: list[str]) -> float:
    if not state_hashes:
        return 0.0
    unique = len(set(state_hashes))
    return (len(state_hashes) - unique) / len(state_hashes)


def _int(value: Any) -> int:
    if value is None:
        return 0
    if hasattr(value, "item"):
        return int(value.item())
    return int(value)


def _flags(value: Any) -> list[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    return [int(item) for item in value]
