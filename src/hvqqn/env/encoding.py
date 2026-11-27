from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from hvqqn.env.candidate_actions import CandidateAction
from hvqqn.env.grounding import MATCH_FEATURE_DIM, element_text, match_features
from miniwob.action import ActionTypes


NODE_FEATURE_DIM = 80
ACTION_FEATURE_DIM = 64
AUX_FEATURE_DIM = 48

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


@dataclass(frozen=True)
class EncodedState:
    node_features: torch.Tensor
    edge_index: torch.Tensor
    aux_features: torch.Tensor
    action_features: torch.Tensor
    action_node_indices: torch.Tensor


def encode_state(
    observation: dict[str, Any],
    candidates: list[CandidateAction],
    *,
    device: torch.device | str = "cpu",
) -> EncodedState:
    elements = tuple(observation.get("dom_elements", ()))
    depths = _compute_depths(elements)
    children = _children_by_parent(elements)
    ref_to_idx = {
        _int(element.get("ref")): idx
        for idx, element in enumerate(elements)
        if _int(element.get("ref")) > 0
    }
    by_ref = {_int(element.get("ref")): element for element in elements}
    sibling_positions = _sibling_positions(children)
    node_features = [
        _encode_node(element, depths, children, by_ref, sibling_positions)
        for element in elements
    ]
    if not node_features:
        node_features = [np.zeros(NODE_FEATURE_DIM, dtype=np.float32)]
    edge_index = _edge_index(elements)
    action_features = [
        _encode_candidate(candidate, observation, by_ref, children, sibling_positions)
        for candidate in candidates
    ]
    action_node_indices = [
        ref_to_idx.get(candidate.ref, 0)
        for candidate in candidates
    ]
    if action_features:
        action_array = np.stack(action_features).astype(np.float32)
    else:
        action_array = np.zeros((0, ACTION_FEATURE_DIM), dtype=np.float32)
    return EncodedState(
        node_features=torch.tensor(
            np.stack(node_features).astype(np.float32), device=device
        ),
        edge_index=torch.tensor(edge_index, dtype=torch.long, device=device),
        aux_features=torch.tensor(
            _encode_aux(observation).astype(np.float32), device=device
        ),
        action_features=torch.tensor(action_array, device=device),
        action_node_indices=torch.tensor(
            action_node_indices,
            dtype=torch.long,
            device=device,
        ),
    )


def _encode_aux(observation: dict[str, Any]) -> np.ndarray:
    utterance = str(observation.get("utterance", ""))
    fields = " ".join(f"{key} {value}" for key, value in observation.get("fields", ()))
    features = np.concatenate(
        [
            _hash_vector(utterance, 32),
            _hash_vector(fields, 16),
        ]
    )
    return _pad(features, AUX_FEATURE_DIM)


def _encode_node(
    element: dict[str, Any],
    depths: dict[int, int],
    children: dict[int, list[int]],
    by_ref: dict[int, dict[str, Any]],
    sibling_positions: dict[int, tuple[int, int]],
) -> np.ndarray:
    ref = _int(element.get("ref"))
    parent = _int(element.get("parent"))
    parent_element = by_ref.get(parent, {})
    left = _float(element.get("left"))
    top = _float(element.get("top"))
    width = _float(element.get("width"))
    height = _float(element.get("height"))
    flags = _flags(element.get("flags", ()))
    sibling_index, sibling_count = sibling_positions.get(ref, (0, 1))
    child_count = len(children.get(ref, ()))
    text = str(element.get("text", ""))
    value = str(element.get("value", ""))
    attr_text = " ".join(
        str(element.get(key, ""))
        for key in ("id", "classes", "input_type", "type", "title", "placeholder")
        if str(element.get(key, ""))
    )
    geometry = np.array(
        [
            left / 800.0,
            top / 250.0,
            width / 800.0,
            height / 250.0,
            (width * height) / (800.0 * 250.0),
            depths.get(ref, 0) / 20.0,
            min(1.0, len(text) / 64.0),
            min(1.0, len(value) / 64.0),
        ],
        dtype=np.float32,
    )
    structure = np.array(
        [
            min(1.0, child_count / 20.0),
            min(1.0, sibling_index / 20.0),
            min(1.0, sibling_count / 20.0),
            1.0 if child_count == 0 else 0.0,
        ],
        dtype=np.float32,
    )
    features = np.concatenate(
        [
            _hash_vector(str(element.get("tag", "")), 12),
            _hash_vector(str(element.get("text", "")), 16),
            _hash_vector(str(element.get("value", "")), 8),
            _hash_vector(attr_text, 12),
            _hash_vector(element_text(parent_element), 8),
            geometry,
            structure,
            flags,
        ]
    )
    return _pad(features, NODE_FEATURE_DIM)


def _encode_candidate(
    candidate: CandidateAction,
    observation: dict[str, Any],
    by_ref: dict[int, dict[str, Any]],
    children: dict[int, list[int]],
    sibling_positions: dict[int, tuple[int, int]],
) -> np.ndarray:
    action_type = np.zeros(2, dtype=np.float32)
    if candidate.action_type is ActionTypes.CLICK_ELEMENT:
        action_type[0] = 1.0
    elif candidate.action_type is ActionTypes.FOCUS_ELEMENT_AND_TYPE_FIELD:
        action_type[1] = 1.0
    element = by_ref.get(candidate.ref, {})
    parent = by_ref.get(_int(element.get("parent")), {})
    sibling_index, sibling_count = sibling_positions.get(candidate.ref, (0, 1))
    child_count = len(children.get(candidate.ref, ()))
    text = " ".join(
        part
        for part in [
            candidate.text,
            candidate.value,
            candidate.field_key or "",
            candidate.field_value or "",
        ]
        if part
    )
    geometry = np.array(
        [
            candidate.left / 800.0,
            candidate.top / 250.0,
            candidate.width / 800.0,
            candidate.height / 250.0,
            (candidate.width * candidate.height) / (800.0 * 250.0),
            candidate.depth / 20.0,
            -1.0 if candidate.field_index is None else candidate.field_index / 10.0,
        ],
        dtype=np.float32,
    )
    structure = np.array(
        [
            min(1.0, child_count / 20.0),
            min(1.0, sibling_index / 20.0),
            min(1.0, sibling_count / 20.0),
            1.0 if child_count == 0 else 0.0,
            min(1.0, len(candidate.text) / 64.0),
            min(1.0, len(candidate.value or candidate.field_value or "") / 64.0),
        ],
        dtype=np.float32,
    )
    matches = np.array(
        match_features(observation, candidate, element),
        dtype=np.float32,
    )
    if len(matches) != MATCH_FEATURE_DIM:
        matches = _pad(matches, MATCH_FEATURE_DIM)
    features = np.concatenate(
        [
            action_type,
            _hash_vector(candidate.tag, 8),
            _hash_vector(text, 12),
            _hash_vector(element_text(parent), 8),
            geometry,
            structure,
            matches,
        ]
    )
    return _pad(features, ACTION_FEATURE_DIM)


def _edge_index(elements: tuple[dict[str, Any], ...]) -> np.ndarray:
    refs = {_int(element.get("ref")) for element in elements if _int(element.get("ref")) > 0}
    edges: list[tuple[int, int]] = []
    ref_to_idx = {
        _int(element.get("ref")): idx
        for idx, element in enumerate(elements)
        if _int(element.get("ref")) > 0
    }
    children_by_parent: dict[int, list[int]] = {}
    for element in elements:
        ref = _int(element.get("ref"))
        parent = _int(element.get("parent"))
        if ref <= 0:
            continue
        if parent in refs:
            edges.append((ref_to_idx[parent], ref_to_idx[ref]))
            edges.append((ref_to_idx[ref], ref_to_idx[parent]))
        children_by_parent.setdefault(parent, []).append(ref)

    for children in children_by_parent.values():
        children = [child for child in children if child in ref_to_idx]
        for left, right in zip(children, children[1:]):
            edges.append((ref_to_idx[left], ref_to_idx[right]))
            edges.append((ref_to_idx[right], ref_to_idx[left]))

    if not edges:
        return np.zeros((2, 0), dtype=np.int64)
    return np.array(edges, dtype=np.int64).T


def _compute_depths(elements: tuple[dict[str, Any], ...]) -> dict[int, int]:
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


def _children_by_parent(elements: tuple[dict[str, Any], ...]) -> dict[int, list[int]]:
    children: dict[int, list[int]] = {}
    for element in elements:
        ref = _int(element.get("ref"))
        parent = _int(element.get("parent"))
        if ref > 0:
            children.setdefault(parent, []).append(ref)
    return children


def _sibling_positions(children: dict[int, list[int]]) -> dict[int, tuple[int, int]]:
    positions: dict[int, tuple[int, int]] = {}
    for siblings in children.values():
        count = max(1, len(siblings))
        for idx, ref in enumerate(siblings):
            positions[ref] = (idx, count)
    return positions


def _hash_vector(text: str, dim: int) -> np.ndarray:
    vector = np.zeros(dim, dtype=np.float32)
    tokens = _TOKEN_RE.findall(text.lower()) or ([text.lower()] if text else [])
    for token in tokens:
        digest = hashlib.md5(token.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "little") % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[bucket] += sign
    norm = math.sqrt(float(np.dot(vector, vector)))
    if norm > 0:
        vector /= norm
    return vector


def _pad(features: np.ndarray, dim: int) -> np.ndarray:
    if len(features) == dim:
        return features.astype(np.float32)
    if len(features) > dim:
        return features[:dim].astype(np.float32)
    padded = np.zeros(dim, dtype=np.float32)
    padded[: len(features)] = features.astype(np.float32)
    return padded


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


def _flags(value: Any) -> np.ndarray:
    if value is None:
        return np.zeros(4, dtype=np.float32)
    if hasattr(value, "tolist"):
        value = value.tolist()
    flags = np.zeros(4, dtype=np.float32)
    for idx, item in enumerate(value[:4]):
        flags[idx] = float(item)
    return flags
