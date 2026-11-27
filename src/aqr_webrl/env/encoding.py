"""DOM-graph state encoding (v2) and batching of many states into one graph batch.

The features follow ``hvqqn.env.encoding`` so representations stay comparable with
VQ-WebRL 1.0, with two corrections:

- node flags are ``[focused, tampered, is_leaf]``; the demonstration-only ``targeted``
  flag is no longer an input;
- the instruction-action match features use the fixed ``aqr_webrl.env.grounding``.

``collate`` concatenates many encoded states into one disjoint-union graph so a whole
replay minibatch is scored in a single forward pass (v1.0 looped over transitions).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from miniwob.action import ActionTypes

from hvqqn.env.candidate_actions import CandidateAction
from hvqqn.env.encoding import (
    _children_by_parent,
    _compute_depths,
    _edge_index,
    _encode_aux,
    _float,
    _hash_vector,
    _int,
    _pad,
    _sibling_positions,
)
from hvqqn.env.grounding import element_text
from aqr_webrl.env.grounding import MATCH_FEATURE_DIM, element_flags, match_features

NODE_FEATURE_DIM = 80
ACTION_FEATURE_DIM = 64
AUX_FEATURE_DIM = 48
STATE_ACTION_DIM_RAW = NODE_FEATURE_DIM * 2 + AUX_FEATURE_DIM + ACTION_FEATURE_DIM


@dataclass(frozen=True)
class EncodedState:
    """CPU tensors describing one browser state and its candidate actions."""

    node_features: torch.Tensor  # (N, NODE_FEATURE_DIM)
    edge_index: torch.Tensor  # (2, E)
    aux_features: torch.Tensor  # (AUX_FEATURE_DIM,)
    action_features: torch.Tensor  # (A, ACTION_FEATURE_DIM)
    action_node_index: torch.Tensor  # (A,)

    @property
    def num_actions(self) -> int:
        return int(self.action_features.shape[0])


@dataclass(frozen=True)
class GraphBatch:
    """Disjoint union of G encoded states, ready for one forward pass."""

    node_features: torch.Tensor  # (N_total, F)
    edge_index: torch.Tensor  # (2, E_total)
    node_graph: torch.Tensor  # (N_total,)
    nodes_per_graph: torch.Tensor  # (G,)
    aux_features: torch.Tensor  # (G, AUX)
    action_features: torch.Tensor  # (M, ACTION)
    action_node: torch.Tensor  # (M,) index into N_total
    action_graph: torch.Tensor  # (M,)
    action_position: torch.Tensor  # (M,) index within its graph
    action_offsets: torch.Tensor  # (G + 1,)
    num_graphs: int
    max_actions: int

    @property
    def num_actions(self) -> int:
        return int(self.action_features.shape[0])


def encode_observation(
    observation: dict[str, Any], candidates: list[CandidateAction]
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
    siblings = _sibling_positions(children)
    nodes = [_encode_node(element, depths, children, by_ref, siblings) for element in elements]
    if not nodes:
        nodes = [np.zeros(NODE_FEATURE_DIM, dtype=np.float32)]
    actions = [
        _encode_candidate(candidate, observation, by_ref, children, siblings)
        for candidate in candidates
    ]
    action_array = (
        np.stack(actions).astype(np.float32)
        if actions
        else np.zeros((0, ACTION_FEATURE_DIM), dtype=np.float32)
    )
    return EncodedState(
        node_features=torch.from_numpy(np.stack(nodes).astype(np.float32)),
        edge_index=torch.from_numpy(_edge_index(elements).astype(np.int64)),
        aux_features=torch.from_numpy(_encode_aux(observation).astype(np.float32)),
        action_features=torch.from_numpy(action_array),
        action_node_index=torch.tensor(
            [ref_to_idx.get(candidate.ref, 0) for candidate in candidates], dtype=torch.long
        ),
    )


def collate(states: list[EncodedState], device: torch.device | str = "cpu") -> GraphBatch:
    if not states:
        raise ValueError("collate() needs at least one state")
    node_offsets = [0]
    action_offsets = [0]
    for state in states:
        node_offsets.append(node_offsets[-1] + state.node_features.shape[0])
        action_offsets.append(action_offsets[-1] + state.num_actions)
    nodes_per_graph = torch.tensor(
        [state.node_features.shape[0] for state in states], dtype=torch.long
    )
    actions_per_graph = torch.tensor([state.num_actions for state in states], dtype=torch.long)
    graph_ids = torch.arange(len(states))
    batch = GraphBatch(
        node_features=torch.cat([state.node_features for state in states]),
        edge_index=torch.cat(
            [state.edge_index + node_offsets[i] for i, state in enumerate(states)], dim=1
        ),
        node_graph=torch.repeat_interleave(graph_ids, nodes_per_graph),
        nodes_per_graph=nodes_per_graph,
        aux_features=torch.stack([state.aux_features for state in states]),
        action_features=torch.cat([state.action_features for state in states]),
        action_node=torch.cat(
            [state.action_node_index + node_offsets[i] for i, state in enumerate(states)]
        ),
        action_graph=torch.repeat_interleave(graph_ids, actions_per_graph),
        action_position=torch.cat([torch.arange(state.num_actions) for state in states]),
        action_offsets=torch.tensor(action_offsets, dtype=torch.long),
        num_graphs=len(states),
        max_actions=int(actions_per_graph.max().item()) if len(states) else 0,
    )
    return batch_to(batch, device)


def batch_to(batch: GraphBatch, device: torch.device | str) -> GraphBatch:
    moved = {
        name: value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
        for name, value in batch.__dict__.items()
    }
    return GraphBatch(**moved)


def _encode_node(element, depths, children, by_ref, siblings) -> np.ndarray:
    ref = _int(element.get("ref"))
    parent_element = by_ref.get(_int(element.get("parent")), {})
    left = _float(element.get("left"))
    top = _float(element.get("top"))
    width = _float(element.get("width"))
    height = _float(element.get("height"))
    sibling_index, sibling_count = siblings.get(ref, (0, 1))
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
    flags = np.array(element_flags(element), dtype=np.float32)
    features = np.concatenate(
        [
            _hash_vector(str(element.get("tag", "")), 12),
            _hash_vector(text, 16),
            _hash_vector(value, 8),
            _hash_vector(attr_text, 12),
            _hash_vector(element_text(parent_element), 8),
            geometry,
            structure,
            flags,
        ]
    )
    return _pad(features, NODE_FEATURE_DIM)


def _encode_candidate(candidate, observation, by_ref, children, siblings) -> np.ndarray:
    action_type = np.zeros(2, dtype=np.float32)
    if candidate.action_type is ActionTypes.CLICK_ELEMENT:
        action_type[0] = 1.0
    elif candidate.action_type is ActionTypes.FOCUS_ELEMENT_AND_TYPE_FIELD:
        action_type[1] = 1.0
    element = by_ref.get(candidate.ref, {})
    parent = by_ref.get(_int(element.get("parent")), {})
    sibling_index, sibling_count = siblings.get(candidate.ref, (0, 1))
    child_count = len(children.get(candidate.ref, ()))
    text = " ".join(
        part
        for part in (candidate.text, candidate.value, candidate.field_key or "", candidate.field_value or "")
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
    matches = np.array(match_features(observation, candidate, element), dtype=np.float32)
    features = np.concatenate(
        [
            action_type,
            _hash_vector(candidate.tag, 8),
            _hash_vector(text, 12),
            _hash_vector(element_text(parent), 8),
            geometry,
            structure,
            _pad(matches, MATCH_FEATURE_DIM),
        ]
    )
    return _pad(features, ACTION_FEATURE_DIM)
