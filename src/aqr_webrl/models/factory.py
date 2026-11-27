"""Method registry, model construction, capacity matching and cost breakdown.

| ID | method                 | critic                                              |
|----|------------------------|-----------------------------------------------------|
| -  | random                 | uniform over valid candidates (no model)            |
| -  | mlp_dqn                | pooled DOM features, no GNN (lower baseline)        |
| B1 | gnn_dqn                | tuned MLP head                                      |
| B2 | gnn_matched_dqn        | MLP sized to the VQQN branch's parameter count      |
| B3 | fourier_dqn            | projection -> Fourier features -> readout           |
| B4 | vqqn_dqn               | projection -> circuit -> readout                    |
| B5 | residual_vqqn_dqn      | MLP head + alpha * VQQN                             |
| -  | residual_fourier_dqn   | MLP head + alpha * Fourier (classical control of B5)|
| P1 | aqr_dqn                | MLP head + learned gate * VQQN                      |
| C1 | aqr_classical_dqn      | MLP head + learned gate * Fourier                   |
| C2 | aqr_random_gate_dqn    | MLP head + random gate * VQQN                       |
| -  | aqr_shortlist_dqn      | P1 with the branch limited to the classical top-K   |
"""
from __future__ import annotations

from dataclasses import replace

from torch import nn

from aqr_webrl.config import ResolvedMethod
from aqr_webrl.models.classical_critic import (
    ClassicalCritic,
    MatchedCritic,
    matched_hidden_dim,
)
from aqr_webrl.models.fourier_critic import FourierBranch, fourier_feature_count
from aqr_webrl.models.gnn_encoder import StateActionEncoder
from aqr_webrl.models.networks import (
    AdaptiveResidualQNetwork,
    BranchQNetwork,
    ClassicalQNetwork,
    QNetwork,
    ResidualQNetwork,
)
from aqr_webrl.models.vqqn_critic import VQQNBranch
from aqr_webrl.quantum.circuits import CircuitSpec

KNOWN_METHODS = {
    "random": {"id": "-", "branch": None},
    "mlp_dqn": {"id": "-", "branch": None},
    "gnn_dqn": {"id": "B1", "branch": None},
    "gnn_matched_dqn": {"id": "B2", "branch": None},
    "fourier_dqn": {"id": "B3", "branch": "fourier"},
    "vqqn_dqn": {"id": "B4", "branch": "vqqn"},
    "residual_vqqn_dqn": {"id": "B5", "branch": "vqqn"},
    "residual_fourier_dqn": {"id": "-", "branch": "fourier"},
    "aqr_dqn": {"id": "P1", "branch": "vqqn"},
    "aqr_classical_dqn": {"id": "C1", "branch": "fourier"},
    "aqr_random_gate_dqn": {"id": "C2", "branch": "vqqn"},
    "aqr_shortlist_dqn": {"id": "-", "branch": "vqqn"},
}
ADAPTIVE_METHODS = {"aqr_dqn", "aqr_classical_dqn", "aqr_random_gate_dqn", "aqr_shortlist_dqn"}
QUANTUM_METHODS = {name for name, meta in KNOWN_METHODS.items() if meta["branch"] == "vqqn"}
DEFAULT_SHORTLIST_K = 3


def circuit_spec(method: ResolvedMethod) -> CircuitSpec:
    q = method.quantum
    return CircuitSpec(
        qubits=q.qubits,
        layers=q.layers,
        encoding=q.encoding,
        entanglement=q.entanglement,
        observables=q.observables,
    )


def build_model(method: ResolvedMethod, *, simulator_device: str = "cpu") -> QNetwork:
    base = method.base_method
    if base not in KNOWN_METHODS or base == "random":
        raise ValueError(f"No Q-network for method '{base}'")
    model_cfg = method.model
    spec = circuit_spec(method)
    encoder = StateActionEncoder(
        gnn_dim=model_cfg.gnn_dim,
        gnn_layers=model_cfg.gnn_layers,
        use_gnn=base != "mlp_dqn",
    )
    dim = encoder.output_dim

    def classical_head() -> nn.Module:
        return ClassicalCritic(dim, model_cfg.hidden_dim, model_cfg.head_norm)

    def vqqn_branch() -> VQQNBranch:
        return VQQNBranch(dim, spec, projection_dim=model_cfg.projection_dim, simulator_device=simulator_device)

    def fourier_branch() -> FourierBranch:
        features = fourier_feature_count(spec, model_cfg.fourier_features)
        return FourierBranch(dim, spec, features=features, projection_dim=model_cfg.projection_dim)

    if base in {"mlp_dqn", "gnn_dqn"}:
        return ClassicalQNetwork(encoder, classical_head())
    if base == "gnn_matched_dqn":
        hidden = model_cfg.matched_hidden_dim or matched_hidden_dim(dim, matched_target_parameters(method))
        return ClassicalQNetwork(encoder, MatchedCritic(dim, hidden))
    if base == "fourier_dqn":
        return BranchQNetwork(encoder, fourier_branch())
    if base == "vqqn_dqn":
        return BranchQNetwork(encoder, vqqn_branch())
    if base == "residual_vqqn_dqn":
        return ResidualQNetwork(encoder, classical_head(), vqqn_branch(), model_cfg.residual_scale_init)
    if base == "residual_fourier_dqn":
        return ResidualQNetwork(encoder, classical_head(), fourier_branch(), model_cfg.residual_scale_init)
    gate_cfg = method.gate
    if base == "aqr_shortlist_dqn" and gate_cfg.shortlist_k <= 0:
        gate_cfg = replace(gate_cfg, shortlist_k=DEFAULT_SHORTLIST_K)
    if base in {"aqr_dqn", "aqr_shortlist_dqn"}:
        return AdaptiveResidualQNetwork(encoder, classical_head(), vqqn_branch(), gate_cfg, "learned")
    if base == "aqr_classical_dqn":
        return AdaptiveResidualQNetwork(encoder, classical_head(), fourier_branch(), gate_cfg, "learned")
    if base == "aqr_random_gate_dqn":
        return AdaptiveResidualQNetwork(encoder, classical_head(), vqqn_branch(), gate_cfg, "random")
    raise ValueError(f"Unhandled method '{base}'")


def matched_target_parameters(method: ResolvedMethod) -> int:
    """Parameter count B2 is matched to (default: the full VQQN branch)."""
    target = method.model.matched_target
    spec = circuit_spec(method)
    encoder_dim = StateActionEncoder(gnn_dim=method.model.gnn_dim, gnn_layers=1).output_dim
    if target == "vqqn_branch":
        return count_parameters(VQQNBranch(encoder_dim, spec, projection_dim=method.model.projection_dim))
    if str(target).isdigit():
        return int(target)
    raise ValueError(f"Unknown matched_target '{target}'")


def count_parameters(module: nn.Module | None) -> int:
    if module is None:
        return 0
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def parameter_breakdown(model: QNetwork) -> dict[str, int]:
    """Whole-agent parameter accounting (plan section 4: count everything, separately)."""
    branch = model.branch
    breakdown = {
        "total_parameters": count_parameters(model),
        "encoder_parameters": count_parameters(model.encoder),
        "classical_head_parameters": count_parameters(getattr(model, "head", None)),
        "branch_parameters": count_parameters(branch),
        "branch_projection_parameters": count_parameters(getattr(branch, "projection", None)),
        "branch_core_parameters": sum(p.numel() for p in branch.core_parameters()) if branch else 0,
        "branch_readout_parameters": count_parameters(getattr(branch, "readout", None)),
        "quantum_circuit_parameters": (
            sum(p.numel() for p in branch.core_parameters()) if branch is not None and branch.is_quantum else 0
        ),
        "gate_parameters": count_parameters(getattr(model, "gate", None)),
    }
    breakdown["critic_parameters"] = breakdown["total_parameters"] - breakdown["encoder_parameters"]
    return breakdown
