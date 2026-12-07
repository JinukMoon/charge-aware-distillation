"""Per-atom charge heads --- the core of charge-aware distillation.

Two interchangeable mechanisms for predicting per-atom charges from shared
backbone features, both enforcing charge conservation PER STRUCTURE (via
``batch_idx``):

* **Local head + neutrality projection.** A local MLP predicts raw
  per-atom charges that are projected onto the constraint sum(q) = Q with a
  single per-structure correction (cf. PhysNet's charge correction). O(N),
  strictly local apart from the global sum.

* **Qeq head -- closed-form charge equilibration.** A single merged MLP
  predicts per-atom electronegativity (chi) and hardness (eta) jointly (two
  outputs of one head, not two separate MLPs) and feeds an analytically solved
  charge-equilibration problem with a single global Lagrange multiplier lambda,
  matching the inductive bias of a charge-equilibrated teacher (e.g. QET).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _per_structure_total(batch_idx: torch.Tensor, n_struct: int,
                         total_charge, dtype, device) -> torch.Tensor:
    """Target total charge Q per structure (defaults to neutral)."""
    Q = torch.zeros(n_struct, device=device, dtype=dtype)
    if total_charge is not None:
        Q = Q + torch.as_tensor(total_charge, device=device, dtype=dtype).reshape(-1)
    return Q


def neutrality_projection(q_raw: torch.Tensor, batch_idx: torch.Tensor,
                          total_charge=None) -> torch.Tensor:
    """Project raw per-atom charges onto sum_i q_i = Q for each structure."""
    n_struct = int(batch_idx.max().item()) + 1
    dtype, device = q_raw.dtype, q_raw.device
    Q = _per_structure_total(batch_idx, n_struct, total_charge, dtype, device)
    ssum = torch.zeros(n_struct, device=device, dtype=dtype).scatter_add_(0, batch_idx, q_raw)
    cnt = torch.zeros(n_struct, device=device, dtype=dtype).scatter_add_(
        0, batch_idx, torch.ones_like(q_raw))
    return q_raw - ((ssum - Q) / cnt)[batch_idx]


def qeq_charges(chi: torch.Tensor, eta: torch.Tensor, batch_idx: torch.Tensor,
                total_charge=None) -> torch.Tensor:
    """Closed-form charge equilibration.

    Minimises sum_i (chi_i q_i + 1/2 eta_i q_i^2) s.t. sum_i q_i = Q, giving
    q_i = (lambda - chi_i) / eta_i with lambda = (Q + sum_j chi_j/eta_j) / sum_j 1/eta_j.
    ``eta`` must be positive.
    """
    n_struct = int(batch_idx.max().item()) + 1
    dtype, device = chi.dtype, chi.device
    Q = _per_structure_total(batch_idx, n_struct, total_charge, dtype, device)
    inv = 1.0 / eta
    sca = torch.zeros(n_struct, device=device, dtype=dtype).scatter_add_(0, batch_idx, chi * inv)
    sib = torch.zeros(n_struct, device=device, dtype=dtype).scatter_add_(0, batch_idx, inv)
    lam = (Q + sca) / sib
    return (lam[batch_idx] - chi) * inv


def _mlp(input_dim: int, hidden: int, activation) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_dim, hidden), activation(), nn.Linear(hidden, 1))


class ChargeHead(nn.Module):
    """Charge head reading shared backbone features.

    Parameters
    ----------
    input_dim : feature dimension fed in (descriptor + species embedding).
    hidden : hidden width of the readout MLP(s).
    mode : ``"local"`` (local head), ``"qeq"`` (charge-equilibration head), or
        ``"local_q"`` (ablation: local head that RECEIVES the total charge as an
        input feature, Q/N appended per atom, before the neutrality projection --
        isolates "knowing Q" from the global Qeq redistribution structure).
    eta_floor : minimum hardness added after softplus (Qeq head only).
    """

    def __init__(self, input_dim: int, hidden: int = 32, mode: str = "local",
                 activation=nn.SiLU, eta_floor: float = 1e-3):
        super().__init__()
        if mode not in ("local", "qeq", "local_q"):
            raise ValueError(f"mode must be 'local', 'qeq', or 'local_q', got {mode!r}")
        self.mode = mode
        self.eta_floor = eta_floor
        if mode == "local":
            self.head = _mlp(input_dim, hidden, activation)
        elif mode == "local_q":
            # +1 input: the intensive total charge Q/N of the structure, broadcast
            # per atom -- the head KNOWS the charge state but has no global solve.
            self.head = _mlp(input_dim + 1, hidden, activation)
        else:
            # merged head: one MLP with 2 outputs (chi, raw_eta) instead of two
            # separate MLPs -- shares the hidden representation between the two
            # physically-coupled quantities.
            self.qeq_head = nn.Sequential(
                nn.Linear(input_dim, hidden), activation(), nn.Linear(hidden, 2))

    def qeq_params(self, features: torch.Tensor):
        """Per-atom electronegativity chi and (positive) hardness eta (Qeq head only)."""
        if self.mode != "qeq":
            raise ValueError("qeq_params is only available for mode='qeq'")
        out = self.qeq_head(features)
        chi = out[..., 0]
        eta = F.softplus(out[..., 1]) + self.eta_floor
        return chi, eta

    def forward(self, features: torch.Tensor, batch_idx=None, total_charge=None) -> torch.Tensor:
        if batch_idx is None:
            batch_idx = torch.zeros(features.shape[0], dtype=torch.long, device=features.device)
        if self.mode == "local":
            q_raw = self.head(features).squeeze(-1)
            return neutrality_projection(q_raw, batch_idx, total_charge)
        if self.mode == "local_q":
            n_struct = int(batch_idx.max().item()) + 1
            dtype, device = features.dtype, features.device
            Q = _per_structure_total(batch_idx, n_struct, total_charge, dtype, device)
            cnt = torch.zeros(n_struct, device=device, dtype=dtype).scatter_add_(
                0, batch_idx, torch.ones(features.shape[0], device=device, dtype=dtype))
            qfeat = (Q / cnt)[batch_idx].unsqueeze(-1)
            q_raw = self.head(torch.cat([features, qfeat], dim=-1)).squeeze(-1)
            return neutrality_projection(q_raw, batch_idx, total_charge)
        chi, eta = self.qeq_params(features)
        return qeq_charges(chi, eta, batch_idx, total_charge)
