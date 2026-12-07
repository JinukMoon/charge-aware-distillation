"""Multi-task distillation loss (energy + forces + per-atom charge).

Provides a fixed-weight loss and an optional uncertainty-based weighting module
(Kendall et al., 2018) to balance the disparate task scales automatically.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def compute_task_losses(model, batch, device):
    """Per-task MSE losses: {'energy', 'forces', 'charge'} (charge only if available).

    Energy is per-atom (eV/atom)^2; forces (eV/A)^2; charge (e)^2.
    """
    pos = batch["positions"].to(device)
    sp = batch["species"].to(device)
    ni = batch["neighbor_indices"].to(device)
    ns = batch["neighbor_shifts"].to(device)
    bidx = batch["batch_idx"].to(device)
    tgt_e = batch["energy"].to(device)
    tgt_f = batch["forces"].to(device)
    na = batch["n_atoms"].to(device)
    cell_eye = torch.eye(3, device=device, dtype=pos.dtype)
    tq = batch.get("total_charge")
    if tq is not None:
        tq = tq.to(device)
    out = model(pos, cell_eye, sp, ni, ns, compute_forces=True, batch_idx=bidx,
                total_charge=tq)
    pred_e = torch.zeros(len(na), device=device)
    pred_e.scatter_add_(0, bidx, out["atomic_energies"])
    nf = na.float()
    losses = {
        "energy": ((pred_e / nf - tgt_e / nf) ** 2).mean(),
        "forces": ((out["forces"] - tgt_f) ** 2).mean(),
    }
    if "charges" in out and "charges" in batch:
        tgt_q = batch["charges"].to(device)
        losses["charge"] = ((out["charges"] - tgt_q) ** 2).mean()
    return losses


def compute_loss(model, batch, ew, fw, device, qw=0.0):
    """Fixed-weight combination of the task losses (backward-compatible API)."""
    losses = compute_task_losses(model, batch, device)
    loss = ew * losses["energy"] + fw * losses["forces"]
    if qw > 0.0 and "charge" in losses:
        loss = loss + qw * losses["charge"]
    return loss


class UncertaintyWeighting(nn.Module):
    """Homoscedastic-uncertainty multi-task weighting (Kendall et al. 2018).

    Learns log-variances and returns sum_k [ exp(-s_k) * L_k + s_k ]. Use the
    returned scalar as the total loss; this module's parameters join the
    optimiser so the task weights are learned.
    """

    def __init__(self, tasks=("energy", "forces", "charge")):
        super().__init__()
        self.tasks = list(tasks)
        self.log_var = nn.Parameter(torch.zeros(len(self.tasks)))

    def forward(self, losses: dict) -> torch.Tensor:
        total = 0.0
        for k, task in enumerate(self.tasks):
            if task in losses:
                total = total + torch.exp(-self.log_var[k]) * losses[task] + self.log_var[k]
        return total
