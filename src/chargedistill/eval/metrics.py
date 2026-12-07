"""Parity metrics: energy, force, and per-atom charge MAE on a dataloader."""
from __future__ import annotations

import numpy as np
import torch


def evaluate(model, loader, device):
    """Return a dict of MAEs and the stacked (target, pred) arrays for parity plots.

    energy_mae : meV/atom; force_mae : meV/A; charge_mae : milli-e (if charges present).
    """
    model.eval()
    e_t, e_p, f_t, f_p, q_t, q_p, sp_all = [], [], [], [], [], [], []
    for batch in loader:
        pos = batch["positions"].to(device).clone().detach().requires_grad_(True)
        sp = batch["species"].to(device)
        ni = batch["neighbor_indices"].to(device)
        ns = batch["neighbor_shifts"].to(device)
        na = batch["n_atoms"].to(device)
        bidx = batch["batch_idx"].to(device)
        cell_eye = torch.eye(3, device=device, dtype=pos.dtype)
        tq = batch.get("total_charge")
        if tq is not None:
            tq = tq.to(device)
        with torch.enable_grad():
            out = model(pos, cell_eye, sp, ni, ns, compute_forces=True, batch_idx=bidx,
                        total_charge=tq)
        pred_e = torch.zeros(len(na), device=device).scatter_add(0, bidx, out["atomic_energies"])
        nf = na.float()
        e_t.append((batch["energy"].to(device) / nf).detach().cpu().numpy())
        e_p.append((pred_e / nf).detach().cpu().numpy())
        f_t.append(batch["forces"].cpu().numpy())
        f_p.append(out["forces"].detach().cpu().numpy())
        if "charges" in out and "charges" in batch:
            q_t.append(batch["charges"].cpu().numpy())
            q_p.append(out["charges"].detach().cpu().numpy())
        sp_all.append(batch["species"].cpu().numpy())
    model.train()

    e_t, e_p = np.concatenate(e_t), np.concatenate(e_p)
    f_t, f_p = np.concatenate(f_t), np.concatenate(f_p)
    metrics = {
        "energy_mae_meV_atom": float(np.abs(e_t - e_p).mean() * 1000),
        "force_mae_meV_A": float(np.abs(f_t - f_p).mean() * 1000),
        "energy": (e_t, e_p),
        "forces": (f_t, f_p),
    }
    if q_t:
        q_t, q_p = np.concatenate(q_t), np.concatenate(q_p)
        metrics["charge_mae_me"] = float(np.abs(q_t - q_p).mean() * 1000)
        metrics["charge"] = (q_t, q_p)
    metrics["species"] = np.concatenate(sp_all)
    return metrics
