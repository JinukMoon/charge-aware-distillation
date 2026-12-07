"""NN-MTP student: a moment-tensor potential with an energy head and a charge head."""
from __future__ import annotations

import torch
import torch.nn as nn

from .descriptor import MTPDescriptor
from .zbl import ZBLRepulsion
from .charge_heads import ChargeHead, qeq_charges

_ACT = {"silu": nn.SiLU, "relu": nn.ReLU, "gelu": nn.GELU}


class NNMTP(nn.Module):
    """Two-head moment-tensor potential.

    The shared moment-tensor backbone feeds an energy head (total energy; forces
    by autograd) and, optionally, a charge head (per-atom charge). Setting
    ``charge=False`` reproduces the original energy/force-only model exactly.
    """

    def __init__(self, species_list, n_radial_basis, n_radial_funcs, r_max,
                 hidden_dims, embed_dim=16, activation="silu", zbl=True, nu_max=2,
                 zbl_r_inner=0.5, zbl_r_outer=2.0, charge=False, charge_mode="local",
                 energy_qeq=False):
        super().__init__()
        if energy_qeq and not (charge and charge_mode == "qeq"):
            raise ValueError("energy_qeq=True requires charge=True and charge_mode='qeq'")
        self.species_list = species_list
        self.n_species = len(species_list)
        self.r_max = r_max
        self.use_zbl = zbl
        self.use_charge = charge
        self.charge_mode = charge_mode
        self.energy_qeq = energy_qeq

        self.descriptor = MTPDescriptor(species_list, n_radial_basis, n_radial_funcs,
                                        r_max, nu_max=nu_max)
        self.species_embedding = nn.Embedding(self.n_species, embed_dim)
        act_fn = _ACT[activation]
        input_dim = self.descriptor.descriptor_dim + embed_dim

        layers, prev = [], input_dim
        for d in hidden_dims:
            layers += [nn.Linear(prev, d), act_fn()]
            prev = d
        layers.append(nn.Linear(prev, 1))
        self.mlp = nn.Sequential(*layers)
        self.energy_shift = nn.Parameter(torch.zeros(self.n_species))

        if charge:
            self.charge_head = ChargeHead(input_dim, hidden=hidden_dims[0],
                                          mode=charge_mode, activation=act_fn)
        if self.use_zbl:
            self.zbl = ZBLRepulsion(r_inner=zbl_r_inner, r_outer=zbl_r_outer)

    def _species_to_idx(self, species: torch.Tensor) -> torch.Tensor:
        return self.descriptor._species_to_idx(species)

    def forward(self, positions, cell, species, neighbor_indices, neighbor_shifts,
                compute_forces=True, batch_idx=None, total_charge=None):
        if compute_forces:
            positions.requires_grad_(True)
        sp_idx = self._species_to_idx(species)
        # compute the pair geometry once and hand it to both the descriptor
        # and ZBL, instead of recomputing rij/r in each
        idx_i, idx_j = neighbor_indices[:, 0], neighbor_indices[:, 1]
        rij = positions[idx_j] - positions[idx_i] + neighbor_shifts @ cell
        r = torch.norm(rij, dim=-1)
        desc = self.descriptor(positions, cell, species, neighbor_indices, neighbor_shifts,
                               idx_i=idx_i, idx_j=idx_j, rij=rij, r=r)
        features = torch.cat([desc, self.species_embedding(sp_idx)], dim=-1)
        atomic_energies = self.mlp(features).squeeze(-1) + self.energy_shift[sp_idx]
        if self.use_zbl:
            # fold ZBL into the per-atom energies so that atomic_energies.sum()
            # IS the total energy (loss/eval aggregate per structure from these)
            e_zbl = 0.5 * self.zbl(r, species[idx_i], species[idx_j])
            atomic_energies = atomic_energies + torch.zeros_like(
                atomic_energies).scatter_add(0, idx_i, e_zbl)
        charges = None
        if self.use_charge:
            if batch_idx is None:
                batch_idx = torch.zeros(positions.shape[0], dtype=torch.long,
                                        device=positions.device)
            if self.charge_mode == "qeq":
                chi, eta = self.charge_head.qeq_params(features)
                charges = qeq_charges(chi, eta, batch_idx, total_charge)
                if self.energy_qeq:
                    # Qeq site energy: makes the PES depend on the total charge Q
                    # (and lets charges contribute to forces via autograd)
                    atomic_energies = atomic_energies + chi * charges + 0.5 * eta * charges ** 2
            else:
                charges = self.charge_head(features, batch_idx, total_charge)
        energy = atomic_energies.sum()
        result = {"energy": energy, "atomic_energies": atomic_energies}
        if charges is not None:
            result["charges"] = charges
        if compute_forces:
            result["forces"] = -torch.autograd.grad(
                energy, positions, create_graph=self.training,
                retain_graph=self.training)[0]
        return result
