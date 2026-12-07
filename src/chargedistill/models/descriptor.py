"""Moment-tensor (MTP-style) per-atom descriptor."""
from __future__ import annotations

import torch
import torch.nn as nn

from .radial import ChebyshevRadialBasis


class MTPDescriptor(nn.Module):
    """Species-resolved moment-tensor descriptor (moments of order nu = 0, 1, 2)."""

    def __init__(self, species_list, n_radial_basis: int = 12, n_radial_funcs: int = 8,
                 r_max: float = 6.0, nu_max: int = 2):
        super().__init__()
        self.species_list = species_list
        self.n_species = len(species_list)
        self.n_radial_basis = n_radial_basis
        self.n_radial_funcs = n_radial_funcs
        self.r_max = r_max
        self.nu_max = nu_max
        self._z_to_idx = {z: i for i, z in enumerate(species_list)}
        self.radial_basis = ChebyshevRadialBasis(n_radial_basis, r_max)
        n_pairs = self.n_species * self.n_species
        self.radial_coeffs = nn.Parameter(
            torch.randn(n_radial_funcs, n_pairs, n_radial_basis) * 0.01
        )
        n_mu = n_radial_funcs
        self.descriptor_dim = n_mu
        if nu_max >= 1:
            self.descriptor_dim += n_mu + n_mu * (n_mu - 1) // 2
        if nu_max >= 2:
            self.descriptor_dim += n_mu

        # Precomputed (mu1, mu2) index pairs for the nu=1 cross-dot block, in
        # the same order as the original nested loop
        # (for mu1 in range(n_mu): for mu2 in range(mu1+1, n_mu)):
        # torch.triu_indices with offset=1 walks the strict upper triangle
        # row-major, i.e. identical (mu1, mu2) enumeration order.
        if nu_max >= 1 and n_mu > 1:
            cross_iu1, cross_iu2 = torch.triu_indices(n_mu, n_mu, offset=1)
        else:
            cross_iu1 = torch.empty(0, dtype=torch.long)
            cross_iu2 = torch.empty(0, dtype=torch.long)
        self.register_buffer("_cross_iu1", cross_iu1, persistent=False)
        self.register_buffer("_cross_iu2", cross_iu2, persistent=False)

        # Species lookup table: table[z] = index into species_list, or -1 if
        # z is unknown. O(1) vectorized lookup instead of a python dict loop;
        # the buffer moves with the module (.to(device)) so lookups work on
        # any device the model is placed on.
        max_z = max(species_list)
        species_table = torch.full((max_z + 1,), -1, dtype=torch.long)
        for i, z in enumerate(species_list):
            species_table[z] = i
        self.register_buffer("species_table", species_table)

    def _species_to_idx(self, species: torch.Tensor) -> torch.Tensor:
        table_size = self.species_table.shape[0]
        in_range = (species >= 0) & (species < table_size)
        safe = species.clamp(min=0, max=table_size - 1)
        idx = self.species_table[safe]
        idx = torch.where(in_range, idx, torch.full_like(idx, -1))
        if (idx < 0).any():
            unknown = sorted(set(species[idx < 0].tolist()))
            raise ValueError(
                f"atomic numbers {unknown} not in the model's species_list "
                f"{self.species_list}; retrain with an extended species_list")
        return idx

    def forward(self, positions, cell, species, neighbor_indices, neighbor_shifts,
                idx_i=None, idx_j=None, rij=None, r=None):
        if idx_i is None:
            idx_i = neighbor_indices[:, 0]
        if idx_j is None:
            idx_j = neighbor_indices[:, 1]
        if rij is None:
            rij = positions[idx_j] - positions[idx_i] + neighbor_shifts @ cell
        if r is None:
            r = torch.norm(rij, dim=-1)
        mask = ((r < self.r_max) & (r > 1e-8)).float()
        sp_idx_i = self._species_to_idx(species[idx_i])
        sp_idx_j = self._species_to_idx(species[idx_j])
        r_safe = r.clamp(min=1e-8)
        rij_hat = rij / r_safe.unsqueeze(-1)
        Q = self.radial_basis(r)
        pair_idx = sp_idx_i * self.n_species + sp_idx_j
        coeffs = self.radial_coeffs[:, pair_idx, :].permute(1, 0, 2)
        f = torch.einsum('pmb,pb->pm', coeffs, Q) * mask.unsqueeze(-1)
        n_atoms = positions.shape[0]
        n_mu = self.n_radial_funcs
        idx_i_exp = idx_i.unsqueeze(-1).expand_as(f)
        M0 = torch.zeros(n_atoms, n_mu, device=positions.device, dtype=positions.dtype)
        M0 = M0.scatter_add(0, idx_i_exp, f)
        descriptors = [M0]
        if self.nu_max >= 1:
            f_rhat = f.unsqueeze(-1) * rij_hat.unsqueeze(1)
            idx_i_exp_3 = idx_i.unsqueeze(-1).unsqueeze(-1).expand_as(f_rhat)
            M1 = torch.zeros(n_atoms, n_mu, 3, device=positions.device, dtype=positions.dtype)
            M1 = M1.scatter_add(0, idx_i_exp_3, f_rhat)
            descriptors.append((M1 ** 2).sum(dim=-1))
            if self._cross_iu1.numel() > 0:
                cross = (M1[:, self._cross_iu1] * M1[:, self._cross_iu2]).sum(dim=-1)
                descriptors.append(cross)
        if self.nu_max >= 2:
            outer = rij_hat.unsqueeze(-1) * rij_hat.unsqueeze(-2)
            f_outer = f.unsqueeze(-1).unsqueeze(-1) * outer.unsqueeze(1)
            idx_i_exp_33 = idx_i.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand_as(f_outer)
            M2 = torch.zeros(n_atoms, n_mu, 3, 3, device=positions.device, dtype=positions.dtype)
            M2 = M2.scatter_add(0, idx_i_exp_33, f_outer)
            # Frobenius invariant ||M2||^2_F. The trace is NOT used: because rij_hat
            # are unit vectors, tr(M2) == M0 identically (a redundant feature).
            descriptors.append((M2 ** 2).sum(dim=(-2, -1)))
        return torch.cat(descriptors, dim=-1)
