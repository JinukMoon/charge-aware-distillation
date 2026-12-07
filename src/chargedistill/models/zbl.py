"""Ziegler-Biersack-Littmark (ZBL) short-range repulsion with a smooth switch."""
from __future__ import annotations

import torch
import torch.nn as nn


class ZBLRepulsion(nn.Module):
    """Screened-nuclear ZBL repulsion, switched off between ``r_inner`` and ``r_outer``."""

    def __init__(self, r_inner: float = 0.5, r_outer: float = 2.0):
        super().__init__()
        self.r_inner = r_inner
        self.r_outer = r_outer

    def forward(self, r: torch.Tensor, Z_i: torch.Tensor, Z_j: torch.Tensor) -> torch.Tensor:
        Z_i_f, Z_j_f = Z_i.float(), Z_j.float()
        a = 0.4543 * 0.529 / (Z_i_f ** 0.23 + Z_j_f ** 0.23)
        x_zbl = r / a
        phi = sum(c * torch.exp(d * x_zbl) for c, d in
                  zip([0.1818, 0.5099, 0.2802, 0.02817], [-3.2, -0.9423, -0.4028, -0.2016]))
        e_zbl = 14.3996 * Z_i_f * Z_j_f / r.clamp(min=1e-6) * phi
        x_sw = ((r - self.r_inner) / (self.r_outer - self.r_inner)).clamp(0, 1)
        switch = (1 - x_sw) ** 3 * (1 + 3 * x_sw + 6 * x_sw ** 2)
        return e_zbl * switch * (r < self.r_outer).float()
