"""ASE calculator for the NN-MTP student (energy, forces, per-atom charge).

Lets the *student* drive its own MD in ASE while exposing the charge head:
``atoms.get_potential_energy()`` / ``get_forces()`` as usual, and per-atom
charges via ``calc.results["charges"]`` after any evaluation.
"""
from __future__ import annotations

import numpy as np
import torch
from ase.calculators.calculator import Calculator, all_changes
from ase.neighborlist import neighbor_list as ase_nl


class StudentCalculator(Calculator):
    implemented_properties = ["energy", "forces", "charges"]

    def __init__(self, model, device: str = "cpu", total_charge: float = 0.0, **kwargs):
        """``model`` is a (charge-enabled or plain) NNMTP instance with loaded weights."""
        super().__init__(**kwargs)
        self.model = model.to(device).eval()
        self.device = device
        self.total_charge = total_charge
        self.r_max = float(model.r_max)

    @classmethod
    def from_checkpoint(cls, path, species_list, model_kwargs, device="cpu", **kw):
        """Build from a ``model_state_dict`` checkpoint + the training-time config."""
        from ..models import NNMTP
        model = NNMTP(species_list=species_list, **model_kwargs)
        ck = torch.load(path, map_location=device, weights_only=False)
        state = ck.get("model_state_dict", ck)
        model.load_state_dict(state)
        return cls(model, device=device, **kw)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        a = self.atoms
        idx_i, idx_j, shifts = ase_nl("ijS", a, self.r_max, self_interaction=False)
        pos = torch.tensor(a.get_positions(), dtype=torch.float32, device=self.device)
        cell = torch.tensor(np.array(a.get_cell()), dtype=torch.float32, device=self.device)
        species = torch.tensor(a.get_atomic_numbers(), dtype=torch.long, device=self.device)
        ni = torch.tensor(np.stack([idx_i, idx_j], axis=1), dtype=torch.long, device=self.device)
        # pre-convert shifts to Cartesian and pass an identity cell (matches training collate)
        ns = torch.tensor(shifts, dtype=torch.float32, device=self.device) @ cell
        cell_eye = torch.eye(3, dtype=torch.float32, device=self.device)
        tq = torch.tensor([self.total_charge], dtype=torch.float32, device=self.device)
        out = self.model(pos, cell_eye, species, ni, ns, compute_forces=True,
                         batch_idx=None, total_charge=tq)
        self.results["energy"] = float(out["energy"].detach().cpu())
        self.results["forces"] = out["forces"].detach().cpu().numpy()
        if "charges" in out:
            self.results["charges"] = out["charges"].detach().cpu().numpy()
