"""QET (Charge-Equilibrated TensorNet) teacher.

Wraps the open ``matgl`` ``QET-PES-MatQ`` foundation potential to label
configurations with energy, forces, and per-atom charge. Requires the optional
``teacher`` dependencies (``matgl`` + backend); install/run in an environment
that has them (see README).

Energy and forces are read through matgl's ASE ``PESCalculator`` (the supported
path); per-atom charge is read from a direct potential call (the calculator does
not expose charges through ASE results).
"""
from __future__ import annotations

import os
import numpy as np

CHARGE_KEY = "initial_charges"
DEFAULT_MODEL = "QET-PES-MatQ"


class QETTeacher:
    def __init__(self, model_name: str = DEFAULT_MODEL, backend: str = "DGL",
                 device: str = "cpu", direct_neutral: bool | None = None):
        """``direct_neutral`` (default off; env ``CHARGEDISTILL_QET_DIRECT=1`` turns it on): label neutral frames with ONE
        direct forward (stress off, total charge 0), as the teacher-MD wrappers do, instead of the ASE-calculator path plus
        a second charge-only forward. The charges are the same; it is faster."""
        os.environ.setdefault("MATGL_BACKEND", backend)
        if direct_neutral is None:
            direct_neutral = os.environ.get("CHARGEDISTILL_QET_DIRECT", "0") == "1"
        self.direct_neutral = bool(direct_neutral)
        import matgl  # noqa: E402  (optional dependency)
        from matgl.ext.ase import PESCalculator
        self.device = device
        self.pot = matgl.load_model(model_name)
        self.pot.calc_charge = True
        self.pot.calc_magmom = False
        self.pot.to(device)
        self.calc = PESCalculator(self.pot)
        self._converter = self.calc._atoms2graph

    def _charges(self, atoms) -> np.ndarray:
        """Charge-only inference: forces disabled so matgl skips the autograd
        graph entirely (torch.no_grad context inside Potential.forward)."""
        import torch
        n = len(atoms)
        g, lat, st = self._converter.get_graph(atoms)
        g, lat = g.to(self.device), lat.to(self.device)
        prev = self.pot.calc_forces
        self.pot.calc_forces = False
        try:
            out = self.pot(g, lat, st)
        finally:
            self.pot.calc_forces = prev
        for o in out:
            if torch.is_tensor(o):
                a = o.detach().cpu().numpy().squeeze()
                if a.ndim == 1 and a.shape[0] == n:   # per-atom scalar = charge
                    return a
        raise RuntimeError("QET did not return a per-atom charge tensor")

    def _label_direct(self, atoms, total_charge: float):
        """Direct potential call with an explicit total charge.

        The forward returns a fixed-order tuple
        ``(total_energies, forces, stresses, hessian, charges)`` when
        ``calc_charge=True`` -- indexed positionally (shape-guessing once
        mis-assigned the energy).
        """
        import torch
        g, lat, st = self._converter.get_graph(atoms)
        g, lat = g.to(self.device), lat.to(self.device)
        tq = torch.tensor([float(total_charge)], device=self.device)
        out = self.pot(g, lat, st, total_charge=tq)
        energy = float(out[0].detach().cpu().reshape(-1)[0])
        forces = out[1].detach().cpu().numpy()
        charges = out[-1].detach().cpu().numpy().squeeze()
        return energy, forces, charges

    def label(self, atoms, total_charge=None):
        """Return (energy [eV], forces [eV/A, (N,3)], charges [e, (N,)]).

        ``total_charge`` conditions QET's charge-equilibration solve; ``None``
        means neutral and uses the validated ASE-calculator path.
        """
        if total_charge is not None and abs(float(total_charge)) > 1e-12:
            return self._label_direct(atoms, total_charge)
        if self.direct_neutral:
            prev = self.pot.calc_stresses
            self.pot.calc_stresses = False
            try:
                return self._label_direct(atoms, 0.0)
            finally:
                self.pot.calc_stresses = prev
        a = atoms.copy()
        a.calc = self.calc
        energy = float(a.get_potential_energy())
        forces = np.asarray(a.get_forces())
        charges = np.asarray(self._charges(a))
        return energy, forces, charges

    def label_trajectory(self, frames, out_xyz=None, total_charges=None):
        """Label many frames; attach E (info/calc), F, and per-atom charge.

        Charges are stored in ``atoms.arrays[CHARGE_KEY]`` so the cache builder
        picks them up; the structure total charge goes to
        ``atoms.info["total_charge"]``. ``total_charges`` may be a scalar or a
        per-frame sequence (None = neutral). If ``out_xyz`` is given, the
        labelled frames are written.
        """
        from ase.calculators.singlepoint import SinglePointCalculator
        from ase.io import write
        labelled = []
        for i, atoms in enumerate(frames):
            if total_charges is None:
                tq = atoms.info.get("total_charge", None)
            elif np.isscalar(total_charges):
                tq = float(total_charges)
            else:
                tq = float(total_charges[i])
            e, f, q = self.label(atoms, total_charge=tq)
            a = atoms.copy()
            a.arrays[CHARGE_KEY] = q
            a.info["total_charge"] = float(q.sum())
            a.calc = SinglePointCalculator(a, energy=e, forces=f)
            labelled.append(a)
            if (i + 1) % 25 == 0:
                print(f"  labelled {i + 1}/{len(frames)}", flush=True)
        if out_xyz is not None:
            write(out_xyz, labelled)
            print(f"  wrote {len(labelled)} labelled frames -> {out_xyz}", flush=True)
        return labelled
