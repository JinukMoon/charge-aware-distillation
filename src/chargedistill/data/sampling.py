"""Configuration sampling for distillation datasets (rattle + short MD seeds).

These generate *geometries only*; energies/forces/charges are attached later by
a teacher (see :mod:`chargedistill.teachers`).
"""
from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.io import read, write


def rattle_configs(atoms: Atoms, n: int = 50, stdevs=(0.05, 0.1), seed: int = 42):
    """Return ``n`` rattled copies of ``atoms`` cycling through ``stdevs`` (Angstrom)."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        a = atoms.copy()
        sigma = stdevs[k % len(stdevs)]
        a.set_positions(a.get_positions() + rng.normal(0.0, sigma, a.get_positions().shape))
        out.append(a)
    return out


def sample_dataset(structure_path, out_xyz, n_rattle=200, stdevs=(0.05, 0.1, 0.15),
                   seed=42):
    """Build a geometry-only sampling dataset from one relaxed structure.

    A thin default sampler (rattle). For thermalised configurations, replace or
    extend with a short teacher/ASE MD run and append the frames here.
    """
    base = read(structure_path)
    frames = [base] + rattle_configs(base, n=n_rattle, stdevs=stdevs, seed=seed)
    write(out_xyz, frames)
    print(f"  wrote {len(frames)} geometries -> {out_xyz}", flush=True)
    return frames
