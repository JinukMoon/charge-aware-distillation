"""Build a small seeded random NNMTP model + a periodic ~20-atom test
structure, run the real PyTorch model, and dump everything the C++
test_core.cpp harness needs to check parity: model weights (NNMTP2 binary,
via export_v2) and a JSON with positions/cell/species/neighbor list/reference
outputs (energy, forces, charges).

Produces, for each charge mode in {local, qeq}:
    reference_<mode>.bin   (NNMTP2 binary weights)
    reference_<mode>.json  (structure + reference outputs)

Variants:
    --four-species   Li/P/S/Cl instead of Li/P      -> reference4s_<mode>.*
    --energy-qeq     qeq mode with the Qeq site
                     energy folded into the PES     -> referenceEQ_qeq.*

Run with: python make_reference.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from ase import Atoms
from ase.neighborlist import neighbor_list

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from chargedistill.models import NNMTP
from chargedistill.export import export_v2

HERE = os.path.dirname(os.path.abspath(__file__))

SPECIES_LIST = [3, 15]     # Li, P -- small, matches project's Li6PS5Cl domain
N_RADIAL_BASIS = 6
N_RADIAL_FUNCS = 4         # n_mu=4 -> 6 cross terms, exercises full descriptor layout
R_MIN = 0.0
R_MAX = 5.0
EMBED_DIM = 6
HIDDEN_DIMS = [16, 8]
ZBL_R_INNER = 0.5
ZBL_R_OUTER = 3.0  # constructor default is 2.0
N_ATOMS = 20
BOX_L = 6.5
TOTAL_CHARGE = 0.7         # nonzero on purpose: exercises the Q != 0 branch


def build_structure(seed: int, species_list=None) -> Atoms:
    species_list = SPECIES_LIST if species_list is None else species_list
    rng = np.random.default_rng(seed)
    positions = np.zeros((N_ATOMS, 3))
    # Force a close pair well inside the ZBL switching window [0.5, 2.0) so
    # the ZBL branch (including the switching function, not just the r<r_inner
    # plateau) is exercised by construction, not left to chance.
    positions[0] = [3.0, 3.0, 3.0]
    positions[1] = [3.0 + 1.4, 3.0, 3.0]
    placed = 2
    while placed < N_ATOMS:
        cand = rng.uniform(0.0, BOX_L, size=3)
        # simple rejection sampler: keep a minimum image spacing so we don't
        # create pathological near-zero-r pairs anywhere in the structure
        ok = True
        for p in positions[:placed]:
            d = cand - p
            d -= BOX_L * np.round(d / BOX_L)
            if np.linalg.norm(d) < 0.9:
                ok = False
                break
        if ok:
            positions[placed] = cand
            placed += 1
    numbers = rng.choice(species_list, size=N_ATOMS)
    numbers[0], numbers[1] = species_list[0], species_list[1]  # mixed-species close pair
    cell = np.eye(3) * BOX_L
    atoms = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=True)
    return atoms


# 1 eV/A^3 in bar (LAMMPS metal units report pressure in bar)
EV_PER_A3_TO_BAR = 1.602176634e6


def fd_pressure_bar(model, atoms, neighbor_indices, neighbor_shifts, total_charge,
                    eps: float = 1e-5) -> float:
    """Virial pressure from a finite-difference isotropic cell strain.

    Scales positions and cell together by (1 + e) and takes P = -dE/dV with
    dV/de = 3 V0. This is an independent check of the LAMMPS global virial
    (virial_fdotr_compute), which nothing in test_core covers -- and for an
    energy_qeq model it also tests that freezing q while differentiating is
    legitimate for STRAIN, not just for displacement.

    The pair list is held fixed: the cutoff function and its first derivative
    both vanish at r_max, so a pair drifting across the cutoff under a 1e-5
    strain contributes nothing.
    """
    V0 = atoms.get_volume()
    pos0 = atoms.get_positions()
    cell0 = np.array(atoms.get_cell())
    species = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long)

    def energy_at(scale: float) -> float:
        positions = torch.tensor(pos0 * scale, dtype=torch.float64)
        cell = torch.tensor(cell0 * scale, dtype=torch.float64)
        out = model(positions, cell, species, neighbor_indices, neighbor_shifts,
                    compute_forces=False, batch_idx=None, total_charge=total_charge)
        return float(out["energy"].item())

    dE_de = (energy_at(1.0 + eps) - energy_at(1.0 - eps)) / (2.0 * eps)
    return -dE_de / (3.0 * V0) * EV_PER_A3_TO_BAR


def run_mode(mode: str, seed: int, species_list=None, tag: str = "", energy_qeq: bool = False):
    species_list = SPECIES_LIST if species_list is None else species_list
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = NNMTP(
        species_list=species_list,
        n_radial_basis=N_RADIAL_BASIS,
        n_radial_funcs=N_RADIAL_FUNCS,
        r_max=R_MAX,
        hidden_dims=HIDDEN_DIMS,
        embed_dim=EMBED_DIM,
        activation="silu",
        zbl=True,
        nu_max=2,
        zbl_r_inner=ZBL_R_INNER,
        zbl_r_outer=ZBL_R_OUTER,
        charge=True,
        charge_mode=mode,
        energy_qeq=energy_qeq,
    )
    model.eval()

    atoms = build_structure(seed=seed + 1000, species_list=species_list)
    i_idx, j_idx, S = neighbor_list("ijS", atoms, cutoff=R_MAX)

    positions = torch.tensor(atoms.get_positions(), dtype=torch.float64, requires_grad=False)
    cell = torch.tensor(np.array(atoms.get_cell()), dtype=torch.float64)
    species = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long)
    neighbor_indices = torch.tensor(np.stack([i_idx, j_idx], axis=1), dtype=torch.long)
    neighbor_shifts = torch.tensor(S, dtype=torch.float64)

    model = model.double()

    result = model(
        positions, cell, species, neighbor_indices, neighbor_shifts,
        compute_forces=True, batch_idx=None, total_charge=TOTAL_CHARGE,
    )

    energy = float(result["energy"].item())
    forces = result["forces"].detach().numpy().tolist()
    charges = result["charges"].detach().numpy().tolist()
    pressure_bar = fd_pressure_bar(model, atoms, neighbor_indices, neighbor_shifts,
                                   TOTAL_CHARGE)

    bin_path = os.path.join(HERE, f"reference{tag}_{mode}.bin")
    json_path = os.path.join(HERE, f"reference{tag}_{mode}.json")

    config = {
        "species_list": species_list,
        "n_radial_basis": N_RADIAL_BASIS,
        "n_radial_funcs": N_RADIAL_FUNCS,
        "r_min": R_MIN,
        "r_max": R_MAX,
        "embed_dim": EMBED_DIM,
        "hidden_dims": HIDDEN_DIMS,
        "nu_max": 2,
        "zbl": True,
        "charge": True,
        "charge_mode": mode,
        "energy_qeq": energy_qeq,
    }
    export_v2(model, config, bin_path)

    n_zbl_active = int(np.sum(np.linalg.norm(
        (atoms.get_positions()[j_idx] + S @ np.array(atoms.get_cell())
         - atoms.get_positions()[i_idx]), axis=1) < ZBL_R_OUTER))

    data = {
        "mode": mode,
        "seed": seed,
        "model_bin": os.path.basename(bin_path),
        "species_list": species_list,
        "n_radial_basis": N_RADIAL_BASIS,
        "n_radial_funcs": N_RADIAL_FUNCS,
        "r_min": R_MIN,
        "r_max": R_MAX,
        "embed_dim": EMBED_DIM,
        "hidden_dims": HIDDEN_DIMS,
        "zbl_r_inner": ZBL_R_INNER,
        "zbl_r_outer": ZBL_R_OUTER,
        "charge_mode": mode,
        "energy_qeq": energy_qeq,
        "total_charge": TOTAL_CHARGE,
        "n_atoms": N_ATOMS,
        "atomic_numbers": atoms.get_atomic_numbers().tolist(),
        "positions": atoms.get_positions().tolist(),
        "cell": np.array(atoms.get_cell()).tolist(),
        "neighbors": [[int(a), int(b), int(s0), int(s1), int(s2)]
                       for a, b, (s0, s1, s2) in zip(i_idx, j_idx, S)],
        "n_pairs_zbl_active": n_zbl_active,
        "ref_energy": energy,
        "ref_forces": forces,
        "ref_charges": charges,
        # virial pressure in bar from an FD isotropic cell strain -- the gate
        # for the LAMMPS global virial (see fd_pressure_bar)
        "ref_pressure_bar": pressure_bar,
    }
    with open(json_path, "w") as f:
        json.dump(data, f, indent=1)

    print(f"[{mode}{' +energy_qeq' if energy_qeq else ''}] atoms={N_ATOMS} pairs={len(i_idx)} "
          f"zbl_active_pairs={n_zbl_active} E={energy:.6f} sum(q)={sum(charges):.6f} "
          f"(target Q={TOTAL_CHARGE}) P_fd={pressure_bar:.3f} bar")
    print(f"  wrote {bin_path}")
    print(f"  wrote {json_path}")


if __name__ == "__main__":
    if "--four-species" in sys.argv:
        # C6: Li/P/S/Cl, the Li6PS5Cl deployment domain (core previously
        # parity-checked with 2 species only)
        run_mode("local", seed=42, species_list=[3, 15, 16, 17], tag="4s")
        run_mode("qeq", seed=43, species_list=[3, 15, 16, 17], tag="4s")
    elif "--energy-qeq" in sys.argv:
        # Qeq site energy folded into the PES: same seed (hence same weights and
        # structure) as reference_qeq, so the two references differ ONLY by the
        # sum_i (chi_i q_i + 1/2 eta_i q_i^2) term and its forces. Q = 0.7 != 0,
        # so the site energy genuinely depends on the total charge.
        run_mode("qeq", seed=43, tag="EQ", energy_qeq=True)
    else:
        run_mode("local", seed=42)
        run_mode("qeq", seed=43)
