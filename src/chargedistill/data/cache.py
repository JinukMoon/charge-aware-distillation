"""Build neighbour-list caches from labelled trajectories, including per-atom charge.

A cache is a list of per-frame dicts (tensors) with optional ``charges``. The
collate function concatenates frames into a single graph with a ``batch_idx``
that maps atoms to structures (required for per-structure charge conservation).
"""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
from ase.io import read, write
from ase.neighborlist import neighbor_list as ase_nl
from torch.utils.data import Dataset, DataLoader, random_split

DEFAULT_FMAX_FILTER = 50.0
DEFAULT_VAL_SPLIT = 0.1
DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 32
CHARGE_KEY = "initial_charges"  # ASE arrays key used by the QET labeller


def build_cache(xyz_path, cache_path, structure_data_path=None, r_max=6.0,
                specorder=None, fmax_filter=DEFAULT_FMAX_FILTER, charge_key=CHARGE_KEY):
    """Read a labelled extxyz trajectory, filter on |F|, build neighbour lists, cache.

    Per-atom charges are stored if present in ``atoms.arrays[charge_key]``.
    """
    print(f"Reading {xyz_path} ...", flush=True)
    t0 = time.time()
    frames = read(xyz_path, index=":")
    print(f"  {len(frames)} frames loaded in {time.time() - t0:.1f}s", flush=True)

    if specorder is None:
        specorder = sorted(set(frames[0].get_chemical_symbols()))
    if structure_data_path is not None:
        write(structure_data_path, frames[0], format="lammps-data", specorder=specorder)

    cache, n_skip, n_err, fmax_seen, n_charge = [], 0, 0, [], 0
    for atoms in frames:
        try:
            f = atoms.get_forces()
            fmax = float(np.abs(f).max())
            fmax_seen.append(fmax)
            if fmax > fmax_filter:
                n_skip += 1
                continue
            e = float(atoms.get_potential_energy())
            idx_i, idx_j, shifts = ase_nl("ijS", atoms, r_max, self_interaction=False)
            entry = {
                "positions":        torch.tensor(atoms.get_positions(), dtype=torch.float32),
                "cell":             torch.tensor(np.array(atoms.get_cell()), dtype=torch.float32),
                "species":          torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long),
                "energy":           torch.tensor(e, dtype=torch.float32),
                "forces":           torch.tensor(f, dtype=torch.float32),
                "neighbor_indices": torch.tensor(np.stack([idx_i, idx_j], axis=1), dtype=torch.long),
                "neighbor_shifts":  torch.tensor(shifts, dtype=torch.float32),
                "n_atoms":          torch.tensor(len(atoms), dtype=torch.long),
            }
            if charge_key in atoms.arrays:
                q = atoms.arrays[charge_key]
                entry["charges"] = torch.tensor(q, dtype=torch.float32)
                entry["total_charge"] = torch.tensor(
                    float(atoms.info.get("total_charge", q.sum())), dtype=torch.float32)
                n_charge += 1
            cache.append(entry)
        except Exception:
            n_err += 1

    torch.save(cache, cache_path)
    stats = {
        "n_total": len(frames),
        "n_kept": len(cache),
        "n_with_charge": n_charge,
        "n_dropped_fmax": n_skip,
        "n_dropped_err": n_err,
        "fmax_median": float(np.median(fmax_seen)) if fmax_seen else 0.0,
        "fmax_p95": float(np.percentile(fmax_seen, 95)) if fmax_seen else 0.0,
        "fmax_max": float(np.max(fmax_seen)) if fmax_seen else 0.0,
    }
    with open(cache_path + ".stats.json", "w") as fp:
        json.dump(stats, fp, indent=2)
    print(f"  cached {stats['n_kept']}/{stats['n_total']} frames "
          f"({n_charge} with charge) -> {cache_path}", flush=True)
    return stats


def extend_cache(prev_cache_path, xyz_path, cache_path, r_max=6.0, fmax_filter=DEFAULT_FMAX_FILTER,
                 charge_key=CHARGE_KEY):
    """Append the frames of ``xyz_path`` to an existing cache instead of rebuilding the
    neighbour lists of every old row. The new entries are made exactly as in ``build_cache`` (same filter, same tensors), so
    ``extend_cache(A, new, out)`` equals ``build_cache(A_frames + new_frames)`` row for row. Returns stats for the new frames plus the total row count."""
    prev = torch.load(prev_cache_path, weights_only=False)
    tmp = cache_path + ".new_rows.pt"
    st = build_cache(xyz_path, tmp, r_max=r_max, fmax_filter=fmax_filter, charge_key=charge_key)
    new = torch.load(tmp, weights_only=False)
    torch.save(prev + new, cache_path)
    os.remove(tmp)
    if os.path.exists(tmp + ".stats.json"):
        os.remove(tmp + ".stats.json")
    st = {**st, "n_prev": len(prev), "n_rows": len(prev) + len(new)}
    with open(cache_path + ".stats.json", "w") as fp:
        json.dump(st, fp, indent=2)
    return st


class CachedDataset(Dataset):
    def __init__(self, cache_path, preload_device=None):
        self.data_list = torch.load(cache_path, weights_only=False)
        if preload_device is not None:
            # move every cached tensor to `preload_device` once, here, rather
            # than per-batch in collate_fn -- collate_fn's own tensor ops
            # (torch.cat/stack, matmul, and the batch_idx it constructs)
            # preserve whatever device the inputs are already on, so nothing
            # downstream copies back to CPU.
            self.data_list = [
                {k: (v.to(preload_device) if torch.is_tensor(v) else v)
                 for k, v in d.items()}
                for d in self.data_list
            ]

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, i):
        return self.data_list[i]


def collate_fn(batch):
    has_charge = all("charges" in d for d in batch)
    keys = ["positions", "species", "energy", "forces",
            "neighbor_indices", "neighbor_shifts", "n_atoms", "batch_idx"]
    if has_charge:
        keys += ["charges", "total_charge"]
    out = {k: [] for k in keys}
    offset = 0
    for i, d in enumerate(batch):
        n = d["n_atoms"].item()
        out["positions"].append(d["positions"])
        out["species"].append(d["species"])
        out["energy"].append(d["energy"])
        out["forces"].append(d["forces"])
        out["neighbor_indices"].append(d["neighbor_indices"].clone() + offset)
        out["neighbor_shifts"].append(d["neighbor_shifts"] @ d["cell"])
        out["n_atoms"].append(d["n_atoms"])
        # match the device of the cached tensors (preload_device may have
        # moved them off CPU) so this key never forces a CPU round trip
        out["batch_idx"].append(torch.full((n,), i, dtype=torch.long,
                                           device=d["positions"].device))
        if has_charge:
            out["charges"].append(d["charges"])
            out["total_charge"].append(d.get("total_charge",
                                             d["charges"].sum().to(torch.float32)))
        offset += n
    result = {}
    for k, v in out.items():
        result[k] = torch.stack(v) if k in ("energy", "n_atoms", "total_charge") else torch.cat(v)
    return result


def get_dataloaders(cache_path, val_split=DEFAULT_VAL_SPLIT, batch_size=DEFAULT_BATCH_SIZE,
                    seed=DEFAULT_SEED, preload_device=None):
    """Build train/val dataloaders from a cache file.

    ``preload_device`` (e.g. ``"cuda"``), when set, moves every cached tensor
    to that device once here rather than per-batch; the dataloaders then run
    with ``num_workers=0`` (multi-process workers can't share GPU tensors,
    and there is nothing left to load off the main process once the cache is
    already resident on-device).
    """
    ds = CachedDataset(cache_path, preload_device=preload_device)
    nv = max(1, int(len(ds) * val_split))
    tr, va = random_split(ds, [len(ds) - nv, nv],
                          generator=torch.Generator().manual_seed(seed))
    tl = DataLoader(tr, batch_size=batch_size, shuffle=True, collate_fn=collate_fn,
                    num_workers=0)
    vl = DataLoader(va, batch_size=batch_size, shuffle=False, collate_fn=collate_fn,
                    num_workers=0)
    print(f"  Train={len(tr)}, Val={len(va)}", flush=True)
    return tl, vl
