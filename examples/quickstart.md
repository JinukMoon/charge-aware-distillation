# Quickstart

A minimal single-point charge-reproduction run (no MD).

## 0. Install

```bash
pip install -e ".[dev]"          # student + tests
pip install -e ".[teacher]"      # QET teacher (matgl); often a separate env
```

## 1. Provide a relaxed structure

Put a relaxed structure where the config points, e.g.
`configs/co2mno4.yaml` -> `structures/Co2MnO4_POSCAR`.

## 2. Sample geometries

```bash
chargedistill sample --config configs/co2mno4.yaml --out geoms.xyz
```

## 3. Label with QET (teacher env)

```bash
chargedistill label --config configs/co2mno4.yaml --in geoms.xyz --out labelled.xyz
```

Each frame gets energy, forces, and per-atom charge
(`atoms.arrays["initial_charges"]`).

## 4. Cache + train + eval

```bash
chargedistill cache --config configs/co2mno4.yaml --in labelled.xyz --out cache.pt
chargedistill train --config configs/co2mno4.yaml --cache cache.pt --out model.pt
chargedistill eval  --config configs/co2mno4.yaml --cache cache.pt --model model.pt
```

`eval` prints energy (meV/atom), force (meV/A), and charge (milli-e) MAEs.

## Export and run

```bash
chargedistill export --config configs/co2mno4.yaml --model model.pt --out student.bin
```

Then use `pair_style nnmtp2` in LAMMPS (see `docs/LAMMPS_BUILD.md`).

## Local head or Qeq head

Choose the charge head in the config:

```yaml
model:
  charge_mode: local   # local readout, shifted to the total charge
  # charge_mode: qeq   # electronegativity/hardness + closed-form charge equilibration
```
