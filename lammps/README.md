# pair_style nnmtp2

LAMMPS pair style for the chargedistill student (energy, forces and per-atom charges).
Build and usage: `../docs/LAMMPS_BUILD.md`. Model-file format: `../docs/MODEL_BIN_FORMAT.md`.

| file | purpose |
|---|---|
| `nnmtp2_core.h` | math core (descriptor and gradients, MLPs, ZBL, charge heads); no LAMMPS dependency |
| `pair_nnmtp2.h`, `pair_nnmtp2.cpp` | LAMMPS `Pair` class: neighbour lists, MPI reductions for the charge heads, `atom->q` output |
| `test_core.cpp` | standalone check of the core against PyTorch reference data |
| `make_reference.py` | writes seeded random reference models (`reference*.bin`) and their PyTorch results (`reference*.json`) |
| `smoke_lammps.py` | runs a built `lmp` (serial and MPI) on the references and checks energy, pressure, forces and charges |
| `reference*.{bin,json}` | test fixtures: local and Qeq heads, 2 and 4 species, Qeq site energy in the PES |

Serial and MPI runs agree to summation-order round-off (the charge heads use a global `MPI_Allreduce`).
