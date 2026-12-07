# Building LAMMPS with `pair_style nnmtp2`

The pair style is pure C++ (no LibTorch, no Python at run time) and needs no optional LAMMPS package.
It was developed and tested on LAMMPS stable 22 Jul 2025, Update 4 (git tag `stable_22Jul2025_update4`),
serial and with MPI (MPICH and Intel MPI).

## Build

```bash
git clone -b stable https://github.com/lammps/lammps.git
cd lammps && git checkout stable_22Jul2025_update4
cp /path/to/charge-aware-distillation/lammps/{pair_nnmtp2.cpp,pair_nnmtp2.h,nnmtp2_core.h} src/
mkdir build && cd build
cmake ../cmake -D CMAKE_BUILD_TYPE=Release -D BUILD_MPI=on      # or BUILD_MPI=off for serial
cmake --build . -j 8                                            # -> ./lmp
```

## Use

```
atom_style  charge
pair_style  nnmtp2 0.0                 # optional total charge Q of the cell (default 0)
pair_coeff  * * student.bin Na Cl Ca   # element symbol per LAMMPS atom type, any order
dump        d all custom 1000 out.dump id type x y z q fx fy fz
```

Export a trained student with `chargedistill export` (or
`chargedistill.export.lammps.export_v2(model, model_config_dict, "student.bin")`). The file format is in
`docs/MODEL_BIN_FORMAT.md`.

- Per-atom charges are written into `atom->q` at every force call (owned atoms), so they can be dumped or
  used by any compute that reads `q`.
- Both charge heads close a constraint over the whole cell (the charges sum to Q), so the style needs
  `newton pair on` and the full atom set. It stops with an error under `newton pair off`, inside
  `pair_style hybrid`, and for `compute stress/atom` (per-atom virial is not tallied). The global virial
  and NPT pressure are supported.

## Tests

- Standalone (no LAMMPS): `g++ -O2 -std=c++17 -I<dir with nlohmann/json.hpp> lammps/test_core.cpp -o test_core`,
  then `./test_core lammps/reference_local.json` (and the other `reference*.json`; the `.bin` next to each is
  the matching export).
- Against a built binary: `python lammps/smoke_lammps.py /path/to/lmp [--mpi-lmp /path/to/lmp --np 4]`
  compares energy, pressure, forces and charges with the PyTorch reference, serial and with MPI.
- `python lammps/make_reference.py` regenerates the fixtures (needs the package installed).
