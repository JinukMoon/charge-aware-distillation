# chargedistill

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24976434.svg)](https://doi.org/10.5281/zenodo.24976434)

Charge-aware distillation of machine learning interatomic potentials.

`chargedistill` trains a fast student potential that reproduces a charge-aware foundation potential
(the teacher) in three channels at once: energy, forces and **per-atom charges**. The trained student
runs in LAMMPS through a pure C++ pair style (`pair_style nnmtp2`, no LibTorch, MPI-parallel) and writes
the predicted charge of every atom into `atom->q` at every step, so charge-resolved MD of very large
systems costs about the same as an ordinary MLIP run.

- **Teacher:** QET (`QET-PES-MatQ`, distributed with [matgl](https://github.com/materialyzeai/matgl)),
  which gives energy, forces and per-atom charges. Any teacher that labels the three can be used.
- **Student:** a moment-tensor (NN-MTP) backbone with an energy head (forces by automatic
  differentiation) and a charge head.
- **Charge heads** (`charge_mode` in the config):
  - `local`: a local readout, shifted uniformly so that the charges sum to the cell's total charge Q.
  - `qeq`: per-atom electronegativity and hardness, followed by a closed-form charge equilibration.

## Install

```bash
git clone https://github.com/JinukMoon/charge-aware-distillation.git
cd charge-aware-distillation
pip install -e .                 # student: torch, ase, pyyaml
pip install -e ".[teacher]"      # + matgl, for labelling with the QET teacher
pip install -e ".[dev]"          # + pytest
pytest tests                     # 17 tests, CPU
```

`environment.yml` gives a tested conda environment (Python 3.11, torch 2.3.0, matgl 4.0.1, ASE 3.28).
Labelling and training can run in separate environments; the teacher is imported only by `label`.

## Pipeline

Each step reads a YAML config (examples in `configs/`).

```bash
chargedistill sample --config configs/nacl_cacl2.yaml --out geoms.xyz                  # rattled geometries
chargedistill label  --config configs/nacl_cacl2.yaml --in geoms.xyz --out labelled.xyz # teacher E, F, q
chargedistill cache  --config configs/nacl_cacl2.yaml --in labelled.xyz --out cache.pt  # neighbour lists
chargedistill train  --config configs/nacl_cacl2.yaml --cache cache.pt --out model.pt
chargedistill eval   --config configs/nacl_cacl2.yaml --cache cache.pt --model model.pt # E / F / q errors
chargedistill export --config configs/nacl_cacl2.yaml --model model.pt --out student.bin
```

Your own labelled data can enter at `cache`: an extended-XYZ file with energies and forces, per-atom
charges in `atoms.arrays["initial_charges"]` and, for charged cells, the total charge in
`atoms.info["total_charge"]` (absent or 0 means neutral). Units: eV, eV/Å, e. `eval` reports
meV/atom, meV/Å and milli-e. Checkpoints are `torch.save({"model_state_dict": ...})` files.
`examples/quickstart.md` walks through one system.

## Run MD

LAMMPS (build instructions in `docs/LAMMPS_BUILD.md`):

```
atom_style  charge
pair_style  nnmtp2 0.0                  # total charge Q of the cell (default 0)
pair_coeff  * * student.bin Na Cl Ca    # element of each atom type, any order
dump        d all custom 1000 out.dump id type x y z q fx fy fz
```

ASE:

```python
import torch
from chargedistill.config import Config
from chargedistill.cli import _build_model
from chargedistill.calculators.ase_calc import StudentCalculator

cfg = Config.from_yaml("configs/nacl_cacl2.yaml")
model = _build_model(cfg)
model.load_state_dict(torch.load("model.pt", map_location="cpu")["model_state_dict"])
atoms.calc = StudentCalculator(model, total_charge=0.0)
atoms.get_forces(); charges = atoms.calc.results["charges"]
```

## Layout

```
src/chargedistill/
  models/        moment-tensor descriptor, ZBL, charge heads, NN-MTP student
  teachers/      QET teacher (labels E, F, q)
  data/          sampling and neighbour-list caching
  train/         multi-task loss, loss balancing, training loop (resumable checkpoints)
  eval/          energy / force / charge errors
  export/        LAMMPS binary export
  calculators/   ASE calculator for the student
  cli.py         sample | label | cache | train | eval | export
lammps/          pair_style nnmtp2 source, standalone test, LAMMPS smoke test and fixtures
docs/            LAMMPS build, model-file format
tools/           read_model_bin.py (reads an exported model back)
configs/         example configs
tests/           unit tests
```

## Citation

If you use this code, please cite:

J. Moon and J. W. Han, *Charge-aware distillation of machine learning interatomic potentials for large-scale simulations* (submitted). See `CITATION.cff`.

## License

MIT (`LICENSE`). The QET-PES-MatQ weights are distributed with matgl under their own license.

## Contact

Jinuk Moon (jumoon@snu.ac.kr), Jeong Woo Han (jwhan98@snu.ac.kr),
Department of Materials Science and Engineering, Seoul National University.
