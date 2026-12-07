"""End-to-end smoke test: run the REAL lmp binary on the reference config and
compare energy/forces/charges/pressure against the PyTorch reference JSON.

Usage:
  smoke_lammps.py [lmp_binary] [reference_*.json ...]
                  [--mpi-lmp PATH] [--mpirun PATH] [--np N]

Defaults to the two 2-species references; pass e.g. referenceEQ_qeq.json to
also gate the Qeq-site-energy pair style (needs a LAMMPS rebuilt from the
current pair_nnmtp2.cpp/nnmtp2_core.h).

Three things this covers that test_core.cpp cannot:
  * real neighbor-list / ghost-atom bookkeeping;
  * the GLOBAL VIRIAL (`press`), checked against a finite-difference
    cell-strain derivative of the Python model. Nothing else in the suite
    touches the virial, and for an energy_qeq model this is also the only check
    that freezing q while differentiating is legitimate for STRAIN, not just
    for displacement;
  * MPI decomposition (--mpi-lmp), by diffing an np>1 run against the serial
    one. The charge heads close a GLOBAL constraint via MPI_Allreduce, so
    serial and parallel agree to summation-order roundoff, not bitwise.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent

argv = sys.argv[1:]


def take_flag(name, default=None):
    if name in argv:
        i = argv.index(name)
        val = argv[i + 1]
        del argv[i:i + 2]
        return val
    return default


MPI_LMP = take_flag("--mpi-lmp")
MPIRUN = take_flag("--mpirun", "mpirun")
NP = int(take_flag("--np", "4"))

LMP = Path(argv[0]) if argv else Path("lmp")
REFS = [Path(a) for a in argv[1:]] or [HERE / "reference_local.json",
                                        HERE / "reference_qeq.json"]
SYMBOL = {3: "Li", 15: "P", 16: "S", 17: "Cl"}
MASS = {3: 6.94, 15: 30.97, 16: 32.06, 17: 35.45}


def run_lammps(work, cmd, natoms):
    r = subprocess.run([str(c) for c in cmd], cwd=work, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"LAMMPS FAILED ({' '.join(str(c) for c in cmd)})\n"
              f"{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
        sys.exit(1)
    log = (work / "log.lammps").read_text().splitlines()
    pe = press = None
    for i, line in enumerate(log):
        if line.strip().startswith("PotEng"):
            cols = line.split()
            vals = log[i + 1].split()
            pe = float(vals[cols.index("PotEng")])
            press = float(vals[cols.index("Press")])
            break
    lines = (work / "out.dump").read_text().splitlines()
    start = lines.index("ITEM: ATOMS id q fx fy fz") + 1
    rows = np.array([[float(x) for x in ln.split()] for ln in lines[start:start + natoms]])
    return pe, press, rows[:, 1], rows[:, 2:5]


failed = False
for ref_path in REFS:
    ref_path = ref_path if ref_path.is_absolute() else HERE / ref_path
    mode = ref_path.stem
    ref = json.loads(ref_path.read_text())
    Z = ref["atomic_numbers"]
    pos = np.array(ref["positions"])
    cell = np.array(ref["cell"])
    assert np.allclose(cell, np.diag(np.diag(cell))), "orthogonal cell expected"
    types = sorted(set(Z))
    t_of = {z: i + 1 for i, z in enumerate(types)}

    work = HERE / f"smoke_{mode}"
    work.mkdir(exist_ok=True)
    with open(work / "data.lmp", "w") as f:
        f.write(f"# smoke {mode}\n{len(Z)} atoms\n{len(types)} atom types\n")
        for a, ax in zip(np.diag(cell), "xyz"):
            f.write(f"0.0 {a} {ax}lo {ax}hi\n")
        f.write("\nMasses\n\n")
        for z in types:
            f.write(f"{t_of[z]} {MASS[z]}\n")
        f.write("\nAtoms # charge\n\n")
        for i, (z, p) in enumerate(zip(Z, pos), 1):
            f.write(f"{i} {t_of[z]} 0.0 {p[0]} {p[1]} {p[2]}\n")

    elems = " ".join(SYMBOL[z] for z in types)
    (work / "in.lmp").write_text(f"""
units metal
atom_style charge
boundary p p p
read_data data.lmp
pair_style nnmtp2 {ref['total_charge']}
pair_coeff * * {ref_path.parent / ref["model_bin"]} {elems}
thermo_style custom pe press
# full float precision: the default thermo format prints ~9 significant
# figures, which would put the floor on the energy and pressure checks below
# at ~3e-7 relative and hide anything smaller.
thermo_modify format float %.14g
dump d1 all custom 1 out.dump id q fx fy fz
dump_modify d1 sort id format float %.12g
run 0
""")
    pe, press, q, F = run_lammps(work, [LMP, "-in", "in.lmp", "-log", "log.lammps"], len(Z))

    e_ref = ref["ref_energy"]
    F_ref = np.array(ref["ref_forces"])
    q_ref = np.array(ref["ref_charges"])
    e_err = abs(pe - e_ref) / abs(e_ref)
    f_err = np.abs(F - F_ref).max()
    q_err = np.abs(q - q_ref).max()
    print(f"[{mode}] pe={pe:.8f} (ref {e_ref:.8f}, rel {e_err:.2e}) | "
          f"F max abs err {f_err:.2e} eV/A | q max abs err {q_err:.2e} e | "
          f"sum(q)={q.sum():.6f} (target {ref['total_charge']})")
    ok = e_err < 1e-6 and f_err < 1e-5 and q_err < 1e-6

    # --- global virial vs the FD cell-strain derivative ---
    p_ref = ref.get("ref_pressure_bar")
    if p_ref is None:
        print(f"[{mode}] press={press:.4f} bar (no ref_pressure_bar in this JSON -- "
              f"regenerate with make_reference.py to gate the virial)")
    else:
        p_err = abs(press - p_ref) / max(1.0, abs(p_ref))
        print(f"[{mode}] press={press:.4f} bar (FD ref {p_ref:.4f} bar, rel {p_err:.2e})")
        # 1e-5, not the 1e-4 that float64 alone would justify. The observed
        # floor is ~4e-7 relative (the same C++-vs-PyTorch accumulation-order
        # difference that shows up in the energy), while the energy_qeq site
        # term is worth 7.9 bar = 7.1e-5 relative here. A 1e-4 gate would
        # therefore pass even if the Qeq virial contribution were dropped
        # entirely; 1e-5 keeps ~25x margin over the floor and still catches it.
        ok = ok and p_err < 1e-5

    # --- MPI vs serial ---
    if MPI_LMP:
        pe_m, press_m, q_m, F_m = run_lammps(
            work, [MPIRUN, "-np", NP, MPI_LMP, "-in", "in.lmp", "-log", "log.lammps"],
            len(Z))
        d_pe = abs(pe_m - pe) / max(1e-12, abs(pe))
        d_f = np.abs(F_m - F).max()
        d_q = np.abs(q_m - q).max()
        d_p = abs(press_m - press) / max(1.0, abs(press))
        print(f"[{mode}] np={NP} vs serial: pe rel {d_pe:.2e} | F max abs {d_f:.2e} eV/A | "
              f"q max abs {d_q:.2e} e | press rel {d_p:.2e}")
        # Deliberately looser than the serial-vs-PyTorch gates: the Qeq/local
        # heads reduce a global sum whose summation order depends on the
        # decomposition, so a ~1e-16 relative wobble in it reaches every atom.
        ok = ok and d_pe < 1e-9 and d_f < 1e-8 and d_q < 1e-10 and d_p < 1e-6

    print(f"[{mode}] {'PASS' if ok else 'FAIL'}")
    failed = failed or not ok

print("SMOKE OK" if not failed else "SMOKE FAILED")
sys.exit(1 if failed else 0)
