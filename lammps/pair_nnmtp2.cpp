/* ----------------------------------------------------------------------
   LAMMPS pair_style nnmtp2
   Pure C++ implementation of the charge-aware NN-MTP2 potential.
   Energy/forces: identical structure to pair_nnmtp (v1) but with the
   corrected nu=2 Frobenius descriptor. Charges: per-atom readout (local
   neutrality-projection head or closed-form Qeq head), written into atom->q.
   The charges are force-free EXCEPT for a model exported with energy_qeq,
   where the Qeq site energy sum_i (chi_i q_i + 1/2 eta_i q_i^2) is part of
   the PES; that mode runs an extra descriptor pass and a global charge solve
   before forces (see compute()).
------------------------------------------------------------------------- */

#include "pair_nnmtp2.h"
#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "update.h"
#include "utils.h"

#include <cstring>
#include <string>
#include <vector>

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */
// Periodic table lookup: element symbol -> atomic number (same table as v1)
static int element_name_to_Z(const std::string &name) {
  static const std::vector<std::pair<std::string, int>> table = {
    {"H",1},{"He",2},{"Li",3},{"Be",4},{"B",5},{"C",6},{"N",7},{"O",8},
    {"F",9},{"Ne",10},{"Na",11},{"Mg",12},{"Al",13},{"Si",14},{"P",15},
    {"S",16},{"Cl",17},{"Ar",18},{"K",19},{"Ca",20},{"Sc",21},{"Ti",22},
    {"V",23},{"Cr",24},{"Mn",25},{"Fe",26},{"Co",27},{"Ni",28},{"Cu",29},
    {"Zn",30},{"Ga",31},{"Ge",32},{"As",33},{"Se",34},{"Br",35},{"Kr",36},
    {"Rb",37},{"Sr",38},{"Y",39},{"Zr",40},{"Nb",41},{"Mo",42},{"Tc",43},
    {"Ru",44},{"Rh",45},{"Pd",46},{"Ag",47},{"Cd",48},{"In",49},{"Sn",50},
    {"Sb",51},{"Te",52},{"I",53},{"Xe",54},{"Cs",55},{"Ba",56},{"La",57},
    {"Ce",58},{"Pr",59},{"Nd",60},{"Pm",61},{"Sm",62},{"Eu",63},{"Gd",64},
    {"Tb",65},{"Dy",66},{"Ho",67},{"Er",68},{"Tm",69},{"Yb",70},{"Lu",71},
    {"Hf",72},{"Ta",73},{"W",74},{"Re",75},{"Os",76},{"Ir",77},{"Pt",78},
    {"Au",79},{"Hg",80},{"Tl",81},{"Pb",82},{"Bi",83},{"Po",84},{"At",85},
    {"Rn",86},{"Fr",87},{"Ra",88},{"Ac",89},{"Th",90},{"Pa",91},{"U",92},
  };
  for (auto &kv : table) if (kv.first == name) return kv.second;
  return -1;
}

/* ---------------------------------------------------------------------- */

PairNNMTP2::PairNNMTP2(LAMMPS *lmp) : Pair(lmp)
{
  single_enable = 0;
  restartinfo = 0;
  manybody_flag = 1;
  // No ev_tally anywhere in this style, so there is no per-atom virial to
  // decompose; declaring it unavailable makes compute centroid/stress/atom
  // fail at setup with LAMMPS's own message instead of at the first step with
  // ours (compute() also guards vflag_atom -- see the note there).
  centroidstressflag = CENTROID_NOTAVAIL;
  total_charge = 0.0;
}

PairNNMTP2::~PairNNMTP2()
{
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }
}

void PairNNMTP2::allocate()
{
  allocated = 1;
  int n = atom->ntypes;
  memory->create(setflag, n + 1, n + 1, "pair:setflag");
  for (int i = 1; i <= n; i++)
    for (int j = i; j <= n; j++) setflag[i][j] = 0;
  memory->create(cutsq, n + 1, n + 1, "pair:cutsq");
}

void PairNNMTP2::settings(int narg, char **arg)
{
  // Optional single argument: total charge Q of the simulation cell
  // (default 0.0, i.e. neutral). Matches the Python model's total_charge.
  if (narg > 1) error->all(FLERR, "Illegal pair_style nnmtp2 command");
  total_charge = (narg == 1) ? utils::numeric(FLERR, arg[0], false, lmp) : 0.0;
}

void PairNNMTP2::coeff(int narg, char **arg)
{
  if (!allocated) allocate();
  if (narg < 3) error->all(FLERR, "Incorrect pair_coeff command");
  if (strcmp(arg[0], "*") != 0 || strcmp(arg[1], "*") != 0)
    error->all(FLERR, "pair_coeff for nnmtp2 must be * *");

  try {
    model = nnmtp2::load_model_v2(std::string(arg[2]));
  } catch (const std::exception &e) {
    error->all(FLERR, e.what());
  }

  int ntypes = atom->ntypes;
  type_map.resize(ntypes + 1, -1);

  if (narg - 3 != ntypes)
    error->all(FLERR, "Number of element names must match atom types");

  for (int i = 0; i < ntypes; i++) {
    std::string name = arg[3 + i];
    int Z = element_name_to_Z(name);
    if (Z < 0) error->all(FLERR, ("Unknown element symbol: " + name).c_str());
    for (int j = 0; j < model.n_species; j++)
      if (model.species_Z[j] == Z) { type_map[i + 1] = j; break; }
    if (type_map[i + 1] < 0)
      error->all(FLERR, ("Element " + name + " not in trained species_list").c_str());
  }

  for (int i = 1; i <= ntypes; i++)
    for (int j = i; j <= ntypes; j++) setflag[i][j] = 1;

  if (comm->me == 0) {
    printf("NN-MTP2 C++ loaded: %d species, desc=%d, charge_mode=%d, energy_qeq=%d\n",
           model.n_species, model.descriptor_dim, model.charge_mode, (int)model.energy_qeq);
  }
}

void PairNNMTP2::init_style()
{
  if (!atom->q_flag)
    error->all(FLERR,
               "pair_style nnmtp2 requires per-atom charge storage "
               "(use atom_style full or charge) to expose predicted charges via atom->q");
  // Newton pair MUST be on, for two independent reasons, both of which fail
  // silently otherwise (same guard as MANYBODY/pair_tersoff.cpp):
  //   1. This style writes the Newton-3 reaction into ghost slots f[j] and
  //      relies on Verlet's automatic comm->reverse_comm() to fold them onto
  //      the owners -- but verlet.cpp only calls it "if (force->newton)", so
  //      with newton off every ghost-mediated force contribution is dropped.
  //   2. integrate.cpp only selects VIRIAL_FDOTR "if (force->newton_pair)".
  //      With newton off, vflag_fdotr stays 0, virial_fdotr_compute() below
  //      never fires, and since this style never calls ev_tally the pair
  //      virial would be identically zero -- wrong pressure, wrong NPT.
  if (force->newton_pair == 0)
    error->all(FLERR, "Pair style nnmtp2 requires newton pair on");
  // Full list needed because the descriptor depends on ALL neighbors within
  // r_max; force application uses ghost-force reverse comm (see v1).
  neighbor->add_request(this, NeighConst::REQ_FULL);
}

double PairNNMTP2::init_one(int i, int j) { return model.r_max; }

/* ---------------------------------------------------------------------- */

void PairNNMTP2::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);

  // This style never calls ev_tally, and virial_fdotr_compute() fills only the
  // GLOBAL virial[6] -- it never touches vatom. Pair::ev_setup zeroes vatom
  // when vflag_atom is set, so compute stress/atom would silently return
  // exactly zero for every atom. Refuse instead of handing back plausible
  // zeros. (Global virial and NPT pressure are fine and stay supported; see
  // the README section "LAMMPS integration limits".) vflag is uniform across
  // ranks, so error->all is right here.
  if (vflag_atom)
    error->all(FLERR,
               "Pair style nnmtp2 does not tally the per-atom virial, so compute "
               "stress/atom would return all zeros; global pressure is supported");

  double **x = atom->x;
  double **f = atom->f;
  double *q = atom->q;
  int *type = atom->type;
  int nlocal = atom->nlocal;

  int inum = list->inum;
  int *ilist = list->ilist;
  int *numneigh = list->numneigh;
  int **firstneigh = list->firstneigh;

  // Every charge head here (local neutrality projection and Qeq alike) closes a
  // GLOBAL constraint over the whole system, so the atom set this style sees
  // must be exactly the local atoms. npair_skip drops atoms from ilist before
  // it is built (pair_style hybrid/overlay, neigh_modify include <group>),
  // leaving inum < nlocal with the missing atoms still local -- a per-atom
  // "i >= nlocal" check cannot see that. The global solve would then silently
  // enforce sum(q) = Q over a SUBSET, redefining Q. Reject it outright rather
  // than pretend to support a partial system.
  if (inum != nlocal)
    // error->one, not ->all: this need not be true on every rank, and a
    // collective abort would deadlock the ranks that never reach it.
    error->one(FLERR,
               "Pair style nnmtp2 requires every local atom in its neighbor list "
               "(inum != nlocal): pair_style hybrid and neigh_modify include are "
               "not supported, because the charge heads solve a global constraint");

  double total_eng = 0.0;

  // Per-atom feature vectors, kept for the charge heads that run after the
  // force loop. (Not needed on the energy_qeq path -- see below.)
  std::vector<std::vector<double>> atom_full_input(inum);

  // energy_qeq: the Qeq site energy is part of the PES, so every atom's energy
  // and force depend on charges that come from a GLOBAL solve. That forces a
  // pre-pass over all atoms (descriptors -> chi/eta -> Allreduce -> q) before
  // any force can be evaluated. The pre-pass keeps only chi/eta/q per atom and
  // throws its descriptor work buffers away, so the main loop re-derives the
  // moment tensors: one extra descriptor evaluation per atom per step, but
  // peak memory stays at O(inum) rather than O(inum * neighbors *
  // n_radial_funcs), which would be hundreds of MB per rank for a large cell.
  // (This tradeoff is only real because forces are applied inline in the main
  // loop below; an earlier version buffered every pair force first, which cost
  // O(inum * neighbors) anyway and made the saving here illusory.)
  const bool eq = model.energy_qeq;
  std::vector<nnmtp2::QeqSite> qeq_sites;

  auto build_neighbors = [&](int i, std::vector<nnmtp2::NeighborRaw> &neighbors,
                              std::vector<int> *nbr_j) {
    int *jlist = firstneigh[i];
    int jnum = numneigh[i];
    neighbors.clear();
    neighbors.reserve(jnum);
    if (nbr_j) { nbr_j->clear(); nbr_j->reserve(jnum); }
    for (int jj = 0; jj < jnum; jj++) {
      int j = jlist[jj] & NEIGHMASK;
      int jtype = type_map[type[j]];
      if (jtype < 0) continue;
      double dx = x[j][0] - x[i][0];
      double dy = x[j][1] - x[i][1];
      double dz = x[j][2] - x[i][2];
      neighbors.push_back({jtype, dx, dy, dz});
      if (nbr_j) nbr_j->push_back(j);
    }
  };

  if (eq) {
    qeq_sites.assign(inum, nnmtp2::QeqSite());
    std::vector<nnmtp2::NeighborRaw> neighbors;
    nnmtp2::AtomWork work;
    double local_S1 = 0.0, local_S2 = 0.0;
    for (int ii = 0; ii < inum; ii++) {
      int i = ilist[ii];
      int itype = type_map[type[i]];
      if (itype < 0) continue;
      build_neighbors(i, neighbors, nullptr);
      nnmtp2::compute_atom_features(model, itype, neighbors, work);
      // work.full_input is deliberately NOT retained: the main loop re-derives
      // it, and the post-force charge block is skipped on this path.
      nnmtp2::qeq_params_grad(model, work.full_input.data(), qeq_sites[ii]);
      local_S1 += qeq_sites[ii].chi / qeq_sites[ii].eta;
      local_S2 += 1.0 / qeq_sites[ii].eta;
    }
    double local_vals[2] = {local_S1, local_S2};
    double global_vals[2] = {0.0, 0.0};
    MPI_Allreduce(local_vals, global_vals, 2, MPI_DOUBLE, MPI_SUM, world);
    double lambda = (total_charge + global_vals[0]) / global_vals[1];
    // lambda is global, so a single pathological site (eta -> 0 => 1/eta -> inf)
    // or an empty system poisons the charge, energy and force of EVERY atom,
    // with nothing local pointing at the culprit. Catch it at the source.
    if (!(global_vals[1] > 0.0) || !std::isfinite(lambda))
      error->one(FLERR,
                 "Pair style nnmtp2: the global Qeq solve produced a non-finite Lagrange "
                 "multiplier (sum(1/eta) is zero or non-finite) -- check the model's "
                 "eta_floor and hardness head");
    for (int ii = 0; ii < inum; ii++) {
      int i = ilist[ii];
      if (type_map[type[i]] < 0) continue;
      qeq_sites[ii].q = (lambda - qeq_sites[ii].chi) / qeq_sites[ii].eta;
      q[i] = qeq_sites[ii].q;
    }
  }

  for (int ii = 0; ii < inum; ii++) {
    int i = ilist[ii];
    int itype = type_map[type[i]];
    if (itype < 0) continue;

    std::vector<nnmtp2::NeighborRaw> neighbors;
    std::vector<int> nbr_j;
    build_neighbors(i, neighbors, &nbr_j);

    nnmtp2::AtomResult res;
    if (eq) {
      nnmtp2::AtomWork work;
      nnmtp2::compute_atom_features(model, itype, neighbors, work);
      res = nnmtp2::compute_atom_energy_forces(model, itype, neighbors, work, &qeq_sites[ii]);
    } else {
      res = nnmtp2::compute_atom(model, itype, neighbors);
      atom_full_input[ii] = res.full_input;
    }
    total_eng += res.e_i;
    if (eflag_atom) eatom[i] += res.e_i;

    // === Apply NN energy/force ===
    // Bookkeeping convention (see nnmtp2_core.h::compute_atom docstring):
    // each neighbor entry stores dE_i/dr_j. Applying f[i] += dE_i/dr_j and
    // f[j] -= dE_i/dr_j for EVERY neighbor of i reproduces both the self
    // term f[i] += sum_j dE_i/dr_j (by summation over the loop) and the
    // Newton-3 reaction on j -- no separate self entry needed.
    //
    // Write the Newton-3rd reaction directly into the neighbor's OWN slot
    // f[j] -- whether j is local or a ghost. Do NOT also call
    // comm->reverse_comm(this) here: LAMMPS's Verlet integrator already calls
    // the plain, no-arg comm->reverse_comm() exactly once per force
    // computation (whenever force->newton is on; see verlet.cpp), which folds
    // every ghost's accumulated f[] onto its real owner using its own internal
    // atom->f-only pack/unpack -- completely independent of any Pair-specific
    // pack_reverse_comm/unpack_reverse_comm. The Pair-specific
    // comm->reverse_comm(this, size) overload (which DOES call this pair
    // style's pack_reverse_comm/unpack_reverse_comm) exists for reverse-
    // communicating auxiliary per-atom data that ISN'T atom->f (e.g. EAM's
    // electron density, computed in a separate pass before forces exist) --
    // it is not needed, and actively wrong, for plain force accumulation.
    // A prior version called it anyway: since neither pass clears a ghost's
    // f[] slot after reading it (that's force_clear()'s job, once per
    // timestep), the ghost-mediated portion of every atom's force got summed
    // onto its owner TWICE -- once by this manual mid-compute() call, once
    // again by Verlet's automatic post-compute call. This was invisible in a
    // big periodic cell (few atoms have any ghost neighbor within cutoff, so
    // few atoms picked up a double-counted contribution) but blew up badly in
    // a small cell where r_max exceeds half the box length and almost every
    // neighbor is a ghost (confirmed: an atom-by-atom neighbor-list diff
    // against the Python/ASE reference showed the neighbor list itself was
    // exactly correct -- same tag+shift pairs, same counts -- so the bug was
    // purely in this double reverse-communication, not in geometry or in the
    // core descriptor/gradient math).
    for (size_t k = 0; k < neighbors.size(); k++) {
      const auto &g3 = res.neighbor_dE_dr[k];
      int j = nbr_j[k];
      f[i][0] += g3[0]; f[i][1] += g3[1]; f[i][2] += g3[2];
      f[j][0] -= g3[0]; f[j][1] -= g3[1]; f[j][2] -= g3[2];
    }
  }

  if (eflag_global) eng_vdwl += total_eng;

  if (vflag_fdotr) virial_fdotr_compute();

  // === Charge heads (forward-only; force-free). Writes atom->q for LOCAL
  // atoms only -- charges are a diagnostic/output quantity here, not part of
  // the physics, so ghost-atom charges are not communicated back.
  // Skipped for an energy_qeq model: there the charges ARE part of the
  // physics and were already solved (and written to atom->q) in the pre-pass
  // above, from the same chi/eta this block would recompute. ===
  if (model.charge_mode != 0 && !eq) {
    if (model.charge_mode == 1) {
      double local_sum = 0.0, local_cnt = 0.0;
      std::vector<double> qraw(inum, 0.0);
      for (int ii = 0; ii < inum; ii++) {
        int i = ilist[ii];
        if (type_map[type[i]] < 0 || i >= nlocal) continue;
        qraw[ii] = nnmtp2::local_charge_raw(model, atom_full_input[ii].data());
        local_sum += qraw[ii];
        local_cnt += 1.0;
      }
      // The neutrality projection must divide by the number of atoms actually
      // summed over, NOT atom->natoms: the two differ whenever an atom is
      // absent from ilist or maps to no species, and using natoms there made
      // sum(q) miss the target Q outright. (The inum == nlocal guard at the top
      // of compute() now rules out the ilist case, and coeff() rules out the
      // unmapped-type case, so the two agree in practice -- but the correction
      // should be self-consistent by construction, not by coincidence.)
      double local_vals[2] = {local_sum, local_cnt};
      double global_vals[2] = {0.0, 0.0};
      MPI_Allreduce(local_vals, global_vals, 2, MPI_DOUBLE, MPI_SUM, world);
      double global_sum = global_vals[0], N = global_vals[1];
      if (!(N > 0.0))
        error->one(FLERR,
                   "Pair style nnmtp2: no atoms mapped to the model, so the charge "
                   "neutrality projection has no atoms to distribute over");
      double corr = (global_sum - total_charge) / N;
      for (int ii = 0; ii < inum; ii++) {
        int i = ilist[ii];
        if (type_map[type[i]] < 0 || i >= nlocal) continue;
        q[i] = qraw[ii] - corr;
      }
    } else if (model.charge_mode == 2) {
      std::vector<double> chi(inum, 0.0), eta(inum, 1.0);
      double local_S1 = 0.0, local_S2 = 0.0;
      for (int ii = 0; ii < inum; ii++) {
        int i = ilist[ii];
        if (type_map[type[i]] < 0 || i >= nlocal) continue;
        nnmtp2::qeq_params(model, atom_full_input[ii].data(), chi[ii], eta[ii]);
        local_S1 += chi[ii] / eta[ii];
        local_S2 += 1.0 / eta[ii];
      }
      double S1 = 0.0, S2 = 0.0;
      double local_vals[2] = {local_S1, local_S2};
      double global_vals[2] = {0.0, 0.0};
      MPI_Allreduce(local_vals, global_vals, 2, MPI_DOUBLE, MPI_SUM, world);
      S1 = global_vals[0]; S2 = global_vals[1];
      double lambda = (total_charge + S1) / S2;
      if (!(S2 > 0.0) || !std::isfinite(lambda))
        error->one(FLERR,
                   "Pair style nnmtp2: the global Qeq solve produced a non-finite Lagrange "
                   "multiplier (sum(1/eta) is zero or non-finite) -- check the model's "
                   "eta_floor and hardness head");
      for (int ii = 0; ii < inum; ii++) {
        int i = ilist[ii];
        if (type_map[type[i]] < 0 || i >= nlocal) continue;
        q[i] = (lambda - chi[ii]) / eta[ii];
      }
    }
  }
}
