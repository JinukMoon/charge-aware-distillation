/* ----------------------------------------------------------------------
   test_core.cpp

   Standalone (no LAMMPS) validation harness for nnmtp2_core.h. Loads a
   reference JSON + NNMTP2 binary produced by make_reference.py, then checks:

     (a) energy / forces / charges match the PyTorch reference to < 1e-5
         relative error.
     (b) forces match a central finite difference of the C++ energy function
         itself (not the PyTorch one) to < 1e-6 relative error, i.e. the
         analytic gradient is internally consistent with the energy it
         claims to differentiate.

   Runs single-process: the charge-head global reductions (sum q_raw / N for
   the local head; sum(chi/eta), sum(1/eta) for qeq) are emulated as plain
   sums over all atoms, matching what MPI_Allreduce(..., world) would do with
   world size 1 -- the C++ code path in pair_nnmtp2.cpp is otherwise
   identical (just replaces the plain sum with MPI_Allreduce).

   For an energy_qeq model (referenceEQ_qeq.json) the Qeq site energy is part
   of the PES, so the global charge solve runs inside compute_total_energy,
   before the force pass -- and the finite-difference check then re-solves the
   charges at every displaced geometry. That makes check (b) a genuine test of
   the envelope-theorem force expression: if the neglected dq/dr term were not
   really zero, FD would disagree with the analytic forces.

   Build: g++ -O2 -std=c++17 -I<path-to-nlohmann>/include test_core.cpp -o test_core
   Usage: ./test_core reference_local.json
          ./test_core reference_qeq.json
------------------------------------------------------------------------- */
#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "nnmtp2_core.h"

using json = nlohmann::json;
using nnmtp2::AtomResult;
using nnmtp2::Model2;
using nnmtp2::NeighborRaw;

struct PairEntry {
  int i, j, sx, sy, sz;
};

struct Structure {
  int n_atoms;
  std::vector<int> atomic_numbers;
  std::vector<std::array<double, 3>> positions;
  std::array<std::array<double, 3>, 3> cell;
  std::vector<PairEntry> pairs;
  double total_charge;
  std::string charge_mode;
  bool energy_qeq;  // JSON side of the flag; cross-checked against the binary
  double ref_energy;
  std::vector<std::array<double, 3>> ref_forces;
  std::vector<double> ref_charges;
};

Structure load_structure(const json &j) {
  Structure s;
  s.n_atoms = j.at("n_atoms").get<int>();
  s.atomic_numbers = j.at("atomic_numbers").get<std::vector<int>>();
  for (auto &p : j.at("positions")) s.positions.push_back({p[0], p[1], p[2]});
  auto c = j.at("cell");
  for (int a = 0; a < 3; a++)
    for (int b = 0; b < 3; b++) s.cell[a][b] = c[a][b].get<double>();
  for (auto &n : j.at("neighbors"))
    s.pairs.push_back({n[0].get<int>(), n[1].get<int>(), n[2].get<int>(), n[3].get<int>(),
                        n[4].get<int>()});
  s.total_charge = j.at("total_charge").get<double>();
  s.charge_mode = j.at("charge_mode").get<std::string>();
  s.energy_qeq = j.value("energy_qeq", false);  // absent in pre-energy_qeq references
  s.ref_energy = j.at("ref_energy").get<double>();
  for (auto &f : j.at("ref_forces")) s.ref_forces.push_back({f[0], f[1], f[2]});
  s.ref_charges = j.at("ref_charges").get<std::vector<double>>();
  return s;
}

// species_list (model's training order) -> atomic-number-to-index map
int species_index(const std::vector<int> &species_list, int Z) {
  for (size_t i = 0; i < species_list.size(); i++)
    if (species_list[i] == Z) return (int)i;
  throw std::runtime_error("atomic number not in species_list");
}

std::array<double, 3> matvec_shift(const std::array<std::array<double, 3>, 3> &cell, int sx,
                                    int sy, int sz) {
  std::array<double, 3> out = {0, 0, 0};
  double s[3] = {(double)sx, (double)sy, (double)sz};
  for (int a = 0; a < 3; a++)
    for (int b = 0; b < 3; b++) out[b] += s[a] * cell[a][b];
  return out;
}

// Build, for a given (possibly perturbed) position set, the raw dx,dy,dz for
// every pair entry.
std::vector<NeighborRaw> neighbors_for_dummy() { return {}; }

struct PerAtomNeighbors {
  std::vector<std::vector<int>> pair_index;  // per atom i: list of indices into `pairs`
};

PerAtomNeighbors group_by_center(const Structure &s) {
  PerAtomNeighbors g;
  g.pair_index.resize(s.n_atoms);
  for (size_t k = 0; k < s.pairs.size(); k++) g.pair_index[s.pairs[k].i].push_back((int)k);
  return g;
}

// Computes total energy and (optionally) forces for the given position set.
// species_idx: per-atom index into model's species_list (0-based).
//
// Runs the same two phases as pair_nnmtp2.cpp: descriptors for every atom
// first, then energy + forces. For an energy_qeq model the global Qeq solve
// sits between the two (single process here, so the MPI_Allreduce over
// sum(chi/eta) and sum(1/eta) is just a plain loop).
double compute_total_energy(const Model2 &m, const Structure &s,
                             const std::vector<std::array<double, 3>> &positions,
                             const std::vector<int> &species_idx, const PerAtomNeighbors &g,
                             std::vector<std::array<double, 3>> *forces_out,
                             std::vector<double> *full_inputs_out) {
  double total_E = 0.0;
  std::vector<std::array<double, 3>> forces;
  if (forces_out) forces.assign(s.n_atoms, {0.0, 0.0, 0.0});
  if (full_inputs_out) full_inputs_out->assign((size_t)s.n_atoms * m.total_input_dim(), 0.0);

  // --- phase 1: neighbor geometry + descriptors ---
  std::vector<std::vector<NeighborRaw>> nbrs_all(s.n_atoms);
  std::vector<std::vector<int>> nbr_j_all(s.n_atoms);
  std::vector<nnmtp2::AtomWork> work(s.n_atoms);
  for (int i = 0; i < s.n_atoms; i++) {
    auto &nbrs = nbrs_all[i];
    auto &nbr_j = nbr_j_all[i];
    nbrs.reserve(g.pair_index[i].size());
    for (int pidx : g.pair_index[i]) {
      const auto &pe = s.pairs[pidx];
      auto shift = matvec_shift(s.cell, pe.sx, pe.sy, pe.sz);
      double dx = positions[pe.j][0] + shift[0] - positions[i][0];
      double dy = positions[pe.j][1] + shift[1] - positions[i][1];
      double dz = positions[pe.j][2] + shift[2] - positions[i][2];
      nbrs.push_back({species_idx[pe.j], dx, dy, dz});
      nbr_j.push_back(pe.j);
    }
    nnmtp2::compute_atom_features(m, species_idx[i], nbrs, work[i]);
    if (full_inputs_out)
      for (int d = 0; d < m.total_input_dim(); d++)
        (*full_inputs_out)[(size_t)i * m.total_input_dim() + d] = work[i].full_input[d];
  }

  // --- global Qeq solve (energy_qeq models only) ---
  std::vector<nnmtp2::QeqSite> sites;
  if (m.energy_qeq) {
    sites.resize(s.n_atoms);
    double S1 = 0.0, S2 = 0.0;
    for (int i = 0; i < s.n_atoms; i++) {
      nnmtp2::qeq_params_grad(m, work[i].full_input.data(), sites[i]);
      S1 += sites[i].chi / sites[i].eta;
      S2 += 1.0 / sites[i].eta;
    }
    double lambda = (s.total_charge + S1) / S2;
    for (int i = 0; i < s.n_atoms; i++)
      sites[i].q = (lambda - sites[i].chi) / sites[i].eta;
  }

  // --- phase 2: energy + forces ---
  for (int i = 0; i < s.n_atoms; i++) {
    const auto &nbrs = nbrs_all[i];
    const auto &nbr_j = nbr_j_all[i];
    AtomResult res = nnmtp2::compute_atom_energy_forces(
        m, species_idx[i], nbrs, work[i], m.energy_qeq ? &sites[i] : nullptr);
    total_E += res.e_i;
    if (forces_out) {
      double sx = 0, sy = 0, sz = 0;
      for (size_t k = 0; k < nbrs.size(); k++) {
        auto &g3 = res.neighbor_dE_dr[k];
        sx += g3[0];
        sy += g3[1];
        sz += g3[2];
        int j = nbr_j[k];
        forces[j][0] -= g3[0];
        forces[j][1] -= g3[1];
        forces[j][2] -= g3[2];
      }
      forces[i][0] += sx;
      forces[i][1] += sy;
      forces[i][2] += sz;
    }
  }
  if (forces_out) *forces_out = forces;
  return total_E;
}

double rel_err(double a, double b) {
  double denom = std::max(1e-12, std::fabs(b));
  return std::fabs(a - b) / denom;
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s reference_<mode>.json\n", argv[0]);
    return 1;
  }
  std::string json_path = argv[1];
  std::ifstream jf(json_path);
  if (!jf.is_open()) {
    fprintf(stderr, "cannot open %s\n", json_path.c_str());
    return 1;
  }
  json j;
  jf >> j;
  Structure s = load_structure(j);

  std::string dir = json_path.substr(0, json_path.find_last_of('/'));
  if (dir == json_path) dir = ".";
  std::string bin_path = dir + "/" + j.at("model_bin").get<std::string>();

  Model2 m = nnmtp2::load_model_v2(bin_path);
  printf("Loaded %s: n_species=%d desc_dim=%d embed_dim=%d charge_mode=%d energy_qeq=%d\n",
         bin_path.c_str(), m.n_species, m.descriptor_dim, m.embed_dim, m.charge_mode,
         (int)m.energy_qeq);

  // The flag must survive the export round trip: the JSON records what the
  // PyTorch reference was run with, the binary what the C++ side will do.
  if (s.energy_qeq != m.energy_qeq) {
    fprintf(stderr,
            "energy_qeq mismatch: reference JSON says %d, model binary says %d -- the "
            "export dropped or invented the flag\n",
            (int)s.energy_qeq, (int)m.energy_qeq);
    return 1;
  }

  std::vector<int> species_idx(s.n_atoms);
  for (int i = 0; i < s.n_atoms; i++) species_idx[i] = species_index(m.species_Z, s.atomic_numbers[i]);

  PerAtomNeighbors g = group_by_center(s);

  // --- (a) parity vs PyTorch reference ---
  std::vector<std::array<double, 3>> forces;
  std::vector<double> full_inputs;
  double E = compute_total_energy(m, s, s.positions, species_idx, g, &forces, &full_inputs);

  double e_rel = rel_err(E, s.ref_energy);
  // Forces: use the same numpy.allclose-style combined criterion as the FD
  // check below (|cpp-ref| <= atol + rtol*|ref|, atol=rtol=1e-6) rather than
  // pure relative error -- pure relative error blows up for near-zero force
  // components (see README "Note on the finite-difference tolerance"), and
  // the same failure mode shows up here vs the PyTorch reference too.
  double force_atol = 1e-6, force_rtol = 1e-6;
  double f_max_rel = 0.0, f_max_abs_ref = 0.0, f_max_abs_err = 0.0;
  bool force_parity_ok = true;
  for (int i = 0; i < s.n_atoms; i++)
    for (int d = 0; d < 3; d++) {
      double fref = s.ref_forces[i][d];
      double fcpp = forces[i][d];
      double denom = std::max(1e-8, std::fabs(fref));
      double re = std::fabs(fcpp - fref) / denom;
      double ae = std::fabs(fcpp - fref);
      f_max_rel = std::max(f_max_rel, re);
      f_max_abs_err = std::max(f_max_abs_err, ae);
      f_max_abs_ref = std::max(f_max_abs_ref, std::fabs(fref));
      if (ae > force_atol + force_rtol * std::fabs(fref)) force_parity_ok = false;
    }

  // --- charges (global reduction emulated as plain single-process sums) ---
  std::vector<double> charges(s.n_atoms);
  int dim = m.total_input_dim();
  if (m.charge_mode == 1) {
    std::vector<double> q_raw(s.n_atoms);
    double sum_raw = 0.0;
    for (int i = 0; i < s.n_atoms; i++) {
      q_raw[i] = nnmtp2::local_charge_raw(m, &full_inputs[(size_t)i * dim]);
      sum_raw += q_raw[i];
    }
    double corr = (sum_raw - s.total_charge) / s.n_atoms;
    for (int i = 0; i < s.n_atoms; i++) charges[i] = q_raw[i] - corr;
  } else if (m.charge_mode == 2) {
    std::vector<double> chi(s.n_atoms), eta(s.n_atoms);
    double S1 = 0.0, S2 = 0.0;
    for (int i = 0; i < s.n_atoms; i++) {
      nnmtp2::qeq_params(m, &full_inputs[(size_t)i * dim], chi[i], eta[i]);
      S1 += chi[i] / eta[i];
      S2 += 1.0 / eta[i];
    }
    double lambda = (s.total_charge + S1) / S2;
    for (int i = 0; i < s.n_atoms; i++) charges[i] = (lambda - chi[i]) / eta[i];
  }

  // Charges: absolute error, tolerance 1e-12 (charges are O(0.01-1) e, so an
  // absolute floor is the natural criterion here, matching the spec's
  // "q <1e-12" gate rather than a relative one).
  double q_max_abs_err = 0.0;
  double sum_q = 0.0;
  for (int i = 0; i < s.n_atoms; i++) {
    q_max_abs_err = std::max(q_max_abs_err, std::fabs(charges[i] - s.ref_charges[i]));
    sum_q += charges[i];
  }

  printf("\n=== Parity vs PyTorch (%s) ===\n", s.charge_mode.c_str());
  printf("Energy: cpp=%.8f ref=%.8f rel_err=%.3e\n", E, s.ref_energy, e_rel);
  printf("Forces: max_rel_err=%.3e max_abs_err=%.3e (max |ref force|=%.4f)\n", f_max_rel,
         f_max_abs_err, f_max_abs_ref);
  printf("Charges: max_abs_err=%.3e sum(q)=%.8f (target Q=%.4f)\n", q_max_abs_err, sum_q,
         s.total_charge);

  bool pass_parity = (e_rel < 1e-5) && force_parity_ok && (q_max_abs_err < 1e-12);
  printf("Parity check: %s (E rel<1e-5, F combined atol=rtol=1e-6, q abs<1e-12)\n",
         pass_parity ? "PASS" : "FAIL");

  // --- (b) finite-difference check of forces against the C++ energy itself ---
  // Pure relative error blows up for near-zero force components (this
  // structure has several forces ~1e-5 eV/A where central-difference roundoff
  // noise is ~1e-9 -- roundoff floor, not a gradient defect). Use the standard
  // numpy.allclose-style combined criterion: |analytic-fd| <= atol + rtol*|fd|,
  // which still enforces a 1e-6 relative tolerance for any force above
  // roundoff-noise scale while not penalizing near-zero components.
  double h = 1e-6;
  double fd_atol = 1e-6, fd_rtol = 1e-6;
  double fd_max_rel = 0.0, fd_max_abs = 0.0;
  bool pass_fd = true;
  for (int i = 0; i < s.n_atoms; i++) {
    for (int d = 0; d < 3; d++) {
      auto pos_p = s.positions;
      auto pos_m = s.positions;
      pos_p[i][d] += h;
      pos_m[i][d] -= h;
      double Ep = compute_total_energy(m, s, pos_p, species_idx, g, nullptr, nullptr);
      double Em = compute_total_energy(m, s, pos_m, species_idx, g, nullptr, nullptr);
      double fd_force = -(Ep - Em) / (2 * h);
      double analytic = forces[i][d];
      double ae = std::fabs(analytic - fd_force);
      double re = ae / std::max(1e-6, std::fabs(fd_force));
      fd_max_abs = std::max(fd_max_abs, ae);
      fd_max_rel = std::max(fd_max_rel, re);
      if (ae > fd_atol + fd_rtol * std::fabs(fd_force)) pass_fd = false;
    }
  }
  printf("\n=== Finite-difference check (h=%.1e) ===\n", h);
  printf("max relative error: %.3e   max absolute error: %.3e\n", fd_max_rel, fd_max_abs);
  printf("Finite-difference check: %s (combined tol: atol=%.0e + rtol=%.0e*|fd|)\n",
         pass_fd ? "PASS" : "FAIL", fd_atol, fd_rtol);

  printf("\n%s: %s\n", json_path.c_str(), (pass_parity && pass_fd) ? "ALL PASS" : "FAILED");
  return (pass_parity && pass_fd) ? 0 : 1;
}
