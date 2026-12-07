/* ----------------------------------------------------------------------
   nnmtp2_core.h

   Pure C++ math core for the NN-MTP2 (charge-aware) potential. Contains NO
   LAMMPS dependency so it can be unit-tested standalone (see test_core.cpp)
   and reused verbatim by pair_nnmtp2.cpp.

   Ground truth this ports: chargedistill/src/chargedistill/models/{descriptor.py,
   nnmtp.py,charge_heads.py,radial.py,zbl.py}. Differences from the v1 LAMMPS
   port (pair_nnmtp.cpp, format NNMTP1):
     1. The nu=2 invariant is the full Frobenius norm ||M2_mu||_F^2 = sum_ab
        M2_mu[a,b]^2, NOT tr(M2_mu). (tr(M2_mu) is degenerate: since u is a
        unit vector, tr(M2_mu) == M0_mu identically, so v1's "nu=2" feature
        carried no information beyond M0.)
     2. Adds two charge heads (local / qeq) that read the same per-atom
        [descriptor, species_embedding] feature vector as the energy MLP.
        They are force-free (pure readout) UNLESS the model was exported with
        energy_qeq=1 (qeq head only), in which case the Qeq site energy
        E_site = sum_i (chi_i q_i + 1/2 eta_i q_i^2) is part of the PES and
        the charges do feed into energy and forces -- see "Qeq site energy"
        below.

   Binary format read by load_model_v2 (magic "NNMTP2"):
     6 bytes  magic "NNMTP2"
     int32    n_species
     int32[n_species]  species_Z
     int32    n_radial_basis
     int32    n_radial_funcs
     float64  r_min
     float64  r_max
     int32    descriptor_dim
     int32    embed_dim
     int32    zbl_flag
       if zbl_flag: float64 zbl_r_inner, float64 zbl_r_outer
     int32    n_energy_mlp_layers
     int32[n_energy_mlp_layers+1]  energy_mlp_dims
     vec      radial_coeffs      (int32 len, then float64[len])
     vec      species_embed
     vec      energy_shift
     int32    n_energy_params
       vec[n_energy_params]      energy MLP weights: W0,b0,W1,b1,...
     int32    charge_mode        0 = none, 1 = local, 2 = qeq
       if charge_mode == 1:
         int32 n_local_params
           vec[n_local_params]   local charge MLP weights: W0,b0,W1,b1
       if charge_mode == 2:
         int32 qeq_head_layout   2 = merged, charges force-free (energy_qeq off)
                                  3 = merged, followed by an explicit
                                      energy_qeq field (see below)
                                  1 = legacy split chi/eta heads, rejected --
                                      see "Format note (2026-07-03)" below
         if qeq_head_layout == 3:
           int32 energy_qeq      0/1 -- 1 means the Qeq site energy is part of
                                  the PES (charges contribute to energy and
                                  forces)
         float64 eta_floor
         int32 n_qeq_params
           vec[n_qeq_params]     merged qeq MLP weights: W0,b0,W1,b1 (final
                                  layer has 2 outputs: chi=out[0],
                                  raw_eta=out[1], eta=softplus(raw_eta)+eta_floor)

   Format note (2026-07-03): the qeq charge head used to be two separate
   MLPs (chi_head, eta_head). It is now a single merged MLP with a final
   Linear(hidden, 2) layer producing both outputs at once (see
   chargedistill/src/chargedistill/models/charge_heads.py::ChargeHead). The
   ``qeq_head_layout`` field disambiguates the two layouts; layout 1 is
   rejected (it is reserved as a format value for old readers/converters, not
   produced by the current exporter).

   Format note (energy_qeq): layout 3 exists only to carry the energy_qeq
   flag, and the exporter writes it ONLY when energy_qeq is on -- an
   energy_qeq=False model is still written as layout 2, byte-identical to
   what the pre-energy_qeq exporter produced. Consequences:
     * old bin + new reader  -> layout 2, energy_qeq = false (correct).
     * new bin (energy_qeq on) + old reader -> layout 3 is unknown to the old
       loader, which throws "Unsupported qeq_head_layout". A loud failure is
       deliberate: silently loading such a model as force-free would give
       wrong energies and forces.

   Qeq site energy (energy_qeq == 1, charge_mode == 2 only). Mirrors
   NNMTP.forward with energy_qeq=True in models/nnmtp.py: atom i's energy
   gains chi_i q_i + 1/2 eta_i q_i^2, with q from the same closed-form
   single-multiplier solve used for the charge readout,
   q_i = (mu - chi_i)/eta_i, mu = (Q + sum_j chi_j/eta_j) / sum_j 1/eta_j.
   Because chi_i + eta_i q_i == mu for every i and sum_i q_i == Q is fixed,
   the sum_i (chi_i + eta_i q_i) dq_i/dr term of the gradient vanishes
   identically (envelope theorem), so the forces only need the position
   gradients of the chi and eta readouts at FIXED q:
     dE_site/dr_k = sum_i [ q_i dchi_i/dr_k + 1/2 q_i^2 deta_i/dr_k ].
   Practically this means the charges must be solved (a GLOBAL reduction over
   all atoms) BEFORE the per-atom force pass -- hence the two-phase
   compute_atom_features / compute_atom_energy_forces split below.
------------------------------------------------------------------------- */
#ifndef NNMTP2_CORE_H
#define NNMTP2_CORE_H

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nnmtp2 {

// ---------------------------------------------------------------------
// Model container
// ---------------------------------------------------------------------

struct Model2 {
  int n_species = 0;
  std::vector<int> species_Z;
  int n_radial_basis = 0;
  int n_radial_funcs = 0;
  double r_min = 0.0, r_max = 0.0;
  int descriptor_dim = 0;
  int embed_dim = 0;

  bool use_zbl = false;
  double zbl_r_inner = 0.5, zbl_r_outer = 2.0;

  std::vector<int> mlp_dims;  // energy MLP layer widths (for logging only)
  std::vector<double> radial_coeffs;  // [n_mu * n_pairs * n_basis]
  std::vector<double> species_embed;  // [n_species * embed_dim]
  std::vector<double> energy_shift;   // [n_species]
  std::vector<std::vector<double>> energy_mlp_weights;  // W0,b0,W1,b1,...

  // charge_mode: 0 = none, 1 = local head, 2 = qeq head
  int charge_mode = 0;
  std::vector<std::vector<double>> local_mlp_weights;  // mode 1
  int qeq_head_layout = 0;                              // mode 2, must be 2 or 3 (merged)
  double eta_floor = 1e-3;                              // mode 2
  std::vector<std::vector<double>> qeq_mlp_weights;     // mode 2, merged: W0,b0,W1,b1 (final layer 2 outputs)
  // mode 2 only: Qeq site energy sum_i (chi_i q_i + 1/2 eta_i q_i^2) is part
  // of the PES, so charges contribute to energy and forces.
  bool energy_qeq = false;

  int total_input_dim() const { return descriptor_dim + embed_dim; }
};

inline void read_i32(std::ifstream &f, int &v) { f.read((char *)&v, sizeof(int)); }
inline void read_f64(std::ifstream &f, double &v) { f.read((char *)&v, sizeof(double)); }

inline void read_vec(std::ifstream &f, std::vector<double> &v) {
  int n;
  read_i32(f, n);
  v.resize(n);
  for (int i = 0; i < n; i++) read_f64(f, v[i]);
}

// Throws std::runtime_error on any format problem (caller / LAMMPS wrapper
// translates to error->all(...)).
inline Model2 load_model_v2(const std::string &filename) {
  std::ifstream file(filename, std::ios::binary);
  if (!file.is_open()) throw std::runtime_error("Cannot open: " + filename);

  char magic[6];
  file.read(magic, 6);
  if (std::string(magic, 6) != "NNMTP2")
    throw std::runtime_error("Invalid model file (expected NNMTP2 magic): " + filename);

  Model2 m;
  read_i32(file, m.n_species);
  m.species_Z.resize(m.n_species);
  for (int i = 0; i < m.n_species; i++) read_i32(file, m.species_Z[i]);
  read_i32(file, m.n_radial_basis);
  read_i32(file, m.n_radial_funcs);
  read_f64(file, m.r_min);
  read_f64(file, m.r_max);
  read_i32(file, m.descriptor_dim);
  read_i32(file, m.embed_dim);

  int zbl_flag = 0;
  read_i32(file, zbl_flag);
  if (zbl_flag) {
    m.use_zbl = true;
    read_f64(file, m.zbl_r_inner);
    read_f64(file, m.zbl_r_outer);
  } else {
    m.use_zbl = false;
  }

  int n_mlp_layers;
  read_i32(file, n_mlp_layers);
  m.mlp_dims.resize(n_mlp_layers + 1);
  for (int i = 0; i <= n_mlp_layers; i++) read_i32(file, m.mlp_dims[i]);

  read_vec(file, m.radial_coeffs);
  read_vec(file, m.species_embed);
  read_vec(file, m.energy_shift);

  int n_energy_params;
  read_i32(file, n_energy_params);
  m.energy_mlp_weights.resize(n_energy_params);
  for (int i = 0; i < n_energy_params; i++) read_vec(file, m.energy_mlp_weights[i]);

  read_i32(file, m.charge_mode);
  if (m.charge_mode == 1) {
    int n_local_params;
    read_i32(file, n_local_params);
    m.local_mlp_weights.resize(n_local_params);
    for (int i = 0; i < n_local_params; i++) read_vec(file, m.local_mlp_weights[i]);
  } else if (m.charge_mode == 2) {
    read_i32(file, m.qeq_head_layout);
    if (m.qeq_head_layout != 2 && m.qeq_head_layout != 3)
      throw std::runtime_error(
          "Unsupported qeq_head_layout in NNMTP2 file (this loader "
          "understands layout 2 = merged chi/eta MLP and layout 3 = merged + "
          "energy_qeq flag; got " +
          std::to_string(m.qeq_head_layout) + " -- re-export with the "
          "current chargedistill.export.lammps.export_v2): " + filename);
    if (m.qeq_head_layout == 3) {
      int eq_flag = 0;
      read_i32(file, eq_flag);
      m.energy_qeq = (eq_flag != 0);
    }
    read_f64(file, m.eta_floor);
    // eta_floor is the only thing keeping eta = softplus(raw) + eta_floor away
    // from zero, and every charge divides by eta. With eta_floor <= 0 a single
    // strongly negative raw_eta sends 1/eta to infinity, which poisons the
    // GLOBAL Lagrange multiplier and hence every atom's charge -- and, for an
    // energy_qeq model, every atom's energy and force. Reject at load time.
    if (!(m.eta_floor > 0.0))
      throw std::runtime_error(
          "Invalid eta_floor in NNMTP2 file (must be > 0, got " +
          std::to_string(m.eta_floor) + "): " + filename);
    int n_qeq_params;
    read_i32(file, n_qeq_params);
    m.qeq_mlp_weights.resize(n_qeq_params);
    for (int i = 0; i < n_qeq_params; i++) read_vec(file, m.qeq_mlp_weights[i]);
    // qeq_params() indexes out[0] and out[1] unconditionally, so a head whose
    // final layer does not have exactly 2 outputs would read out of bounds.
    // The final bias vector's length is that output dimension.
    if (n_qeq_params < 2 || m.qeq_mlp_weights.back().size() != 2)
      throw std::runtime_error(
          "Malformed merged qeq head in NNMTP2 file: its final layer must have exactly "
          "2 outputs (chi, raw_eta), got " +
          std::to_string(n_qeq_params < 2 ? 0 : (int)m.qeq_mlp_weights.back().size()) +
          ": " + filename);
  } else if (m.charge_mode != 0) {
    throw std::runtime_error("Invalid charge_mode in NNMTP2 file: " +
                              std::to_string(m.charge_mode));
  }

  file.close();
  return m;
}

// ---------------------------------------------------------------------
// Elementary math
// ---------------------------------------------------------------------

inline double silu(double x) {
  double s = 1.0 / (1.0 + std::exp(-x));
  return x * s;
}

// Numerically stable softplus: log(1+exp(x))
inline double softplus(double x) {
  if (x > 20.0) return x;
  if (x < -20.0) return std::exp(x);
  return std::log1p(std::exp(x));
}

inline double cutoff_fn(double r, double r_max) {
  if (r >= r_max) return 0.0;
  double x = r / r_max;
  double t = 1.0 - x * x;
  return t * t;
}

inline double dcutoff_dr(double r, double r_max) {
  if (r >= r_max) return 0.0;
  double x = r / r_max;
  return -4.0 * x * (1.0 - x * x) / r_max;
}

// Chebyshev basis T_0..T_{n-1} evaluated at the clamped-affine map of r, plus
// dT_k/dr. When r is outside [r_min, r_max] the affine argument is clamped so
// the derivative w.r.t. r is zero there (matches v1's convention).
inline void chebyshev_basis_and_deriv(double r, double r_min, double r_max, int n,
                                       double *basis, double *dbasis_dr) {
  double x = 2.0 * (r - r_min) / (r_max - r_min) - 1.0;
  double dx_dr = (r >= r_min && r <= r_max) ? 2.0 / (r_max - r_min) : 0.0;
  if (x < -1.0) x = -1.0;
  if (x > 1.0) x = 1.0;

  basis[0] = 1.0;
  dbasis_dr[0] = 0.0;
  if (n > 1) {
    basis[1] = x;
    dbasis_dr[1] = dx_dr;
  }
  for (int i = 2; i < n; i++) {
    basis[i] = 2.0 * x * basis[i - 1] - basis[i - 2];
    dbasis_dr[i] = 2.0 * (basis[i - 1] * dx_dr + x * dbasis_dr[i - 1]) - dbasis_dr[i - 2];
  }
}

// ZBL pair energy and dE/dr (sign convention: e_zbl is the *raw* switched
// pair energy; caller applies the 0.5 double-counting factor for a full
// neighbor list, matching v1 and the Python zbl.py 0.5 prefactor).
inline void zbl_pair(double r, int Z_i, int Z_j, double r_inner, double r_outer,
                      double &e_zbl, double &de_zbl_dr) {
  double Zi = (double)Z_i, Zj = (double)Z_j;
  double a = 0.4543 * 0.529 / (std::pow(Zi, 0.23) + std::pow(Zj, 0.23));
  double x = r / a;

  static const double c[4] = {0.1818, 0.5099, 0.2802, 0.02817};
  static const double d[4] = {-3.2, -0.9423, -0.4028, -0.2016};

  double phi = 0.0, dphi_dx = 0.0;
  for (int k = 0; k < 4; k++) {
    double ex = std::exp(d[k] * x);
    phi += c[k] * ex;
    dphi_dx += c[k] * d[k] * ex;
  }
  double dphi_dr = dphi_dx / a;

  double coulomb = 14.3996 * Zi * Zj;
  double r_safe = (r < 1e-6) ? 1e-6 : r;
  double e_raw = coulomb / r_safe * phi;
  double de_raw = coulomb * (-phi / (r_safe * r_safe) + dphi_dr / r_safe);

  double sw, dsw_dr;
  if (r <= r_inner) {
    sw = 1.0;
    dsw_dr = 0.0;
  } else if (r >= r_outer) {
    sw = 0.0;
    dsw_dr = 0.0;
  } else {
    double t = (r - r_inner) / (r_outer - r_inner);
    double omt = 1.0 - t;
    sw = omt * omt * omt * (1.0 + 3.0 * t + 6.0 * t * t);
    double dsw_dt = -3.0 * omt * omt * (1.0 + 3.0 * t + 6.0 * t * t) + omt * omt * omt * (3.0 + 12.0 * t);
    dsw_dr = dsw_dt / (r_outer - r_inner);
  }

  e_zbl = e_raw * sw;
  de_zbl_dr = de_raw * sw + e_raw * dsw_dr;
}

// ---------------------------------------------------------------------
// Generic MLP: Linear -> SiLU -> Linear -> SiLU -> ... -> Linear (last
// layer has no activation). weights = [W0,b0,W1,b1,...], W row-major
// [out_dim x in_dim].
// ---------------------------------------------------------------------

// General multi-output forward (last layer may have any out_dim, e.g. 2 for
// the merged qeq head's [chi, raw_eta]).
inline void mlp_forward_vec(const std::vector<std::vector<double>> &weights, const double *input,
                             int input_dim, std::vector<double> &output) {
  std::vector<double> current(input, input + input_dim);
  int n_layers = (int)weights.size() / 2;
  for (int layer = 0; layer < n_layers; layer++) {
    const auto &W = weights[layer * 2];
    const auto &b = weights[layer * 2 + 1];
    int out_dim = (int)b.size();
    int in_dim = (int)current.size();
    std::vector<double> next(out_dim);
    for (int o = 0; o < out_dim; o++) {
      double sum = b[o];
      for (int i = 0; i < in_dim; i++) sum += W[o * in_dim + i] * current[i];
      if (layer < n_layers - 1) sum = silu(sum);
      next[o] = sum;
    }
    current = next;
  }
  output = current;
}

inline double mlp_forward(const std::vector<std::vector<double>> &weights, const double *input,
                           int input_dim) {
  std::vector<double> out;
  mlp_forward_vec(weights, input, input_dim, out);
  return out[0];
}

// MLP forward + backward for an arbitrary output gradient. `grad_output` must
// hold exactly one entry per output of the final layer (1 for the energy MLP,
// 2 for the merged qeq head's [chi, raw_eta]) -- it is checked, since a short
// grad_output would otherwise be read past its end. `output` receives the
// forward pass and `grad_input` the vector-Jacobian product
// grad_output^T dOut/d(input).
inline void mlp_forward_backward_vec(const std::vector<std::vector<double>> &weights,
                                      const double *input, int input_dim,
                                      const std::vector<double> &grad_output,
                                      double *grad_input, std::vector<double> &output) {
  int n_layers = (int)weights.size() / 2;

  std::vector<std::vector<double>> pre_acts(n_layers);
  std::vector<std::vector<double>> acts(n_layers + 1);
  acts[0].assign(input, input + input_dim);

  for (int layer = 0; layer < n_layers; layer++) {
    const auto &W = weights[layer * 2];
    const auto &b = weights[layer * 2 + 1];
    int out_dim = (int)b.size();
    int in_dim = (int)acts[layer].size();
    pre_acts[layer].resize(out_dim);
    acts[layer + 1].resize(out_dim);
    for (int o = 0; o < out_dim; o++) {
      double sum = b[o];
      for (int i = 0; i < in_dim; i++) sum += W[o * in_dim + i] * acts[layer][i];
      pre_acts[layer][o] = sum;
      if (layer < n_layers - 1) {
        double sig = 1.0 / (1.0 + std::exp(-sum));
        acts[layer + 1][o] = sum * sig;
      } else {
        acts[layer + 1][o] = sum;
      }
    }
  }

  output = acts[n_layers];
  if (grad_output.size() != acts[n_layers].size())
    throw std::runtime_error(
        "mlp_forward_backward_vec: grad_output has " + std::to_string(grad_output.size()) +
        " entries but this MLP has " + std::to_string(acts[n_layers].size()) + " outputs");

  std::vector<double> grad_out = grad_output;
  for (int layer = n_layers - 1; layer >= 0; layer--) {
    const auto &W = weights[layer * 2];
    const auto &b = weights[layer * 2 + 1];
    int out_dim = (int)b.size();
    int in_dim = (int)acts[layer].size();

    std::vector<double> grad_pre(out_dim);
    for (int o = 0; o < out_dim; o++) {
      if (layer < n_layers - 1) {
        double z = pre_acts[layer][o];
        double sig = 1.0 / (1.0 + std::exp(-z));
        double dsilu = sig + z * sig * (1.0 - sig);
        grad_pre[o] = grad_out[o] * dsilu;
      } else {
        grad_pre[o] = grad_out[o];
      }
    }

    std::vector<double> grad_in(in_dim, 0.0);
    for (int i = 0; i < in_dim; i++)
      for (int o = 0; o < out_dim; o++) grad_in[i] += W[o * in_dim + i] * grad_pre[o];
    grad_out = grad_in;
  }

  for (int i = 0; i < input_dim; i++) grad_input[i] = grad_out[i];
}

// Scalar-output convenience wrapper: energy = out[0], grad_input = dE/d(input).
inline void mlp_forward_backward(const std::vector<std::vector<double>> &weights,
                                  const double *input, int input_dim, double *grad_input,
                                  double &energy) {
  std::vector<double> out;
  mlp_forward_backward_vec(weights, input, input_dim, std::vector<double>{1.0}, grad_input, out);
  energy = out[0];
}

// ---------------------------------------------------------------------
// Per-atom descriptor + energy + analytic force gradient
// ---------------------------------------------------------------------

// Raw neighbor input: displacement dx,dy,dz = x_j - x_i (already resolved
// through any periodic shift), and the neighbor's species index (0-based
// index into the model's species_list, NOT the atomic number).
struct NeighborRaw {
  int jtype;
  double dx, dy, dz;
};

struct AtomResult {
  double e_i = 0.0;
  std::vector<double> full_input;                    // [descriptor_dim + embed_dim]
  std::vector<std::array<double, 3>> neighbor_dE_dr;  // dE_i/dr_j, same order as input neighbors
};

// Per-neighbor radial data, cached by the descriptor pass for the force pass.
struct NeighData {
  double r = 0.0, ux = 0.0, uy = 0.0, uz = 0.0;
  std::vector<double> f_mu, df_mu_dr;
};

// Everything compute_atom_energy_forces needs from compute_atom_features.
struct AtomWork {
  std::vector<NeighData> nd;
  std::vector<double> M0, M1, M2;
  std::vector<double> full_input;  // [descriptor_dim + embed_dim]
};

// Per-site Qeq quantities for an energy_qeq model. The caller fills these
// AFTER the global charge solve (which needs chi/eta of every atom in the
// system) and hands them to compute_atom_energy_forces.
struct QeqSite {
  double chi = 0.0;
  double eta = 1.0;
  double deta_draw = 0.0;  // d(eta)/d(raw_eta) = sigmoid(raw_eta), for the chain rule
  double q = 0.0;
};

// Phase 1: moment tensors, cached radial data, and the per-atom feature
// vector [descriptor, species_embedding]. No MLP is evaluated here, so an
// energy_qeq model can solve its charges from the resulting features before
// the force pass runs.
inline void compute_atom_features(const Model2 &m, int itype,
                                   const std::vector<NeighborRaw> &neighbors, AtomWork &w) {
  const int n_mu = m.n_radial_funcs;
  const int n_pairs = m.n_species * m.n_species;
  const int n_basis = m.n_radial_basis;

  std::vector<double> &M0 = w.M0;
  std::vector<double> &M1 = w.M1;
  std::vector<double> &M2 = w.M2;
  M0.assign(n_mu, 0.0);
  M1.assign(n_mu * 3, 0.0);
  M2.assign(n_mu * 9, 0.0);

  std::vector<NeighData> &nd = w.nd;
  nd.assign(neighbors.size(), NeighData());

  std::vector<double> basis(n_basis), dbasis_dr(n_basis);

  for (size_t k = 0; k < neighbors.size(); k++) {
    const auto &nb = neighbors[k];
    double r = std::sqrt(nb.dx * nb.dx + nb.dy * nb.dy + nb.dz * nb.dz);
    NeighData &d = nd[k];
    d.f_mu.assign(n_mu, 0.0);
    d.df_mu_dr.assign(n_mu, 0.0);
    if (r >= m.r_max || r < 1e-8) {
      d.r = r;
      continue;
    }
    double fc = cutoff_fn(r, m.r_max);
    double dfc_dr = dcutoff_dr(r, m.r_max);
    double ri = 1.0 / r;
    double ux = nb.dx * ri, uy = nb.dy * ri, uz = nb.dz * ri;
    d.r = r;
    d.ux = ux;
    d.uy = uy;
    d.uz = uz;

    chebyshev_basis_and_deriv(r, m.r_min, m.r_max, n_basis, basis.data(), dbasis_dr.data());

    int pair_idx = itype * m.n_species + nb.jtype;
    for (int mu = 0; mu < n_mu; mu++) {
      double fm = 0.0, dfm = 0.0;
      for (int b = 0; b < n_basis; b++) {
        int cidx = mu * n_pairs * n_basis + pair_idx * n_basis + b;
        double c = m.radial_coeffs[cidx];
        fm += c * basis[b] * fc;
        dfm += c * (dbasis_dr[b] * fc + basis[b] * dfc_dr);
      }
      d.f_mu[mu] = fm;
      d.df_mu_dr[mu] = dfm;

      M0[mu] += fm;
      M1[mu * 3 + 0] += fm * ux;
      M1[mu * 3 + 1] += fm * uy;
      M1[mu * 3 + 2] += fm * uz;
      M2[mu * 9 + 0] += fm * ux * ux;
      M2[mu * 9 + 4] += fm * uy * uy;
      M2[mu * 9 + 8] += fm * uz * uz;
      M2[mu * 9 + 1] += fm * ux * uy;
      M2[mu * 9 + 2] += fm * ux * uz;
      M2[mu * 9 + 5] += fm * uy * uz;
      M2[mu * 9 + 3] += fm * uy * ux;
      M2[mu * 9 + 6] += fm * uz * ux;
      M2[mu * 9 + 7] += fm * uz * uy;
    }
  }

  // --- Build descriptor: [M0 (n_mu), ||M1||^2 (n_mu), M1 cross dots
  //     (n_mu*(n_mu-1)/2), ||M2||_F^2 (n_mu)] --- matches descriptor.py order.
  w.full_input.resize(m.total_input_dim());
  int idx = 0;
  for (int mu = 0; mu < n_mu; mu++) w.full_input[idx++] = M0[mu];
  for (int mu = 0; mu < n_mu; mu++) {
    double sq = 0;
    for (int a = 0; a < 3; a++) sq += M1[mu * 3 + a] * M1[mu * 3 + a];
    w.full_input[idx++] = sq;
  }
  for (int mu1 = 0; mu1 < n_mu; mu1++)
    for (int mu2 = mu1 + 1; mu2 < n_mu; mu2++) {
      double dot = 0;
      for (int a = 0; a < 3; a++) dot += M1[mu1 * 3 + a] * M1[mu2 * 3 + a];
      w.full_input[idx++] = dot;
    }
  for (int mu = 0; mu < n_mu; mu++) {
    double fro = 0;
    for (int a = 0; a < 9; a++) fro += M2[mu * 9 + a] * M2[mu * 9 + a];
    w.full_input[idx++] = fro;
  }
  // species embedding
  for (int d = 0; d < m.embed_dim; d++)
    w.full_input[idx++] = m.species_embed[itype * m.embed_dim + d];
}

// Phase 2: atom i's contribution to the total energy (including its own ZBL
// share, energy_shift and, for an energy_qeq model, its Qeq site energy) plus
// the per-neighbor gradient dE_i/dr_j. The caller accumulates:
// f[i] += sum_j dE_i/dr_j ; f[j] -= dE_i/dr_j (the standard "atom-centered"
// bookkeeping: summing over ALL atoms i as centers recovers the exact
// total-energy gradient with no double counting, provided each atom's
// neighbor list is the FULL list, i.e. j appears once per periodic image
// within r_max regardless of i<j ordering).
//
// `site` is required (and used) only when m.energy_qeq is set; it must carry
// the charge from the GLOBAL solve, not a per-atom guess.
inline AtomResult compute_atom_energy_forces(const Model2 &m, int itype,
                                              const std::vector<NeighborRaw> &neighbors,
                                              const AtomWork &w,
                                              const QeqSite *site = nullptr) {
  const int n_mu = m.n_radial_funcs;
  const std::vector<NeighData> &nd = w.nd;
  const std::vector<double> &M1 = w.M1;
  const std::vector<double> &M2 = w.M2;

  AtomResult res;
  res.full_input = w.full_input;

  // --- Energy MLP forward + backward ---
  std::vector<double> grad_input(m.total_input_dim());
  double e_i;
  mlp_forward_backward(m.energy_mlp_weights, w.full_input.data(), m.total_input_dim(),
                        grad_input.data(), e_i);
  e_i += m.energy_shift[itype];

  // --- Qeq site energy chi_i q_i + 1/2 eta_i q_i^2 (energy_qeq models only) ---
  // Its position gradient is taken at FIXED q (envelope theorem, see the
  // format comment at the top): backprop the chi/eta head with per-output
  // weights q_i and 1/2 q_i^2 * d(eta)/d(raw_eta), then add the result to the
  // energy head's gradient so the descriptor chain rule below runs once.
  if (m.energy_qeq) {
    if (site == nullptr)
      throw std::runtime_error(
          "compute_atom_energy_forces: this model has energy_qeq set, which needs the "
          "globally solved per-atom charge (QeqSite) -- caller passed none");
    const double q = site->q;
    e_i += site->chi * q + 0.5 * site->eta * q * q;
    const std::vector<double> grad_out = {q, 0.5 * q * q * site->deta_draw};
    std::vector<double> grad_qeq(m.total_input_dim()), qeq_out;
    mlp_forward_backward_vec(m.qeq_mlp_weights, w.full_input.data(), m.total_input_dim(),
                              grad_out, grad_qeq.data(), qeq_out);
    for (int d = 0; d < m.total_input_dim(); d++) grad_input[d] += grad_qeq[d];
  }

  const double *dE_dD = grad_input.data();  // dE/d(descriptor), first descriptor_dim entries

  // --- ZBL energy (0.5 factor for full neighbor list double counting) ---
  double e_zbl_total = 0.0;
  if (m.use_zbl) {
    for (size_t k = 0; k < neighbors.size(); k++) {
      if (nd[k].r >= m.zbl_r_outer) continue;
      double e_zbl, de_zbl_dr;
      zbl_pair(nd[k].r, m.species_Z[itype], m.species_Z[neighbors[k].jtype], m.zbl_r_inner,
                m.zbl_r_outer, e_zbl, de_zbl_dr);
      e_zbl_total += 0.5 * e_zbl;
    }
  }
  e_i += e_zbl_total;
  res.e_i = e_i;

  // --- Analytic forces: dE_i/dr_j for each neighbor ---
  int cross_base = 2 * n_mu;
  int n_cross = n_mu * (n_mu - 1) / 2;
  int frob_base = cross_base + n_cross;

  res.neighbor_dE_dr.assign(neighbors.size(), {0.0, 0.0, 0.0});

  for (size_t k = 0; k < neighbors.size(); k++) {
    const auto &d = nd[k];
    if (d.r >= m.r_max || d.r < 1e-8) continue;
    double r = d.r, ri = 1.0 / r;
    double u[3] = {d.ux, d.uy, d.uz};

    double fx = 0.0, fy = 0.0, fz = 0.0;

    // Precompute dM1_all[mu][a][dim] = d(M1[mu,a])/dr_j[dim]
    std::vector<std::array<std::array<double, 3>, 3>> dM1_all(n_mu);
    for (int mu = 0; mu < n_mu; mu++) {
      double fm = d.f_mu[mu], dfm = d.df_mu_dr[mu];
      for (int dim = 0; dim < 3; dim++)
        for (int a = 0; a < 3; a++) {
          double delta_ad = (a == dim) ? 1.0 : 0.0;
          dM1_all[mu][a][dim] = dfm * u[dim] * u[a] + fm * (delta_ad - u[a] * u[dim]) * ri;
        }
    }

    double grad3[3] = {0.0, 0.0, 0.0};

    // nu=0
    for (int mu = 0; mu < n_mu; mu++) {
      double dE_dM0 = dE_dD[mu];
      double dfm = d.df_mu_dr[mu];
      grad3[0] += dE_dM0 * dfm * u[0];
      grad3[1] += dE_dM0 * dfm * u[1];
      grad3[2] += dE_dM0 * dfm * u[2];
    }

    // nu=1 self: |M1_mu|^2
    for (int mu = 0; mu < n_mu; mu++) {
      double dE_dM1sq = dE_dD[n_mu + mu];
      for (int dim = 0; dim < 3; dim++) {
        double g = 0.0;
        for (int a = 0; a < 3; a++) g += 2.0 * M1[mu * 3 + a] * dM1_all[mu][a][dim];
        grad3[dim] += dE_dM1sq * g;
      }
    }

    // nu=1 cross: M1_mu1 . M1_mu2
    {
      int cidx = 0;
      for (int mu1 = 0; mu1 < n_mu; mu1++)
        for (int mu2 = mu1 + 1; mu2 < n_mu; mu2++) {
          double dE_dcross = dE_dD[cross_base + cidx];
          for (int dim = 0; dim < 3; dim++) {
            double g = 0.0;
            for (int a = 0; a < 3; a++) {
              g += M1[mu2 * 3 + a] * dM1_all[mu1][a][dim];
              g += M1[mu1 * 3 + a] * dM1_all[mu2][a][dim];
            }
            grad3[dim] += dE_dcross * g;
          }
          cidx++;
        }
    }

    // nu=2: ||M2_mu||_F^2 = sum_ab M2_mu[a,b]^2.
    // dD_mu/dr_j[c] = 2*[ f'_mu * S * u[c] + (f_mu/r) * (2*V[c] - 2*S*u[c]) ]
    // with S = u^T M2_mu u, V = M2_mu . u (M2_mu symmetric 3x3).
    for (int mu = 0; mu < n_mu; mu++) {
      double dE_dFrob = dE_dD[frob_base + mu];
      const double *M2mu = &M2[mu * 9];
      double V[3] = {0.0, 0.0, 0.0};
      for (int a = 0; a < 3; a++)
        for (int b = 0; b < 3; b++) V[a] += M2mu[a * 3 + b] * u[b];
      double S = u[0] * V[0] + u[1] * V[1] + u[2] * V[2];
      double fm = d.f_mu[mu], dfm = d.df_mu_dr[mu];
      for (int c = 0; c < 3; c++) {
        double g = 2.0 * (dfm * S * u[c] + (fm * ri) * (2.0 * V[c] - 2.0 * S * u[c]));
        grad3[c] += dE_dFrob * g;
      }
    }

    fx = grad3[0];
    fy = grad3[1];
    fz = grad3[2];

    // ZBL: dE_i/dr_j += d(0.5*ZBL(r_ij))/dr_j = 0.5 * de_zbl_dr * u
    if (m.use_zbl && d.r < m.zbl_r_outer) {
      double e_zbl, de_zbl_dr;
      zbl_pair(d.r, m.species_Z[itype], m.species_Z[neighbors[k].jtype], m.zbl_r_inner,
                m.zbl_r_outer, e_zbl, de_zbl_dr);
      // dE_i/dr_j = d(0.5*ZBL(r))/dr_j = 0.5 * de_zbl_dr * u
      double fzbl = 0.5 * de_zbl_dr;
      fx += fzbl * d.ux;
      fy += fzbl * d.uy;
      fz += fzbl * d.uz;
    }

    res.neighbor_dE_dr[k] = {fx, fy, fz};
  }

  return res;
}

// Single-call convenience wrapper (phase 1 + phase 2). Only valid for models
// whose energy does not depend on the charges; an energy_qeq model needs the
// global charge solve between the two phases and must call them separately.
inline AtomResult compute_atom(const Model2 &m, int itype,
                                const std::vector<NeighborRaw> &neighbors) {
  if (m.energy_qeq)
    throw std::runtime_error(
        "compute_atom: this model has energy_qeq set, so its energy depends on the "
        "globally solved charges -- use compute_atom_features + the global Qeq solve "
        "+ compute_atom_energy_forces instead");
  AtomWork w;
  compute_atom_features(m, itype, neighbors, w);
  return compute_atom_energy_forces(m, itype, neighbors, w, nullptr);
}

// ---------------------------------------------------------------------
// Charge heads. Forward-only (never contributing to energy/forces) EXCEPT for
// a qeq model exported with energy_qeq, where the site energy built from these
// chi/eta values is part of the PES.
// ---------------------------------------------------------------------

inline double local_charge_raw(const Model2 &m, const double *full_input) {
  return mlp_forward(m.local_mlp_weights, full_input, m.total_input_dim());
}

inline void qeq_params(const Model2 &m, const double *full_input, double &chi, double &eta) {
  // Merged head: one MLP, final layer has 2 outputs [chi, raw_eta] -- see
  // chargedistill.models.charge_heads.ChargeHead.qeq_params.
  std::vector<double> out;
  mlp_forward_vec(m.qeq_mlp_weights, full_input, m.total_input_dim(), out);
  chi = out[0];
  eta = softplus(out[1]) + m.eta_floor;
}

// As qeq_params, plus d(eta)/d(raw_eta) = sigmoid(raw_eta) -- the extra factor
// the energy_qeq force pass needs to backprop through the softplus.
inline void qeq_params_grad(const Model2 &m, const double *full_input, QeqSite &site) {
  std::vector<double> out;
  mlp_forward_vec(m.qeq_mlp_weights, full_input, m.total_input_dim(), out);
  site.chi = out[0];
  site.eta = softplus(out[1]) + m.eta_floor;
  site.deta_draw = 1.0 / (1.0 + std::exp(-out[1]));
}

}  // namespace nnmtp2

#endif  // NNMTP2_CORE_H
