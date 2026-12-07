# `model.bin` format (`NNMTP2`)

The binary file that `pair_style nnmtp2` reads. It is written by
`chargedistill.export.lammps.export_v2(model, config, path)` and read by
`nnmtp2::load_model_v2()` in `lammps/nnmtp2_core.h`. Those two functions are
the normative definition; this page restates them. `tools/read_model_bin.py` parses a file
against this description and checks that every byte is consumed.

## Encoding

- Byte order: little-endian (the exporter uses Python `struct` native order on x86-64; the
  reader uses a raw `ifstream::read` into `int`/`double`). No padding, no alignment.
- `int32` = 4-byte signed integer; `float64` = 8-byte IEEE-754 double.
- `vec` = `int32 n` followed by `n` x `float64`. Tensors are flattened in PyTorch
  (row-major, C) order.
- Units: lengths in Angstrom, energies in eV, charges in elementary charges *e*.

## Layout

| # | field | type | meaning |
|---|---|---|---|
| 1 | magic | 6 bytes | ASCII `NNMTP2` (the reader rejects anything else, including v1 `NNMTP1`) |
| 2 | `n_species` | int32 | number of species S |
| 3 | `species_Z` | int32[S] | atomic numbers, in the model's training `species_list` order |
| 4 | `n_radial_basis` | int32 | Chebyshev basis size B |
| 5 | `n_radial_funcs` | int32 | number of radial functions n_mu |
| 6 | `r_min` | float64 | lower end of the Chebyshev interval (A) |
| 7 | `r_max` | float64 | cutoff radius (A) |
| 8 | `descriptor_dim` | int32 | D = n_mu + n_mu + n_mu(n_mu-1)/2 + n_mu (for nu_max = 2) |
| 9 | `embed_dim` | int32 | species-embedding width E |
| 10 | `zbl_flag` | int32 | 0/1 |
| 10a | `zbl_r_inner`, `zbl_r_outer` | float64, float64 | only if `zbl_flag` = 1: ZBL switching window (A) |
| 11 | `n_energy_mlp_layers` | int32 | L = number of Linear layers of the energy MLP |
| 12 | `energy_mlp_dims` | int32[L+1] | layer widths, first = D + E, last = 1 (informational) |
| 13 | `radial_coeffs` | vec | shape [n_mu, S*S, B] (pair index = i_species * S + j_species) |
| 14 | `species_embed` | vec | shape [S, E] |
| 15 | `energy_shift` | vec | shape [S], per-species energy offset (eV) |
| 16 | `n_energy_params` | int32 | 2L |
| 17 | energy MLP | vec x 2L | W0, b0, W1, b1, ...; W is [out, in] |
| 18 | `charge_mode` | int32 | 0 = no charge head, 1 = local head, 2 = Qeq head |
| 19 (mode 1) | `n_local_params` | int32 | then vec x n: local-head MLP W0, b0, ...; final layer has 1 output |
| 19 (mode 2) | `qeq_head_layout` | int32 | 2 = merged chi/eta MLP; 3 = merged + `energy_qeq` field; 1 = legacy split heads (reserved, rejected) |
| 19a (layout 3) | `energy_qeq` | int32 | 0/1: Qeq site energy is part of the PES |
| 19b (mode 2) | `eta_floor` | float64 | must be > 0 |
| 19c (mode 2) | `n_qeq_params` | int32 | then vec x n: merged MLP W0, b0, ...; final layer has exactly 2 outputs (chi, raw_eta) |

The exporter writes layout 2 whenever `energy_qeq` is off, so such files are byte-identical
to those of the earlier exporter; layout 3 is written only for `energy_qeq` models, which
`pair_style nnmtp2` evaluates including the site-energy forces. Every released student uses
`energy_qeq` off except the Q-dependent-PES pilot `11_causal_pilot/student_causal.bin` (and the
test fixture `lammps/referenceEQ_qeq.bin`).

## What the reader computes

For atom i of species s_i with neighbours j (full neighbour list, r_ij < r_max):

- Radial functions: f_mu(r) = sum_b c[mu, s_i*S + s_j, b] T_b(x) f_c(r), with T_b the
  Chebyshev polynomials of x = 2 (r - r_min)/(r_max - r_min) - 1 (x clipped to [-1, 1]) and
  f_c(r) = (1 - (r/r_max)^2)^2.
- Moments with unit vectors u = r_ij / r_ij: M0_mu = sum_j f_mu, M1_mu = sum_j f_mu u,
  M2_mu = sum_j f_mu u u^T.
- Descriptor (this order): M0_mu (n_mu); |M1_mu|^2 (n_mu); M1_mu1 . M1_mu2 for mu1 < mu2
  (n_mu(n_mu-1)/2); ||M2_mu||_F^2 (n_mu). The input of every MLP is
  [descriptor, species_embed[s_i]] (length D + E).
- MLPs: Linear -> SiLU -> ... -> Linear (no activation after the last layer).
- Energy: E_i = MLP_E(input) + energy_shift[s_i] + 1/2 sum_j E_ZBL(r_ij) (ZBL only if
  `zbl_flag`, only for r_ij < zbl_r_outer, Ziegler-Biersack-Littmark universal screening,
  switched off smoothly between `zbl_r_inner` and `zbl_r_outer`). Forces are the analytic
  negative gradient of sum_i E_i.
- Local head (mode 1): q_i = q_raw_i - (sum_k q_raw_k - Q)/N, with q_raw_i = MLP_q(input),
  N the number of atoms and Q the total charge given as the `pair_style nnmtp2 Q` argument.
- Qeq head (mode 2): (chi_i, raw_eta_i) = MLP_qeq(input), eta_i = softplus(raw_eta_i) +
  eta_floor; q_i = (mu - chi_i)/eta_i with mu = (Q + sum_k chi_k/eta_k) / sum_k 1/eta_k.
- Charges are written to `atom->q` of owned atoms on every `compute()`; with `energy_qeq` off
  they do not enter energy or forces.

## Element mapping in LAMMPS

`pair_coeff * * model.bin El1 El2 ...` maps LAMMPS atom types 1..N to element symbols in any
order; each symbol is looked up against `species_Z`.
