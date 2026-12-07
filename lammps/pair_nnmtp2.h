/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS pair_style for NN-MTP2 (charge-aware Neural Network Moment Tensor
   Potential). Pure C++ implementation -- no LibTorch, no Python.

   Forked from pair_nnmtp.cpp/h (format NNMTP1, v1). See nnmtp2_core.h for
   the full description of what changed (Frobenius nu=2 invariant, force-free
   charge heads) and the NNMTP2 binary format.
------------------------------------------------------------------------- */

#ifdef PAIR_CLASS
// clang-format off
PairStyle(nnmtp2,PairNNMTP2);
// clang-format on
#else

#ifndef LMP_PAIR_NNMTP2_H
#define LMP_PAIR_NNMTP2_H

#include "pair.h"
#include <string>
#include <vector>

#include "nnmtp2_core.h"

namespace LAMMPS_NS {

class PairNNMTP2 : public Pair {
 public:
  PairNNMTP2(class LAMMPS *);
  ~PairNNMTP2() override;

  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;

  // No pack_reverse_comm/unpack_reverse_comm override: plain force
  // accumulation (this pair style writes directly into atom->f, including
  // ghost slots) is handled automatically by LAMMPS's own Verlet-level
  // comm->reverse_comm() once per step -- see the long comment in
  // PairNNMTP2::compute() for why manually calling comm->reverse_comm(this)
  // here would double-count every ghost-mediated force contribution.

 protected:
  nnmtp2::Model2 model;
  std::vector<int> type_map;  // LAMMPS atom type -> model species index
  double total_charge;        // Q, set via pair_style argument (default 0.0)

  void allocate();
};

}  // namespace LAMMPS_NS

#endif
#endif
