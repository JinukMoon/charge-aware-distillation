"""chargedistill --- charge-aware knowledge distillation of foundation interatomic potentials.

Distil per-atom charge (not just energy/forces) from a charge-aware foundation
potential (QET) into a fast, deployable moment-tensor student.

Subpackages
-----------
models    : NN-MTP student (descriptor, ZBL, charge heads, two-head model)
teachers  : charge-aware teachers (QET) that label E/F/charge
data      : sampling + neighbour-list caching (with per-atom charge)
train     : multi-task loss, weighting, training loop
eval      : energy/force/charge parity metrics
export    : LAMMPS pair_nnmtp binary export
"""
from .models import NNMTP, ChargeHead
from .config import Config, ModelConfig, TrainConfig

__version__ = "0.1.0"
__all__ = ["NNMTP", "ChargeHead", "Config", "ModelConfig", "TrainConfig", "__version__"]
