"""Run configuration: a dataclass plus YAML (de)serialisation.

A single config drives sampling -> labelling -> caching -> training -> eval for
one system, so experiments are reproducible from a versioned ``.yaml``.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import List


@dataclass
class ModelConfig:
    species_list: List[int]
    n_radial_basis: int = 12
    n_radial_funcs: int = 8
    r_max: float = 6.0
    hidden_dims: List[int] = field(default_factory=lambda: [64, 32])
    embed_dim: int = 16
    activation: str = "silu"
    zbl: bool = True
    nu_max: int = 2
    zbl_r_inner: float = 0.5
    zbl_r_outer: float = 3.0
    charge: bool = True
    charge_mode: str = "local"   # "local" (local head) or "qeq" (Qeq head)
    energy_qeq: bool = False     # add the Qeq site energy to the PES (qeq mode only)


@dataclass
class TrainConfig:
    epochs: int = 300
    lr: float = 0.005
    energy_weight: float = 1e-5
    force_weight: float = 10.0
    charge_weight: float = 1.0
    patience: int = 40
    batch_size: int = 32
    val_split: float = 0.1
    seed: int = 42


@dataclass
class Config:
    name: str
    structure: str                 # relaxed structure file (POSCAR/cif/...)
    teacher: str = "QET-PES-MatQ"
    n_rattle: int = 200
    model: ModelConfig = None
    train: TrainConfig = None

    def __post_init__(self):
        if isinstance(self.model, dict):
            self.model = ModelConfig(**self.model)
        if isinstance(self.train, dict):
            self.train = TrainConfig(**self.train)

    @classmethod
    def from_yaml(cls, path):
        import yaml
        with open(path) as f:
            return cls(**yaml.safe_load(f))

    def to_yaml(self, path):
        import yaml
        with open(path, "w") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False)
