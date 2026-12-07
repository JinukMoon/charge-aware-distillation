"""Import surface + a tiny end-to-end forward on a 2-atom cell."""
import pytest
import torch

import chargedistill
from chargedistill import NNMTP
from chargedistill.models import MTPDescriptor, ChargeHead  # noqa: F401
from chargedistill.train import compute_loss, train_student  # noqa: F401
from chargedistill.eval import evaluate  # noqa: F401


def test_version():
    assert isinstance(chargedistill.__version__, str)


def test_nnmtp_forward_with_charge():
    model = NNMTP(species_list=[1, 8], n_radial_basis=6, n_radial_funcs=4, r_max=5.0,
                  hidden_dims=[16, 8], embed_dim=4, zbl=False, charge=True, charge_mode="qeq")
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    cell = torch.eye(3, dtype=torch.float32) * 10.0
    species = torch.tensor([1, 8])
    ni = torch.tensor([[0, 1], [1, 0]])
    ns = torch.zeros(2, 3, dtype=torch.float32)
    out = model(pos, cell, species, ni, ns, compute_forces=True)
    assert out["forces"].shape == (2, 3)
    assert out["charges"].shape == (2,)
    assert abs(out["charges"].sum().item()) < 1e-4   # neutral by construction


def test_charge_false_has_no_charges():
    model = NNMTP(species_list=[1, 8], n_radial_basis=6, n_radial_funcs=4, r_max=5.0,
                  hidden_dims=[16, 8], embed_dim=4, zbl=False, charge=False)
    assert model.use_charge is False


def test_unknown_species_raises():
    model = NNMTP(species_list=[1, 8], n_radial_basis=6, n_radial_funcs=4, r_max=5.0,
                  hidden_dims=[16, 8], embed_dim=4, zbl=False, charge=False)
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    cell = torch.eye(3, dtype=torch.float32) * 10.0
    species = torch.tensor([1, 6])   # C not in species_list
    ni = torch.tensor([[0, 1], [1, 0]])
    ns = torch.zeros(2, 3, dtype=torch.float32)
    with pytest.raises(ValueError, match="not in the model's species_list"):
        model(pos, cell, species, ni, ns, compute_forces=False)
