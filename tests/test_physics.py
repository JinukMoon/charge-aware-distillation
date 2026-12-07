"""Physics regression tests: descriptor invariance, ZBL/energy consistency,
and the Q-dependent PES (energy_qeq)."""
import pytest
import torch

from chargedistill import NNMTP
from chargedistill.models import MTPDescriptor


def _random_cluster(n=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    pos = torch.rand(n, 3, generator=g) * 4.0
    species = torch.tensor([11, 17] * (n // 2))
    ni = torch.tensor([[i, j] for i in range(n) for j in range(n) if i != j])
    ns = torch.zeros(len(ni), 3)
    cell = torch.eye(3) * 20.0
    return pos, cell, species, ni, ns


def _model(seed=0, **kw):
    torch.manual_seed(seed)
    return NNMTP(species_list=[11, 17], n_radial_basis=6, n_radial_funcs=4, r_max=5.0,
                 hidden_dims=[16, 8], embed_dim=4, **kw)


def test_descriptor_rotation_invariance():
    torch.manual_seed(0)
    d = MTPDescriptor([11, 17], n_radial_basis=6, n_radial_funcs=4, r_max=5.0, nu_max=2)
    pos, cell, species, ni, ns = _random_cluster()
    out = d(pos, cell, species, ni, ns)
    # random rotation via QR
    A = torch.randn(3, 3, generator=torch.Generator().manual_seed(1))
    R, _ = torch.linalg.qr(A)
    out_rot = d(pos @ R.T, cell, species, ni, ns)
    assert torch.allclose(out, out_rot, atol=1e-5)


def test_nu2_block_is_not_redundant():
    """||M2||^2_F must NOT reduce to M0 (the pre-fix trace variant did)."""
    torch.manual_seed(0)
    n_mu = 4
    d = MTPDescriptor([11, 17], n_radial_basis=6, n_radial_funcs=n_mu, r_max=5.0, nu_max=2)
    pos, cell, species, ni, ns = _random_cluster()
    out = d(pos, cell, species, ni, ns)
    M0, nu2 = out[:, :n_mu], out[:, -n_mu:]
    assert not torch.allclose(M0, nu2, atol=1e-6)


def test_zbl_included_in_atomic_energies():
    """Total energy must equal the per-atom sum, with ZBL active (close pair)."""
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # 1 A < zbl r_outer
    cell = torch.eye(3) * 10.0
    species = torch.tensor([11, 17])
    ni = torch.tensor([[0, 1], [1, 0]])
    ns = torch.zeros(2, 3)
    m_on = _model(zbl=True, zbl_r_inner=0.5, zbl_r_outer=2.0, charge=False)
    m_off = _model(zbl=False, charge=False)
    out_on = m_on(pos, cell, species, ni, ns, compute_forces=False)
    out_off = m_off(pos, cell, species, ni, ns, compute_forces=False)
    # same seed -> identical MLP; difference is exactly the (positive) ZBL energy
    assert (out_on["energy"] - out_off["energy"]).item() > 0.1
    # and the per-atom decomposition carries it (loss/eval aggregate from this)
    assert torch.allclose(out_on["energy"], out_on["atomic_energies"].sum(), atol=1e-5)


def test_energy_qeq_makes_pes_q_dependent():
    pos, cell, species, ni, ns = _random_cluster()
    m = _model(zbl=False, charge=True, charge_mode="qeq", energy_qeq=True)
    out0 = m(pos, cell, species, ni, ns, compute_forces=True,
             total_charge=torch.tensor([0.0]))
    out1 = m(pos.clone(), cell, species, ni, ns, compute_forces=True,
             total_charge=torch.tensor([1.0]))
    assert abs((out1["energy"] - out0["energy"]).item()) > 1e-4
    assert out1["forces"].shape == pos.shape
    # without the flag the PES ignores Q
    m2 = _model(zbl=False, charge=True, charge_mode="qeq", energy_qeq=False)
    e0 = m2(pos.clone(), cell, species, ni, ns, compute_forces=False,
            total_charge=torch.tensor([0.0]))["energy"]
    e1 = m2(pos.clone(), cell, species, ni, ns, compute_forces=False,
            total_charge=torch.tensor([1.0]))["energy"]
    assert torch.allclose(e0, e1, atol=1e-6)


def test_energy_qeq_requires_qeq_mode():
    with pytest.raises(ValueError, match="energy_qeq"):
        _model(zbl=False, charge=True, charge_mode="local", energy_qeq=True)
    with pytest.raises(ValueError, match="energy_qeq"):
        _model(zbl=False, charge=False, energy_qeq=True)
