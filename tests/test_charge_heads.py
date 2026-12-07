"""Charge heads must conserve charge per structure (neutral and charged)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from chargedistill.models.charge_heads import (
    ChargeHead, neutrality_projection, qeq_charges,
)


def _batch_idx():
    # two structures: 5 + 5 atoms
    return torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])


def test_neutrality_projection_neutral():
    q_raw = torch.randn(10)
    bidx = _batch_idx()
    q = neutrality_projection(q_raw, bidx)
    assert abs(q[bidx == 0].sum().item()) < 1e-5
    assert abs(q[bidx == 1].sum().item()) < 1e-5


def test_neutrality_projection_charged():
    q_raw = torch.randn(10)
    bidx = _batch_idx()
    q = neutrality_projection(q_raw, bidx, total_charge=torch.tensor([1.0, -2.0]))
    assert abs(q[bidx == 0].sum().item() - 1.0) < 1e-5
    assert abs(q[bidx == 1].sum().item() + 2.0) < 1e-5


def test_qeq_conserves_charge():
    chi = torch.randn(10)
    eta = torch.rand(10) + 0.5            # positive hardness
    bidx = _batch_idx()
    q = qeq_charges(chi, eta, bidx, total_charge=torch.tensor([0.0, 3.0]))
    assert abs(q[bidx == 0].sum().item()) < 1e-5
    assert abs(q[bidx == 1].sum().item() - 3.0) < 1e-5


def test_charge_head_modules():
    bidx = _batch_idx()
    for mode in ("local", "qeq"):
        head = ChargeHead(input_dim=16, hidden=32, mode=mode).eval()
        q = head(torch.randn(10, 16), bidx)
        assert q.shape == (10,)
        assert abs(q[bidx == 0].sum().item()) < 1e-5
        assert abs(q[bidx == 1].sum().item()) < 1e-5


def test_qeq_merged_head_matches_closed_form():
    """Numerical guard for the 0.1 chi/eta merge: hand-set the merged head's
    weights so (chi, eta) are an exact, independently-computable affine
    function of the input features (activation=Identity keeps qeq_head a pure
    linear map end to end), then check that qeq_charges() from those params
    reproduces the closed-form two-head Qeq solution and that the Qeq site
    energy matches the direct formula -- catching e.g. an accidental
    chi/eta column swap in the merge.
    """
    input_dim, hidden = 4, 3
    head = ChargeHead(input_dim=input_dim, hidden=hidden, mode="qeq",
                      activation=nn.Identity, eta_floor=1e-3).eval()
    assert hasattr(head, "qeq_head") and not hasattr(head, "chi_head")

    lin1, lin2 = head.qeq_head[0], head.qeq_head[2]
    with torch.no_grad():
        lin1.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0],
                                        [0.0, 1.0, 0.0, 0.0],
                                        [0.0, 0.0, 1.0, 1.0]]))
        lin1.bias.zero_()
        lin2.weight.copy_(torch.tensor([[1.0, 1.0, 0.0],
                                        [0.0, 0.0, 1.0]]))
        lin2.bias.copy_(torch.tensor([0.5, -0.3]))

    torch.manual_seed(1)
    n = 6
    features = torch.randn(n, input_dim)
    batch_idx = torch.tensor([0, 0, 0, 1, 1, 1])
    total_charge = torch.tensor([0.5, -1.0])

    # ground truth chi/eta re-derived independently of head.qeq_params
    hidden_out = torch.stack([features[:, 0], features[:, 1],
                              features[:, 2] + features[:, 3]], dim=-1)
    out = hidden_out @ torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]) \
        + torch.tensor([0.5, -0.3])
    chi_expected, eta_expected = out[:, 0], F.softplus(out[:, 1]) + 1e-3

    chi, eta = head.qeq_params(features)
    assert torch.allclose(chi, chi_expected, atol=1e-6)
    assert torch.allclose(eta, eta_expected, atol=1e-6)

    def closed_form_two_head(chi, eta, batch_idx, Q):
        n_struct = int(batch_idx.max().item()) + 1
        q = torch.zeros_like(chi)
        for s in range(n_struct):
            m = batch_idx == s
            inv = 1.0 / eta[m]
            lam = (Q[s] + (chi[m] * inv).sum()) / inv.sum()
            q[m] = (lam - chi[m]) * inv
        return q

    q_module = qeq_charges(chi, eta, batch_idx, total_charge)
    q_manual = closed_form_two_head(chi, eta, batch_idx, total_charge)
    assert torch.allclose(q_module, q_manual, atol=1e-6)

    e_site_module = (chi * q_module + 0.5 * eta * q_module ** 2).sum()
    e_site_manual = (chi_expected * q_manual + 0.5 * eta_expected * q_manual ** 2).sum()
    assert torch.allclose(e_site_module, e_site_manual, atol=1e-6)
