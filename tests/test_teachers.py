"""QETTeacher device placement (requires the optional 'teacher' extra)."""
import pytest

pytest.importorskip("matgl")

from ase import Atoms

from chargedistill.teachers import QETTeacher


def _nacl_pair():
    return Atoms("NaCl", positions=[[0.0, 0.0, 0.0], [2.8, 0.0, 0.0]],
                 cell=[10.0, 10.0, 10.0], pbc=True)


def test_qet_teacher_device_default_is_cpu():
    qt = QETTeacher()
    assert qt.device == "cpu"
    assert next(qt.pot.parameters()).device.type == "cpu"


def test_qet_teacher_ase_path_on_cpu_device():
    """Neutral labeling path (ASE PESCalculator energy/forces + direct-call charges)."""
    qt = QETTeacher(device="cpu")
    e, f, q = qt.label(_nacl_pair())
    assert isinstance(e, float)
    assert f.shape == (2, 3)
    assert q.shape == (2,)


def test_qet_teacher_direct_call_path_on_cpu_device():
    """Charged labeling path (matches label_trajectory with a nonzero total_charge)."""
    qt = QETTeacher(device="cpu")
    e, f, q = qt.label(_nacl_pair(), total_charge=1.0)
    assert isinstance(e, float)
    assert f.shape == (2, 3)
    assert q.shape == (2,)
