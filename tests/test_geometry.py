import json

import numpy as np
import pytest
import torch

from fourcdip.api import audit, repair
from fourcdip._core.audit_colored_affinity_precision import determinants
from fourcdip._core.polyhedral_colored_projection import color_partition, stencil_offsets, hildreth_projection


@pytest.fixture(autouse=True)
def one_cpu_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def test_identity_conventions_and_double_certificate():
    field = np.zeros((7, 8, 9, 3), dtype=np.float32)
    result = audit(field)
    assert result["certified"]
    assert result["components"] == ["z", "y", "x"]
    for key, minimum in result["production"]["per_stencil_minimum_detj"].items():
        assert minimum == pytest.approx(2.0 if key in {"j1*", "j2*"} else 1.0)


@pytest.mark.parametrize("a", [
    np.array([[1.1, .1, 0], [0, .9, .05], [0, 0, 1.2]]),
    np.diag([-1., 1., 1.]),
])
def test_interior_affine_determinants(a):
    grid = np.stack(np.meshgrid(np.arange(7), np.arange(8), np.arange(9), indexing="ij"), axis=-1)
    field = np.einsum("ij,...j->...i", a, grid) - grid
    maps = determinants(torch.from_numpy(field).permute(3, 0, 1, 2)[None])
    expected = np.linalg.det(a)
    for key, values in maps.items():
        if key == "000":
            continue
        factor = 2 if key in {"j1*", "j2*"} else 1
        np.testing.assert_allclose(values.detach().numpy()[..., 1:-1, 1:-1, 1:-1], factor * expected, atol=1e-12)
    if expected < 0:
        assert not audit(field.astype(np.float32))["certified"]


def test_each_tetrahedron_contains_all_four_colors():
    for _, offsets, _ in stencil_offsets(torch.device("cpu")):
        colors, count = color_partition(offsets + torch.tensor([3, 4, 5]), "four")
        assert count == 4
        assert set(colors.tolist()) == {0, 1, 2, 3}


def test_local_projection_known_orthant_solution():
    q = torch.zeros((1, 3), dtype=torch.float64)
    matrix = torch.eye(3, dtype=torch.float64)[None]
    lower = torch.tensor([[1., 2., 3.]], dtype=torch.float64)
    projected, residuals = hildreth_projection(q, matrix, lower, feasible_point=lower,
                                             sweeps=120, primal_tolerance=1e-12,
                                             dual_tolerance=1e-10)
    np.testing.assert_allclose(projected.numpy(), lower.numpy(), atol=1e-12)
    assert residuals["maximum_primal_violation"] <= 1e-12
    assert residuals["maximum_stationarity_residual"] <= 1e-10


def test_certified_input_is_preserved(tmp_path):
    field = np.zeros((7, 8, 9, 3), dtype=np.float32)
    result = repair(field, tmp_path / "repair", preset="lpba", device="cpu", threads=1)
    assert result["status"] == "certified_noop"
    np.testing.assert_array_equal(field, np.load(tmp_path / "repair/repaired.npy"))
    assert json.loads((tmp_path / "repair/certificate.json").read_text())["certified"]


def test_small_inversion_repaired_and_serialized(tmp_path):
    field = np.zeros((7, 8, 9, 3), dtype=np.float32)
    field[3, 4, 4, 0] = -1.25
    original = field.copy()
    assert not audit(field)["certified"]
    result = repair(field, tmp_path / "repair", preset="lpba", device="cpu", cycles=2, threads=1)
    stored = np.load(tmp_path / "repair/repaired.npy")
    assert stored.dtype == np.float32 and audit(stored)["certified"]
    assert result["certificate"]["certified"]
    np.testing.assert_array_equal(field, original)


def test_nonfinite_input_cannot_receive_certificate():
    field = np.zeros((3, 3, 3, 3), dtype=np.float32)
    field[1, 1, 1, 0] = np.nan
    with pytest.raises(ValueError):
        audit(field)

