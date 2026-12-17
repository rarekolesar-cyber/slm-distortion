import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "examples")]

import slm_distortion as S  # noqa: E402
from make_example import bracket  # noqa: E402

E, NU = 110e3, 0.34


def beam(nx=40, nz=4):
    """100 x 10 x 10 mm beam, stretched elements."""
    P, C, _ = S.voxel_mesh(np.ones((nx, 2, nz), bool), 1.0)
    return P * [100 / nx, 5.0, 10 / nz], C


def clamp(P):
    return S.element_free(np.nonzero(P[:, 0] < 1e-9)[0])


def test_cantilever_matches_beam_theory():
    P, C = beam()
    D = S.stiffness_tensor(E, NU)
    K = S.assemble(S.element_matrices(P[C], D)["Ke"], C, 3 * len(P))
    tip = np.nonzero(P[:, 0] > 100 - 1e-9)[0]
    f = np.zeros(3 * len(P))
    f[3 * tip + 2] = -100 / len(tip)
    u = S.solve(K, f, clamp(P))
    shear = E / (2 * (1 + NU))
    theory = 100 * 100 ** 3 / (3 * E * 10 ** 4 / 12) + 100 * 100 / (5 / 6 * shear * 100)
    assert -u[3 * tip + 2].mean() == pytest.approx(theory, rel=0.03)


def test_inherent_strain_bends_like_a_bimetal():
    P, C = beam()
    D = S.stiffness_tensor(E, NU)
    em = S.element_matrices(P[C], D)
    eps = np.zeros((len(C), 6))
    eps[P[C][:, :, 2].mean(1) > 5, 0] = -0.005
    fe, _ = S.element_load(em, D, eps)
    u = S.solve(S.assemble(em["Ke"], C, 3 * len(P)), S.assemble_vector(fe, C, 3 * len(P)), clamp(P))
    tip = np.nonzero(P[:, 0] > 100 - 1e-9)[0]
    assert u[3 * tip + 2].mean() == pytest.approx(1.5 * 0.005 / 10 * 100 ** 2 / 2, rel=0.03)


def test_free_uniform_shrinkage_has_no_stress():
    P, C = beam(8, 2)
    D = S.stiffness_tensor(E, NU)
    em = S.element_matrices(P[C], D)
    eps = np.tile([-0.003, -0.003, -0.005, 0, 0, 0], (len(C), 1))
    _, fa = S.element_load(em, D, eps)
    u = (P * [-0.003, -0.003, -0.005]).ravel()
    s = S.von_mises(S.element_stress(em, D, u[S.element_dofs(C)], fa, eps))
    assert s.max() < 1e-6


def test_distortion_is_linear_in_strain():
    P, C, k = S.voxel_mesh(np.ones((10, 4, 6), bool), 2.0)
    one, two = (S.Build(P, C, k, eps_xy=-0.003 * f, eps_z=-0.005 * f) for f in (1, 2))
    assert np.allclose(two.u + two.release(), 2 * (one.u + one.release()), atol=1e-8)


def test_compensation_reduces_deviation():
    tri = bracket()
    report, predicted, fixed = S.simulate(tri, h=2.0, layer=4.0, compensate=1)
    before, after = report["steps"]
    assert after["max_deviation"] < 0.2 * before["max_deviation"]
    for t in (predicted, fixed):
        assert t.shape == tri.shape and S.open_edges(t) == 0
    assert np.allclose(fixed[tri[:, :, 2] < 1e-6, 2], 0)


def test_command_line(tmp_path):
    src = tmp_path / "part.stl"
    S.write_stl(src, bracket())
    assert S.main([str(src), "--voxel", "4", "--layer", "4", "--compensate", "1"]) == 0
    assert {p.name for p in tmp_path.iterdir()} == {
        "part.stl", "part_predicted.stl", "part_compensated.stl", "part_distortion.json"}


def test_open_mesh_is_rejected(tmp_path):
    src = tmp_path / "open.stl"
    S.write_stl(src, bracket()[1:])
    with pytest.raises(SystemExit, match="not closed"):
        S.main([str(src)])
