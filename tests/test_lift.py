"""
Tests for the learnable 3D lift (the `--lift` feature).

The 2-plane time-conditioned Sigma_3D(t_0) is rank 1 (a needle). The lift adds an
isotropic per-Gaussian sigma_i^2 * I_3 so the rasterizer gets a full-rank, splattable
ellipsoid. These tests pin the math and the plumbing (param, optimizer group,
no-op-when-disabled, density-control reindexing).
"""
import torch
import torch.nn.functional as F

from grassmann.gaussian import TimeConditioned, apply_world_lift
from grassmann.trainable import TrainableGaussians, build_optimizer
from grassmann.density_control import DensityTracker
from grassmann.synthetic import make_default_scene
from grassmann.initialization import init_gaussians_from_points


DT = torch.float64


def _rank1_tc(N=5):
    """A TimeConditioned whose Sigma_3D_t is exactly rank 1 (outer product d d^T)."""
    d = torch.randn(N, 3, dtype=DT)
    Sigma = d.unsqueeze(-1) * d.unsqueeze(-2)  # (N,3,3), rank 1
    return TimeConditioned(
        V_3D_t=torch.randn(N, 3, dtype=DT),
        Sigma_3D_t=Sigma,
        alpha_eff=torch.rand(N, dtype=DT),
        w_t=torch.rand(N, dtype=DT),
    )


def test_apply_world_lift_makes_full_rank():
    tc = _rank1_tc(N=6)
    # rank-1 input: smallest two eigenvalues ~ 0
    eig_in = torch.linalg.eigvalsh(tc.Sigma_3D_t)
    assert (eig_in[:, 0].abs() < 1e-9).all()

    sigma2 = torch.full((6,), 0.03 ** 2, dtype=DT)
    out = apply_world_lift(tc, sigma2)
    eig_out = torch.linalg.eigvalsh(out.Sigma_3D_t)
    # every eigenvalue now >= sigma^2 (full rank, splattable)
    assert (eig_out >= 0.03 ** 2 - 1e-9).all()
    # other fields untouched
    assert torch.equal(out.V_3D_t, tc.V_3D_t)
    assert torch.equal(out.alpha_eff, tc.alpha_eff)


def test_apply_world_lift_none_is_noop():
    tc = _rank1_tc()
    out = apply_world_lift(tc, None)
    assert out is tc


def _toy_model(enable_lift, n_per_point=3, seed=0):
    scene = make_default_scene(n_cams=4)
    g = torch.Generator().manual_seed(seed)
    pts, tms, cols = [], [], []
    for pt in scene.scene_points:
        for _ in range(n_per_point):
            t = float(torch.rand((), generator=g))
            pts.append(pt.trajectory(t))
            tms.append(t)
            cols.append(pt.color)
    init = init_gaussians_from_points(
        torch.stack(pts), torch.tensor(tms, dtype=DT), scene.cameras,
        colors=torch.stack(cols),
    )
    return TrainableGaussians(init, dtype=DT, device="cpu", enable_lift=enable_lift)


def test_lift_param_and_optimizer_group():
    model = _toy_model(enable_lift=True)
    assert isinstance(model.lift_raw, torch.nn.Parameter)
    assert model.lift_raw.shape == (model.N,)
    s2 = model.lift_sigma2()
    assert s2 is not None and s2.shape == (model.N,)
    assert (s2 > 0).all()
    names = [g.get("name") for g in build_optimizer(model).param_groups]
    assert "lift" in names


def test_no_lift_disabled():
    model = _toy_model(enable_lift=False)
    assert model.lift_raw is None
    assert model.lift_sigma2() is None
    names = [g.get("name") for g in build_optimizer(model).param_groups]
    assert "lift" not in names


def test_lift_survives_density_reindex():
    model = _toy_model(enable_lift=True)
    n0 = model.N
    tracker = DensityTracker(model)
    # prune the first two rows via _keep_rows; lift_raw must shrink in lockstep
    keep = torch.ones(n0, dtype=torch.bool)
    keep[:2] = False
    tracker._keep_rows(keep)
    assert model.lift_raw.shape[0] == model.N == n0 - 2
    # clone one row; lift_raw must grow in lockstep
    clone_mask = torch.zeros(model.N, dtype=torch.bool)
    clone_mask[0] = True
    tracker._perform_clone(clone_mask)
    assert model.lift_raw.shape[0] == model.N == (n0 - 2) + 1
