"""
Tests for the affine support plane (the `--affine` feature).

E_{p,q} = { z in H : p z = z q } is a LINEAR 2-plane: it contains the origin of
R^4. A Gaussian supported directly on it has its world-line pinned to the
spacetime origin -- the slice of E_{p,q} at time t is the line through
-t s/(1+c) with direction d_hat, which at t = 0 always passes through the world
origin. Giving every primitive a free anchor mu in R^4 moves the support to the
AFFINE plane mu + E_{p,q}, so mu IS the mean and position is decoupled from the
plane.

These tests pin:
  * mu is the mean, exactly;
  * the mean can leave E_{p,q} (the whole point);
  * `enable_affine=False` recovers the old linear model class;
  * the covariance is untouched by mu;
  * initialization is now exact rather than a least-squares projection;
  * the conditioned trajectory shifts by the predicted amount;
  * gradients reach mu, and density control carries it correctly.
"""
import math

import pytest
import torch

from grassmann import grassmann as G
from grassmann import quaternion as Q
from grassmann.gaussian import GaussianParams, compute_derived, condition_on_time
from grassmann.trainable import TrainableGaussians, build_optimizer
from grassmann.density_control import DensityTracker, DensityConfig
from grassmann.initialization import init_gaussians_from_points
from grassmann.synthetic import make_default_scene
from grassmann.projection import world_to_camera
from grassmann.rasterizer import project_to_screen, rasterize


DT = torch.float64


def _pq(n=4, seed=0):
    """Random (p, q) in S^2 x S^2, kept away from the antidiagonal p = -q."""
    g = torch.Generator().manual_seed(seed)
    p_im = torch.randn(n, 3, generator=g, dtype=DT)
    p_im = p_im / p_im.norm(dim=-1, keepdim=True)
    q_im = torch.randn(n, 3, generator=g, dtype=DT)
    q_im = q_im / q_im.norm(dim=-1, keepdim=True)
    flip = (p_im * q_im).sum(dim=-1) < -0.5
    q_im[flip] = -q_im[flip]
    return p_im, q_im


def _params(mu, p_im=None, q_im=None, sigma_aa=0.02, sigma_bb=0.05, sigma_ab=0.0):
    n = mu.shape[0]
    if p_im is None:
        p_im, q_im = _pq(n)
    L = torch.zeros(n, 2, 2, dtype=DT)
    sa = math.sqrt(sigma_aa)
    L[:, 0, 0] = sa
    L[:, 1, 0] = sigma_ab / sa
    L[:, 1, 1] = math.sqrt(sigma_bb - sigma_ab * sigma_ab / sigma_aa)
    return GaussianParams(
        p_im=p_im, q_im=q_im, mu=mu, L=L,
        opacity=torch.full((n,), 0.8, dtype=DT),
        color=torch.rand(n, 3, dtype=DT),
        sigma_k_pixel=1.0, sigma_k_temporal=0.0,
    )


# =============================================================================
# mu is the mean
# =============================================================================

def test_mu_is_the_mean_exactly():
    """V_k and v_0 are just the spatial / temporal parts of mu, bit for bit."""
    mu = torch.tensor([
        [0.5, 1.0, -2.0, 3.0],
        [-1.5, 0.0, 0.0, 0.0],
        [7.5, -0.25, 4.0, 0.125],
    ], dtype=DT)
    derived = compute_derived(_params(mu))
    assert torch.equal(derived.V_k, mu[:, 1:])
    assert torch.equal(derived.v_0, mu[:, 0])


def test_zero_mu_puts_mean_at_origin():
    """Sanity check on the layout: mu = 0 is the origin of R^4, as before."""
    derived = compute_derived(_params(torch.zeros(3, 4, dtype=DT)))
    assert torch.equal(derived.V_k, torch.zeros(3, 3, dtype=DT))
    assert torch.equal(derived.v_0, torch.zeros(3, dtype=DT))


# =============================================================================
# The point of the change: the mean can leave E_{p,q}
# =============================================================================

def test_project_to_plane_is_a_projection():
    """P_E is idempotent, symmetric in the inner product, and lands in E_{p,q}."""
    p_im, q_im = _pq(n=5, seed=3)
    p, q = Q.unit_imag(p_im), Q.unit_imag(q_im)
    z = torch.randn(5, 4, dtype=DT)

    Pz = G.project_to_plane(p, q, z)
    assert torch.allclose(G.project_to_plane(p, q, Pz), Pz, atol=1e-12)

    # The residual is orthogonal to both basis vectors.
    e1, e2 = G.orthonormal_basis(p, q)
    resid = z - Pz
    assert (resid * e1).sum(-1).abs().max() < 1e-12
    assert (resid * e2).sum(-1).abs().max() < 1e-12


def test_mean_can_leave_the_plane():
    """A generic mu has a nonzero E-perp component, and the affine mean keeps it.

    This is exactly what the linear model could not represent.
    """
    p_im, q_im = _pq(n=5, seed=1)
    p, q = Q.unit_imag(p_im), Q.unit_imag(q_im)
    mu = torch.randn(5, 4, dtype=DT)

    off_plane = mu - G.project_to_plane(p, q, mu)
    assert off_plane.norm(dim=-1).min() > 1e-6, "test setup: mu should be off-plane"

    derived = compute_derived(_params(mu, p_im, q_im))
    v = torch.cat([derived.v_0.unsqueeze(-1), derived.V_k], dim=-1)
    assert torch.allclose(v, mu, atol=1e-14)


def test_linear_fallback_projects_mean_onto_plane():
    """enable_affine=False confines the mean to E_{p,q} -- the pre-affine model."""
    p_im, q_im = _pq(n=5, seed=2)
    mu = torch.randn(5, 4, dtype=DT)
    init = _params(mu, p_im, q_im)

    lin = TrainableGaussians(init, dtype=DT, device="cpu", enable_affine=False)
    aff = TrainableGaussians(init, dtype=DT, device="cpu", enable_affine=True)

    p, q = Q.unit_imag(p_im), Q.unit_imag(q_im)
    expected = G.project_to_plane(p, q, mu)

    assert torch.allclose(lin.forward().mu, expected, atol=1e-12)
    assert torch.allclose(aff.forward().mu, mu, atol=1e-14)
    # And the two genuinely differ -- the flag is not a no-op.
    assert (lin.forward().mu - aff.forward().mu).norm() > 1e-6


def test_linear_fallback_matches_old_alpha_beta_form():
    """The projected mean equals alpha*e1_hat + beta*e2_hat with the old coefficients."""
    p_im, q_im = _pq(n=4, seed=5)
    mu = torch.randn(4, 4, dtype=DT)
    model = TrainableGaussians(_params(mu, p_im, q_im), dtype=DT, device="cpu",
                               enable_affine=False)

    p, q = Q.unit_imag(p_im), Q.unit_imag(q_im)
    e1, e2 = G.orthonormal_basis(p, q)
    alpha = (mu * e1).sum(-1, keepdim=True)     # the old alpha_0
    beta = (mu * e2).sum(-1, keepdim=True)      # the old beta_0
    old_form = alpha * e1 + beta * e2

    assert torch.allclose(model.forward().mu, old_form, atol=1e-12)


# =============================================================================
# The covariance never depended on the mean
# =============================================================================

def test_covariance_invariant_under_mu():
    """Sigma_3D, Sigma_tt and c_world are untouched by any change to mu."""
    p_im, q_im = _pq(n=6, seed=4)
    base = compute_derived(_params(torch.zeros(6, 4, dtype=DT), p_im, q_im))
    moved = compute_derived(_params(torch.randn(6, 4, dtype=DT) * 10.0, p_im, q_im))

    assert torch.equal(base.Sigma_3D, moved.Sigma_3D)
    assert torch.equal(base.Sigma_tt, moved.Sigma_tt)
    assert torch.equal(base.c_world, moved.c_world)


# =============================================================================
# Initialization is now exact
# =============================================================================

def test_init_is_exact_at_arbitrary_times():
    """init_gaussians_from_points places the mean at (t, X) with no residual.

    NOTE on the baseline: the linear model was NOT generally inexact here. Its
    `x_line = c_ref / t` trick builds the plane phi_t(L), which contains
    (t, X_world) exactly, so the old initializer already hit the target for
    every t != 0 (the stale comments in initialization.py claimed otherwise).
    What it could not do is t = 0 -- see the next test -- and, more importantly,
    it bought that exactness by tying the CHOICE OF PLANE to the target's
    position and time. With the affine anchor, exactness is free and (p, q) is
    left to describe motion and covariance orientation.
    """
    scene = make_default_scene(n_cams=4)
    pts = torch.randn(8, 3, dtype=DT) * 0.5
    tms = torch.tensor([0.0, 0.25, 1.0, 2.0, 3.5, 7.5, 0.1, 12.0], dtype=DT)
    params = init_gaussians_from_points(pts, tms, scene.cameras)
    derived = compute_derived(params)

    assert (derived.V_k - pts).norm(dim=-1).max() < 1e-12
    assert (derived.v_0 - tms).abs().max() < 1e-12


def test_init_exact_at_t_zero():
    """t = 0 is the case the linear model could not represent at all.

    A linear plane's t = 0 slice is a line THROUGH THE WORLD ORIGIN, so a
    Gaussian centred at (0, X) for X != 0 is unreachable; `init_gaussian_from_point`
    had to fall back to an unscaled x_line and accept the error. On main this
    leaves ~0.4 m of spatial residual. With the affine anchor it is exact.
    """
    scene = make_default_scene(n_cams=4)
    X = torch.tensor([[0.5, 0.3, -0.1]], dtype=DT)
    params = init_gaussians_from_points(X, torch.zeros(1, dtype=DT), scene.cameras)
    derived = compute_derived(params)

    assert (derived.V_k - X).norm().item() < 1e-12
    assert abs(derived.v_0.item()) < 1e-12

    # And the target genuinely does not lie in E_{p,q}: the linear model could
    # not have placed the mean there no matter how (alpha, beta) were chosen.
    resid = params.mu - G.project_to_plane(params.p(), params.q(), params.mu)
    assert resid.norm().item() > 1e-6


# =============================================================================
# Trajectory
# =============================================================================

def test_conditioned_mean_shifts_by_predicted_amount():
    """Under mu -> mu + delta, V_3D(t_0) shifts by delta_x - c_world delta_t / Sigma_tt_pure.

    (The mean shift, not the trajectory shape: the drift velocity itself is
    still c_world / Sigma_tt_pure, a function of (p, q) alone.)
    """
    p_im, q_im = _pq(n=5, seed=7)
    mu = torch.randn(5, 4, dtype=DT)
    delta = torch.randn(5, 4, dtype=DT) * 0.3
    t_0 = 1.7

    pa = _params(mu, p_im, q_im, sigma_ab=0.01)
    pb = _params(mu + delta, p_im, q_im, sigma_ab=0.01)
    da, db = compute_derived(pa), compute_derived(pb)

    tca = condition_on_time(pa, da, t_0)
    tcb = condition_on_time(pb, db, t_0)

    inv = 1.0 / da._sigma_tt_pure
    expected = delta[:, 1:] - (delta[:, 0] * inv).unsqueeze(-1) * da.c_world
    assert torch.allclose(tcb.V_3D_t - tca.V_3D_t, expected, atol=1e-10)


def test_drift_velocity_still_set_by_pq():
    """Documents the LIMIT of this change: with sigma_ab = 0 the drift is
    -s/(1+c), independent of mu."""
    p_im, q_im = _pq(n=5, seed=8)
    params = _params(torch.randn(5, 4, dtype=DT), p_im, q_im, sigma_ab=0.0)
    derived = compute_derived(params)

    velocity = derived.c_world / derived._sigma_tt_pure.unsqueeze(-1)
    frame = G.canonical_frame(params.p(), params.q())
    expected = -frame.s / (1.0 + frame.c).unsqueeze(-1)
    assert torch.allclose(velocity, expected, atol=1e-10)


# =============================================================================
# Plumbing: gradients and density control
# =============================================================================

def _toy_model(enable_affine=True, n_points=5):
    scene = make_default_scene(n_cams=2, image_w=30, image_h=20)
    torch.manual_seed(0)
    points = torch.randn(n_points, 3, dtype=DT) * 0.3
    times = torch.ones(n_points, dtype=DT)
    colors = torch.rand(n_points, 3, dtype=DT)
    init = init_gaussians_from_points(
        points, times, scene.cameras, colors=colors,
        sigma_aa=0.02, sigma_bb=0.05, opacity=0.5, sigma_k_pixel=2.0,
    )
    model = TrainableGaussians(init, dtype=DT, device="cpu", enable_affine=enable_affine)
    return model, scene


def _render_backward(model, scene):
    params = model.forward()
    derived = compute_derived(params)
    tc = condition_on_time(params, derived, 1.0)
    sg = project_to_screen(params, tc, scene.cameras[0])
    rasterize(sg, H=scene.H, W=scene.W).sum().backward()


@pytest.mark.parametrize("enable_affine", [True, False])
def test_gradient_reaches_mu(enable_affine):
    model, scene = _toy_model(enable_affine=enable_affine)
    _render_backward(model, scene)
    assert model.mu.grad is not None
    assert torch.isfinite(model.mu.grad).all()
    assert model.mu.grad.abs().max() > 0


def test_linear_fallback_gradient_stays_in_plane():
    """With enable_affine=False, dL/dmu = P_E dL/dv already lives in E_{p,q},
    so the off-plane component of mu can never move."""
    model, scene = _toy_model(enable_affine=False)
    _render_backward(model, scene)

    p, q = Q.unit_imag(model.p_im), Q.unit_imag(model.q_im)
    g = model.mu.grad
    assert torch.allclose(G.project_to_plane(p, q, g), g, atol=1e-10)


def test_optimizer_covers_mu():
    model, _ = _toy_model()
    groups = build_optimizer(model).param_groups
    mean_group = [g for g in groups if g.get("name") == "mean"]
    assert len(mean_group) == 1
    assert any(prm is model.mu for prm in mean_group[0]["params"])


def test_density_control_carries_mu():
    """Prune / clone / split all keep mu at (N, 4) and in lockstep with N."""
    model, scene = _toy_model(n_points=6)
    tracker = DensityTracker(model)
    n0 = model.N

    keep = torch.ones(n0, dtype=torch.bool)
    keep[:2] = False
    tracker._keep_rows(keep)
    assert model.mu.shape == (n0 - 2, 4) == (model.N, 4)

    clone_mask = torch.zeros(model.N, dtype=torch.bool)
    clone_mask[0] = True
    tracker._perform_clone(clone_mask)
    assert model.mu.shape == (model.N, 4)


def test_split_offset_stays_in_plane():
    """The split still displaces along the principal axis of Sigma_k INSIDE
    E_{p,q}; lifting the offset to R^4 must not introduce an off-plane part."""
    model, scene = _toy_model(n_points=4)
    tracker = DensityTracker(model)

    mu_before = model.mu.data.clone()
    p_before = Q.unit_imag(model.p_im.data.clone())
    q_before = Q.unit_imag(model.q_im.data.clone())

    split_mask = torch.zeros(model.N, dtype=torch.bool)
    split_mask[1] = True
    tracker._perform_split(split_mask, DensityConfig())

    # The two children are appended, then the parent row is dropped. After the
    # drop the children are the last two rows.
    child_plus, child_minus = model.mu.data[-2], model.mu.data[-1]
    parent = mu_before[1]
    p1, q1 = p_before[1:2], q_before[1:2]

    for child in (child_plus, child_minus):
        offset = (child - parent).unsqueeze(0)
        assert torch.allclose(G.project_to_plane(p1, q1, offset), offset, atol=1e-12)
    # symmetric about the parent
    assert torch.allclose(child_plus + child_minus, 2.0 * parent, atol=1e-12)


def test_grad_accumulate_uses_full_4d_norm():
    """accumulate() records ||dL/dmu||, which dominates the old in-plane norm."""
    model, scene = _toy_model()
    tracker = DensityTracker(model)
    _render_backward(model, scene)
    tracker.accumulate()

    expected = model.mu.grad.norm(dim=-1)
    assert torch.allclose(tracker.grad_accum, expected, atol=1e-12)

    # It is >= the quantity the linear model tracked (the in-plane part).
    p, q = Q.unit_imag(model.p_im), Q.unit_imag(model.q_im)
    in_plane = G.project_to_plane(p, q, model.mu.grad).norm(dim=-1)
    assert (expected >= in_plane - 1e-12).all()
