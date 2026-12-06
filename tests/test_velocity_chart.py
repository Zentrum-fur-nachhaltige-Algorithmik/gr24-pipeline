"""
Falsification tests for B1 (velocity-chart (d_hat, v) parameterization) and
B4 (time-scale calibration).

B1 claims: the (d_hat, v) chart is an exact closed-form reparameterization of
the same model class (round trip, render equivalence), v is perpendicular to
d_hat with |v| = tan(theta/2), direction and velocity are separable modes, and
-- the actual point of B1 -- the chart conditions a high-velocity fit better
than the (p, q) chart under Adam.

MEASURED OUTCOME OF THE CONDITIONING CLAIM (report sec 5 B1 kill criterion):
REFUTED on this harness. At every matched LR tried (0.01/0.03/0.1/0.3), Adam
in the pq chart reaches |v_err| < 0.1 in 2-5x FEWER iterations than the dv
chart (e.g. lr=0.03: pq 38 iters vs dv 177; lr=0.1: pq 10 vs dv 37; at
lr=0.01 dv does not even make the 200-iter budget, pq does in 82). The
corresponding test below is xfail(strict=False), NOT weakened. See its
docstring.

B4 claims: S = median_speed / target_v lands the |v| population at
tan(theta/2) ~ 0.4, and lambda_t rescaling is a pure reparameterization when
all temporal quantities co-transform. The invariance test PINS the exact
co-transformation (which for a moving primitive includes a (1+c)/(1+c')
factor on sigma_bb that the sec-4(a) script rule omits; the script rule is
exact for static/camera-ray primitives, which is what the scripts initialize).

All tests CPU, float64, fixed seeds.
"""
import math

import pytest
import torch

from grassmann import quaternion as Q
from grassmann import grassmann as G
from grassmann.gaussian import GaussianParams, compute_derived, condition_on_time
from grassmann.initialization import (
    init_gaussians_from_points, calibrate_time_scale,
)
from grassmann.projection import Camera
from grassmann.rasterizer import project_to_screen, rasterize
from grassmann.synthetic import make_default_scene
from grassmann.trainable import TrainableGaussians, build_optimizer
from grassmann.density_control import DensityTracker, DensityConfig

DT = torch.float64


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _random_dhat_vperp(n, gen, v_lo=0.0, v_hi=10.0):
    d = torch.randn(n, 3, generator=gen, dtype=DT)
    d = d / d.norm(dim=-1, keepdim=True)
    w = torch.randn(n, 3, generator=gen, dtype=DT)
    w = w - (w * d).sum(-1, keepdim=True) * d
    w = w / w.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    mag = v_lo + torch.rand(n, 1, generator=gen, dtype=DT) * (v_hi - v_lo)
    return d, w * mag


def _one_primitive_dv(dhat, v, X=None, parameterization="dv",
                      saa=0.01, sbb=1.0):
    p, q = G.dv_to_pq(dhat, v)
    mu = torch.zeros(1, 4, dtype=DT)
    if X is not None:
        mu[0, 1:] = X
    L = torch.zeros(1, 2, 2, dtype=DT)
    L[0, 0, 0] = saa ** 0.5
    L[0, 1, 1] = sbb ** 0.5
    gp = GaussianParams(p_im=Q.imag(p), q_im=Q.imag(q), mu=mu, L=L,
                        opacity=torch.tensor([0.5], dtype=DT),
                        color=torch.full((1, 3), 0.5, dtype=DT))
    return TrainableGaussians(gp, dtype=DT, device="cpu",
                              parameterization=parameterization)


def _v_eff(model):
    """Effective (v, d_hat) through the library forward path."""
    params = model.forward()
    v, dh = G.pq_to_dv(params.p(), params.q())
    return v, dh


# ---------------------------------------------------------------------------
# B1 1. Chart round trip
# ---------------------------------------------------------------------------

def test_chart_round_trip():
    """Refuted if: pq_to_dv(dv_to_pq(dhat, v)) != (v, dhat) to 1e-12 for |v|
    in [0, 10], or dv_to_pq differs from the library ground truth
    line_to_pq(x=v, u=dhat) by more than 1e-12 -- i.e. if the closed-form
    inverse chart (sec 2.1) is wrong."""
    gen = torch.Generator().manual_seed(1)
    dhat, v = _random_dhat_vperp(256, gen, 0.0, 10.0)
    p, q = G.dv_to_pq(dhat, v)
    v_rt, dhat_rt = G.pq_to_dv(p, q)
    assert (v_rt - v).abs().max() < 1e-12, \
        f"v round-trip err {(v_rt - v).abs().max().item():.3e}"
    assert (dhat_rt - dhat).abs().max() < 1e-12, \
        f"dhat round-trip err {(dhat_rt - dhat).abs().max().item():.3e}"

    p_ref, q_ref = G.line_to_pq(v, dhat)
    assert (p - p_ref).abs().max() < 1e-12
    assert (q - q_ref).abs().max() < 1e-12


# ---------------------------------------------------------------------------
# B1 2. Render equivalence pq vs dv
# ---------------------------------------------------------------------------

def test_render_equivalence_pq_vs_dv():
    """Refuted if: a pq-model and a dv-model built from the SAME init render
    differently (>1e-10) on any of 3 (cam, t) pairs -- i.e. if the chart does
    not represent the same forward model / reachable set."""
    scene = make_default_scene(n_cams=3)
    gen = torch.Generator().manual_seed(2)
    pts, tms, cols = [], [], []
    for pt in scene.scene_points:
        for _ in range(3):
            t = float(torch.rand((), generator=gen))
            pts.append(pt.trajectory(t))
            tms.append(t)
            cols.append(pt.color)
    init = init_gaussians_from_points(
        torch.stack(pts), torch.tensor(tms, dtype=DT), scene.cameras,
        colors=torch.stack(cols),
    )
    m_pq = TrainableGaussians(init, dtype=DT, parameterization="pq")
    m_dv = TrainableGaussians(init, dtype=DT, parameterization="dv")

    def render(model, cam_idx, t):
        params = model.forward()
        derived = compute_derived(params)
        tc = condition_on_time(params, derived, t)
        sg = project_to_screen(params, tc, scene.cameras[cam_idx])
        return rasterize(sg, H=scene.H, W=scene.W)

    for cam_idx, t in [(0, 0.2), (1, 0.7), (2, 1.1)]:
        img_pq = render(m_pq, cam_idx, t)
        img_dv = render(m_dv, cam_idx, t)
        err = (img_pq - img_dv).abs().max().item()
        assert err < 1e-10, f"cam {cam_idx}, t {t}: render diff {err:.3e}"


# ---------------------------------------------------------------------------
# B1 3. v perp dhat and |v| = tan(theta/2), through the library path
# ---------------------------------------------------------------------------

def test_v_perp_dhat_and_tan_half_theta():
    """Refuted if: through the LIBRARY code path (forward() ->
    canonical_frame, not a numpy re-derivation), v is not perpendicular to
    d_hat or |v| != tan(theta/2) to 1e-12, where theta is the angle between
    p_im and q_im (cos theta = c). Closes the gap the report's Appendix A
    flags."""
    gen = torch.Generator().manual_seed(3)
    dhat, v = _random_dhat_vperp(64, gen, 0.05, 5.0)
    model = TrainableGaussians(
        GaussianParams(
            p_im=Q.imag(G.dv_to_pq(dhat, v)[0]),
            q_im=Q.imag(G.dv_to_pq(dhat, v)[1]),
            mu=torch.zeros(64, 4, dtype=DT),
            L=torch.eye(2, dtype=DT).expand(64, 2, 2).contiguous() * 0.3,
            opacity=torch.full((64,), 0.5, dtype=DT),
            color=torch.full((64, 3), 0.5, dtype=DT),
        ),
        dtype=DT, parameterization="dv")

    params = model.forward()
    frame = G.canonical_frame(params.p(), params.q())
    v_lib, dhat_lib = G.pq_to_dv(params.p(), params.q())

    # v perp dhat
    dot = (v_lib * dhat_lib).sum(-1).abs().max()
    assert dot < 1e-12, f"v.dhat = {dot.item():.3e}"
    # |v| = tan(theta/2) = sqrt((1-c)/(1+c))
    tan_half = torch.sqrt((1.0 - frame.c) / (1.0 + frame.c))
    err = (v_lib.norm(dim=-1) - tan_half).abs().max()
    assert err < 1e-12, f"|v| vs tan(theta/2) err {err.item():.3e}"
    # and it equals the stored velocity (the chart is the identity on its own
    # parameters)
    assert (v_lib - v).abs().max() < 1e-12


# ---------------------------------------------------------------------------
# B1 4. Mode decoupling
# ---------------------------------------------------------------------------

def _drift_fit_setup(v0_mag=1.0):
    dhat0 = torch.tensor([[0.0, 0.0, 1.0]], dtype=DT)
    v0 = torch.tensor([[v0_mag, 0.0, 0.0]], dtype=DT)
    X0 = torch.tensor([0.1, -0.2, 3.0], dtype=DT)
    model = _one_primitive_dv(dhat0, v0, X=X0)
    t0 = 1.0
    target = X0 + t0 * torch.tensor([0.3, 0.8, 0.1], dtype=DT)
    return model, t0, target


def _drift_loss(model, t0, target):
    params = model.forward()
    derived = compute_derived(params)
    tc = condition_on_time(params, derived, t0)
    return ((tc.V_3D_t[0] - target) ** 2).sum()


def test_mode_decoupling_first_order():
    """Refuted if: d loss/d vel is zero, or a pure direction perturbation at
    fixed vel changes |v| at FIRST order (the gradient of |v_perp| w.r.t.
    dir_raw must vanish exactly when vel is perpendicular to dhat -- the
    dhat-parallel change is the documented gauge term), or a vel-only
    optimizer fails to change the rendered drift."""
    model, t0, target = _drift_fit_setup()

    # d loss / d vel nonzero.
    loss = _drift_loss(model, t0, target)
    g_vel, g_dir = torch.autograd.grad(loss, [model.vel, model.dir_raw])
    assert g_vel.norm() > 1e-3, f"dloss/dvel = {g_vel.norm().item():.3e}"

    # First-order gauge exactness: grad of |v_perp| w.r.t. dir_raw == 0.
    model2, _, _ = _drift_fit_setup()
    d = model2.dir_raw / model2.dir_raw.norm(dim=-1, keepdim=True)
    v_perp = model2.vel - (model2.vel * d).sum(-1, keepdim=True) * d
    g = torch.autograd.grad(v_perp.norm(), model2.dir_raw)[0]
    assert g.abs().max() < 1e-12, \
        f"d|v|/d dir_raw = {g.abs().max().item():.3e} (should be exactly 0)"

    # vel-only optimizer changes the drift.
    model3, t0, target = _drift_fit_setup()
    opt = build_optimizer(model3, lr_pq=0.0, lr_dir=0.0, lr_vel=0.1,
                          lr_mean=0.0, lr_L=0.0, lr_opacity=0.0, lr_color=0.0)
    v_init, _ = _v_eff(model3)
    for _ in range(50):
        loss = _drift_loss(model3, t0, target)
        opt.zero_grad(); loss.backward(); opt.step()
        model3.renormalize_manifold_()
    v_fin, dh_fin = _v_eff(model3)
    assert (v_fin - v_init).norm() > 0.5, "vel-only arm did not change the drift"
    # and it never touched the direction
    assert (dh_fin - torch.tensor([[0.0, 0.0, 1.0]], dtype=DT)).abs().max() < 1e-12


@pytest.mark.xfail(
    strict=False,
    reason="MEASURED: the dir-only arm changes the effective |v| by 3.4e-2 "
           "after 50 Adam steps at lr_dir=0.1 (0.38 without renormalize), not "
           "< 1e-6 as the SPEC states. The decoupling is exact only at FIRST "
           "order (see test_mode_decoupling_first_order, which passes): as "
           "dhat rotates, the projection vel -> vel - (vel.dhat)dhat "
           "accumulates a second-order |v| change of order |Delta dhat|^2 "
           "per step. The stored vel PARAMETER is untouched (lr_vel=0), but "
           "the SPEC's stated quantity is |v| itself.")
def test_mode_decoupling_lr_split_50steps():
    """SPEC 3(c)4 falsifier, literal form. Refuted if: with (lr_vel=0,
    lr_dir=0.1), 50 optimizer steps change |v| by more than 1e-6.
    Measured on this harness: |Delta |v|| = 3.4e-2 -> the literal claim is
    REFUTED (second-order gauge accumulation); kept as xfail(strict=False)
    per the honesty protocol rather than loosening the tolerance."""
    model, t0, target = _drift_fit_setup()
    opt = build_optimizer(model, lr_pq=0.0, lr_dir=0.1, lr_vel=0.0,
                          lr_mean=0.0, lr_L=0.0, lr_opacity=0.0, lr_color=0.0)
    v_init, _ = _v_eff(model)
    for _ in range(50):
        loss = _drift_loss(model, t0, target)
        opt.zero_grad(); loss.backward(); opt.step()
        model.renormalize_manifold_()
    v_fin, _ = _v_eff(model)
    dv_mag = abs(v_fin.norm().item() - v_init.norm().item())
    assert dv_mag < 1e-6, f"dir-only arm changed |v| by {dv_mag:.3e}"


# ---------------------------------------------------------------------------
# B1 5. Conditioning claim -- THE B1 KILL CRITERION
# ---------------------------------------------------------------------------

def _velocity_fit(parameterization, lr, iters, v_true, X0):
    """One-primitive velocity fit from |v|=0 init; returns first iteration at
    which |v_err| < 0.1 (or None) and the final error."""
    dhat0 = torch.tensor([[0.0, 0.0, 1.0]], dtype=DT)
    model = _one_primitive_dv(dhat0, torch.zeros(1, 3, dtype=DT), X=X0,
                              parameterization=parameterization)
    opt = build_optimizer(model, lr_pq=lr, lr_dir=lr, lr_vel=lr,
                          lr_mean=0.0, lr_L=0.0, lr_opacity=0.0, lr_color=0.0)
    ts = [-1.0, -0.5, 0.5, 1.0]
    hit = None
    err = None
    for i in range(1, iters + 1):
        params = model.forward()
        derived = compute_derived(params)
        loss = 0.0
        for t in ts:
            tc = condition_on_time(params, derived, t)
            loss = loss + ((tc.V_3D_t[0] - (X0 + t * v_true)) ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        model.renormalize_manifold_()
        with torch.no_grad():
            v, _ = _v_eff(model)
            err = (v[0] - v_true).norm().item()
        if hit is None and err < 0.1:
            hit = i
    return hit, err


@pytest.mark.xfail(
    strict=False,
    reason="MEASURED (deterministic, no RNG in the fit; robust across "
           "v_true in {(3,0,0),(2.1,2.1,0),(0,-3,0)}): at matched Adam LR "
           "the pq chart is FASTER, not slower -- iterations to |v_err|<0.1: "
           "lr=0.01 pq 82 / dv 579; lr=0.03 pq 38 / dv 177; lr=0.1 pq 10 / "
           "dv 37; lr=0.3 pq 5 / dv 11. dv also misses the 200-iter budget "
           "outright at lr=0.01. Adam's per-coordinate normalization makes "
           "the pq route SHORTER (~1.25 rad of angle vs |Delta vel| = 3), and "
           "the tan-warp helps pq near the target. Per the report's own "
           "sec 5 B1 kill criterion this REFUTES the conditioning claim and "
           "demotes B1 to a presentational change (clean lr_dir/lr_vel "
           "split + honest |v| logging).")
def test_dv_chart_conditioning_beats_pq():
    """SPEC 3(c)5, the report's B1 kill criterion in CPU form. Refuted if:
    on a one-primitive velocity fit with true |v| = 3 (theta ~ 143 deg) from
    |v| = 0 init at matched LR and a 200-iteration Adam budget, pq-mode
    matches dv-mode (reaches |v_err| < 0.1 without needing > 2x dv's
    iterations). (The p90-drift-on-chicken version of this criterion is
    GPU-only; this is its CPU-runnable form.)
    MEASURED: pq beats dv 2-5x at every matched LR -> REFUTED; kept as
    xfail(strict=False) per the honesty protocol."""
    X0 = torch.tensor([0.1, -0.2, 3.0], dtype=DT)
    v_true = torch.tensor([3.0, 0.0, 0.0], dtype=DT)
    for lr in (0.01, 0.03, 0.1):
        hit_dv, _ = _velocity_fit("dv", lr, 200, v_true, X0)
        hit_pq, _ = _velocity_fit("pq", lr, 600, v_true, X0)
        assert hit_dv is not None and hit_dv <= 200, \
            f"lr={lr}: dv did not reach |v_err|<0.1 in 200 iters"
        assert hit_pq is None or hit_pq > 2 * hit_dv, \
            (f"lr={lr}: pq matched dv (pq {hit_pq} iters vs dv {hit_dv}) -> "
             f"conditioning claim refuted")


# ---------------------------------------------------------------------------
# B1 plumbing: density control in dv-mode
# ---------------------------------------------------------------------------

def test_dv_density_reindex_lockstep():
    """Refuted if: in dv-mode, prune/clone/split do not keep dir_raw/vel in
    row lockstep with N, or the split children leave the parent's plane
    (pq_data must supply the same E_{p,q} basis as pq-mode)."""
    scene = make_default_scene(n_cams=2, image_w=30, image_h=20)
    gen = torch.Generator().manual_seed(4)
    pts = torch.randn(6, 3, generator=gen, dtype=DT) * 0.3
    init = init_gaussians_from_points(
        pts, torch.ones(6, dtype=DT), scene.cameras,
        colors=torch.rand(6, 3, generator=gen, dtype=DT))
    model = TrainableGaussians(init, dtype=DT, parameterization="dv",
                               enable_lift=True)
    n0 = model.N
    assert model.row_param_names()[:2] == ["dir_raw", "vel"]
    tracker = DensityTracker(model)

    keep = torch.ones(n0, dtype=torch.bool)
    keep[:2] = False
    tracker._keep_rows(keep)
    assert model.dir_raw.shape == (n0 - 2, 3)
    assert model.vel.shape == (n0 - 2, 3)
    assert model.lift_raw.shape[0] == model.N == n0 - 2

    clone_mask = torch.zeros(model.N, dtype=torch.bool)
    clone_mask[0] = True
    tracker._perform_clone(clone_mask)
    assert model.dir_raw.shape[0] == model.vel.shape[0] == model.N

    # Split: children must stay in the parent's plane E_{p,q}.
    mu_before = model.mu.data.clone()
    p_before, q_before = model.pq_data()
    split_mask = torch.zeros(model.N, dtype=torch.bool)
    split_mask[1] = True
    tracker._perform_split(split_mask, DensityConfig())
    child_plus, child_minus = model.mu.data[-2], model.mu.data[-1]
    parent = mu_before[1]
    p1, q1 = p_before[1:2], q_before[1:2]
    for child in (child_plus, child_minus):
        offset = (child - parent).unsqueeze(0)
        assert torch.allclose(G.project_to_plane(p1, q1, offset), offset,
                              atol=1e-12)
    assert torch.allclose(child_plus + child_minus, 2.0 * parent, atol=1e-12)


# ---------------------------------------------------------------------------
# B4 1. Calibration lands the population where claimed
# ---------------------------------------------------------------------------

def test_calibration_population():
    """Refuted if: after rescaling by S = calibrate_time_scale(speeds), the
    median tan(theta/2) read back through the LIBRARY canonical_frame is not
    0.4 +- 0.02, or the p10-p90 spread (p90 minus p10) of the chart stretch
    0.5*(1+|v|^2) exceeds 1.6, for log-normal speeds with p90/p50 = 3.

    NOTE on the spread: interpreted as the p90 - p10 DIFFERENCE of the
    stretch factor. Under the ratio interpretation the SPEC's own bound is
    unsatisfiable at p90/p50 = 3 (the ratio is 2.40 there); the difference is
    0.71. Recorded as a spec ambiguity."""
    gen = torch.Generator().manual_seed(5)
    M = 500
    sigma_ln = math.log(3.0) / 1.2816   # p90/p50 = 3 for a log-normal
    speeds = torch.exp(torch.randn(M, generator=gen, dtype=DT) * sigma_ln
                       + math.log(0.02))
    S = calibrate_time_scale(speeds)
    assert S > 0
    # After t' = S t, per-new-unit-time speeds are speed / S.
    v_mag = speeds / S
    dhat = torch.randn(M, 3, generator=gen, dtype=DT)
    dhat = dhat / dhat.norm(dim=-1, keepdim=True)
    w = torch.randn(M, 3, generator=gen, dtype=DT)
    w = w - (w * dhat).sum(-1, keepdim=True) * dhat
    w = w / w.norm(dim=-1, keepdim=True)
    v = w * v_mag.unsqueeze(-1)

    p, q = G.dv_to_pq(dhat, v)
    frame = G.canonical_frame(p, q)
    tan_half = torch.sqrt((1.0 - frame.c) / (1.0 + frame.c))
    med = tan_half.median().item()
    assert abs(med - 0.4) < 0.02, f"median tan(theta/2) = {med:.4f}, want 0.4 +- 0.02"

    stretch = 0.5 * (1.0 + tan_half ** 2)
    p10 = stretch.quantile(0.10).item()
    p90 = stretch.quantile(0.90).item()
    assert p90 - p10 <= 1.6, f"stretch p90-p10 spread = {p90 - p10:.3f} > 1.6"


# ---------------------------------------------------------------------------
# B4 2. Invariance of the represented scene -- defines the co-transformation
# ---------------------------------------------------------------------------

def _build_params(dhat, v, mu_t, X, saa, sab, sbb, sk_temporal):
    p, q = G.dv_to_pq(dhat, v)
    mu = torch.zeros(1, 4, dtype=DT)
    mu[0, 0] = mu_t
    mu[0, 1:] = X
    L = torch.zeros(1, 2, 2, dtype=DT)
    L[0, 0, 0] = saa ** 0.5
    L[0, 1, 0] = sab / (saa ** 0.5)
    L[0, 1, 1] = (sbb - sab * sab / saa) ** 0.5
    return GaussianParams(p_im=Q.imag(p), q_im=Q.imag(q), mu=mu, L=L,
                          opacity=torch.tensor([0.7], dtype=DT),
                          color=torch.tensor([[0.9, 0.4, 0.2]], dtype=DT),
                          sigma_k_pixel=1.0, sigma_k_temporal=sk_temporal)


def _render(gp, t, cam, H, W):
    d = compute_derived(gp)
    tc = condition_on_time(gp, d, t)
    sg = project_to_screen(gp, tc, cam)
    return rasterize(sg, H=H, W=W)


def test_time_scale_invariance():
    """THE test that defines the correct co-transformation for lambda_t
    rescaling (t' = S t). Refuted if: rendering the co-transformed model at
    S*t differs from the original at t by more than 1e-8 -- in which case the
    scaling rules would silently change the represented scene.

    Exact rules pinned here, for a general (moving) primitive:
        mu_t'    = S mu_t
        v'       = v / S                       (via the dv chart)
        sigma_bb'= m^2 sigma_bb,  sigma_ab' = m sigma_ab,
                   m^2 = S^2 (1+c)/(1+c')     (c' from the rescaled v')
        sigma_aa'= sigma_aa
        sigma_k_temporal' = S^2 sigma_k_temporal
    For a STATIC primitive (v = 0, c = 1 -- e.g. the camera-ray inits the
    scripts use) m^2 == S^2 exactly, which is the sec-4(a) script rule
    (sigma_bb *= S^2); for v != 0 the plain script rule is NOT
    scene-invariant (measured image diff 0.23 at S = 0.25, |v| = 0.58) --
    it is an init heuristic only. Both facts are asserted below."""
    cam = Camera(R=torch.eye(3, dtype=DT),
                 c=torch.tensor([0.2, 0.1, 0.0], dtype=DT),
                 fx=120.0, fy=120.0, cx=32.0, cy=24.0)
    H, W = 48, 64
    dhat = torch.tensor([[0.3, -0.5, 0.8]], dtype=DT)
    dhat = dhat / dhat.norm()
    v = torch.tensor([[0.5, 0.3, 0.0]], dtype=DT)
    v = v - (v * dhat).sum(-1, keepdim=True) * dhat
    X = torch.tensor([0.1, -0.1, 3.0], dtype=DT)
    saa, sab, sbb, skt = 0.02, 0.004, 0.4, 0.05
    mu_t, t_render = 0.6, 1.1
    S = 0.25

    # ---- moving primitive, exact rule ----
    one_plus_c = 2.0 / (1.0 + (v * v).sum())
    v2 = v / S
    one_plus_c2 = 2.0 / (1.0 + (v2 * v2).sum())
    m2 = S * S * one_plus_c / one_plus_c2
    m = float(m2 ** 0.5)

    gp1 = _build_params(dhat, v, mu_t, X, saa, sab, sbb, skt)
    gp2 = _build_params(dhat, v2, mu_t * S, X, saa, sab * m, float(sbb * m2),
                        skt * S * S)
    img1 = _render(gp1, t_render, cam, H, W)
    img2 = _render(gp2, t_render * S, cam, H, W)
    err = (img1 - img2).abs().max().item()
    assert err < 1e-8, f"exact co-transform not scene-invariant: {err:.3e}"

    # ---- static primitive (v = 0): the plain script rule is exact ----
    v0 = torch.zeros(1, 3, dtype=DT)
    gpa = _build_params(dhat, v0, mu_t, X, saa, sab, sbb, skt)
    gpb = _build_params(dhat, v0, mu_t * S, X, saa, sab * S, sbb * S * S,
                        skt * S * S)
    err0 = (_render(gpa, t_render, cam, H, W)
            - _render(gpb, t_render * S, cam, H, W)).abs().max().item()
    assert err0 < 1e-8, f"script rule not exact at v=0: {err0:.3e}"

    # ---- moving primitive, plain script rule: NOT invariant (documented) ----
    gpc = _build_params(dhat, v2, mu_t * S, X, saa, sab * S, sbb * S * S,
                        skt * S * S)
    err_naive = (img1 - _render(gpc, t_render * S, cam, H, W)).abs().max().item()
    assert err_naive > 1e-3, \
        "unexpected: the plain sigma_bb *= S^2 rule became scene-invariant " \
        "for a moving primitive; revisit the co-transformation documentation"


# ---------------------------------------------------------------------------
# B1 1b. Round trip with a NON-perpendicular v  (closes a mutation-test hole)
# ---------------------------------------------------------------------------

def test_chart_round_trip_non_perpendicular_v():
    """The v_perp projection inside dv_to_pq is load-bearing, and every other
    chart test feeds an already-perpendicular v, so it is a no-op there. In
    real dv-mode training Adam's per-coordinate updates DO give `vel` a
    d_hat-parallel component (a perpendicular vector does not stay
    perpendicular under per-coordinate rescaling), so this is the live case.

    Refuted if: dv_to_pq stops projecting out the d_hat-parallel part -- which
    leaves |p_im|, |q_im| != 1 (the cross product kills the parallel component
    but lam still divides by 1+|v|^2), silently feeding non-unit quaternions
    into canonical_frame. Also refuted if the chart does not quotient the
    gauge direction, i.e. if v and v_perp map to different planes."""
    gen = torch.Generator().manual_seed(11)
    dhat, v_perp = _random_dhat_vperp(256, gen, 0.1, 10.0)
    # Add a substantial d_hat-parallel (gauge) component.
    par = (torch.rand(256, 1, generator=gen, dtype=DT) * 4.0 - 2.0) * dhat
    v = v_perp + par
    assert ((v * dhat).sum(-1).abs() > 1e-3).any(), "test input is degenerate"

    p, q = G.dv_to_pq(dhat, v)

    # The mutation's signature: non-unit quaternions.
    assert (Q.imag(p).norm(dim=-1) - 1.0).abs().max() < 1e-12, \
        f"|p_im| deviates by {(Q.imag(p).norm(dim=-1) - 1.0).abs().max().item():.3e}"
    assert (Q.imag(q).norm(dim=-1) - 1.0).abs().max() < 1e-12, \
        f"|q_im| deviates by {(Q.imag(q).norm(dim=-1) - 1.0).abs().max().item():.3e}"

    # The gauge component is quotiented: v and v_perp give the same plane, and
    # the round trip returns the perpendicular representative.
    p_perp, q_perp = G.dv_to_pq(dhat, v_perp)
    assert (p - p_perp).abs().max() < 1e-12
    assert (q - q_perp).abs().max() < 1e-12
    v_rt, dhat_rt = G.pq_to_dv(p, q)
    assert (v_rt - v_perp).abs().max() < 1e-12, \
        f"round trip did not return v_perp: {(v_rt - v_perp).abs().max().item():.3e}"
    assert (dhat_rt - dhat).abs().max() < 1e-12


def test_pq_data_matches_pq_mode_twin():
    """pq_data() is what density control uses to rebuild E_{p,q} without
    knowing which chart the plane lives in, so it must agree with the pq chart
    -- not merely with itself. test_dv_density_reindex_lockstep takes its
    reference basis FROM pq_data(), so it cannot detect a wrong plane there.

    Refuted if: a dv-mode model's pq_data() disagrees with a pq-mode twin
    built from the same init (e.g. a mis-scaled or mis-signed `vel`), which
    would silently make every density split offset children out of the
    parent's plane."""
    scene = make_default_scene(n_cams=2, image_w=30, image_h=20)
    gen = torch.Generator().manual_seed(21)
    pts = torch.randn(8, 3, generator=gen, dtype=DT) * 0.3
    init = init_gaussians_from_points(
        pts, torch.ones(8, dtype=DT), scene.cameras,
        colors=torch.rand(8, 3, generator=gen, dtype=DT))

    m_pq = TrainableGaussians(init, dtype=DT, parameterization="pq")
    m_dv = TrainableGaussians(init, dtype=DT, parameterization="dv")

    p_pq, q_pq = m_pq.pq_data()
    p_dv, q_dv = m_dv.pq_data()
    assert (p_dv - p_pq).abs().max() < 1e-12, \
        f"pq_data p mismatch {(p_dv - p_pq).abs().max().item():.3e}"
    assert (q_dv - q_pq).abs().max() < 1e-12, \
        f"pq_data q mismatch {(q_dv - q_pq).abs().max().item():.3e}"

    # And pq_data must agree with the differentiable forward path it shadows.
    fwd = m_dv.forward()
    assert (Q.imag(p_dv) - fwd.p_im).abs().max() < 1e-12
    assert (Q.imag(q_dv) - fwd.q_im).abs().max() < 1e-12
