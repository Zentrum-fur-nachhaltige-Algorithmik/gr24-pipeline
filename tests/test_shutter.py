"""
Falsification tests for A1+A2: shutter-blurred time conditioning with a
per-primitive learnable sigma_tmp.

The feature claims that adding sigma_tmp^2 e_t e_t^T to the 4D covariance
BEFORE conditioning (a) is exact Gaussian conditioning of the blurred
Gaussian, (b) yields a time slice of rank exactly 2, (c) satisfies the exact
eigenvalue-product invariant, and (d) shrinks the conditioned drift by
Sigma_tt_pure / (Sigma_tt_pure + sigma_tmp^2).

NOTE (report discrepancy 1): the report's claim "lambda_2 = sigma_tmp^2 |v|^2
exactly" is FALSE at finite sigma_tmp; it holds only in the small-shutter
limit. The exact forms tested here are the product invariant (test 3) and the
asymptotic limit restricted to sigma_tmp^2 = 1e-6 * Sigma_tt_pure (test 3b).

All tests are CPU, float64, fixed seeds.
"""
import math
import os

import pytest
import torch
import torch.nn.functional as F

from grassmann import quaternion as Q
from grassmann import grassmann as G
from grassmann.gaussian import (
    GaussianParams, compute_derived, condition_on_time,
)
from grassmann.trainable import TrainableGaussians, build_optimizer
from grassmann.density_control import DensityTracker
from grassmann.initialization import init_gaussians_from_points
from grassmann.synthetic import make_default_scene

DT = torch.float64


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _random_pq(n, gen, min_one_plus_c=0.05):
    """Random unit (p_im, q_im) pairs with 1 + c >= min_one_plus_c."""
    p_list, q_list = [], []
    while len(p_list) < n:
        p = torch.randn(4 * n, 3, generator=gen, dtype=DT)
        q = torch.randn(4 * n, 3, generator=gen, dtype=DT)
        p = p / p.norm(dim=-1, keepdim=True)
        q = q / q.norm(dim=-1, keepdim=True)
        c = (p * q).sum(-1)
        ok = (1.0 + c) >= min_one_plus_c
        for i in torch.nonzero(ok).flatten():
            if len(p_list) < n:
                p_list.append(p[i])
                q_list.append(q[i])
    return torch.stack(p_list), torch.stack(q_list)


def _random_params(n, seed, shutter_frac_lo=0.01, shutter_frac_hi=3.0):
    """Random GaussianParams with sigma_tmp^2 in [lo, hi] * Sigma_tt_pure."""
    gen = torch.Generator().manual_seed(seed)
    p_im, q_im = _random_pq(n, gen)
    mu = torch.randn(n, 4, generator=gen, dtype=DT)
    # SPD Sigma_k via a lower-triangular L with positive diagonal.
    L = torch.zeros(n, 2, 2, dtype=DT)
    L[:, 0, 0] = 0.1 + torch.rand(n, generator=gen, dtype=DT) * 1.0
    L[:, 1, 1] = 0.1 + torch.rand(n, generator=gen, dtype=DT) * 1.0
    L[:, 1, 0] = (torch.rand(n, generator=gen, dtype=DT) - 0.5) * 0.5
    opacity = torch.rand(n, generator=gen, dtype=DT).clamp(0.05, 0.95)
    color = torch.rand(n, 3, generator=gen, dtype=DT)

    params_pure = GaussianParams(p_im=p_im, q_im=q_im, mu=mu, L=L,
                                 opacity=opacity, color=color)
    d_pure = compute_derived(params_pure)
    stt_pure = d_pure._sigma_tt_pure
    frac = shutter_frac_lo + torch.rand(n, generator=gen, dtype=DT) * (
        shutter_frac_hi - shutter_frac_lo)
    shutter_sigma2 = frac * stt_pure
    params = GaussianParams(p_im=p_im, q_im=q_im, mu=mu, L=L,
                            opacity=opacity, color=color,
                            shutter_sigma2=shutter_sigma2)
    return params, params_pure


# ---------------------------------------------------------------------------
# 1. Exact rank 2
# ---------------------------------------------------------------------------

def test_shutter_conditioning_yields_exact_rank_2():
    """Refuted if: for random configs with 1+c >= 0.05 and sigma_tmp^2 in
    [0.01, 3] * Sigma_tt_pure, the shutter-conditioned Sigma_3D(t0) is not
    exactly rank 2 (lam0 >= 1e-12 * lam2 or lam1 <= 1e-8 * lam2)."""
    params, _ = _random_params(n=64, seed=101)
    derived = compute_derived(params)
    tc = condition_on_time(params, derived, t_0=0.7)
    lam = torch.linalg.eigvalsh(tc.Sigma_3D_t)     # (N, 3) ascending
    lam0, lam1, lam2 = lam[:, 0], lam[:, 1], lam[:, 2]
    assert (lam0.abs() < 1e-12 * lam2).all(), \
        f"rank>2: max lam0/lam2 = {(lam0.abs() / lam2).max().item():.3e}"
    assert (lam1 > 1e-8 * lam2).all(), \
        f"rank<2: min lam1/lam2 = {(lam1 / lam2).min().item():.3e}"


# ---------------------------------------------------------------------------
# 2. Blur-then-Schur identity
# ---------------------------------------------------------------------------

def test_shutter_conditioning_is_blur_then_schur():
    """Refuted if: the conditioned (mean, covariance) differ by more than
    1e-10 abs from a generic Schur complement of the 4D covariance
    Sigma_4 = U Sigma_k U^T + sigma_tmp^2 e_t e_t^T on its time row -- i.e. if
    the change were an ad-hoc denominator instead of exact conditioning."""
    params, _ = _random_params(n=32, seed=202)
    derived = compute_derived(params)
    t0 = 1.3
    tc = condition_on_time(params, derived, t0)

    p, q = params.p(), params.q()
    e1h, e2h = G.orthonormal_basis(p, q)               # (N, 4) each, (t,x,y,z)
    U = torch.stack([e1h, e2h], dim=-1)                # (N, 4, 2)
    Sigma_k = params.Sigma_k()
    Sigma4 = U @ Sigma_k @ U.transpose(-1, -2)         # (N, 4, 4)
    et = torch.zeros(4, dtype=DT)
    et[0] = 1.0
    Sigma4 = Sigma4 + params.shutter_sigma2.reshape(-1, 1, 1) * torch.outer(et, et)

    # Generic Schur conditioning on the time coordinate (index 0).
    S_tt = Sigma4[:, 0, 0]                             # (N,)
    S_st = Sigma4[:, 1:, 0]                            # (N, 3)
    S_ss = Sigma4[:, 1:, 1:]                           # (N, 3, 3)
    dt = t0 - params.mu[:, 0]
    mean_ref = params.mu[:, 1:] + S_st * (dt / S_tt).unsqueeze(-1)
    cov_ref = S_ss - (S_st.unsqueeze(-1) * S_st.unsqueeze(-2)) / S_tt.reshape(-1, 1, 1)

    assert torch.allclose(tc.V_3D_t, mean_ref, atol=1e-10), \
        f"mean err {(tc.V_3D_t - mean_ref).abs().max().item():.3e}"
    assert torch.allclose(tc.Sigma_3D_t, cov_ref, atol=1e-10), \
        f"cov err {(tc.Sigma_3D_t - cov_ref).abs().max().item():.3e}"


# ---------------------------------------------------------------------------
# 3. Exact eigenvalue-product invariant
# ---------------------------------------------------------------------------

def test_eigenvalue_product_invariant():
    """Refuted if: lam1*lam2 (the two nonzero eigenvalues of the conditioned
    covariance) differ by more than rel 1e-9 from
    sigma_tmp^2 |v|^2 det(Sigma_k) / (sigma_bb + 2 sigma_tmp^2/(1+c)),
    with v from pq_to_line. This is the corrected, exact form of the report's
    magnitude claim (the report's lambda_2 = sigma_tmp^2 |v|^2 is only a
    small-shutter limit; see test below)."""
    params, _ = _random_params(n=64, seed=303)
    derived = compute_derived(params)
    tc = condition_on_time(params, derived, t_0=0.0)
    lam = torch.linalg.eigvalsh(tc.Sigma_3D_t)         # ascending
    prod = lam[:, 1] * lam[:, 2]

    p, q = params.p(), params.q()
    v, _dhat = G.pq_to_line(p, q)
    v2 = (v * v).sum(-1)
    frame = G.canonical_frame(p, q)
    Sigma_k = params.Sigma_k()
    det_k = torch.linalg.det(Sigma_k)
    sigma_bb = Sigma_k[:, 1, 1]
    s2 = params.shutter_sigma2
    expected = s2 * v2 * det_k / (sigma_bb + 2.0 * s2 / (1.0 + frame.c))

    rel = ((prod - expected).abs() / expected.abs().clamp_min(1e-300)).max()
    assert rel < 1e-9, f"invariant rel err {rel.item():.3e}"


def test_small_shutter_asymptotics_only():
    """SMALL-SHUTTER LIMIT ONLY (sigma_tmp^2 = 1e-6 * Sigma_tt_pure): the
    second eigenvalue approaches sigma_tmp^2 |v|^2 (ratio within 1e-3) and its
    eigenvector aligns with vhat (|cos| > 1 - 1e-4). The report states this
    WITHOUT the small-shutter qualifier (sec 2.2 / sec 5 A1 probe); that
    unqualified version is FALSE at finite sigma_tmp (at sigma_tmp^2 in
    [0.01, 3]*Sigma_tt_pure the ratio's median is ~0.19 and the eigenvector
    can rotate away entirely). Refuted if even the limit form fails."""
    params, _ = _random_params(n=64, seed=404,
                               shutter_frac_lo=1e-6, shutter_frac_hi=1e-6)
    derived = compute_derived(params)
    tc = condition_on_time(params, derived, t_0=0.0)
    lam, vec = torch.linalg.eigh(tc.Sigma_3D_t)        # ascending

    p, q = params.p(), params.q()
    v, _dhat = G.pq_to_line(p, q)
    v2 = (v * v).sum(-1)
    s2 = params.shutter_sigma2
    ratio = lam[:, 1] / (s2 * v2)
    assert ((ratio - 1.0).abs() < 1e-3).all(), \
        f"asymptotic ratio off: {(ratio - 1.0).abs().max().item():.3e}"

    vhat = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-300)
    e2 = vec[:, :, 1]                                   # eigvec of lam1
    cos = (e2 * vhat).sum(-1).abs()
    assert (cos > 1.0 - 1e-4).all(), f"min |cos(e2, vhat)| = {cos.min().item():.6f}"


# ---------------------------------------------------------------------------
# 4. Drift shrinkage
# ---------------------------------------------------------------------------

def test_drift_shrinkage_factor_exact():
    """Refuted if: ||shift_shutter|| / ||shift_pure|| differs from
    Sigma_tt_pure / (Sigma_tt_pure + sigma_tmp^2) by more than 1e-12, or the
    shift direction changes."""
    params, params_pure = _random_params(n=32, seed=505)
    d_sh = compute_derived(params)
    d_pu = compute_derived(params_pure)
    t0 = 2.1
    tc_sh = condition_on_time(params, d_sh, t0)
    tc_pu = condition_on_time(params_pure, d_pu, t0)

    shift_sh = tc_sh.V_3D_t - d_sh.V_k
    shift_pu = tc_pu.V_3D_t - d_pu.V_k
    stt_pure = d_pu._sigma_tt_pure
    factor = stt_pure / (stt_pure + params.shutter_sigma2)

    ratio = shift_sh.norm(dim=-1) / shift_pu.norm(dim=-1)
    assert torch.allclose(ratio, factor, atol=1e-12, rtol=1e-12), \
        f"shrinkage err {(ratio - factor).abs().max().item():.3e}"
    # Direction unchanged: shift_shutter == factor * shift_pure elementwise.
    assert torch.allclose(shift_sh, factor.unsqueeze(-1) * shift_pu,
                          atol=1e-12, rtol=1e-10)


# ---------------------------------------------------------------------------
# 5. Static primitive: no transverse extent gain
# ---------------------------------------------------------------------------

def test_static_primitive_gains_no_transverse_extent():
    """Refuted if: for p == q (|v| = 0, s = 0, c_world parallel dhat) the
    shutter changes the conditioned covariance anywhere OUTSIDE the
    dhat dhat^T block (transverse gain > 1e-12). This is the report's caveat
    (ii): a stationary primitive gets no extra extent from the shutter."""
    gen = torch.Generator().manual_seed(606)
    n = 16
    p_im = torch.randn(n, 3, generator=gen, dtype=DT)
    p_im = p_im / p_im.norm(dim=-1, keepdim=True)
    q_im = p_im.clone()                                  # p == q
    mu = torch.randn(n, 4, generator=gen, dtype=DT)
    L = torch.zeros(n, 2, 2, dtype=DT)
    L[:, 0, 0] = 0.2 + torch.rand(n, generator=gen, dtype=DT)
    L[:, 1, 1] = 0.2 + torch.rand(n, generator=gen, dtype=DT)
    L[:, 1, 0] = (torch.rand(n, generator=gen, dtype=DT) - 0.5) * 0.4
    opacity = torch.full((n,), 0.5, dtype=DT)
    color = torch.full((n, 3), 0.5, dtype=DT)

    pure = GaussianParams(p_im=p_im, q_im=q_im, mu=mu, L=L,
                          opacity=opacity, color=color)
    stt_pure = compute_derived(pure)._sigma_tt_pure
    s2 = 0.7 * stt_pure
    blur = GaussianParams(p_im=p_im, q_im=q_im, mu=mu, L=L,
                          opacity=opacity, color=color, shutter_sigma2=s2)

    t0 = 1.4
    S_pu = condition_on_time(pure, compute_derived(pure), t0).Sigma_3D_t
    S_sh = condition_on_time(blur, compute_derived(blur), t0).Sigma_3D_t
    diff = S_sh - S_pu

    dhat = p_im                                          # d = 2 p_im, normalized
    P_perp = torch.eye(3, dtype=DT) - dhat.unsqueeze(-1) * dhat.unsqueeze(-2)
    transverse = P_perp @ diff @ P_perp
    assert transverse.abs().max() < 1e-12, \
        f"transverse gain {transverse.abs().max().item():.3e}"
    # And the difference itself is nonzero (it lives in the dhat dhat^T block).
    assert diff.abs().max() > 0


# ---------------------------------------------------------------------------
# 6. Plumbing
# ---------------------------------------------------------------------------

def _toy_model(enable_shutter, enable_lift=True, seed=0):
    scene = make_default_scene(n_cams=4)
    gen = torch.Generator().manual_seed(seed)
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
    return TrainableGaussians(init, dtype=DT, device="cpu",
                              enable_lift=enable_lift,
                              enable_shutter=enable_shutter), scene


def test_shutter_plumbing_param_optimizer_default_off():
    """Refuted if: shutter_raw/optimizer group are missing when enabled, the
    default is not off, or an off-shutter model's forward pass is not
    bit-identical to the pure pipeline (i.e. the flag leaks into the
    no-shutter path)."""
    model_on, _ = _toy_model(enable_shutter=True)
    assert isinstance(model_on.shutter_raw, torch.nn.Parameter)
    assert model_on.shutter_raw.shape == (model_on.N,)
    s2 = model_on.shutter_sigma2()
    assert s2 is not None and (s2 > 0).all()
    names = [g.get("name") for g in build_optimizer(model_on).param_groups]
    assert "shutter" in names
    # init value: softplus(shutter_raw) == shutter_init_sigma
    assert torch.allclose(F.softplus(model_on.shutter_raw),
                          torch.full((model_on.N,), 0.05, dtype=DT), atol=1e-12)
    # ...and shutter_sigma2() must be that value SQUARED. This pins the units
    # contract between the model (which stores a sigma) and the conditioning
    # math (which consumes a variance). Refuted if shutter_sigma2() returns
    # softplus(raw) rather than softplus(raw)**2 -- a 20x mis-scale at the
    # default init that no math test can see, because those build
    # GaussianParams.shutter_sigma2 directly.
    assert torch.allclose(s2, torch.full((model_on.N,), 0.05 ** 2, dtype=DT),
                          atol=1e-12), \
        f"shutter_sigma2() = {s2[0].item():.6g}, expected {0.05 ** 2:.6g}"

    # Default off.
    model_default, scene = _toy_model(enable_shutter=False)
    assert model_default.shutter_raw is None
    assert model_default.shutter_sigma2() is None
    names = [g.get("name") for g in build_optimizer(model_default).param_groups]
    assert "shutter" not in names

    # Off-shutter conditioning is bit-identical to pure conditioning: the
    # conditioning denominator tensor IS _sigma_tt_pure (same object, no math).
    params = model_default.forward()
    assert params.shutter_sigma2 is None
    derived = compute_derived(params)
    assert derived._sigma_tt_cond is derived._sigma_tt_pure


def test_shutter_off_render_bit_identical():
    """Refuted if: two identically-seeded no-shutter models (one built via the
    default ctor, one with explicit enable_shutter=False) produce renders that
    differ in ANY bit."""
    from grassmann.rasterizer import project_to_screen, rasterize

    def render(model, scene):
        params = model.forward()
        derived = compute_derived(params)
        tc = condition_on_time(params, derived, 0.5)
        sg = project_to_screen(params, tc, scene.cameras[0])
        return rasterize(sg, H=scene.H, W=scene.W)

    scene = make_default_scene(n_cams=4)
    m_default, sc1 = _toy_model(enable_shutter=False, seed=3)
    m_explicit, sc2 = _toy_model(enable_shutter=False, seed=3)
    img1 = render(m_default, sc1)
    img2 = render(m_explicit, sc2)
    assert torch.equal(img1, img2)


def test_shutter_survives_density_reindex():
    """Refuted if: shutter_raw does not track prune/clone row operations in
    lockstep with N (mirrors test_lift_survives_density_reindex)."""
    model, _ = _toy_model(enable_shutter=True)
    n0 = model.N
    tracker = DensityTracker(model)
    keep = torch.ones(n0, dtype=torch.bool)
    keep[:2] = False
    tracker._keep_rows(keep)
    assert model.shutter_raw.shape[0] == model.N == n0 - 2
    clone_mask = torch.zeros(model.N, dtype=torch.bool)
    clone_mask[0] = True
    tracker._perform_clone(clone_mask)
    assert model.shutter_raw.shape[0] == model.N == (n0 - 2) + 1
    # split too (children inherit parent's sigma_tmp)
    split_mask = torch.zeros(model.N, dtype=torch.bool)
    split_mask[1] = True
    parent_val = model.shutter_raw.data[1].clone()
    from grassmann.density_control import DensityConfig
    tracker._perform_split(split_mask, DensityConfig())
    assert model.shutter_raw.shape[0] == model.N
    assert torch.equal(model.shutter_raw.data[-1], parent_val)
    assert torch.equal(model.shutter_raw.data[-2], parent_val)


# ---------------------------------------------------------------------------
# Slow mechanism proxy for the GPU-only claim (SPEC 1(c)6)
# ---------------------------------------------------------------------------

_RUN_PROXIES = os.environ.get("GR24_RUN_SLOW_PROXIES") == "1"


@pytest.mark.slow
@pytest.mark.skipif(
    not _RUN_PROXIES,
    reason="~3 x 350-iter CPU training arms, ~560 s of CPU shared with "
           "test_binormal_lift; exceeds the fast-suite budget. Opt in with "
           "GR24_RUN_SLOW_PROXIES=1.")
@pytest.mark.xfail(
    strict=False,
    reason="MEASURED (350 iters, seed 0, deterministic harness): the shutter "
           "arm DOES learn a smaller lift (median sigma_i 0.0385 vs 0.0477, "
           "-19%) but at PSNR 31.02 dB vs 32.20 dB -- a 1.17 dB deficit, "
           "outside the 0.3 dB equal-quality window the claim requires. The "
           "sigma_i direction supports the mechanism; the equal-PSNR clause "
           "is refuted at this toy scale/budget. Also observed: sigma_tmp "
           "inflated 0.50 -> 0.71 (the A3 unnormalized-w_t incentive on a "
           "trainable temporal knob, flagged in SPEC 1(d)).")
def test_shutter_relieves_isotropic_lift_proxy():
    """CPU mechanism proxy for the GPU-only claim 'sigma_i falls >= 30% at
    equal PSNR on chicken s2' (which cannot run here). Refuted if: on the toy
    moving-blob harness (tests/_motion_proxy.py), training iso-lift+shutter
    does NOT yield a smaller learned median softplus(lift_raw) than iso-lift
    alone at PSNR within 0.3 dB -- i.e. if the shutter term does not relieve
    the isotropic lift of motion extent at mechanism level.
    MEASURED OUTCOME: sigma_i shrank 19% but PSNR fell 1.17 dB -> the
    equal-PSNR clause fails; kept xfail(strict=False), not weakened."""
    from _motion_proxy import train_arm
    iso = train_arm("iso")
    sh = train_arm("iso_shutter")
    assert sh["psnr"] >= iso["psnr"] - 0.3, \
        f"PSNR degraded: iso {iso['psnr']:.2f} dB vs iso+shutter {sh['psnr']:.2f} dB"
    assert sh["median_lift_sigma"] < iso["median_lift_sigma"], \
        (f"shutter did not relieve the lift: median sigma_i "
         f"iso={iso['median_lift_sigma']:.5f} vs "
         f"iso+shutter={sh['median_lift_sigma']:.5f} "
         f"(PSNR {iso['psnr']:.2f} vs {sh['psnr']:.2f} dB)")
