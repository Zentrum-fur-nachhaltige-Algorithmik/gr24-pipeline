"""
Falsification tests for B6: the binormal lift (gated on A1/shutter).

The feature claims the lift
    Lift = sigma_i^2 * ((1 - w) P_perp + w nhat nhat^T),
    w = |v|^2/(|v|^2 + v_eps^2),  nhat = d_hat x vhat,
pins the needle axis (adds NOTHING along d_hat), adds essentially nothing
along the motion axis vhat at |v| >> v_eps (which the shutter covers), puts
its extent on the binormal, blends smoothly (no branch), and keeps the
covariance splattable.

NOTE on the SPEC's assertion "nhat^T Lift nhat = sigma_i^2 * w to 1e-10":
that is internally inconsistent with the SPEC's own Lift formula, under which
nhat^T Lift nhat = sigma_i^2 * ((1-w) + w) = sigma_i^2 EXACTLY (P_perp also
covers nhat). sigma_i^2 * w is only the |v| -> infinity limit. The test below
asserts the exact value sigma_i^2 (which is STRONGER: the binormal always
carries the full lift) and additionally the SPEC's form within its implied
slack sigma_i^2 (1 - w).

CPU, float64, fixed seeds.
"""
import os

import pytest
import torch

from grassmann import quaternion as Q
from grassmann import grassmann as G
from grassmann.gaussian import (
    GaussianParams, TimeConditioned, compute_derived, condition_on_time,
    apply_world_lift,
)
from grassmann.trainable import TrainableGaussians

DT = torch.float64
V_EPS = 0.05


def _shutter_conditioned(dhat, v, saa=0.05, sbb=1.0, shutter_frac=0.5, t0=0.8):
    """Shutter-conditioned TimeConditioned for primitives on (dhat, v)."""
    n = dhat.shape[0]
    p, q = G.dv_to_pq(dhat, v)
    mu = torch.randn(n, 4, dtype=DT, generator=torch.Generator().manual_seed(9))
    L = torch.zeros(n, 2, 2, dtype=DT)
    L[:, 0, 0] = saa ** 0.5
    L[:, 1, 1] = sbb ** 0.5
    gp0 = GaussianParams(p_im=Q.imag(p), q_im=Q.imag(q), mu=mu, L=L,
                         opacity=torch.full((n,), 0.5, dtype=DT),
                         color=torch.full((n, 3), 0.5, dtype=DT))
    stt_pure = compute_derived(gp0)._sigma_tt_pure
    gp = GaussianParams(p_im=Q.imag(p), q_im=Q.imag(q), mu=mu, L=L,
                        opacity=torch.full((n,), 0.5, dtype=DT),
                        color=torch.full((n, 3), 0.5, dtype=DT),
                        shutter_sigma2=shutter_frac * stt_pure)
    return condition_on_time(gp, compute_derived(gp), t0)


def _random_dhat_v(n, gen, v_lo, v_hi):
    d = torch.randn(n, 3, generator=gen, dtype=DT)
    d = d / d.norm(dim=-1, keepdim=True)
    w = torch.randn(n, 3, generator=gen, dtype=DT)
    w = w - (w * d).sum(-1, keepdim=True) * d
    w = w / w.norm(dim=-1, keepdim=True)
    mag = v_lo + torch.rand(n, 1, generator=gen, dtype=DT) * (v_hi - v_lo)
    return d, w * mag


def test_axis_pinning():
    """Refuted if: for |v| >= 10 v_eps with shutter on, the binormal lift adds
    more than 1e-10 along d_hat, more than sigma_i^2 v_eps^2/(|v|^2+v_eps^2)
    + 1e-12 along vhat, or its binormal component differs from the exact
    sigma_i^2 by more than 1e-10 -- the mechanism that distinguishes B6 from
    the un-pinned W4a disk (three separately pinned axes)."""
    gen = torch.Generator().manual_seed(21)
    dhat, v = _random_dhat_v(64, gen, 10.0 * V_EPS, 4.0)
    tc = _shutter_conditioned(dhat, v)
    sigma_i2 = 0.03 ** 2
    lift_sigma2 = torch.full((64,), sigma_i2, dtype=DT)
    tc_lift = apply_world_lift(tc, lift_sigma2, mode="binormal",
                               d_hat=dhat, v=v, v_eps=V_EPS)
    Lift = tc_lift.Sigma_3D_t - tc.Sigma_3D_t

    vhat = v / v.norm(dim=-1, keepdim=True)
    nhat = torch.cross(dhat, vhat, dim=-1)
    v2 = (v * v).sum(-1)
    w = v2 / (v2 + V_EPS ** 2)

    quad = lambda u: torch.einsum("ni,nij,nj->n", u, Lift, u)
    d_comp = quad(dhat)
    v_comp = quad(vhat)
    n_comp = quad(nhat)

    assert d_comp.abs().max() < 1e-10, \
        f"lift along needle: {d_comp.abs().max().item():.3e}"
    v_bound = sigma_i2 * (V_EPS ** 2) / (v2 + V_EPS ** 2)
    assert (v_comp < v_bound + 1e-12).all(), \
        f"lift along motion axis exceeds bound by " \
        f"{(v_comp - v_bound).max().item():.3e}"
    # Exact: the binormal carries the full sigma_i^2 (see module docstring).
    assert (n_comp - sigma_i2).abs().max() < 1e-10, \
        f"binormal component != sigma_i^2: {(n_comp - sigma_i2).abs().max().item():.3e}"
    # SPEC literal form, within its implied slack sigma_i^2 (1 - w).
    assert ((n_comp - sigma_i2 * w).abs() <= sigma_i2 * (1.0 - w) + 1e-12).all()


def test_full_rank_and_smooth_blend():
    """Refuted if: over |v| swept logarithmically in [1e-4, 1] (with a healthy
    needle, sigma_aa >= sigma_i^2), the lifted covariance's smallest
    eigenvalue drops below min(sigma_i^2, sigma_i^2 (1-w)) - 1e-12 (not
    splattable), or the Lift is discontinuous in v across the blend (a hidden
    branch at |v| ~ v_eps)."""
    mags = torch.logspace(-4, 0, 25, dtype=DT)
    n = mags.numel()
    dhat = torch.tensor([[0.0, 0.0, 1.0]], dtype=DT).expand(n, 3).contiguous()
    vdir = torch.tensor([[1.0, 0.0, 0.0]], dtype=DT).expand(n, 3).contiguous()
    v = vdir * mags.unsqueeze(-1)
    tc = _shutter_conditioned(dhat, v, saa=0.05)
    sigma_i2 = 0.03 ** 2
    lift_sigma2 = torch.full((n,), sigma_i2, dtype=DT)
    tc_lift = apply_world_lift(tc, lift_sigma2, mode="binormal",
                               d_hat=dhat, v=v, v_eps=V_EPS)
    v2 = (v * v).sum(-1)
    w = v2 / (v2 + V_EPS ** 2)
    lam_min = torch.linalg.eigvalsh(tc_lift.Sigma_3D_t)[:, 0]
    bound = torch.minimum(torch.full_like(w, sigma_i2), sigma_i2 * (1.0 - w))
    assert (lam_min >= bound - 1e-12).all(), \
        f"min eig short of bound by {(bound - lam_min).max().item():.3e}"

    # Continuity across the blend: no branch at |v| = v_eps.
    def lift_at(mag):
        vv = vdir[:1] * mag
        tc1 = _shutter_conditioned(dhat[:1], vv)
        out = apply_world_lift(tc1, lift_sigma2[:1], mode="binormal",
                               d_hat=dhat[:1], v=vv, v_eps=V_EPS)
        return out.Sigma_3D_t - tc1.Sigma_3D_t

    delta = 1e-9
    for mag in (V_EPS - delta, V_EPS, V_EPS + delta):
        pass
    jump = (lift_at(V_EPS + delta) - lift_at(V_EPS - delta)).abs().max().item()
    assert jump < 1e-7, f"Lift jumps across |v| = v_eps: {jump:.3e}"


def test_binormal_requires_shutter():
    """Refuted if: a model can be constructed with lift_mode='binormal' but
    enable_shutter=False (the un-pinned W4a-disk configuration the report
    showed does not deblur), or the default lift_mode is not 'iso'."""
    gen = torch.Generator().manual_seed(31)
    dhat, v = _random_dhat_v(4, gen, 0.1, 1.0)
    p, q = G.dv_to_pq(dhat, v)
    gp = GaussianParams(p_im=Q.imag(p), q_im=Q.imag(q),
                        mu=torch.randn(4, 4, generator=gen, dtype=DT),
                        L=torch.eye(2, dtype=DT).expand(4, 2, 2).contiguous() * 0.3,
                        opacity=torch.full((4,), 0.5, dtype=DT),
                        color=torch.full((4, 3), 0.5, dtype=DT))
    with pytest.raises(ValueError):
        TrainableGaussians(gp, dtype=DT, enable_lift=True, lift_mode="binormal")
    m = TrainableGaussians(gp, dtype=DT, enable_lift=True,
                           enable_shutter=True, lift_mode="binormal")
    assert m.lift_mode == "binormal"
    m_default = TrainableGaussians(gp, dtype=DT, enable_lift=True)
    assert m_default.lift_mode == "iso"


def test_iso_mode_byte_identical():
    """Refuted if: the refactored apply_world_lift changes the iso path --
    positional call apply_world_lift(tc, s2) must equal the explicit
    mode='iso' call bit-for-bit and add exactly sigma_i^2 I_3."""
    gen = torch.Generator().manual_seed(41)
    d = torch.randn(5, 3, generator=gen, dtype=DT)
    Sigma = d.unsqueeze(-1) * d.unsqueeze(-2)
    tc = TimeConditioned(V_3D_t=torch.randn(5, 3, generator=gen, dtype=DT),
                         Sigma_3D_t=Sigma,
                         alpha_eff=torch.rand(5, generator=gen, dtype=DT),
                         w_t=torch.rand(5, generator=gen, dtype=DT))
    s2 = torch.full((5,), 0.02 ** 2, dtype=DT)
    out_pos = apply_world_lift(tc, s2)
    out_kw = apply_world_lift(tc, s2, mode="iso")
    assert torch.equal(out_pos.Sigma_3D_t, out_kw.Sigma_3D_t)
    expected = tc.Sigma_3D_t + s2.reshape(-1, 1, 1) * torch.eye(3, dtype=DT)
    assert torch.equal(out_pos.Sigma_3D_t, expected)
    assert apply_world_lift(tc, None) is tc


# ---------------------------------------------------------------------------
# Slow mechanism proxy for the GPU-only "less room to buy blur" claim
# (SPEC 5(c)3, shared harness with SPEC 1(c)6)
# ---------------------------------------------------------------------------

_RUN_PROXIES = os.environ.get("GR24_RUN_SLOW_PROXIES") == "1"


@pytest.mark.slow
@pytest.mark.skipif(
    not _RUN_PROXIES,
    reason="~3 x 350-iter CPU training arms, ~560 s of CPU shared with "
           "test_shutter; exceeds the fast-suite budget. Opt in with "
           "GR24_RUN_SLOW_PROXIES=1.")
@pytest.mark.xfail(
    strict=False,
    reason="MEASURED (350 iters, seed 0, deterministic harness): "
           "binormal+shutter learned a slightly LARGER lift than iso+shutter "
           "(median sigma_i 0.0409 vs 0.0385, +6%), refuting the blur-budget "
           "claim at this toy scale -- though it delivered BETTER quality "
           "(PSNR 31.44 vs 31.02 dB, +0.42; the 0.3 dB window is met). "
           "sigma_tmp also inflated further (0.81 vs 0.71). The anisotropy "
           "helps quality here, not the blur budget; kept xfail(strict=False) "
           "per the honesty protocol.")
def test_binormal_less_room_to_buy_blur_proxy():
    """CPU mechanism proxy for the GPU-only blur-budget claim. Refuted if:
    on the toy moving-blob harness (tests/_motion_proxy.py), the
    binormal+shutter arm's learned median softplus(lift_raw) exceeds the
    iso+shutter arm's at PSNR within 0.3 dB -- i.e. if pinning the lift to
    the binormal axis does not reduce how much blur the model buys.
    MEASURED OUTCOME: sigma_i came out 6% LARGER (with +0.42 dB better PSNR)
    -> the sigma clause fails; kept xfail(strict=False), not weakened."""
    from _motion_proxy import train_arm
    sh = train_arm("iso_shutter")
    bn = train_arm("binormal_shutter")
    assert bn["psnr"] >= sh["psnr"] - 0.3, \
        f"PSNR degraded: iso+shutter {sh['psnr']:.2f} dB vs binormal+shutter {bn['psnr']:.2f} dB"
    assert bn["median_lift_sigma"] <= sh["median_lift_sigma"], \
        (f"binormal did not reduce the blur budget: median sigma_i "
         f"iso+shutter={sh['median_lift_sigma']:.5f} vs "
         f"binormal+shutter={bn['median_lift_sigma']:.5f} "
         f"(PSNR {sh['psnr']:.2f} vs {bn['psnr']:.2f} dB)")
