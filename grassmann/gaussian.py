"""
Gaussian model: a container for the parameters of one or more Grassmann Gaussians,
together with the derived quantities needed for rendering.

Following the Jacobian paper §9 "Implementation Recipe", each Gaussian is
parameterized by:

  * p, q       in S^2         (2 DOF each)       -- identifies the plane E_{p,q}
  * mu         in R^4          (4 DOF)           -- free AFFINE anchor; the mean
  * Sigma_k    in Sym+(2)       (3 DOF)          -- 2x2 covariance in (alpha, beta)
                                                    parameterized via L s.t. Sigma = L L^T
  * opacity    in [0, 1]        (1 DOF)          -- base opacity
  * color      in R^3           (3 DOF, simple)  -- RGB; spherical harmonics deferred
  * sigma_k_pixel    scalar     -- isotropic screen-space (pixel-domain) blur variance
  * sigma_k_temporal scalar     -- additive temporal smoothing variance

Total geometry: 11 DOF.  Plus opacity + color.

AFFINE SUPPORT PLANE.
E_{p,q} = { z in H : p z = z q } is a LINEAR 2-plane: it contains the origin
of R^4 by construction. A Gaussian supported directly on it therefore has its
world-line pinned to the spacetime origin -- since e1_hat = r(0, d) is purely
spatial and e2_hat = r(1+c, -s) carries all of the time component, the slice of
E_{p,q} at time t is the line through -t s/(1+c) with direction d_hat, which at
t = 0 always passes through the world origin.

We therefore support each Gaussian on the AFFINE plane

    mu + E_{p,q},      mu in R^4 free,

so the mean is mu itself and the position is fully decoupled from the plane.
The (alpha, beta) chart survives as the local coordinate system of the
COVARIANCE only: Sigma_k is still 2x2 in (alpha, beta), which are offsets from
the mean along (e1_hat, e2_hat). The former mean coordinates alpha_0, beta_0
are gone -- mu replaces them.

Note what this does NOT change: the drift velocity of the conditioned 3D mean
is c_world / Sigma_tt_pure = -s/(1+c) for sigma_ab = 0, still a function of
(p, q) alone, and Sigma_3D(t_0) is still rank 1 (so the `--lift` feature
remains necessary). See docs/affine_support_plane.md.

The math spec (gradient note v6, §6) defines a single sigma_k acting jointly on
the (pixel x time) observation. We split it into two scalars because the natural
scales differ: pixel space is ~O(1) px^2; the temporal axis spans the frame
range. Keeping them as one field forced a workaround (sigma_k=20 in the legacy
N3DV trainer) that masked an unrelated bug. See docs/issues/rca_streak_collapse.md
"Bug B".

This module computes the derived quantities from the parameters:
  - V_k = spatial part of the mean v = mu (world coords)
  - v_0 = time part of v
  - Sigma_3D = J_embed Sigma_k J_embed^T (rank-2, 3x3)
  - Sigma_tt = r^2 (1+c)^2 sigma_bb + sigma_k_temporal (eq. 32, with split sigma_k)
  - c_world = r(1+c) J_embed @ (sigma_ab, sigma_bb)^T (eq. 43)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from . import quaternion as Q
from . import grassmann as G
from . import jacobian as Jac


@dataclass
class GaussianParams:
    """Raw parameters of a batch of Grassmann Gaussians.

    All tensors are batched with leading shape (N,) for N Gaussians.

    p_im, q_im: the imaginary parts of p, q (we store R^3 unit vectors for
                simplicity of optimization; .unit_imag() is applied on demand).
    mu: the free affine anchor, shape (N, 4), in quaternion layout
        (time, i, j, k) -- so mu[:, 0] is the temporal anchor and mu[:, 1:] the
        spatial one. The Gaussian is supported on the affine plane mu + E_{p,q}
        and mu IS its mean in R^4.
    L: lower-triangular 2x2 factor of Sigma_k so that Sigma_k = L L^T.
       Stored as shape (N, 2, 2). This parameterization makes Sigma_k SPD by construction.
    opacity: shape (N,), typically passed through sigmoid if trained.
    color: shape (N, 3).
    sigma_k_pixel:    pixel^2 blur variance, added to the 2D screen-space cov.
    sigma_k_temporal: temporal blur variance, added to Sigma_tt for the w_t weight.
    """
    p_im: Tensor                    # (N, 3)
    q_im: Tensor                    # (N, 3)
    mu: Tensor                      # (N, 4)  affine anchor = mean, layout (t, x, y, z)
    L: Tensor                       # (N, 2, 2)  lower-triangular
    opacity: Tensor                 # (N,)
    color: Tensor                   # (N, 3)
    sigma_k_pixel: float = 1.0      # +sigma^2 I term in 2D EWA cov (rasterizer)
    sigma_k_temporal: float = 0.0   # +sigma^2 in Sigma_tt for temporal weight w_t
    # Optional per-primitive shutter variance sigma_tmp^2 (the A1+A2 feature),
    # shape (N,), >= 0. When set, the 4D Gaussian is blurred along the time axis
    # (Sigma_4 + sigma_tmp^2 e_t e_t^T) BEFORE conditioning, which makes the
    # time slice exactly rank 2 (needle + motion streak) instead of rank 1.
    # None (the default) keeps the historical pure-conditioning behaviour
    # bit-identically.
    shutter_sigma2: Optional[Tensor] = None

    @property
    def N(self) -> int:
        return self.p_im.shape[0]

    def p(self) -> Tensor:
        """Unit imaginary quaternion p, shape (N, 4)."""
        return Q.unit_imag(self.p_im)

    def q(self) -> Tensor:
        """Unit imaginary quaternion q, shape (N, 4)."""
        return Q.unit_imag(self.q_im)

    def Sigma_k(self) -> Tensor:
        """Covariance in local (alpha, beta) coords, shape (N, 2, 2), SPD."""
        # Sigma_k = L L^T where L is lower-triangular.
        # Zero out the upper triangle of L first to ensure strict lower-triangular.
        L = torch.tril(self.L)
        return L @ L.transpose(-1, -2)


# ---- Derived quantities: done in WORLD coordinates, per Jacobian paper §9 ---

@dataclass
class DerivedQuantities:
    """View-independent quantities derived from GaussianParams.

    Computed once per Gaussian (or whenever p, q, alpha, beta, L change).
    All shapes have leading batch (N,).

    V_k:       (N, 3)     Spatial mean in WORLD coords.
    v_0:       (N,)       Temporal mean.
    Sigma_3D:  (N, 3, 3)  View-independent 3D covariance (rank 2).
    Sigma_tt:  (N,)       Temporal variance.
    c_world:   (N, 3)     Spatial-temporal cross-covariance vector.
    """
    V_k: Tensor
    v_0: Tensor
    Sigma_3D: Tensor
    Sigma_tt: Tensor
    c_world: Tensor


def compute_derived(params: GaussianParams) -> DerivedQuantities:
    """Compute all view-independent derived quantities from raw parameters.

    This implements steps 1-5 of §9.2 "The algorithm" in the Jacobian paper.

    NOTE on temporal variance.
    The paper's eq. (32) defines Sigma_tt = r^2(1+c)^2 sigma_bb + sigma_k^2.
    This value is used in two places:
      (a) the 3D conditioning eqs. (44) and (45) for V_3D(t_0) and Sigma_3D(t_0);
      (b) the temporal weight w_t = exp(-(t_0-v_0)^2 / (2 Sigma_tt))  [eq. 37].
    Using (a)+sigma_k^2 however breaks the exact rank-1 property from Remark 20,
    because c_world only encodes the "pure" spatial-temporal covariance
    r(1+c) * J_embed * (sigma_ab, sigma_bb)^T  (eq. 43), which has no sigma_k^2
    contribution.

    We therefore split the two roles:
      - sigma_tt_pure = r^2(1+c)^2 sigma_bb               (used for 3D conditioning, eqs. 44/45)
      - sigma_tt_blur = sigma_tt_pure + sigma_k_temporal  (used for the temporal weight, eq. 37)
    This preserves the rank-1 property exactly while keeping the temporal
    fall-off well-behaved. The pixel-domain sigma_k (sigma_k_pixel) is applied
    separately by the rasterizer as +sigma^2 I_2 on the 2D screen covariance.
    """
    p = params.p()                                      # (N, 4)
    q = params.q()                                      # (N, 4)
    frame = G.canonical_frame(p, q)                     # c, d, s, r

    # Mean v: the free affine anchor itself. The Gaussian is supported on the
    # affine plane mu + E_{p,q}, so its mean in R^4 is exactly mu -- no longer
    # constrained to the linear span of (e1_hat, e2_hat).
    v = params.mu                                       # (N, 4)

    V_k = Q.imag(v)                                     # (N, 3) spatial mean
    v_0 = Q.real(v)                                     # (N,)   temporal mean

    # J_embed: 3x2 spatial embedding matrix.
    J_e = Jac.jacobian_embed(p, q)                      # (N, 3, 2)

    # Sigma_3D = J_embed @ Sigma_k @ J_embed^T  -> (N, 3, 3), rank <= 2.
    Sigma_k = params.Sigma_k()                          # (N, 2, 2)
    Sigma_3D = J_e @ Sigma_k @ J_e.transpose(-1, -2)    # (N, 3, 3)

    # Pure temporal variance r^2 (1+c)^2 * sigma_bb  (for exact rank-1 on conditioning).
    # r(1+c) = sqrt((1+c)/2), so r^2(1+c)^2 = (1+c)/2.
    sigma_bb = Sigma_k[..., 1, 1]                       # (N,)
    time_scale_sq = (1.0 + frame.c) * 0.5               # (N,)
    sigma_tt_pure = time_scale_sq * sigma_bb            # (N,)
    # Shutter-conditioned temporal variance: the per-primitive shutter blur
    # sigma_tmp^2 (A1+A2) is a REAL part of the 4D covariance (added along
    # e_t e_t^T), so it belongs in the conditioning denominator -- unlike the
    # global sigma_k_temporal, which keeps its weight-only role.
    if params.shutter_sigma2 is not None:
        sigma_tt_cond = sigma_tt_pure + params.shutter_sigma2   # (N,)
    else:
        sigma_tt_cond = sigma_tt_pure
    # Blurred temporal variance (for the unnormalized weight w_t). We ALSO use this
    # as the "Sigma_tt" exposed publicly, for consistency with the paper's eq. (32).
    Sigma_tt = sigma_tt_cond + params.sigma_k_temporal  # (N,)
    # Stash the pure one privately for the conditioning step.
    # We attach it as an extra field.

    # c_world = r(1+c) * J_embed @ (sigma_ab, sigma_bb)^T     (eq. 43)
    time_scale = torch.sqrt(time_scale_sq)              # (N,)
    sigma_ab = Sigma_k[..., 0, 1]                       # (N,)
    ab_bb = torch.stack([sigma_ab, sigma_bb], dim=-1)   # (N, 2)
    c_world = time_scale.unsqueeze(-1) * (J_e @ ab_bb.unsqueeze(-1)).squeeze(-1)   # (N, 3)

    derived = DerivedQuantities(
        V_k=V_k,
        v_0=v_0,
        Sigma_3D=Sigma_3D,
        Sigma_tt=Sigma_tt,
        c_world=c_world,
    )
    # Attach the pure variance for exact-rank conditioning. Its semantics are
    # UNCHANGED (never includes the shutter term); tests/test_affine.py depends
    # on that. The conditioning denominator is the separate _sigma_tt_cond.
    derived._sigma_tt_pure = sigma_tt_pure   # type: ignore[attr-defined]
    derived._sigma_tt_cond = sigma_tt_cond   # type: ignore[attr-defined]
    return derived


# ---- Time conditioning (3D-lifted, per §9.1) -------------------------------

@dataclass
class TimeConditioned:
    """Per-frame conditioned quantities for rendering.

    V_3D_t:        (N, 3)     Time-conditioned 3D mean.
    Sigma_3D_t:    (N, 3, 3)  Time-conditioned 3D covariance (rank 1 typically).
    alpha_eff:     (N,)       Time-modulated effective opacity.
    w_t:           (N,)       Unnormalized temporal weight (for debugging/culling).
    """
    V_3D_t: Tensor
    Sigma_3D_t: Tensor
    alpha_eff: Tensor
    w_t: Tensor


def condition_on_time(
    params: GaussianParams,
    derived: DerivedQuantities,
    t_0: float,
) -> TimeConditioned:
    """Per-frame conditioning at time t_0 (steps 6-8 of §9.2).

    Implements eqs. (44), (45), and (37):
        V_3D(t_0)   = V_k + c_world * Sigma_tt_pure^{-1} * (t_0 - v_0)
        Sigma_3D(t_0) = Sigma_3D - c_world c_world^T / Sigma_tt_pure
        w_t = exp(-(t_0 - v_0)^2 / (2 Sigma_tt))   [UNNORMALIZED! cf. Remark 18]
        alpha_eff = opacity * w_t

    NOTE: we use the CONDITIONING temporal variance for the 3D conditioning:
    sigma_tt_cond = sigma_tt_pure + shutter_sigma2 (A1+A2). With no shutter
    (shutter_sigma2 is None) this is exactly sigma_tt_pure, preserving the
    rank-1 property of Sigma_3D(t_0) from Remark 20 bit-identically. With a
    shutter, this implements EXACT Gaussian conditioning of the blurred 4D
    covariance Sigma_4 + sigma_tmp^2 e_t e_t^T:
        V_3D(t_0)     = V_k + c_world * dt / (Sigma_tt_pure + sigma_tmp^2)
        Sigma_3D(t_0) = Sigma_3D - c_world c_world^T / (Sigma_tt_pure + sigma_tmp^2)
    which yields rank EXACTLY 2 (needle + motion streak) and shrinks the drift
    by the factor Sigma_tt_pure / (Sigma_tt_pure + sigma_tmp^2). The BLURRED
    Sigma_tt (with the global sigma_k_temporal, weight-only) is used only for
    the temporal weight w_t, where it provides a well-behaved fall-off even
    when sigma_bb -> 0. See the docstring of compute_derived for the rationale.
    """
    dt = t_0 - derived.v_0                                      # (N,)

    # Conditioning variance: pure + per-primitive shutter (== pure when no shutter).
    sigma_tt_cond = getattr(
        derived, "_sigma_tt_cond",
        getattr(derived, "_sigma_tt_pure", derived.Sigma_tt))
    # Guard against division by zero when sigma_bb == 0 (degenerate Gaussian,
    # no temporal extent); in that case the conditioning is ill-defined and we
    # fall back to "no shift, no shrinkage" (the Gaussian is a line at a fixed instant).
    eps = 1e-20
    inv_Stt_cond = 1.0 / sigma_tt_cond.clamp_min(eps)            # (N,)

    # Mean shift: V_3D(t_0) = V_k + c_world * (dt / sigma_tt_cond)
    shift = (dt * inv_Stt_cond).unsqueeze(-1) * derived.c_world  # (N, 3)
    V_3D_t = derived.V_k + shift                                 # (N, 3)

    # Covariance shrinkage: Sigma_3D - (c_world c_world^T) / sigma_tt_cond
    cw = derived.c_world                                         # (N, 3)
    outer = cw.unsqueeze(-1) * cw.unsqueeze(-2)                  # (N, 3, 3)
    Sigma_3D_t = derived.Sigma_3D - inv_Stt_cond.unsqueeze(-1).unsqueeze(-1) * outer

    # UNNORMALIZED temporal weight (eq. 37). Uses the blurred Sigma_tt.
    inv_Stt_blur = 1.0 / derived.Sigma_tt.clamp_min(eps)
    w_t = torch.exp(-0.5 * dt * dt * inv_Stt_blur)               # (N,)
    alpha_eff = params.opacity * w_t                             # (N,)

    return TimeConditioned(V_3D_t=V_3D_t, Sigma_3D_t=Sigma_3D_t,
                           alpha_eff=alpha_eff, w_t=w_t)


def apply_world_lift(
    tc: TimeConditioned,
    lift_sigma2: Optional[Tensor],
    *,
    mode: str = "iso",
    d_hat: Optional[Tensor] = None,
    v: Optional[Tensor] = None,
    v_eps: float = 0.05,
) -> TimeConditioned:
    """Add a per-Gaussian world-space lift to the time-conditioned covariance.

    mode="iso" (default, byte-identical to the historical behaviour; d_hat/v
    ignored): sigma_i^2 * I_3. In the 2-plane (Gr(2,4)) parameterization the
    time-conditioned Sigma_3D(t_0) fed to the rasterizer is rank EXACTLY 1 --
    a needle along d = p+q (Remark 20). A needle can only render as a dot
    (end-on) or a streak (side-on), never a 2D footprint. Adding a learnable
    isotropic sigma_i^2 * I_3 lifts the needle to a full-rank ellipsoid the
    rasterizer can splat as a ball/disk. This is the `--lift` feature;
    `lift_sigma2` is (N,) = softplus(lift_raw)^2. No-op when None.

    mode="binormal" (B6; requires d_hat (N, 3) unit and v (N, 3)):
        P_perp = I_3 - d_hat d_hat^T
        vhat   = v / ||v||  (safe-normalized),  nhat = d_hat x vhat
        w      = |v|^2 / (|v|^2 + v_eps^2)     # smooth blend, no branch
        Lift   = sigma_i^2 * ((1 - w) * P_perp + w * nhat nhat^T)
    At |v| >> v_eps the lift is purely along the binormal (the needle supplies
    d_hat, the shutter supplies vhat -- three separately pinned axes); at
    |v| -> 0 it smoothly recovers the transverse disk perpendicular to d_hat
    (full transverse coverage, no rank deficiency at the CUDA 2D-cov
    inversion). Requires the shutter (A1) at the model level -- enforced in
    TrainableGaussians -- since without it the vhat axis has zero extent.
    v_eps is a documented constant, deliberately NOT learnable.
    """
    if lift_sigma2 is None:
        return tc
    dtype = tc.Sigma_3D_t.dtype
    device = tc.Sigma_3D_t.device
    eye = torch.eye(3, dtype=dtype, device=device)
    if mode == "iso":
        Lift = lift_sigma2.reshape(-1, 1, 1) * eye
    elif mode == "binormal":
        if d_hat is None or v is None:
            raise ValueError("mode='binormal' requires d_hat and v")
        v2 = (v * v).sum(dim=-1)                                     # (N,)
        w = v2 / (v2 + v_eps * v_eps)                                # (N,)
        vhat = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)     # (N, 3)
        nhat = torch.cross(d_hat, vhat, dim=-1)                      # (N, 3)
        P_perp = eye - d_hat.unsqueeze(-1) * d_hat.unsqueeze(-2)     # (N, 3, 3)
        nn = nhat.unsqueeze(-1) * nhat.unsqueeze(-2)                 # (N, 3, 3)
        Lift = lift_sigma2.reshape(-1, 1, 1) * (
            (1.0 - w).reshape(-1, 1, 1) * P_perp + w.reshape(-1, 1, 1) * nn)
    else:
        raise ValueError(f"unknown lift mode {mode!r}; expected 'iso' or 'binormal'")
    Sigma = tc.Sigma_3D_t + Lift
    return TimeConditioned(
        V_3D_t=tc.V_3D_t, Sigma_3D_t=Sigma,
        alpha_eff=tc.alpha_eff, w_t=tc.w_t,
    )
