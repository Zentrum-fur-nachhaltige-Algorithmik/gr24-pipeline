"""
Trainable Grassmann Gaussian model.

Wraps GaussianParams as torch.nn.Parameters so the whole pipeline is
differentiable end-to-end. Also handles:

  * The manifold constraint on (p, q): after each optimizer step, we must
    re-normalize p_im, q_im back to S^2. Equivalently, we can project
    gradients onto the tangent space of S^2 before stepping (Jacobian paper §8.4).
    In practice, "normalize after step" is a standard trick that works well
    for small learning rates and is what we implement.

  * Bounded opacity via sigmoid reparameterization: the raw parameter is an
    unbounded 'opacity_logit' and the value used by the rasterizer is
    sigmoid(opacity_logit) in [0, 1].

  * Bounded color via sigmoid reparameterization: same pattern for the RGB
    triples.

  * The Cholesky factor L of Sigma_k is stored directly as (N, 2, 2).
    We zero the upper triangle on every forward pass to enforce lower-triangular.
    An additional exp() or softplus() on the diagonal would guarantee
    positive definiteness; for now we rely on gradient descent not driving
    the diagonal entries to zero in practice, and add a tiny eps to the
    diagonal for numerical safety.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import quaternion as Q
from . import grassmann as G
from .gaussian import GaussianParams


DTYPE_DEFAULT = torch.float32   # float32 for training speed; float64 for correctness tests


class TrainableGaussians(nn.Module):
    """Trainable batch of Grassmann Gaussians.

    All parameters are torch.nn.Parameters. Call .forward() to get a
    GaussianParams snapshot that the rasterizer can consume.

    Reparameterizations used:
      * p_im, q_im: raw R^3 vectors, normalized on the fly (projection onto S^2).
      * mu: the free affine anchor in R^4, used as-is when `enable_affine`.
        When `enable_affine=False` it is orthogonally projected onto E_{p,q}
        on every forward, which recovers the old LINEAR model class (support
        plane through the origin) from the same parameter tensor. Note this
        reproduces the linear MODEL, not bit-identical OPTIMIZATION: Adam
        normalizes per-coordinate in the ambient R^4 basis rather than in
        (e1_hat, e2_hat). For a bit-exact baseline, compare against `main`.
      * opacity: stored as 'opacity_logit', exposed via sigmoid().
      * color: stored as 'color_logit', exposed via sigmoid().
      * L: lower-triangular, we zero the upper triangle on every forward.
      * sigma_k_pixel, sigma_k_temporal: scalars (non-trainable by default).
        Only sigma_k_pixel is exposed as learnable via `learn_sigma_k_pixel` --
        the temporal component is a config knob, not an optimization target.
    """

    def __init__(
        self,
        params: GaussianParams,
        *,
        dtype: torch.dtype = DTYPE_DEFAULT,
        device: str = "cpu",
        learn_sigma_k_pixel: bool = False,
        enable_lift: bool = False,
        lift_init_sigma: float = 0.02,
        enable_affine: bool = True,
        enable_shutter: bool = False,
        shutter_init_sigma: float = 0.05,
        parameterization: str = "pq",
        lift_mode: str = "iso",
    ):
        super().__init__()
        # Affine support plane (the `--affine` feature, default on). When False,
        # mu is projected back onto E_{p,q} in forward() -> the linear ablation.
        self.enable_affine = bool(enable_affine)

        if parameterization not in ("pq", "dv"):
            raise ValueError(f"parameterization must be 'pq' or 'dv', got {parameterization!r}")
        self.parameterization = parameterization

        if lift_mode not in ("iso", "binormal"):
            raise ValueError(f"lift_mode must be 'iso' or 'binormal', got {lift_mode!r}")
        if lift_mode == "binormal" and not enable_shutter:
            # Without the shutter (A1) the vhat axis has zero extent and the
            # binormal configuration degenerates to the un-pinned W4a disk.
            raise ValueError("lift_mode='binormal' requires enable_shutter=True")
        self.lift_mode = lift_mode

        # Register parameters. We move everything to the requested dtype/device.
        if self.parameterization == "dv":
            # Velocity chart (B1): store the plane as (dir_raw, vel) instead of
            # (p_im, q_im). dir_raw is normalized on the fly like p_im/q_im;
            # vel is the free transverse velocity (its d_hat-parallel part is a
            # gauge direction removed in renormalize_manifold_).
            v, d_hat = G.pq_to_dv(params.p(), params.q())
            self.dir_raw = nn.Parameter(d_hat.to(dtype=dtype, device=device))
            self.vel = nn.Parameter(v.to(dtype=dtype, device=device))
        else:
            self.p_im = nn.Parameter(params.p_im.to(dtype=dtype, device=device))
            self.q_im = nn.Parameter(params.q_im.to(dtype=dtype, device=device))
        self.mu = nn.Parameter(params.mu.to(dtype=dtype, device=device))
        self.L = nn.Parameter(params.L.to(dtype=dtype, device=device))

        # Reparameterize opacity and color to their logits.
        # opacity in [0,1] <-> logit in R,  logit = log(p / (1 - p)).
        # Clamp for numerical safety.
        opacity_clamped = params.opacity.clamp(1e-6, 1.0 - 1e-6)
        opacity_logit = torch.log(opacity_clamped / (1.0 - opacity_clamped))
        self.opacity_logit = nn.Parameter(opacity_logit.to(dtype=dtype, device=device))

        color_clamped = params.color.clamp(1e-6, 1.0 - 1e-6)
        color_logit = torch.log(color_clamped / (1.0 - color_clamped))
        self.color_logit = nn.Parameter(color_logit.to(dtype=dtype, device=device))

        # sigma_k_pixel: pixel-domain blur. Optionally trainable.
        sigma_k_pixel_t = torch.tensor(float(params.sigma_k_pixel), dtype=dtype, device=device)
        if learn_sigma_k_pixel:
            self.sigma_k_pixel_param = nn.Parameter(sigma_k_pixel_t)
        else:
            self.register_buffer("sigma_k_pixel_param", sigma_k_pixel_t)

        # sigma_k_temporal: temporal blur. Always a buffer (config-only).
        sigma_k_temporal_t = torch.tensor(float(params.sigma_k_temporal), dtype=dtype, device=device)
        self.register_buffer("sigma_k_temporal_param", sigma_k_temporal_t)

        # World-space 3D lift (the `--lift` feature). Optional per-Gaussian isotropic
        # sigma_i, softplus-parameterized. At render time sigma_i^2 * I_3 is added to the
        # rank-1 time-conditioned covariance, lifting the 2-plane needle to a renderable
        # ellipsoid (see gaussian.apply_world_lift). Default off.
        if enable_lift:
            raw0 = math.log(math.expm1(float(lift_init_sigma)))   # softplus^-1(sigma0)
            self.lift_raw = nn.Parameter(
                torch.full((self.N,), raw0, dtype=dtype, device=device)
            )
        else:
            self.lift_raw = None

        # Per-primitive learnable shutter width sigma_tmp (the A1+A2 feature).
        # softplus-parameterized like lift_raw; sigma_tmp^2 is added along
        # e_t e_t^T to the 4D covariance before conditioning (see
        # gaussian.compute_derived / condition_on_time). Default off.
        if enable_shutter:
            sraw0 = math.log(math.expm1(float(shutter_init_sigma)))  # softplus^-1(sigma0)
            self.shutter_raw = nn.Parameter(
                torch.full((self.N,), sraw0, dtype=dtype, device=device)
            )
        else:
            self.shutter_raw = None

    @property
    def N(self) -> int:
        return self.mu.shape[0]

    def row_param_names(self) -> list[str]:
        """Names of all per-row (N, ...) nn.Parameters in the ACTIVE configuration.

        This is the single registry density control iterates over when it
        prunes / clones / splits rows, so every new per-primitive parameter
        (e.g. lift_raw, shutter_raw) only needs to be listed here once.
        """
        if self.parameterization == "dv":
            names = ["dir_raw", "vel", "mu", "L", "opacity_logit", "color_logit"]
        else:
            names = ["p_im", "q_im", "mu", "L", "opacity_logit", "color_logit"]
        if getattr(self, "lift_raw", None) is not None:
            names.append("lift_raw")
        if getattr(self, "shutter_raw", None) is not None:
            # Children inherit the parent's sigma_tmp on clone/split -- correct,
            # since the shutter width is a property of the same physical content.
            names.append("shutter_raw")
        return names

    def pq_data(self) -> tuple[Tensor, Tensor]:
        """No-grad snapshot of the unit imaginary quaternions (p, q), each (N, 4).

        Density control uses this to build the orthonormal basis of E_{p,q}
        without caring which chart the plane is stored in.
        """
        with torch.no_grad():
            if self.parameterization == "dv":
                d_hat = self.dir_raw.data / self.dir_raw.data.norm(
                    dim=-1, keepdim=True).clamp_min(1e-8)
                return G.dv_to_pq(d_hat, self.vel.data)
            return Q.unit_imag(self.p_im.data), Q.unit_imag(self.q_im.data)

    def forward(self) -> GaussianParams:
        """Build a GaussianParams snapshot with all reparameterizations applied."""
        eps = 1e-8
        if self.parameterization == "dv":
            # Velocity chart (B1): normalize the direction, then map through
            # the inverse chart. dv_to_pq produces |p_im| = |q_im| = 1 by
            # construction; gradients flow through the whole map.
            d_hat = self.dir_raw / self.dir_raw.norm(dim=-1, keepdim=True).clamp_min(eps)
            p_quat, q_quat = G.dv_to_pq(d_hat, self.vel)
            p_im_unit = Q.imag(p_quat)
            q_im_unit = Q.imag(q_quat)
        else:
            # Normalize p_im, q_im onto S^2. This is where the manifold projection
            # happens implicitly -- gradients flow through the normalization so the
            # effective update is along the tangent space.
            p_norm = self.p_im.norm(dim=-1, keepdim=True).clamp_min(eps)
            q_norm = self.q_im.norm(dim=-1, keepdim=True).clamp_min(eps)
            p_im_unit = self.p_im / p_norm
            q_im_unit = self.q_im / q_norm

        # The affine anchor. In the linear ablation we project it back onto
        # E_{p,q}; gradients flow through the projection, so dL/dmu = P_E dL/dv
        # automatically lives in the plane and the reachable set is exactly
        # E_{p,q} -- i.e. the pre-affine model.
        if self.enable_affine:
            mu_eff = self.mu
        else:
            mu_eff = G.project_to_plane(
                Q.pure_imag(p_im_unit), Q.pure_imag(q_im_unit), self.mu
            )

        # Ensure L is lower-triangular.
        L_tri = torch.tril(self.L)
        # Guard diagonal against collapsing to 0: add tiny epsilon to the diagonal.
        diag_safe = torch.diagonal(L_tri, dim1=-2, dim2=-1).abs().clamp_min(1e-6)
        L_tri = L_tri.clone()
        # Rewrite the diagonal with the safe version, preserving sign (take abs).
        idx = torch.arange(2, device=L_tri.device)
        L_tri[..., idx, idx] = diag_safe

        # Recover positive quantities.
        opacity = torch.sigmoid(self.opacity_logit)
        color = torch.sigmoid(self.color_logit)

        # If sigma_k_pixel is trainable, pass the tensor through so gradients flow;
        # otherwise unwrap to float to match the GaussianParams: float dataclass field.
        sigma_k_pixel_v = (
            self.sigma_k_pixel_param
            if isinstance(self.sigma_k_pixel_param, nn.Parameter)
            else float(self.sigma_k_pixel_param.item())
        )
        return GaussianParams(
            p_im=p_im_unit,
            q_im=q_im_unit,
            mu=mu_eff,
            L=L_tri,
            opacity=opacity,
            color=color,
            sigma_k_pixel=sigma_k_pixel_v,
            sigma_k_temporal=float(self.sigma_k_temporal_param.item()),
            shutter_sigma2=self.shutter_sigma2(),
        )

    def shutter_sigma2(self) -> Optional[Tensor]:
        """Per-primitive shutter variance sigma_tmp^2 = softplus(shutter_raw)^2,
        or None when the shutter is disabled. Consumed by gaussian.compute_derived
        via GaussianParams.shutter_sigma2 (mirrors lift_sigma2)."""
        if self.shutter_raw is None:
            return None
        return F.softplus(self.shutter_raw) ** 2

    def lift_sigma2(self) -> Optional[Tensor]:
        """Per-Gaussian world-space lift variance sigma_i^2 = softplus(lift_raw)^2,
        or None when the lift is disabled. Consumed by gaussian.apply_world_lift."""
        if self.lift_raw is None:
            return None
        return F.softplus(self.lift_raw) ** 2

    def renormalize_manifold_(self) -> None:
        """Hard-normalize p_im and q_im onto S^2. Call after each optimizer step.

        This is redundant with the normalization in forward() but keeps the
        parameter values themselves bounded (helps numerical conditioning).

        In dv-mode the analogue is: normalize dir_raw onto S^2 and project the
        d_hat-parallel (gauge) part out of vel, so the stored numbers equal
        their effective values.
        """
        with torch.no_grad():
            eps = 1e-8
            if self.parameterization == "dv":
                self.dir_raw.data /= self.dir_raw.data.norm(dim=-1, keepdim=True).clamp_min(eps)
                d_hat = self.dir_raw.data
                self.vel.data -= (self.vel.data * d_hat).sum(dim=-1, keepdim=True) * d_hat
            else:
                self.p_im.data /= self.p_im.data.norm(dim=-1, keepdim=True).clamp_min(eps)
                self.q_im.data /= self.q_im.data.norm(dim=-1, keepdim=True).clamp_min(eps)


def trainable_from_params(
    params: GaussianParams,
    *,
    dtype: torch.dtype = DTYPE_DEFAULT,
    device: str = "cpu",
    learn_sigma_k_pixel: bool = False,
    enable_affine: bool = True,
) -> TrainableGaussians:
    """Convenience constructor."""
    return TrainableGaussians(
        params, dtype=dtype, device=device, learn_sigma_k_pixel=learn_sigma_k_pixel,
        enable_affine=enable_affine,
    )


# ---- Per-parameter-group learning rate setup -------------------------------

def build_optimizer(
    model: TrainableGaussians,
    *,
    lr_pq: float = 1e-3,
    lr_mean: float = 5e-3,       # mu, the affine anchor
    lr_L: float = 5e-3,
    lr_opacity: float = 5e-2,
    lr_color: float = 2e-2,
    lr_sigma_k_pixel: float = 1e-2,
    lr_lift: float = 2e-3,
    lr_shutter: float = 2e-3,
    lr_dir: Optional[float] = None,
    lr_vel: Optional[float] = None,
) -> torch.optim.Optimizer:
    """Adam with separate learning rates per parameter type, following the
    standard 3DGS setup. Rates are in a scale-invariant-ish order: p, q are
    dimensionless unit vectors (small lr); colors and opacity are 1D sigmoid
    logits (larger lr); spatial/temporal means and covariance have intermediate rates.

    NOTE: `lr_mean` now drives mu, which is a displacement in WORLD units rather
    than a coordinate in the (e1_hat, e2_hat) chart. The 5e-3 default carries
    over as a starting point, but treat it as a tuning knob.
    """
    if getattr(model, "parameterization", "pq") == "dv":
        # Velocity chart (B1): separate LRs for the needle direction and the
        # transverse velocity; both fall back to lr_pq. NO 2/(1+|v|^2)
        # preconditioner anywhere -- in this chart a fixed optimizer step IS a
        # fixed velocity step (the preconditioner is the chart itself), and
        # Adam would re-absorb any static per-coordinate scaling anyway.
        pq_groups = [
            {"params": [model.dir_raw], "lr": (lr_dir if lr_dir is not None else lr_pq), "name": "dir"},
            {"params": [model.vel], "lr": (lr_vel if lr_vel is not None else lr_pq), "name": "vel"},
        ]
    else:
        pq_groups = [{"params": [model.p_im, model.q_im], "lr": lr_pq, "name": "pq"}]
    param_groups = [
        *pq_groups,
        {"params": [model.mu], "lr": lr_mean, "name": "mean"},
        {"params": [model.L], "lr": lr_L, "name": "L"},
        {"params": [model.opacity_logit], "lr": lr_opacity, "name": "opacity"},
        {"params": [model.color_logit], "lr": lr_color, "name": "color"},
    ]
    if isinstance(model.sigma_k_pixel_param, nn.Parameter):
        param_groups.append(
            {"params": [model.sigma_k_pixel_param], "lr": lr_sigma_k_pixel, "name": "sigma_k_pixel"}
        )
    if getattr(model, "lift_raw", None) is not None and isinstance(model.lift_raw, nn.Parameter):
        param_groups.append(
            {"params": [model.lift_raw], "lr": lr_lift, "name": "lift"}
        )
    if getattr(model, "shutter_raw", None) is not None and isinstance(model.shutter_raw, nn.Parameter):
        param_groups.append(
            {"params": [model.shutter_raw], "lr": lr_shutter, "name": "shutter"}
        )

    return torch.optim.Adam(param_groups)
