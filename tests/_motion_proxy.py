"""
Shared toy training harness for the two slow mechanism proxies
(SPEC 1(c)6 and 5(c)3): moving colored blobs with KNOWN velocities, trained
with three arms:

    "iso"              -- isotropic lift only          (the `--lift` baseline)
    "iso_shutter"      -- isotropic lift + shutter     (A1+A2)
    "binormal_shutter" -- binormal lift + shutter      (B6)

The GPU-only claims ("sigma_i falls >= 30% at equal PSNR on chicken s2";
"binormal leaves less room to buy blur") cannot run on CPU; these arms probe
the same mechanism at toy scale: does the shutter/binormal configuration let
the learned lift sigma_i stay smaller at comparable PSNR?

Arms are trained once per test session and cached (functools.lru_cache), so
the two proxy tests share the cost. Deterministic: fixed seeds, no CUDA.
"""
from __future__ import annotations

import functools
import math

import torch

from grassmann.projection import Camera
from grassmann.gaussian import GaussianParams
from grassmann import quaternion as Q
from grassmann import grassmann as G
from grassmann.synthetic import (
    MultiCameraSyntheticScene, ScenePoint, render_synthetic_frame,
)
from grassmann.trainable import TrainableGaussians
from grassmann.training import Trainer, TrainerConfig

DT = torch.float64   # keep correctness-grade dtype; the scene is tiny

N_CAMS = 5
N_POINTS = 10
T_FRAMES = 8
H, W, F = 40, 64, 160.0
BLOB_SIGMA = 3.0
N_TIME_CENTERS = 3
N_PER = 2
ITERS = 350
SEED = 0


def _make_scene():
    bg = torch.tensor([0.05, 0.05, 0.1], dtype=DT)
    cams = []
    for k in range(N_CAMS):
        x = -0.5 + 1.0 * k / (N_CAMS - 1)
        cams.append(Camera(R=torch.eye(3, dtype=DT),
                           c=torch.tensor([x, 0.0, 0.0], dtype=DT),
                           fx=F, fy=F, cx=W / 2, cy=H / 2))
    g = torch.Generator().manual_seed(SEED)
    P0 = (torch.rand(N_POINTS, 3, generator=g, dtype=DT)
          * torch.tensor([1.2, 0.7, 0.8], dtype=DT)
          + torch.tensor([-0.6, -0.35, 2.8], dtype=DT))
    # FAST blobs (~4 px/frame at F=160, depth ~3): motion extent matters.
    VEL = (torch.rand(N_POINTS, 3, generator=g, dtype=DT) - 0.5) * 0.16
    VEL[:, 2] = 0.0
    COL = torch.rand(N_POINTS, 3, generator=g, dtype=DT) * 0.8 + 0.2

    def make_traj(i):
        return lambda t: P0[i] + t * VEL[i]

    scene = MultiCameraSyntheticScene(
        cameras=cams,
        scene_points=[ScenePoint(trajectory=make_traj(i), color=COL[i])
                      for i in range(N_POINTS)],
        H=H, W=W, background=bg,
    )
    times = [float(t) for t in range(T_FRAMES)]
    frames = torch.stack([
        torch.stack([render_synthetic_frame(scene, k, t, blob_sigma=BLOB_SIGMA)
                     for t in times])
        for k in range(N_CAMS)
    ]).to(dtype=DT)
    return scene, times, frames, P0, VEL, COL


def _ray_dot_init(scene, P0, VEL, COL):
    g = torch.Generator().manual_seed(SEED)
    ref = scene.cameras[N_CAMS // 2]
    sigma_w = BLOB_SIGMA * 3.5 / F
    span = float(T_FRAMES - 1)
    tcs = [0.5 + span * j / N_TIME_CENTERS for j in range(N_TIME_CENTERS)]
    pts_l, tms_l, col_l = [], [], []
    for tcen in tcs:
        for i in range(N_POINTS):
            X = P0[i] + tcen * VEL[i]
            off = torch.randn(N_PER, 3, generator=g, dtype=DT) * sigma_w
            off[:, 2] = 0.0
            pts_l.append(X.unsqueeze(0) + off)
            tms_l.append(torch.full((N_PER,), float(tcen), dtype=DT))
            col_l.append(COL[i].expand(N_PER, 3))
    pts, tms, cols = torch.cat(pts_l), torch.cat(tms_l), torch.cat(col_l)
    u = pts - ref.c
    u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    x_line = ref.c.unsqueeze(0) / tms.unsqueeze(-1)
    p, q = G.line_to_pq(x_line, u)
    mu = torch.cat([tms.unsqueeze(-1), pts], dim=-1)
    N = pts.shape[0]
    L = torch.zeros(N, 2, 2, dtype=DT)
    L[:, 0, 0] = 1e-6 ** 0.5
    L[:, 1, 1] = 2.0 ** 0.5
    opacity = torch.full((N,), 1.0 / N_TIME_CENTERS, dtype=DT)
    return GaussianParams(p_im=Q.imag(p), q_im=Q.imag(q), mu=mu, L=L,
                          opacity=opacity, color=cols.clone(),
                          sigma_k_pixel=1.0, sigma_k_temporal=0.0)


def _psnr(a, b):
    mse = (a - b).pow(2).mean().clamp_min(1e-12)
    return float(-10.0 * torch.log10(mse))


@functools.lru_cache(maxsize=None)
def train_arm(arm: str) -> dict:
    """Train one arm; returns {'psnr', 'median_lift_sigma', 'median_shutter_sigma'}."""
    assert arm in ("iso", "iso_shutter", "binormal_shutter")
    scene, times, frames, P0, VEL, COL = _make_scene()
    init = _ray_dot_init(scene, P0, VEL, COL)
    model = TrainableGaussians(
        init, dtype=DT, device="cpu",
        enable_lift=True, lift_init_sigma=0.02,
        enable_shutter=(arm != "iso"), shutter_init_sigma=0.5,
        lift_mode=("binormal" if arm == "binormal_shutter" else "iso"),
    )
    cfg = TrainerConfig(
        num_iters=ITERS, log_every=10 ** 9,
        lr_pq=5e-4, lr_mean=5e-4, lr_opacity=5e-3, lr_color=2e-3,
        lr_L=0.0,                       # freeze L: the lift carries the extent
        lr_lift=5e-3, lr_shutter=5e-3,
        background=scene.background,
    )
    torch.manual_seed(SEED)
    trainer = Trainer(model, scene.cameras, frames, times, H, W, cfg)
    trainer.train(num_iters=ITERS, log_every=10 ** 9)

    eval_pairs = [(k, ti) for k in (0, N_CAMS // 2, N_CAMS - 1)
                  for ti in (0, T_FRAMES // 2, T_FRAMES - 1)]
    with torch.no_grad():
        psnr = sum(_psnr(trainer.render_one(k, times[ti]).clamp(0, 1),
                         frames[k, ti]) for k, ti in eval_pairs) / len(eval_pairs)
        out = {
            "psnr": psnr,
            "median_lift_sigma": float(
                torch.nn.functional.softplus(model.lift_raw).median()),
            "median_shutter_sigma": (
                float(torch.nn.functional.softplus(model.shutter_raw).median())
                if model.shutter_raw is not None else None),
        }
    return out
