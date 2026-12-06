"""
Falsification tests for C3(ii): per-frame photometric gain/bias.

The feature claims a per-frame affine correction of the render,
    rendered' = (1 + frame_gain_raw[t]) * rendered + frame_bias[t],
is identifiable and LOCALIZES: fitted on data where a subset of frames carry a
global photometric transient, the gain concentrates on exactly those frames
and stays near zero elsewhere. If the fitted gains came out uniform, the
parameter would be absorbing something else and the feature should be pulled.

CPU, fixed seeds.
"""
import torch

from grassmann.initialization import init_gaussians_from_points
from grassmann.synthetic import make_default_scene
from grassmann.trainable import TrainableGaussians
from grassmann.training import Trainer, TrainerConfig

DT = torch.float64


def _scene_model_frames(T=8, K=2, seed=11):
    """Tiny scene whose GT frames are the model's OWN renders (perfect model),
    so with model LRs zeroed the photometric parameters are exactly
    identifiable."""
    scene = make_default_scene(n_cams=K, image_w=24, image_h=16)
    gen = torch.Generator().manual_seed(seed)
    pts, tms, cols = [], [], []
    for pt in scene.scene_points:
        for _ in range(2):
            t = float(torch.rand((), generator=gen)) * (T - 1)
            pts.append(pt.trajectory(t))
            tms.append(t)
            cols.append(pt.color)
    init = init_gaussians_from_points(
        torch.stack(pts), torch.tensor(tms, dtype=DT), scene.cameras,
        colors=torch.stack(cols), sigma_k_pixel=2.0,
    )
    model = TrainableGaussians(init, dtype=DT, device="cpu")
    times = [float(t) for t in range(T)]

    cfg0 = TrainerConfig(background=scene.background.to(DT))
    dummy = torch.zeros(K, T, scene.H, scene.W, 3, dtype=DT)
    trainer0 = Trainer(model, scene.cameras, dummy, times, scene.H, scene.W, cfg0)
    with torch.no_grad():
        frames = torch.stack([
            torch.stack([trainer0.render_one(k, t).clamp(0, 1) for t in times])
            for k in range(K)
        ])
    return scene, model, frames, times


def test_gain_localizes_on_transient_frames():
    """Refuted if: after fitting ONLY the photometric parameters against GT
    corrupted by 0.84*I - 0.05 on frames {3,4,5}, the recovered 1+gain is not
    0.84 +- 0.05 (or bias not -0.05 +- 0.03) on the corrupted frames, or
    |gain| >= 0.03 on any clean frame -- i.e. if the per-frame correction does
    not localize on the transient (report sec 5 C3(ii) in miniature)."""
    scene, model, frames, times = _scene_model_frames()
    corrupted = frames.clone()
    corrupt_ts = [3, 4, 5]
    for t in corrupt_ts:
        corrupted[:, t] = 0.84 * frames[:, t] - 0.05

    cfg = TrainerConfig(
        num_iters=900, log_every=1000,
        per_frame_photometric=True, lr_photometric=2e-2,
        # all model LRs zeroed: isolates the photometric mechanism
        lr_pq=0.0, lr_mean=0.0, lr_L=0.0, lr_opacity=0.0, lr_color=0.0,
        background=scene.background.to(DT),
    )
    torch.manual_seed(123)
    trainer = Trainer(model, scene.cameras, corrupted, times,
                      scene.H, scene.W, cfg)
    trainer.train(num_iters=900, log_every=1000)

    gain = trainer.frame_gain_raw.detach()
    bias = trainer.frame_bias.detach()
    for t in corrupt_ts:
        assert abs(1.0 + gain[t].item() - 0.84) < 0.05, \
            f"frame {t}: 1+gain = {1.0 + gain[t].item():.4f}, expected 0.84 +- 0.05"
        assert abs(bias[t].item() - (-0.05)) < 0.03, \
            f"frame {t}: bias = {bias[t].item():.4f}, expected -0.05 +- 0.03"
    for t in range(len(times)):
        if t in corrupt_ts:
            continue
        assert abs(gain[t].item()) < 0.03, \
            f"clean frame {t}: |gain| = {abs(gain[t].item()):.4f} >= 0.03 (not localized)"


def test_photometric_off_by_default_and_byte_identical():
    """Refuted if: with the flag off, photometric tensors exist, the correction
    is not a pass-through of the same object, or 5 seeded train_step losses
    differ from an identically-built reference trainer by more than 1e-12."""
    scene, model_a, frames, times = _scene_model_frames(seed=17)
    _, model_b, _, _ = _scene_model_frames(seed=17)

    cfg = TrainerConfig(background=scene.background.to(DT), log_every=1000)
    assert cfg.per_frame_photometric is False  # default OFF

    trainer_a = Trainer(model_a, scene.cameras, frames, times, scene.H, scene.W, cfg)
    trainer_b = Trainer(model_b, scene.cameras, frames, times, scene.H, scene.W, cfg)
    assert trainer_a.frame_gain_raw is None
    assert trainer_a.frame_bias is None
    assert trainer_a.photo_optimizer is None
    x = torch.randn(4, 4, 3, dtype=DT)
    assert trainer_a._apply_photometric(x, 0) is x  # identity, same object

    torch.manual_seed(7)
    losses_a = [trainer_a.train_step()[0] for _ in range(5)]
    torch.manual_seed(7)
    losses_b = [trainer_b.train_step()[0] for _ in range(5)]
    for la, lb in zip(losses_a, losses_b):
        assert abs(la - lb) < 1e-12
