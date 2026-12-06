# The affine support plane

**Status:** implemented on branch `affine`. Enabled by default; `--no-affine`
restores the previous behaviour as an ablation.

## The problem: `E_{p,q}` is linear, so every primitive is pinned to the origin

The Grassmann parameterization identifies a primitive's support with a point of
`Gr(2,4)`, realized concretely as

```
E_{p,q} = { z ∈ H : p z = z q }
```

(`grassmann/grassmann.py`). This is a two-dimensional **linear** subspace of
`R⁴` — it contains the origin by construction. Before this change, the Gaussian's
mean was placed strictly inside it:

```python
v = alpha_0 * e1_hat + beta_0 * e2_hat      # the old gaussian.py
```

so at `alpha_0 = beta_0 = 0` the mean was exactly the origin of `R⁴`.

Why that is costly. With the quaternion layout `(real = time, i, j, k)` the
orthonormal basis is

```
e1_hat = r (0, d)          purely spatial,     d = p + q
e2_hat = r (1+c, -s)       carries all time,   s = p × q,  c = p·q,  r = 1/√(2(1+c))
```

A point of `E_{p,q}` at time `t` needs `β r(1+c) = t`, i.e. `β = t / √((1+c)/2)`.
Its spatial part is then

```
α r d  −  (t / √((1+c)/2)) · r s     =     α r d  −  t · s/(1+c)
```

So **the slice of `E_{p,q}` at time `t` is the line with direction `d̂` through
the point `−t·s/(1+c)`**. Three consequences:

1. **At `t = 0` that line passes through the world origin, always.** Every
   primitive's world-line is anchored to the spacetime origin. A scene can only
   be represented as something expanding radially away from the origin.
2. **Position and velocity are not independent.** Both the foot point
   `−t·s/(1+c)` and the drift are functions of `(p, q)` alone — the same two
   parameters that set the covariance orientation.
3. **Initialization had to buy exactness by constraining the plane.**
   `initialization.py` used the `x_line = c_ref / t` trick to build the plane
   `φ_t(L)`, which *does* contain `(t, X_world)` exactly — so the old
   initializer hit the target for every `t ≠ 0`. (The comments in
   `initialization.py` claiming a general least-squares residual were stale;
   measured on `main`, the residual is 0 for `t ≠ 0`.) The cost was structural,
   not numerical: the choice of plane was dictated by the target's position and
   time, leaving `(p, q)` no freedom to describe motion. And `t = 0` was
   unreachable outright — the hack cannot divide by zero, and a linear plane's
   `t = 0` slice passes through the world origin anyway. Measured on `main`,
   a point at `t = 0` lands ~0.4 m away from its target.

## The change: support on `mu + E_{p,q}`

Each primitive gets a free anchor `mu ∈ R⁴` and is supported on the **affine**
plane `mu + E_{p,q}`. The mean is `mu` itself:

```python
v = params.mu          # (N, 4), layout (t, x, y, z)
V_k = Q.imag(v)        # spatial mean
v_0 = Q.real(v)        # temporal mean
```

`mu` **replaces** `alpha_0, beta_0` rather than supplementing them — 4 DOF with
no redundancy. Geometry per primitive is now 4 (`p, q`) + 4 (`mu`) + 3
(`Sigma_k`) = 11 DOF.

The `(alpha, beta)` chart survives, but only as the local coordinate system of
the **covariance**: `Sigma_k` is still 2×2 in `(alpha, beta)`, which are offsets
*from* the mean along `(e1_hat, e2_hat)`. That is why `jacobian.py` needed no
change — `J_embed` and `J_time` were always derivatives with respect to those
offsets, never to the mean's position.

Nothing else in `compute_derived` moved: `Sigma_3D`, `Sigma_tt` and `c_world`
never depended on the mean. `tests/test_affine.py::test_covariance_invariant_under_mu`
pins this.

## What this fixes

- **Position is decoupled from the plane.** `V_k` and `v_0` are freely and
  independently settable; the `t = 0` slice is no longer tied to the origin.
- **Initialization is exact at every `t`, including `t = 0`,** and it no longer
  needs the plane to be chosen around the target. `init_gaussian_from_point`
  sets `mu = (t, X)` and the mean lands there to machine precision. The old
  tests asserted `err < 0.1` near `t = 1`; they now assert `err < 1e-12` at
  `t ∈ {1.0, 0.25, 7.5}`, and `test_init_exact_at_t_zero` covers the case that
  was genuinely unreachable before.
- **The `1/t` trick is no longer load-bearing.** It is retained in
  `init_gaussian_from_point` because it still selects which plane a primitive
  starts on — hence its initial drift and covariance orientation — but it has
  nothing to do with where the mean lands. Dropping it is now a free
  experiment rather than a correctness regression.

## What this does **not** fix

Be clear-eyed about the scope:

- **The drift velocity is still `−s/(1+c)`.** From `condition_on_time`,
  `V_3D(t) = V_k + c_world·(t − v_0)/Sigma_tt_pure`, and for `sigma_ab = 0` that
  ratio reduces to `−s/(1+c)` — a function of `(p, q)` alone, unchanged by `mu`.
  Position and velocity are now decoupled *from each other*, but velocity is
  still tied to the same `(p, q)` that orients the covariance.
  Pinned by `test_drift_velocity_still_set_by_pq`.
- **`Sigma_3D(t_0)` is still rank 1.** The time-conditioned covariance is still
  a needle along `d`, so the learnable 3D lift (`--lift`) remains necessary.

## The `--no-affine` ablation

Rather than maintaining two parameter layouts, `TrainableGaussians.forward()`
orthogonally projects `mu` onto `E_{p,q}` when the flag is off, using
`grassmann.project_to_plane`. The reachable set is then exactly `E_{p,q}`, i.e.
the pre-affine model class, and because `dL/dmu = P_E dL/dv` the gradient
automatically lives in the plane — the off-plane component can never move
(`test_linear_fallback_gradient_stays_in_plane`).

**Caveat:** this reproduces the linear *model*, not bit-identical
*optimization*. Adam normalizes per-coordinate in the ambient `R⁴` basis rather
than in `(e1_hat, e2_hat)`, so the trajectories differ. For a bit-exact
baseline, compare against `main`.

## Empirical status: a small win, and a misleading transient

CPU runs of `scripts/train_synthetic.py --n-cams 5 --n-points 12
--n-time-centers 3 --n-per 2 --t-frames 6`, one seed, `--lr-mu 5e-4`:

| iters | `--affine` PSNR | `--no-affine` PSNR | affine loss | linear loss |
|---|---|---|---|---|
| 300 | 35.26 dB | **35.61 dB** | 0.0057 | 0.0059 |
| 1500 | **44.38 dB** | 44.26 dB | **0.0018** | 0.0021 |

**Read the 300-iteration row as a transient, not a result.** Affine converges
more slowly at first and then overtakes; its training loss is below the linear
model's from iteration 500 onward. A true `main` run at 300 iters scores
35.585 dB, confirming `--no-affine` (35.615 dB) is a faithful stand-in.

The 1500-iteration margin is small — +0.12 dB, though a more comfortable 14% on
loss. Treat it as directionally right, not as a headline number: 72 primitives,
one seed, and density control never fires (`N` stays 72).

### Why the early transient favours the linear model

Substituting `v_0 = beta r(1+c)`, `V_k = alpha r d - beta r s` and
`c_world/Sigma_tt_pure = -s/(1+c)` into `condition_on_time`, the linear model's
rendered position collapses to

```
V_3D(t_0) = alpha * d_hat - t_0 * s/(1+c)
```

— `beta` cancels exactly (verified: `d|V|/dbeta` is 0.000e+00 to machine
precision). Two consequences:

1. `(p, q)` swings the linear model's position about a lever arm of
   `|alpha| ~ 3.5`, giving it ~3x more position-moving power per step at equal
   `lr_pq` (measured `|dV/dpq|`: 35.9 linear vs 11.7 affine). That is a head
   start in the transient, not better capacity.
2. Position is forced perpendicular to velocity — the linear model structurally
   cannot fit an arbitrary trajectory, so it trades velocity error for pixel
   error. Measured on the trained checkpoints: affine recovers the true blob
   speed (0.019 vs true 0.020) while linear gets **half** (0.009).

Note that raising `lr_mu` does **not** close the transient — it makes it worse
(35.26 / 35.24 / 34.64 dB at `lr_mu` = 5e-4 / 1e-3 / 5e-3). Leave it at 5e-4
and train longer instead.

### L1 and MSE disagree

At 300 iters on the eval grid, affine has the *lower* L1 (0.005483 vs 0.005604)
and the *higher* MSE (0.000508 vs 0.000457). The training objective is
L1-dominated (`lambda_l1 = 0.8`) while PSNR is MSE-based, so the two rank the
models oppositely. When comparing arms, report both — a PSNR-only comparison
was what made affine look like a regression.

### Sanity checks that passed

- Identical iter-0 PSNR (22.499) in both arms is expected, not a coincidence:
  the synthetic initializer uses the `c_ref / t` scaling and all its time
  centres are nonzero, so the target already lies in `E_{p,q}` and the
  `--no-affine` projection is a no-op at init.
- The affine model is a superset **in code**: loading the trained `--no-affine`
  solution into an affine model (`mu <- P_E(mu)`) reproduces it bit-for-bit
  (`dV = dSigma = dAlpha = 0`).
- The new DOF are exercised: the trained affine effective mean sits 0.060 world
  units off `E_{p,q}` (1.41% of `|mu| ~ 4.26`); under `--no-affine`, exactly 0.
- No runaway primitives in either arm, and comparable lift/opacity statistics.

## Migration notes

- **Checkpoints break.** `state_dict` keys change (`alpha_0`, `beta_0` → `mu`),
  so `main`-era checkpoints will not load. There are no checkpoint *load* sites
  in the repo, so no migration shim was written.
- **Densification thresholds need retuning.** `DensityTracker.accumulate()` now
  records `‖dL/dmu‖`, the full `R⁴` mean gradient. The old quantity
  `√(g_α² + g_β²)` is exactly `‖P_E g‖ ≤ ‖g‖`, so the same
  `DensityConfig.grad_threshold` densifies *more* aggressively than it did on
  the linear model. Retune it empirically before treating an affine-vs-`main`
  PSNR comparison as fair.
- **`lr_mean` now drives `mu`**, a displacement in world units rather than a
  coordinate in the `(e1_hat, e2_hat)` chart. The kwarg name is unchanged to
  avoid churn at call sites; `--lr-mu` (synthetic) / `--lr_mu` (N3DV) expose it.
