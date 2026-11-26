"""Throwaway repo layout for exercising 25_distribution_comparison.py and
26_interp_extrap.py end to end, without the real ~450 MB of frames or a GPU.

Same trick tests/test_smoke_train.py uses: point SPRAYVAE_CVAE_DIR at a
fabricated layout. Not a test itself -- a fixture builder.

Frames are synthetic spray-like images (a Gaussian plume whose FWHM grows as a
power law in z, with per-frame width and brightness jitter), so the Gaussian
width fit has real structure to fit and the feature extractor is exercised on
plausible input rather than noise. It also writes per-fold
step04_gaussian_validation_*.csv / step06_ssim_*.csv in the exact shape the real
scripts produce, with a width MAE deliberately made to grow with the held-out
condition's distance from its fold -- so a working Part A must recover a
positive rank correlation, and a broken join cannot pass.

Usage:
    set SPRAYVAE_CVAE_DIR=%TEMP%\smoke_cvae_2526
    python tests/smoke_fixture_2526.py %SPRAYVAE_CVAE_DIR%
    python Models/cvae/25_distribution_comparison.py --run_name smoke_prod --k 40
    python Models/cvae/26_interp_extrap.py --run_name smoke_prod --skip_sweep
"""
import os
import sys
import tempfile

import numpy as np

# This file lives in tests/, so the repo root -- where the sprayvae package is --
# is one level up. Same reason tests/conftest.py does it.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

N = 128
CROP_MM = 15.0


def synth_frames(n_frames, d_mm, w0, expo, seed):
    """(n, 128, 128) uint8. Row 0 = far field, row 127 = nozzle (crop builder
    orientation), plume centred with a per-frame jitter in width and brightness."""
    rng = np.random.RandomState(seed)
    z = CROP_MM * (N - 0.5 - np.arange(N)) / N          # descending
    x = np.arange(N) - (N - 1) / 2.0
    out = np.empty((n_frames, N, N), dtype=np.uint8)
    for i in range(n_frames):
        scale = 1.0 + 0.08 * rng.randn()
        amp = 0.75 + 0.12 * rng.randn()
        w_mm = w0 * scale * np.maximum(z / d_mm, 1e-6) ** expo
        sigma_px = np.clip(w_mm / 2.3548 / (CROP_MM / N), 1.2, 40.0)
        img = amp * np.exp(-(x[None, :] ** 2) / (2.0 * sigma_px[:, None] ** 2))
        img += 0.02 * rng.rand(N, N)
        out[i] = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    return out


def _fit(model, train_keys, nd, frames_dir, cond_mean, cond_std, steps=250, seed=0):
    """A few hundred plume-weighted reconstruction steps -- enough that the
    decoder emits something the Gaussian width fit can measure. Not a training
    run and not meant to be one; the real training script is exercised by
    tests/test_smoke_train.py."""
    import numpy as _np
    import torch as _t

    imgs, conds = [], []
    for (b, e) in train_keys:
        arr = _np.load(os.path.join(frames_dir, f"b{b}_n{e}.npy")).astype(_np.float32) / 255.0
        row = nd[(nd.batch == b) & (nd.exp == e)].iloc[0]
        raw = _np.array([_np.log(row.Ja_PZ), _np.log(row.Oh), _np.log(row.d_mm)])
        cn = ((raw - cond_mean) / cond_std).astype(_np.float32)
        imgs.append(arr)
        conds.append(_np.repeat(cn[None], len(arr), axis=0))
    X = _t.from_numpy(_np.concatenate(imgs))[:, None]
    C = _t.from_numpy(_np.concatenate(conds))

    g = _t.Generator().manual_seed(seed)
    opt = _t.optim.Adam(model.parameters(), lr=2e-3)
    model.train()
    for _ in range(steps):
        idx = _t.randint(0, len(X), (32,), generator=g)
        xb, cb = X[idx], C[idx]
        xh, mu, logvar = model(xb, cb)
        w = 1.0 + 3.0 * xb                      # plume-weighted, as in training
        loss = (w * (xh - xb) ** 2).mean() + 1e-3 * (
            -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(1).mean())
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return float(loss.detach())


def build(base, n_exp=8, n_frames=40, latent_dim=5, embed_dim=32, folds=5, steps=250):
    import pandas as pd
    import torch

    from sprayvae.checkpoint import ModelConfig, save_checkpoint
    from sprayvae.model import CVAEEmbed

    frames = os.path.join(base, "frames_z15mm")
    out = os.path.join(base, "output")
    for p in (frames, out, os.path.join(base, "checkpoints")):
        os.makedirs(p, exist_ok=True)

    rng = np.random.RandomState(0)
    rows, keys, wrows = [], [], []
    for i in range(n_exp):
        b, e = 1 + i // 4, 100 + i
        # two clusters, mirroring the real regime split: d<=0.3 flashing,
        # d=0.4 non-flashing
        # round(): 0.2 + 0.1 is 0.30000000000000004, so an exact `<= 0.3`
        # reclassifies every 0.3 mm nozzle as non-flashing. The real script's
        # regime fallback uses a 0.35 midpoint cut for the same reason.
        d_mm = round(0.2 + 0.1 * (i % 3), 2)
        flashing = d_mm < 0.35
        Ja = float(40 + 40 * rng.rand()) if flashing else float(20 + 15 * rng.rand())
        Oh = float(0.0025 + 0.0006 * rng.rand()) if flashing else float(0.0021 + 0.0002 * rng.rand())
        expo = 0.55 + 0.1 * rng.rand()
        # w0 in mm, chosen so W(z) spans roughly 0.5-3 mm over the 15 mm crop --
        # the real range. A smaller w0 pins sigma at the 1.2 px floor on every
        # row, which flattens the profile to constant width and drives the
        # spreading exponent and cone angle to ~0, so the features under test
        # would never see a realistic value.
        w0 = 0.18 * (1.0 + 0.35 * rng.rand())
        np.save(os.path.join(frames, f"b{b}_n{e}.npy"),
                synth_frames(n_frames, d_mm, w0, expo, seed=10 + i))
        rows.append(dict(batch=b, exp=e, d_mm=d_mm, Ja_PZ=Ja, Oh=Oh, excluded=0,
                         Rp=2.0 + rng.rand(), dT=15 + 10 * rng.rand()))
        keys.append((b, e))
        # a gold-standard-shaped width table, z ascending
        for zz in np.linspace(0.5, 14.5, 40):
            wrows.append(dict(batch=b, exp=e, z_mm=float(zz),
                              W_mean=float(w0 * (zz / d_mm) ** expo),
                              regime="flashing" if flashing else "non-flashing"))

    nd = pd.DataFrame(rows)
    nd.to_csv(os.path.join(out, "nondim_full.csv"), index=False)
    pd.DataFrame(wrows).to_csv(os.path.join(out, "step01_width_stats_z15mm.csv"), index=False)

    # deterministic k-fold assignment, same schema as data.make_or_load_kfold_assignment
    assign = {k: i % folds for i, k in enumerate(keys)}
    pd.DataFrame([dict(batch=b, exp=e, fold=f,
                       d_mm=float(nd[(nd.batch == b) & (nd.exp == e)].d_mm.iloc[0]))
                  for (b, e), f in assign.items()]
                 ).to_csv(os.path.join(out, f"kfold_assignment_k{folds}_seed0.csv"), index=False)

    ln = np.column_stack([np.log(nd.Ja_PZ), np.log(nd.Oh), np.log(nd.d_mm)])
    cond_mean, cond_std = ln.mean(0), ln.std(0) + 1e-6
    cfg = ModelConfig(latent_dim=latent_dim, embed_dim=embed_dim)

    written = []
    # a production (no_holdout) checkpoint plus one per fold
    specs = [("smoke_prod", keys, [], {})]
    for f in range(folds):
        val = [k for k in keys if assign[k] == f]
        specs.append((f"smoke_f{f}", [k for k in keys if assign[k] != f], val, {"fold": f}))
    # A SECOND complete campaign over the same partition. Deliberate: output/ in
    # the real repo holds several (cvae_batch3, cvae_final2, cvae_kfold, plus
    # single-fold ablations), and pooling them is what produced the meaningless
    # 228-row Spearman on the first real run. Two campaigns here means
    # 26_interp_extrap.py's refusal path is exercised by the fixture rather than
    # only in the field.
    for f in range(folds):
        val = [k for k in keys if assign[k] == f]
        specs.append((f"smoke_alt_f{f}", [k for k in keys if assign[k] != f], val,
                      {"fold": f}))

    for name, tr, va, hp in specs:
        torch.manual_seed(0)
        model = CVAEEmbed(latent_dim=latent_dim, embed_dim=embed_dim)
        # An untrained decoder emits a flat ~0.5 field, which the Gaussian fit
        # rejects on every row -- so every metric comes back NaN and the run
        # exercises none of the arithmetic. A short fit is what makes this a
        # real end-to-end check rather than a NaN-propagation check.
        #
        # The alt campaign is skipped: it exists only so Part A sees two
        # campaigns (it reads CSVs, never these weights), and fitting it would
        # double the fixture's runtime for nothing.
        if not name.startswith("smoke_alt"):
            _fit(model, tr, nd, frames, cond_mean, cond_std, steps=steps)
        pts = np.column_stack([np.log([nd[(nd.batch == b) & (nd.exp == e)].Ja_PZ.iloc[0] for b, e in tr]),
                               np.log([nd[(nd.batch == b) & (nd.exp == e)].Oh.iloc[0] for b, e in tr]),
                               np.log([nd[(nd.batch == b) & (nd.exp == e)].d_mm.iloc[0] for b, e in tr])])
        p = save_checkpoint(os.path.join(base, "checkpoints", name, "last.pt"),
                            model=model, config=cfg, run_name=name, epoch=1,
                            cond_mean=cond_mean, cond_std=cond_std,
                            train_exps=tr, val_exps=va,
                            hyperparams={"latent_dim": latent_dim, **hp},
                            cond_min=pts.min(0), cond_max=pts.max(0), cond_points=pts)
        written.append(p)

        # Per-fold validation CSVs in exactly the shape 04_validate_gaussian.py
        # and 06_uncertainty_residual.py write, so 26_interp_extrap.py's Part A
        # reads real files rather than a mock. MAE is fabricated but made to
        # GROW with the held-out condition's distance from the fold's training
        # set, so a working Part A must recover a positive rank correlation --
        # a constant MAE would let a broken join pass.
        if not va:
            continue
        import pandas as _pd
        tr_pts = pts
        sd = tr_pts.std(0); sd[sd <= 0] = 1.0
        v4, v6 = [], []
        for (b, e) in va:
            row = nd[(nd.batch == b) & (nd.exp == e)].iloc[0]
            q = np.array([np.log(row.Ja_PZ), np.log(row.Oh), np.log(row.d_mm)])
            dist = float(np.min(np.linalg.norm((tr_pts - q) / sd, axis=1)))
            flash = row.d_mm < 0.35
            v4.append(dict(batch=b, exp=e, d_mm=row.d_mm,
                           regime="flashing" if flash else "non-flashing",
                           mae_mm=0.10 + 0.9 * dist, gen_fit_r2=0.9,
                           gen_fit_frac=1.0, n_z_compared=40, run_name=name))
            v6.append(dict(batch=b, exp=e, d_mm=row.d_mm,
                           regime="flashing" if flash else "non-flashing",
                           ssim_mean=max(0.05, 0.9 - 0.35 * dist)))
        _pd.DataFrame(v4).to_csv(
            os.path.join(out, f"step04_gaussian_validation_{name}.csv"), index=False)
        _pd.DataFrame(v6).to_csv(
            os.path.join(out, f"step06_ssim_{name}.csv"), index=False)

    return dict(base=base, keys=keys, checkpoints=written, n_frames=n_frames)


if __name__ == "__main__":
    # gettempdir() rather than a hard-coded /tmp: this repo is developed on
    # Windows, where /tmp does not exist.
    base = (sys.argv[1] if len(sys.argv) > 1
            else os.path.join(tempfile.gettempdir(), "smoke_cvae_2526"))
    os.environ.setdefault("SPRAYVAE_CVAE_DIR", base)
    info = build(base)
    print(f"built {info['base']} with {len(info['keys'])} experiments, "
          f"{len(info['checkpoints'])} checkpoints, {info['n_frames']} frames each")
