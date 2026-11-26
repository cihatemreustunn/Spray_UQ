"""
cvae step 2: conditional VAE for the EXPANDED dataset (42 experiments:
15 d=0.2mm + 15 d=0.3mm flashing, from the original validated pipeline, plus
12 d=0.4mm mostly-non-flashing experiments newly added -- n132 excluded,
since it shared essentially identical Ja/Oh/We with n134 yet showed
completely different, flashing, behavior -- a real ambiguity no
condition-only model can resolve).

Instead, the decoder is conditioned on the raw physics scalars directly --
ln(Ja_PZ), ln(Oh), ln(d_mm) -- via a small MLP ("embedding") that projects
to the same (128, 8, 8) shape the template's conv tower used to produce, so
the rest of the architecture (concat with z-features, deconv to 128x128) is
unchanged. This makes no assumption about what shape the spray should have
at a given condition -- the network has to learn the whole Ja/Oh/d -> image
mapping itself, including whether a condition flashes at all. Deliberately
does NOT feed the network a flashing/non-flashing flag or We -- the point is
to see what (ln Ja, ln Oh, ln d) alone can and can't explain, consistent
with earlier findings that We didn't add predictive power for the flashing
subset.

Loss = recon_mse + beta*KL, with the plume-weighting trick from v2 kept but
changed to weight by the REAL (target) image's own intensity rather than a
template -- this works identically for a wide flashing cone or a thin
non-flashing jet, no correlation needed.

EXPERIMENT (branch experiment/ssim-loss): plain plume-weighted MSE was
identified as a likely contributor to the severe uncertainty-calibration
problem documented in the calibration analysis (generated sample std only
4-29% of real frame-to-frame std) -- MSE is known to reward low-variance,
"safe" (blurry) reconstructions, on top of which two reweighting fixes
(beta sweep, width_weight=0 ablation) were both tried and both failed to
help (see the calibration analysis). This adds an optional SSIM term to the
reconstruction loss -- a genuinely different loss *shape*, not just a
reweighting -- via --ssim_weight (default 0.0, i.e. unchanged behavior).
recon = plume_weighted_mse + ssim_weight * (1 - SSIM(x_hat, x)), SSIM
computed with an 11x11 Gaussian window, unweighted (whole image, not
plume-masked) for a first pass.

Run LOCALLY (needs PyTorch; GPU recommended).

Usage:
  python 02_train_conditional_vae_embed.py --epochs 60 --latent_dim 12
  python 02_train_conditional_vae_embed.py --epochs 60 --latent_dim 4 --beta_max 0.003 --ssim_weight 0.02 --run_name cvae_ssim0.02_f0 --fold 0
  # note on scale: converged train recon (weighted MSE) is ~0.001-0.0015, while
  # (1-SSIM) for a decent reconstruction is typically ~0.1-0.3 -- roughly 100-200x
  # larger. ssim_weight=0.02 puts the SSIM term at a similar order of magnitude
  # to the existing recon loss rather than swamping it; ssim_weight=0.1+ would
  # likely dominate training and override the validated plume-weighted MSE signal.
Resumable: rerun with the same --run_name to continue from the last checkpoint.
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import sys

import torch
from torch.utils.data import DataLoader

# Repo root on sys.path so `sprayvae` imports whether this script is run from
# the repo root, from Models/cvae/, or from a Slurm job's own working
# directory (not needed after `pip install -e .`).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sprayvae import (                                          # noqa: E402
    COND_COLS,
    ModelConfig,
    load_checkpoint,
    save_checkpoint,
    PhysicsConfig,
    WidthResidualHead,
    batch_losses,
    compute_physics_stats,
    FRAMES_DIR,
    OUT_DIR,
    REGISTERED_MODEL_NAME,
    SprayFramesEmbed,
    checkpoint_dir,
    load_nondim,
    make_or_load_kfold_assignment,
    mlflow_start_or_resume,
    pick_val_experiments,
    vae_losses,
)
from sprayvae.physics import physics_ramp                        # noqa: E402
from sprayvae.tracking import MLFLOW_TRACKING_URI, mlflow        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--latent_dim", type=int, default=12)
    ap.add_argument("--embed_dim", type=int, default=64,
                     help="width of the condition-embedding MLP (Ja,Oh,d -> this many features, "
                          "fed to both encoder and decoder). Previously hardcoded at 64.")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--beta_max", type=float, default=1e-3)
    ap.add_argument("--warmup_epochs", type=int, default=15)
    ap.add_argument("--free_bits", type=float, default=0.02)
    ap.add_argument("--free_bits_mode", type=str, default="per_dim", choices=["per_dim", "sum"])
    ap.add_argument("--width_weight", type=float, default=3.0)
    ap.add_argument("--ssim_weight", type=float, default=0.0,
                     help="adds ssim_weight*(1-SSIM(xh,im)) to the recon loss (see vae_losses docstring). "
                          "0.0 (default) reproduces prior behavior exactly.")
    ap.add_argument("--val_seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=None,
                     help="if set (0-indexed), use the deterministic k-fold partition instead of "
                          "--val_seed random subsampling. Requires --n_folds.")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--kfold_seed", type=int, default=0,
                     help="seed for the k-fold partition itself (NOT which fold is held out) -- "
                          "keep this fixed across all folds of the same experiment so the partition matches.")
    ap.add_argument("--run_name", type=str, default="cvae_embed_v1")
    ap.add_argument("--num_workers", type=int, default=4)
    # --- physics-informed terms (all default 0.0 = today's two-term loss) ---
    ap.add_argument("--phys_nozzle_floor", type=float, default=0.0,
                     help="hinge weight for W >= d near the nozzle")
    ap.add_argument("--phys_monotone", type=float, default=0.0,
                     help="hinge weight for dW/dz >= 0")
    ap.add_argument("--phys_residual_head", type=float, default=0.0,
                     help="weight for predicting the frame's width residual from (z, c)")
    ap.add_argument("--phys_consistency", type=float, default=0.0,
                     help="weight tying the decoded image's width to the head's prediction")
    ap.add_argument("--phys_fluctuation", type=float, default=0.0,
                     help="weight matching generated width spread to the measured W'/W")
    ap.add_argument("--phys_warmup", type=int, default=15,
                     help="epochs to ramp the physics terms in, same shape as beta's warm-up")
    ap.add_argument("--phys_k", type=int, default=8,
                     help="prior samples per condition for the fluctuation spread")
    ap.add_argument("--phys_n_cond", type=int, default=4,
                     help="conditions per step used for the fluctuation spread")
    ap.add_argument("--no_holdout", action="store_true",
                     help="train on ALL 42 experiments, nothing held out. For the production/"
                          "visualization model used in gallery+sweep figures -- NOT for reporting "
                          "validation metrics (use --fold for that).")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    nd = load_nondim()
    all_exps = {tuple(map(int, os.path.splitext(f)[0][1:].split("_n")))
                for f in os.listdir(FRAMES_DIR) if f.startswith("b")}
    if args.no_holdout:
        val_exps = set()
        print("no_holdout mode: training on all 42 experiments, no validation split "
              "(this run is for visualization only, not for reporting metrics)")
    elif args.fold is not None:
        assignment = make_or_load_kfold_assignment(all_exps, nd, n_folds=args.n_folds, seed=args.kfold_seed)
        val_exps = {k for k, f in assignment.items() if f == args.fold}
        print(f"k-fold mode: fold {args.fold}/{args.n_folds} (partition seed {args.kfold_seed})")
    else:
        val_exps = pick_val_experiments(all_exps, nd, seed=args.val_seed)
    train_exps = all_exps - val_exps
    print(f"train experiments: {len(train_exps)}, held-out: {len(val_exps)} -> {sorted(val_exps)}")

    phys_cfg = PhysicsConfig(
        w_nozzle_floor=args.phys_nozzle_floor, w_monotone=args.phys_monotone,
        w_residual_head=args.phys_residual_head, w_consistency=args.phys_consistency,
        w_fluctuation=args.phys_fluctuation, warmup_epochs=args.phys_warmup,
        fluctuation_k=args.phys_k, fluctuation_n_cond=args.phys_n_cond)

    phys_stats = None
    if phys_cfg.any_active():
        # one full pass over the frames, cached -- see compute_physics_stats
        cache = os.path.join(OUT_DIR, "physics_width_stats.csv")
        phys_stats = compute_physics_stats(sorted(all_exps), cache_path=cache)
        active = {n: w for n, w in (
            ("nozzle_floor", args.phys_nozzle_floor), ("monotone", args.phys_monotone),
            ("residual_head", args.phys_residual_head), ("consistency", args.phys_consistency),
            ("fluctuation", args.phys_fluctuation)) if w > 0}
        print(f"physics: {', '.join(f'{n}={w:g}' for n, w in active.items())}"
              f" | warmup {args.phys_warmup} epochs"
              f" | width stats for {len(phys_stats)} experiments ({cache})")

    train_ds = SprayFramesEmbed(train_exps, nd, physics_stats=phys_stats)
    # In sorted(train_exps) order, which is also the order they are recorded in
    # below -- sprayvae.domain names a nearest neighbour by that index.
    cond_pts = nd.set_index(["batch", "exp"]).loc[sorted(train_exps), COND_COLS].values
    cond_domain = (cond_pts.min(axis=0), cond_pts.max(axis=0))
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                           num_workers=args.num_workers, drop_last=True)
    if val_exps:
        val_ds = SprayFramesEmbed(val_exps, nd, physics_stats=phys_stats)
        val_ds.set_norm_stats(train_ds)  # normalize val with train statistics -- no leakage
        val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)
        print(f"train frames: {len(train_ds)}, val frames: {len(val_ds)}")
    else:
        val_ds, val_dl = None, None
        print(f"train frames: {len(train_ds)}, val frames: 0 (no_holdout mode)")

    model_config = ModelConfig(latent_dim=args.latent_dim, embed_dim=args.embed_dim)
    model = model_config.build().to(device)

    # The residual head is part of the trained system, not a side object: its
    # parameters go in the optimizer and its weights go in the checkpoint, or
    # the run cannot be resumed and the latent-to-width mapping the
    # interpretability figures rely on is lost.
    head = None
    if args.phys_residual_head > 0 or args.phys_consistency > 0:
        head = WidthResidualHead(args.latent_dim).to(device)
    trainable = list(model.parameters()) + (list(head.parameters()) if head else [])
    opt = torch.optim.Adam(trainable, lr=args.lr)

    ckpt_dir = checkpoint_dir(args.run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "last.pt")
    start_epoch = 0
    if os.path.exists(ckpt_path):
        ck = load_checkpoint(ckpt_path, device=device)
        if ck.config != model_config:
            raise SystemExit(
                f"cannot resume {args.run_name}: the checkpoint was trained with "
                f"{ck.config} but this run asks for {model_config}. Use a different "
                f"--run_name rather than silently loading mismatched weights.")
        model.load_state_dict(ck.model_state)
        if head is not None and ck.head_state is not None:
            head.load_state_dict(ck.head_state)
        if ck.opt_state:
            opt.load_state_dict(ck.opt_state)
        start_epoch = ck.meta.epoch + 1
        print(f"resumed from epoch {start_epoch}"
              + ("  (legacy checkpoint format)" if ck.is_legacy else ""))

    # per-epoch loss history, for convergence/overfitting plots (12_loss_curves.py).
    # One row per epoch; append-mode so --run_name resume continues the same file
    # instead of overwriting earlier epochs' history.
    history_path = os.path.join(OUT_DIR, f"train_history_{args.run_name}.csv")
    history_cols = ["epoch", "beta", "train_recon", "train_kl", "train_total",
                     "val_recon", "val_kl", "val_total"]
    if start_epoch == 0 or not os.path.exists(history_path):
        with open(history_path, "w") as f:
            f.write(",".join(history_cols) + "\n")

    mlflow_run = mlflow_start_or_resume(args.run_name)
    if mlflow_run:
        mlflow.log_params(vars(args))
        print(f"mlflow: logging to run '{args.run_name}' ({mlflow_run.info.run_id}) "
              f"in {MLFLOW_TRACKING_URI}")

    for epoch in range(start_epoch, args.epochs):
        beta = args.beta_max * min(1.0, epoch / max(1, args.warmup_epochs))

        model.train()
        if head is not None:
            head.train()
        tr_recon = tr_kl = 0.0
        phys_sums, phys_n = {}, 0
        for batch in train_dl:
            im, cond = batch[0].to(device), batch[1].to(device)
            aux = batch[2].to(device) if len(batch) > 2 else None
            out = batch_losses(model, im, cond, epoch=epoch, beta=beta,
                                free_bits=args.free_bits, width_weight=args.width_weight,
                                free_bits_mode=args.free_bits_mode,
                                ssim_weight=args.ssim_weight,
                                physics_cfg=phys_cfg, head=head, aux=aux)
            recon_v, kl_v, loss = out["recon"], out["kl"], out["total"]
            for k, v in out.items():
                if k.startswith("phys_"):
                    phys_sums[k] = phys_sums.get(k, 0.0) + v
            phys_n += 1
            opt.zero_grad()
            loss.backward()
            # gradient clipping -- added after a real crash: fold 1 of the
            # Batch-3 k-fold retrain reproducibly hit recon=nan from epoch 0
            # on repeated fresh restarts (new random init/data order each
            # time), yet neither the per-experiment conditioning stats nor
            # the raw frame data showed any anomaly for that fold's split.
            # max_norm=5.0 fixed fold 1, but the --no_holdout run (all 58
            # experiments together) still hit recon=nan from epoch 0 even
            # WITH this clipping active -- tightened to 1.0 to try a
            # stronger cap before digging further. NOTE: clipping only
            # helps if the underlying gradient is large-but-finite; if the
            # real cause is a genuine NaN entering the computation (not
            # just a large value), clip_grad_norm_ is a no-op (norm-of-NaN
            # is NaN, so the resulting clip scale factor is also NaN and
            # nothing gets capped) -- if 1.0 doesn't fix it either, that's
            # good evidence the problem is a true NaN, not just scale, and
            # needs the isfinite()-check-and-skip approach instead.
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            opt.step()
            tr_recon += recon_v * im.size(0)
            tr_kl += kl_v * im.size(0)
        tr_recon, tr_kl = tr_recon / len(train_ds), tr_kl / len(train_ds)

        if val_dl is not None:
            model.eval()
            va_recon = va_kl = 0.0
            with torch.no_grad():
                for batch in val_dl:
                    im, cond = batch[0].to(device), batch[1].to(device)
                    xh, mu, logvar = model(im, cond)
                    recon, kl = vae_losses(xh, im, mu, logvar, args.free_bits, args.width_weight,
                                    args.free_bits_mode, args.ssim_weight)
                    va_recon += recon.item() * im.size(0)
                    va_kl += kl.item() * im.size(0)
            nv = max(len(val_ds), 1)
            va_recon, va_kl = va_recon / nv, va_kl / nv
            print(f"epoch {epoch:3d}  beta={beta:.5f}  "
                  f"train recon={tr_recon:.5f} kl={tr_kl:.3f}  |  val recon={va_recon:.5f} kl={va_kl:.3f}")
        else:
            va_recon = va_kl = float("nan")
            print(f"epoch {epoch:3d}  beta={beta:.5f}  train recon={tr_recon:.5f} kl={tr_kl:.3f}")

        with open(history_path, "a") as f:
            f.write(f"{epoch},{beta:.6f},{tr_recon:.6f},{tr_kl:.6f},{tr_recon + beta * tr_kl:.6f},"
                     f"{va_recon:.6f},{va_kl:.6f},{va_recon + beta * va_kl:.6f}\n")

        # Physics terms go to their OWN file rather than into
        # train_history_*.csv, so 12_loss_curves.py and every existing history
        # file keep their exact schema.
        if phys_sums:
            phys_path = os.path.join(OUT_DIR, f"train_physics_{args.run_name}.csv")
            phys_row = {k: v / max(phys_n, 1) for k, v in sorted(phys_sums.items())}
            if epoch == start_epoch and not os.path.exists(phys_path):
                with open(phys_path, "w") as f:
                    f.write("epoch,phys_scale," + ",".join(phys_row) + "\n")
            with open(phys_path, "a") as f:
                f.write(f"{epoch},{physics_ramp(epoch, phys_cfg.warmup_epochs):.4f},"
                         + ",".join(f"{v:.8g}" for v in phys_row.values()) + "\n")
            print("            physics: " + "  ".join(f"{k[5:]}={v:.4g}"
                                                       for k, v in phys_row.items()))

        if mlflow_run:
            metrics = {"beta": beta, "train_recon": tr_recon, "train_kl": tr_kl}
            metrics.update({k: v / max(phys_n, 1) for k, v in phys_sums.items()})
            if val_dl is not None:
                metrics.update({"val_recon": va_recon, "val_kl": va_kl})
            mlflow.log_metrics(metrics, step=epoch)

        # Versioned, loadable without unpickling, and the run's actual mode is
        # recorded rather than taken from a flag -- save_checkpoint refuses a
        # no_holdout label contradicted by held-out data.
        save_checkpoint(
            ckpt_path, model=model, config=model_config, run_name=args.run_name,
            epoch=epoch, cond_mean=train_ds.cond_mean, cond_std=train_ds.cond_std,
            train_exps=sorted(train_exps), val_exps=sorted(val_exps),
            hyperparams=vars(args), opt=opt, head=head,
            mode="no_holdout" if args.no_holdout else None,
            # The training domain, so a deployed model can tell whether a
            # requested condition is an extrapolation without needing the
            # training CSV alongside it. Both forms: the box for a bounds check,
            # and the conditions themselves so sprayvae.domain can say how far
            # from any actual measurement a request is -- 56 points do not fill
            # their own bounding box, so "inside" is necessary, not sufficient.
            cond_min=cond_domain[0], cond_max=cond_domain[1],
            cond_points=cond_pts)

    print("training complete. checkpoint:", ckpt_path)
    print(f"loss history: {history_path}")
    if mlflow_run:
        # log + register the trained model itself, not just params/metrics.
        # Every completed run becomes a new VERSION under one shared
        # registered name (REGISTERED_MODEL_NAME) -- cheap (metadata +
        # artifact pointer, no duplication beyond the checkpoint already on
        # disk under checkpoints/), and gives a single browsable version
        # history in the MLflow UI/registry instead of hunting through
        # checkpoints/ by folder name. Raw torch.save() to checkpoints/
        # above is UNCHANGED and remains the source of truth this repo's
        # other scripts (04/05/06/etc, which load via torch.load(ckpt_path))
        # actually read from -- this is in addition to that, for
        # versioning/comparison/promotion, not a replacement.
        # aliased import -- NOT "import mlflow.pytorch", which would rebind
        # the name "mlflow" and make Python treat it as a local variable
        # for this whole function, breaking the mlflow.log_params(...) call
        # earlier in main() (UnboundLocalError, a real crash hit here).
        import mlflow.pytorch as mlflow_pytorch
        # try/except around registration specifically -- hit a real crash
        # here too: resuming the same run_id across retries (intentional,
        # so one run_name's curve stays in one place) left some leftover
        # NaN-flagged metric rows in the DB from earlier failed attempts,
        # and log_model()'s internal "snapshot latest metrics onto the
        # model" step collided with one of them (a MLflow-internal SQLite
        # unique-constraint conflict, not a bug in this script). A model
        # registry hiccup after 100 real epochs of GPU time should never
        # be able to make the run look like it failed -- the checkpoint
        # and loss history above are already safely saved regardless of
        # what happens here, so this is best-effort: warn and move on
        # rather than crash.
        try:
            model_info = mlflow_pytorch.log_model(
                model, artifact_path="model", registered_model_name=REGISTERED_MODEL_NAME)
            print(f"mlflow: registered model version under '{REGISTERED_MODEL_NAME}' "
                  f"(model uri: {model_info.model_uri})")
        except Exception as e:
            print(f"mlflow: WARNING -- model logging/registration failed ({type(e).__name__}: {e}); "
                  f"training results (checkpoint + loss history) are unaffected, only the "
                  f"registry entry for this run is missing.")
        mlflow.end_run()
        print("mlflow: run closed (04/11 will reopen it by run_name to add eval metrics)")


if __name__ == "__main__":
    main()
