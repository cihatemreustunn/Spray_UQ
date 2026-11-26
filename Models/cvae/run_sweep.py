"""
cvae hyperparameter sweep runner. Run LOCALLY (needs PyTorch/GPU).

Grid search over 5 knobs, all --fold 0 only (cheap proxy; the winning
config gets a full 5-fold + production retrain afterward, same pattern
used for the earlier latent_dim/free_bits diagnostic runs). NOT Bayesian
search -- deliberately: at one-fold-per-trial cost we can afford to cover
the grid exhaustively, which stays fully interpretable (every result is
inspectable, nothing is hidden inside an optimizer's internal model of the
search space).

Grid (108 trials -- see note below if you want to trim to ~100 or fewer):
  latent_dim  [3, 4, 5]              -- per-run request
  free_bits   [0.02, 0.05, 0.08]     -- 0.05 already confirmed safe WITH
                                         the logvar clamp added to encode()
                                         in 02_train_conditional_vae_embed.py
                                         (that's the exact value the
                                         successful ld4/fb05 100-epoch run
                                         used). The clamp fixes the actual
                                         NaN mechanism (exp(logvar)
                                         overflow), so higher free_bits
                                         should generally be safe now too --
                                         still kept in a moderate range here
                                         rather than pushed to extremes,
                                         since none of the 3 values has
                                         been tested in combination with
                                         latent_dim=3 or 5 yet.
  lr          [5e-4, 1e-3, 2e-3]     -- 1e-3 is the existing default
  batch_size  [32, 64]               -- 64 is the existing default
  embed_dim   [32, 64]               -- 64 is the existing (hardcoded)
                                         default; the condition-embedding
                                         MLP width, newly exposed as a CLI
                                         flag for this sweep

3*3*3*2*2 = 108 trials, all at --epochs 80 (per-run request). To trim to
closer to 100 or shorten total wall-clock time, drop one LRS value (e.g.
just [1e-3, 2e-3] -> 72 trials) or one EMBED_DIMS value (fix at 64 ->
54 trials) below.

Each trial: train (02), then run all 4 evaluation scripts (04 width MAE,
05 latent diagnostics, 06 uncertainty+SSIM, 11 calibration) against that
checkpoint. Resumable at the TRIAL level (skips a trial's training if its
checkpoint already reached the target epoch; skips an individual eval step
if its output file already exists) -- safe to Ctrl-C and rerun this script,
important given the total runtime is realistically multiple days.

Per-trial stdout/stderr goes to output/sweep_logs/{run_name}.log (100+
trials of console output would be unmanageable otherwise). Progress is
tracked incrementally in output/sweep_run_log.csv, updated after every
trial (not just at the end) so you can check status mid-sweep or if it's
interrupted.

Usage: python run_sweep.py [--dry_run]
"""
import argparse
import itertools
import os
import subprocess
import sys
import time


HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
LOG_DIR = os.path.join(OUT, "sweep_logs")
os.makedirs(LOG_DIR, exist_ok=True)
RUN_LOG_PATH = os.path.join(OUT, "sweep_run_log.csv")

LATENT_DIMS = [3, 4, 5]
FREE_BITS = [0.02, 0.05, 0.08]
LRS = [5e-4, 1e-3, 2e-3]
BATCH_SIZES = [32, 64]
EMBED_DIMS = [32, 64]
EPOCHS = 80
FOLD = 0
N_FOLDS = 5
RUN_PREFIX = "cvae_sweep"


def run_name_for(ld, fb, lr, bs, ed):
    return f"{RUN_PREFIX}_ld{ld}_fb{fb}_lr{lr}_bs{bs}_ed{ed}".replace(".", "p")


def training_already_done(run_name):
    ckpt_path = os.path.join(HERE, "checkpoints", run_name, "last.pt")
    if not os.path.exists(ckpt_path):
        return False
    try:
        from sprayvae import load_checkpoint
        return load_checkpoint(ckpt_path).meta.epoch >= EPOCHS - 1
    except Exception:
        return False  # corrupt/partial checkpoint from an interrupted run -- retrain


def run_step(cmd, run_name, step_name, dry_run):
    print(f"  [{step_name}] {' '.join(cmd)}")
    if dry_run:
        return True
    log_path = os.path.join(LOG_DIR, f"{run_name}_{step_name}.log")
    t0 = time.time()
    with open(log_path, "w") as logf:
        proc = subprocess.run(cmd, cwd=HERE, stdout=logf, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    ok = proc.returncode == 0
    status = "ok" if ok else f"FAILED (exit {proc.returncode}, see {log_path})"
    print(f"  [{step_name}] {status}  [{dt:.0f}s]")
    return ok


def append_run_log(row):
    import pandas as pd
    header = not os.path.exists(RUN_LOG_PATH)
    pd.DataFrame([row]).to_csv(RUN_LOG_PATH, mode="a", header=header, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true", help="print the plan without running anything")
    args = ap.parse_args()

    grid = list(itertools.product(LATENT_DIMS, FREE_BITS, LRS, BATCH_SIZES, EMBED_DIMS))
    print(f"{len(grid)} trials total, --fold {FOLD} --epochs {EPOCHS} each\n")

    py = sys.executable
    for i, (ld, fb, lr, bs, ed) in enumerate(grid):
        rn = run_name_for(ld, fb, lr, bs, ed)
        print(f"=== trial {i + 1}/{len(grid)}: {rn} "
              f"(latent_dim={ld}, free_bits={fb}, lr={lr}, batch_size={bs}, embed_dim={ed}) ===")

        if training_already_done(rn):
            print("  [train] already complete, skipping")
            train_ok = True
        else:
            train_cmd = [py, "02_train_conditional_vae_embed.py",
                         "--fold", str(FOLD), "--n_folds", str(N_FOLDS),
                         "--epochs", str(EPOCHS), "--latent_dim", str(ld),
                         "--free_bits", str(fb), "--lr", str(lr),
                         "--batch_size", str(bs), "--embed_dim", str(ed),
                         "--run_name", rn]
            train_ok = run_step(train_cmd, rn, "train", args.dry_run)

        if not train_ok:
            append_run_log(dict(run_name=rn, latent_dim=ld, free_bits=fb, lr=lr,
                                 batch_size=bs, embed_dim=ed, status="train_failed"))
            print("  training failed, skipping eval steps for this trial\n")
            continue

        eval_specs = [
            ("04_validate_gaussian.py", ["--k", "12"], f"step04_gaussian_validation_{rn}.csv"),
            ("05_latent_diagnostics.py", [], f"step05_active_units_{rn}.csv"),
            ("06_uncertainty_residual.py", ["--k", "24"], f"step06_ssim_{rn}.csv"),
            ("11_uncertainty_calibration.py", [], f"step11_calibration_{rn}.csv"),
        ]
        eval_status = []
        for script, extra, out_marker in eval_specs:
            out_path = os.path.join(OUT, out_marker)
            if os.path.exists(out_path):
                print(f"  [{script}] output already exists, skipping")
                eval_status.append("ok")
                continue
            cmd = [py, script, "--run_name", rn] + extra
            ok = run_step(cmd, rn, script.replace(".py", ""), args.dry_run)
            eval_status.append("ok" if ok else "failed")

        append_run_log(dict(run_name=rn, latent_dim=ld, free_bits=fb, lr=lr,
                             batch_size=bs, embed_dim=ed, status="done",
                             eval_status=";".join(eval_status)))
        print()

    print("sweep complete (or dry run finished). See output/sweep_run_log.csv for a summary, "
          "output/sweep_logs/ for per-step logs.")
    print("Next: python 13_aggregate_sweep.py")


if __name__ == "__main__":
    main()
