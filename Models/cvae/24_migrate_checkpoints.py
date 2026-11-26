"""cvae step 24: bring checkpoints up to the current versioned, safe format.

Legacy checkpoints must be unpickled to read (weights_only=False), which
executes whatever the file contains. That is fine for files you produced and
not fine for one arriving from a collaborator or a model registry. This
rewrites them in the schema-versioned format, which loads without unpickling
and carries an explicit record of the run's mode.

Content-preserving: same weights, same conditioning statistics, same
hyperparameters. The original is left in place unless --replace is given.

Usage:
It also upgrades already-migrated files that predate a schema addition. v2
added cond_points -- the training conditions themselves, not just their
bounding box -- which is what lets sprayvae.domain say how far a request is
from any actual measurement. A v1 file loads fine but can only be
bounds-checked, so it is re-migrated rather than skipped.

Usage:
  python 24_migrate_checkpoints.py --dry_run          # list what would change
  python 24_migrate_checkpoints.py                    # write last_current.pt alongside
  python 24_migrate_checkpoints.py --replace          # overwrite, keeping a .bak
"""
import argparse
import os
import shutil

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from sprayvae.checkpoint import load_checkpoint, migrate_checkpoint  # noqa: E402
from sprayvae.paths import CHECKPOINTS_DIR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--replace", action="store_true",
                     help="overwrite last.pt in place, keeping last.pt.bak")
    ap.add_argument("--no_backfill_domain", action="store_true",
                     help="do not reconstruct the training domain from nondim_full.csv")
    args = ap.parse_args()

    if not os.path.isdir(CHECKPOINTS_DIR):
        sys.exit(f"no checkpoints directory: {CHECKPOINTS_DIR}")

    nondim = None
    if not args.no_backfill_domain:
        try:
            from sprayvae import load_nondim
            nondim = load_nondim()
            print("training domains will be reconstructed from nondim_full.csv\n")
        except Exception as exc:  # noqa: BLE001
            print(f"(no nondim table, domains will stay absent: {exc})\n")

    runs = sorted(d for d in os.listdir(CHECKPOINTS_DIR)
                  if os.path.exists(os.path.join(CHECKPOINTS_DIR, d, "last.pt")))
    print(f"{len(runs)} checkpoints under {CHECKPOINTS_DIR}\n")
    print(f"  {'run':<28}{'format':>10}{'mode':>16}{'epoch':>7}{'val exps':>10}"
          f"{'domain':>8}   action")
    print("  domain: 'points' = full training conditions (distance-checkable), "
          "'box' = bounds only, 'no' = nothing recorded")

    n_done = 0
    for run in runs:
        src = os.path.join(CHECKPOINTS_DIR, run, "last.pt")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            ck = load_checkpoint(src)
        fmt = "legacy" if ck.is_legacy else f"v{ck.meta.schema_version}"
        if ck.cond_points is not None:
            dom = "points"
        elif ck.cond_min is not None:
            dom = "box"
        else:
            dom = "no"
        flag = "*" if ck.meta.mode_inferred else " "
        # A v1 file is safe to load but carries no cond_points, so it cannot be
        # distance-checked. Re-migrating backfills them from train_exps.
        stale = (not ck.is_legacy) and ck.cond_points is None and nondim is not None
        if not ck.is_legacy and not stale:
            action = "already current"
        elif args.dry_run:
            action = "would upgrade (v1 -> v2)" if stale else "would migrate"
        else:
            dst = src if args.replace else os.path.join(CHECKPOINTS_DIR, run,
                                                         "last_current.pt")
            if args.replace:
                shutil.copy2(src, src + ".bak")
            migrate_checkpoint(src, dst, nondim=nondim)
            action = "-> " + os.path.basename(dst) + (" (backup .bak)" if args.replace else "")
            n_done += 1
        print(f"  {run:<28}{fmt:>10}{ck.meta.mode + flag:>16}{ck.meta.epoch:>7}"
              f"{ck.meta.n_val_experiments:>10}{dom:>8}   {action}")

    print("\n  * mode was inferred from the file's contents, not recorded by the run")
    if args.dry_run:
        print("  dry run -- nothing written")
    else:
        print(f"  migrated {n_done} checkpoint(s)")


if __name__ == "__main__":
    main()
