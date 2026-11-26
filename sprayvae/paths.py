"""Canonical filesystem locations, resolved from this file's own position.

Replaces the HERE/ANALYSIS/ROOT triple that was copy-pasted into more than
twenty scripts, each recomputing os.path.dirname a different number of times
and each carrying its own comment explaining the arithmetic.
"""
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(PKG_DIR)

MODELS_DIR = os.path.join(REPO_ROOT, "Models")
# SPRAYVAE_CVAE_DIR relocates the whole Stage-2 tree. Added so the end-to-end
# smoke test can run the real training script against a throwaway repo layout
# rather than the 450 MB of real frames -- the alternative was to leave the
# script itself untested, which is where two production NaN crashes and one
# silently-wrong-mode run came from.
CVAE_DIR = os.environ.get("SPRAYVAE_CVAE_DIR") or os.path.join(MODELS_DIR, "cvae")
WIDTHCORR_DIR = (os.environ.get("SPRAYVAE_WIDTHCORR_DIR")
                 or os.path.join(MODELS_DIR, "widthcorrelation"))

FRAMES_DIR = os.path.join(CVAE_DIR, "frames_z15mm")   # 15mm crop; frames/ (25mm) is retired
OUT_DIR = os.path.join(CVAE_DIR, "output")
CHECKPOINTS_DIR = os.path.join(CVAE_DIR, "checkpoints")
NONDIM_CSV = os.path.join(OUT_DIR, "nondim_full.csv")

EXPERIMENTS_DIR = os.path.join(REPO_ROOT, "experiments")


def checkpoint_dir(run_name):
    return os.path.join(CHECKPOINTS_DIR, run_name)


def checkpoint_file(run_name):
    return os.path.join(CHECKPOINTS_DIR, run_name, "last.pt")
