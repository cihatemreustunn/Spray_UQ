"""
Stage 1 orchestrator: runs the width-correlation pipeline end to end, one
command instead of remembering the run order and invoking ~10 scripts by
hand.

Each step below is still a separate, independently runnable, independently
testable script (unchanged) -- this just calls them in the right order and
stops immediately if one fails, instead of silently continuing on stale
inputs. Steps that were historically one-off prototyping/validation
are deliberately NOT included; this covers
the part of the pipeline that's meant to be rerun whenever a new batch of
experiments is added.

When a new batch is added, the convention is a parallel
script per Batch-3-style step (e.g. 03a3_geometry_detection_batch3.py
alongside 03a_geometry_detection.py and 03a2_geometry_detection_new.py) --
add its filename to the relevant STEPS entry below and the orchestrator
picks it up with no other changes.

Usage:
  python run_pipeline.py                    # run every step
  python run_pipeline.py --from statistics   # resume from a given step
  python run_pipeline.py --only geometry     # run just one step
  python run_pipeline.py --list              # print step names and exit
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Each entry: (step name, [script filenames run in order], extra CLI args
# applied to every script in that step). Scripts within a step are
# independent of each other (e.g. the original-30 and new-13 geometry
# detection don't depend on each other) but must both finish before the
# next step starts.
FIT_SECONDS = "999999"  # effectively "run until actually done" -- both
                          # batch-fit scripts are resumable/skip-if-exists
                          # per experiment, so a large budget just means
                          # "one call instead of several", not wasted work.

STEPS = [
    ("geometry", [
        "03a_geometry_detection.py",
        "03a2_geometry_detection_new.py",
    ], []),
    ("gaussian_fit", [
        "03b_batch_fit.py",
        "03b2_batch_fit_new.py",
    ], ["--seconds", FIT_SECONDS]),
    ("statistics", [
        "04_statistics.py",
    ], []),
    ("nondimensional", [
        "05a_nondimensional.py",
        "05a2_nondimensional_new.py",
    ], []),
    ("model", [
        "05b_model.py",
        "05c_collapse.py",
        "05e_ja_model.py",
    ], []),
    ("convergence", [
        "06_convergence.py",
    ], []),
    ("excel", [
        "07_build_excel.py",
    ], []),
    ("regression_plots", [
        "08_regression_plots.py",
    ], []),
]


def run_step(name, scripts, extra_args):
    print(f"\n{'=' * 60}\nSTEP: {name}\n{'=' * 60}")
    for script in scripts:
        path = HERE / script
        if not path.exists():
            print(f"  SKIP {script} (not present -- fine if this batch doesn't need it)")
            continue
        print(f"  -- running {script} {' '.join(extra_args)}")
        t0 = time.time()
        result = subprocess.run([sys.executable, str(path), *extra_args])
        elapsed = time.time() - t0
        if result.returncode != 0:
            print(f"  FAILED: {script} exited {result.returncode} after {elapsed:.0f}s")
            return False
        print(f"  done: {script} ({elapsed:.0f}s)")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="from_step", default=None,
                     help="resume starting at this step name (see --list)")
    ap.add_argument("--only", default=None,
                     help="run only this single step")
    ap.add_argument("--list", action="store_true", help="print step names and exit")
    args = ap.parse_args()

    if args.list:
        for name, scripts, _ in STEPS:
            print(f"{name}: {', '.join(scripts)}")
        return

    steps = STEPS
    if args.only:
        steps = [s for s in STEPS if s[0] == args.only]
        if not steps:
            sys.exit(f"unknown step {args.only!r}, see --list")
    elif args.from_step:
        names = [s[0] for s in STEPS]
        if args.from_step not in names:
            sys.exit(f"unknown step {args.from_step!r}, see --list")
        steps = STEPS[names.index(args.from_step):]

    t_start = time.time()
    for name, scripts, extra_args in steps:
        if not run_step(name, scripts, extra_args):
            sys.exit(f"\nPipeline stopped at step '{name}'. Fix the error above, "
                     f"then resume with --from {name}")
    print(f"\nPipeline complete ({time.time() - t_start:.0f}s total).")


if __name__ == "__main__":
    main()
