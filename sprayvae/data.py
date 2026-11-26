"""Dataset, conditioning scalars, and the k-fold partition.

Moved verbatim from 02_train_conditional_vae_embed.py.
"""
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .paths import FRAMES_DIR, NONDIM_CSV, OUT_DIR

COND_COLS = ["ln_Ja", "ln_Oh", "ln_d"]


def load_nondim():
    df = pd.read_csv(NONDIM_CSV)
    df["ln_Ja"] = np.log(df.Ja_PZ)
    df["ln_Oh"] = np.log(df.Oh)
    df["ln_d"] = np.log(df.d_mm)
    return df


def pick_val_experiments(exp_keys, nd, seed=0):
    """Same discipline as before: hold out ~20% of experiments, stratified by
    nozzle diameter (now 3 groups: 0.2/0.3/0.4mm) so validation exercises
    unseen condition combos in each regime, not just unseen frames.

    NOTE: kept for backward compatibility (--val_seed). For publication-grade
    validation, prefer --fold/--n_folds below -- repeated random subsampling
    with different seeds can (and did) re-draw the same experiment into the
    held-out set more than once while never touching others, which isn't a
    real k-fold partition."""
    sub = nd[nd.apply(lambda r: (int(r.batch), int(r.exp)) in exp_keys, axis=1)]
    val = []
    rng = np.random.RandomState(seed)
    for d, g in sub.groupby("d_mm"):
        n = max(1, round(0.2 * len(g)))
        val += list(g.sample(n=n, random_state=rng).apply(
            lambda r: (int(r.batch), int(r.exp)), axis=1))
    return set(val)


def make_or_load_kfold_assignment(all_exps, nd, n_folds=5, seed=0):
    """Deterministic, stratified (by d_mm), non-overlapping k-fold partition
    of ALL experiments -- computed once, cached to disk, and reused by every
    fold's training run so the partition is guaranteed identical regardless
    of which fold is trained first/in what order. This is the standard
    small-N validation practice (repeated/nested k-fold), replacing the
    independent-random-draw val_seed scheme."""
    path = os.path.join(OUT_DIR, f"kfold_assignment_k{n_folds}_seed{seed}.csv")
    if os.path.exists(path):
        df = pd.read_csv(path)
        return {(int(r.batch), int(r.exp)): int(r.fold) for r in df.itertuples()}

    sub = nd[nd.apply(lambda r: (int(r.batch), int(r.exp)) in all_exps, axis=1)].copy()
    rng = np.random.RandomState(seed)
    assignment = {}
    for d, g in sub.groupby("d_mm"):
        keys = list(g.apply(lambda r: (int(r.batch), int(r.exp)), axis=1))
        rng.shuffle(keys)
        for i, k in enumerate(keys):
            assignment[k] = i % n_folds  # round-robin -> near-equal fold sizes within each diameter group

    rows = [dict(batch=b, exp=e, fold=f, d_mm=float(nd.set_index(["batch", "exp"]).loc[(b, e)].d_mm))
            for (b, e), f in assignment.items()]
    pd.DataFrame(rows).sort_values(["fold", "batch", "exp"]).to_csv(path, index=False)
    print(f"wrote new k-fold assignment: {path}")
    return assignment


class SprayFramesEmbed(Dataset):
    """Frames plus their conditioning scalars.

    physics_stats : optional {(batch, exp): (mean_width_mm, std_width_mm)}.
        When given, __getitem__ returns a THIRD element -- a (3,) tensor of
        [mean_width_mm, std_width_mm, d_mm] for that sample's own experiment --
        which is what sprayvae.physics needs to build the residual target and
        the fluctuation target. When omitted (the default) the return value is
        the (image, cond) pair it has always been, because the training loop
        and six other scripts depend on that signature.

    frames_dir : override for testing; defaults to the package's FRAMES_DIR.
    """

    def __init__(self, exp_list, nd, frames_dir=None, physics_stats=None):
        self.frames_dir = frames_dir or FRAMES_DIR
        self.physics_stats = physics_stats
        self.nd = nd.set_index(["batch", "exp"])
        # normalize conditioning scalars using stats from THIS split's experiments
        # (caller passes train stats to val via set_norm_stats, same as v1/v2)
        rows = self.nd.loc[list(exp_list)]
        self.cond_mean = rows[COND_COLS].values.mean(axis=0)
        self.cond_std = rows[COND_COLS].values.std(axis=0) + 1e-6

        # mmap_mode="r" hit WinError 8 ("not enough memory resources") on
        # Windows for some users -- a known mmap/virtual-address-space quirk,
        # not an actual RAM shortage. Dataset is small (42 files, ~8MB each,
        # ~340MB total), so just load fully into memory instead; avoids mmap
        # entirely and is simpler/more robust.
        self.items = []
        for (b, e) in sorted(exp_list):
            n = np.load(os.path.join(self.frames_dir, f"b{b}_n{e}.npy")).shape[0]
            self.items += [(b, e, fi) for fi in range(n)]
        self._frame_cache = {}

        # Build the aux rows up front, and fail loudly on a missing experiment.
        # Substituting a default width would train the residual head against a
        # fabricated target for that experiment and never say so.
        self._aux = None
        if physics_stats is not None:
            nd_i = nd.set_index(["batch", "exp"])
            rows = {}
            for (b, e) in sorted(exp_list):
                if (b, e) not in physics_stats:
                    raise KeyError(
                        f"no width statistics for experiment b{b}_n{e}; compute them with "
                        f"compute_physics_stats() over the SAME experiment list as this "
                        f"dataset, or the physics terms would use a fabricated target")
                mean_mm, std_mm = physics_stats[(b, e)]
                rows[(b, e)] = np.array(
                    [mean_mm, std_mm, float(nd_i.loc[(b, e)].d_mm)], dtype=np.float32)
            self._aux = rows

    def set_norm_stats(self, other):
        self.cond_mean, self.cond_std = other.cond_mean, other.cond_std

    def _frames(self, b, e):
        key = (b, e)
        if key not in self._frame_cache:
            self._frame_cache[key] = np.load(
                os.path.join(self.frames_dir, f"b{b}_n{e}.npy"))
        return self._frame_cache[key]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        b, e, fi = self.items[idx]
        im = np.asarray(self._frames(b, e)[fi], dtype=np.float32) / 255.0
        cond_raw = self.nd.loc[(b, e), COND_COLS].values.astype(np.float32)
        cond = (cond_raw - self.cond_mean) / self.cond_std
        im_t = torch.from_numpy(im[None])
        cond_t = torch.from_numpy(cond.astype(np.float32))
        if self._aux is None:
            return im_t, cond_t
        return im_t, cond_t, torch.from_numpy(self._aux[(b, e)])


def compute_physics_stats(exp_keys, frames_dir=None, cache_path=None, device="cpu", **kw):
    """Per-experiment mean and std of frame width, in mm.

    `mean` becomes the residual head's baseline (the head predicts departures
    from it); `std` becomes the fluctuation-matching target. Both are measured
    with sprayvae.physics.row_widths -- the SAME estimator the loss uses -- so
    its systematic bias cancels between prediction and target instead of being
    baked into the target. Measuring the target with the numpy Gaussian fit
    instead would mix two estimators and leave a constant offset the model
    would spend capacity chasing.

    Cached to CSV because it is a full pass over every frame (~450 MB), which
    is not something to repeat on every training run or Slurm task.
    """
    import pandas as pd_

    keys = [tuple(map(int, k)) for k in exp_keys]
    if cache_path and os.path.exists(cache_path):
        df = pd_.read_csv(cache_path)
        cached = {(int(r.batch), int(r.exp)): (float(r.mean_w_mm), float(r.std_w_mm))
                  for r in df.itertuples()}
        if all(k in cached for k in keys):
            return {k: cached[k] for k in keys}

    from .physics import experiment_mean_widths
    frames_dir = frames_dir or FRAMES_DIR
    frames = {k: np.load(os.path.join(frames_dir, f"b{k[0]}_n{k[1]}.npy")) for k in keys}
    stats = experiment_mean_widths(frames, device=device, **kw)

    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        pd_.DataFrame([{"batch": b, "exp": e, "mean_w_mm": m, "std_w_mm": s}
                       for (b, e), (m, s) in sorted(stats.items())]
                      ).to_csv(cache_path, index=False)
    return stats


def condition_domain(exp_keys, nd=None):
    """Min/max of the conditioning scalars over a set of experiments, in ln space.

    Returns (cond_min, cond_max), each a (3,) array ordered as COND_COLS.

    Exists so a legacy checkpoint's training domain can be RECOVERED rather than
    lost: those files never recorded the domain, but they do record which
    experiments they trained on, and those experiments' conditions are in
    nondim_full.csv. Without this, a migrated production checkpoint would still
    be unable to tell whether a request is an extrapolation.
    """
    vals = condition_points(exp_keys, nd)
    return vals.min(axis=0), vals.max(axis=0)


def condition_points(exp_keys, nd=None):
    """The conditioning vectors themselves, one row per experiment, in ln space.

    Returned in the order given, so row i belongs to exp_keys[i] and a nearest
    neighbour can be named ("b1 n45") rather than just indexed.

    condition_domain() reduces these to a box, and a box is a lossy summary: it
    admits combinations that were never run, and -- because Oh's floor comes
    from the d=0.4 experiments and its ceiling from the d=0.2 ones -- some that
    no ammonia state can produce. Keeping the points lets sprayvae.domain
    measure how far a request actually is from the data.
    """
    nd = load_nondim() if nd is None else nd
    idx = nd.set_index(["batch", "exp"])
    keys = [tuple(int(v) for v in k) for k in exp_keys]
    missing = [k for k in keys if k not in idx.index]
    if missing:
        raise KeyError(
            f"experiments {missing} are not in the nondimensional table, so the "
            f"training domain cannot be reconstructed for them")
    return idx.loc[keys, COND_COLS].values.astype(float)
