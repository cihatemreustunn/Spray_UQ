"""The inference surface: ask a trained model a question in one call.

    from sprayvae import load_model
    out = load_model("cvae_final3_prod").predict(ja=56.8, oh=0.00315, d_mm=0.20, n=12)
    out.images         # (12, 128, 128)
    out.width_mean_mm  # (128,) width profile, measured the way the paper does
    out.extrapolating  # False -- this condition is inside the training domain

    # or, in the units the rig is actually set in:
    out = load_model("cvae_final3_prod").predict_from_conditions(
        T_K=261.4, Pamb_MPa=0.10, d_mm=0.20, n=12)

Everything downstream of a trained model -- a REST handler, a notebook, a
co-author's script -- is then a thin shell over one tested function, instead of
forty lines of checkpoint loading and condition normalisation re-derived (and
subtly re-broken) in each place.

THE DOMAIN CHECK IS THE POINT
-----------------------------
The plumbing is easy. What matters is that the model answers just as
confidently outside its training range as inside it. The validation results show a
diameter sweep from 0.2 to 0.4 mm and labels it "an honest
extrapolation/exploration panel, not a validated result" -- no experiment was
ever run between those diameters. A deployed model that does not say so is the
most likely way this work gets misused, so every prediction is checked against
the recorded training domain, the result carries the verdict (a warning is lost
the moment output is written to a file), and `strict_domain=True` refuses
outright.
"""
import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import torch

from .checkpoint import load_checkpoint
from .paths import CHECKPOINTS_DIR
from .width import fit_image_profile

COND_NAMES = ("Ja", "Oh", "d")

#: gap_ratio above this means the request is further from every training
#: condition than the loneliest training condition is from its own nearest
#: neighbour -- i.e. no training point ever stood in for a hole this wide.
#: Measured from the data rather than chosen; see sprayvae.domain.
DOMAIN_GAP_LIMIT = 1.0


@dataclass
class Prediction:
    """Generated sprays for one condition, with everything a caller needs."""
    images: np.ndarray            # (n, 128, 128) float32 in [0, 1]
    z_mm: np.ndarray              # (128,) distance from the nozzle, increasing
    width_mm: np.ndarray          # (n, 128) per-sample width profile
    width_mean_mm: np.ndarray     # (128,) mean across samples
    width_std_mm: np.ndarray      # (128,) spread across samples
    pixel_std: np.ndarray         # (128, 128) per-pixel spread
    conditions: dict
    run_name: str
    extrapolating: bool = False
    out_of_domain: list = field(default_factory=list)
    domain_checked: bool = True
    # (T_K, Pamb_MPa, superheat, We, ...) when the caller asked in physical
    # units; None when they asked in (Ja, Oh, d) -- the nondimensional entry
    # point genuinely does not know Pamb, and guessing one would be worse
    # than saying so.
    physical: dict = None
    # Distance to the nearest training condition, in training-spread units, and
    # that distance read against the training set's own spacing. None when the
    # checkpoint predates cond_points (schema v1 and legacy) -- unknown, which
    # is not the same as fine.
    domain_distance: float = None
    gap_ratio: float = None
    nearest_experiment: tuple = None

    @property
    def n_samples(self):
        return int(self.images.shape[0])

    def __repr__(self):
        c = self.conditions
        flag = ""
        if not self.domain_checked:
            flag = "  [domain unchecked]"
        elif self.extrapolating:
            flag = f"  [EXTRAPOLATING: {', '.join(self.out_of_domain)}]"
        if self.gap_ratio is not None:
            flag += f"  gap={self.gap_ratio:.2f}"
        # catch_warnings, not errstate: numpy's "Mean of empty slice" is a
        # RuntimeWarning raised by nanmean, which errstate does not cover, and a
        # __repr__ that emits warnings pollutes every log line that prints one.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            w = np.nanmean(self.width_mean_mm)
        phys = ""
        if self.physical is not None:
            phys = (f" (T={self.physical['T_K']:.1f}K "
                    f"Pamb={self.physical['Pamb_MPa']:g}MPa)")
        return (f"<Prediction {self.run_name} Ja={c['ja']:g} Oh={c['oh']:g} "
                f"d={c['d_mm']:g}mm{phys} n={self.n_samples} meanW={w:.3f}mm{flag}>")


class SprayModel:
    """A trained conditional VAE, ready to answer questions."""

    def __init__(self, checkpoint, device="cpu"):
        self._ck = checkpoint
        self.device = device
        self.model = checkpoint.build_model(device)
        self.model.eval()
        self.cond_mean = np.asarray(checkpoint.cond_mean, dtype=np.float64)
        self.cond_std = np.asarray(checkpoint.cond_std, dtype=np.float64)
        self.cond_points = (None if checkpoint.cond_points is None
                            else np.asarray(checkpoint.cond_points, dtype=np.float64))
        self.train_exps = list(checkpoint.train_exps or [])

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        return cls(load_checkpoint(path, device=device), device=device)

    @property
    def run_name(self):
        return self._ck.meta.run_name

    @property
    def config(self):
        return self._ck.config

    @property
    def meta(self):
        return self._ck.meta

    @property
    def domain(self):
        """(min, max) per condition in ln space, or None if not recorded.

        A necessary check, not a sufficient one -- see SprayModel._check_distance
        and sprayvae.domain for why the points matter more than their box.
        """
        if self._ck.cond_min is None or self._ck.cond_max is None:
            return None
        return np.asarray(self._ck.cond_min), np.asarray(self._ck.cond_max)

    def __repr__(self):
        d = "recorded" if self.domain is not None else "NOT recorded"
        return (f"<SprayModel {self.run_name} latent_dim={self.config.latent_dim} "
                f"epoch={self.meta.epoch} mode={self.meta.mode} domain={d}>")

    # ------------------------------------------------------------------

    def _check_distance(self, raw, strict):
        """How far the request is from anything actually measured.

        The box check below asks whether a request is out of bounds. This asks
        the more useful question -- how far from the data it is -- and it fires
        on conditions the box waves through: the 56 training points do not fill
        their own bounding box, so "inside" is necessary, not sufficient.
        """
        if self.cond_points is None or len(self.cond_points) < 2:
            return None, None, None
        from .domain import domain_report
        r = domain_report(raw, self.cond_points)
        ratio = r["gap_ratio"]
        exp = None
        if r["nearest_index"] < len(self.train_exps):
            exp = tuple(self.train_exps[r["nearest_index"]])
        if ratio is not None and ratio > DOMAIN_GAP_LIMIT:
            msg = (f"condition is {ratio:.1f}x further from {self.run_name}'s "
                   f"training conditions than the widest gap within them "
                   f"(nearest experiment: "
                   + (f"b{exp[0]} n{exp[1]}" if exp else f"index {r['nearest_index']}")
                   + f", at {r['distance']:.2f} training-spread units). No training "
                     f"point ever stood in for a hole this wide, so the answer is "
                     f"an extrapolation even if it is inside the recorded box.")
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, UserWarning, stacklevel=3)
        return r["distance"], ratio, exp

    def _check_domain(self, raw, strict):
        """raw: (3,) in ln space. Returns (extrapolating, names, checked)."""
        dom = self.domain
        if dom is None:
            warnings.warn(
                f"{self.run_name} has no recorded training domain, so this prediction "
                f"cannot be checked for extrapolation. Legacy checkpoints predate the "
                f"field; migrate and retrain, or check the condition against "
                f"nondim_full.csv yourself before trusting the result.",
                UserWarning, stacklevel=3)
            return False, [], False

        lo, hi = dom
        bad = [COND_NAMES[i] for i in range(len(raw)) if raw[i] < lo[i] or raw[i] > hi[i]]
        if bad:
            detail = ", ".join(
                f"{COND_NAMES[i]}={np.exp(raw[i]):.4g} outside "
                f"[{np.exp(lo[i]):.4g}, {np.exp(hi[i]):.4g}]"
                for i in range(len(raw)) if COND_NAMES[i] in bad)
            msg = (f"condition is outside {self.run_name}'s training domain: {detail}. "
                   f"The model will still answer, and its answer is an extrapolation, "
                   f"which has not been validated against measurements.")
            if strict:
                raise ValueError(msg)
            warnings.warn(msg, UserWarning, stacklevel=3)
        return bool(bad), bad, True

    def predict(self, ja, oh, d_mm, n=12, seed=None, strict_domain=False):
        """Generate `n` sprays at one physical condition.

        ja, oh, d_mm are PHYSICAL values (not logs, not normalised).
        """
        for name, v in (("ja", ja), ("oh", oh), ("d_mm", d_mm)):
            if not np.isfinite(v) or v <= 0:
                raise ValueError(
                    f"{name}={v!r} must be positive and finite: the model is conditioned "
                    f"on ln({name}), so a non-positive value has no representation.")
        n = int(n)
        if n < 1:
            raise ValueError(f"n={n} must be at least 1")

        raw = np.array([np.log(ja), np.log(oh), np.log(d_mm)], dtype=np.float64)
        extrapolating, bad, checked = self._check_domain(raw, strict_domain)
        distance, gap_ratio, nearest_exp = self._check_distance(raw, strict_domain)

        cond_n = ((raw - self.cond_mean) / self.cond_std).astype(np.float32)
        cond = torch.from_numpy(cond_n)[None].repeat(n, 1).to(self.device)
        # CPU generator so a given seed gives the same z on CPU and GPU
        g = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        z = torch.randn(n, self.config.latent_dim, generator=g)
        with torch.no_grad():
            imgs = self.model.decode(z.to(self.device), cond).cpu().numpy()[:, 0]
        imgs = imgs.astype(np.float32)

        profiles = np.stack([fit_image_profile(im.astype(np.float64))[1] for im in imgs])
        z_mm = fit_image_profile(imgs[0].astype(np.float64))[0]
        order = np.argsort(z_mm)              # report nozzle-first, z increasing
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN rows are expected
            w_mean = np.nanmean(profiles, axis=0)
            w_std = np.nanstd(profiles, axis=0)

        return Prediction(
            images=imgs, z_mm=z_mm[order], width_mm=profiles[:, order],
            width_mean_mm=w_mean[order], width_std_mm=w_std[order],
            pixel_std=imgs.std(axis=0), run_name=self.run_name,
            conditions={"ja": float(ja), "oh": float(oh), "d_mm": float(d_mm)},
            extrapolating=extrapolating, out_of_domain=bad, domain_checked=checked,
            domain_distance=distance, gap_ratio=gap_ratio,
            nearest_experiment=nearest_exp)

    def predict_from_conditions(self, T_K, Pamb_MPa, d_mm, mdot_g_min=None, **kw):
        """Generate sprays for a condition stated the way the rig is set.

        A pure change of variables onto predict(), not a second code path: the
        conversion is sprayvae.conditions.to_nondimensional, pinned against the
        table the model was trained on, and everything after it -- domain check
        included -- is the same code. Ja_PZ and Oh depend only on (T, Pamb) and
        (T, d), so mdot is recorded but cannot move the prediction.

        Refusing a subcooled condition here rather than in predict() is
        deliberate: "Pamb=0.30 MPa is above the saturation pressure at 261 K, so
        the jet is not superheated" is actionable, and "ja=-12.4 must be
        positive" -- what predict() would say two frames later -- is not.
        """
        from .conditions import to_nondimensional
        c = to_nondimensional(T_K=T_K, Pamb_MPa=Pamb_MPa, d_mm=d_mm,
                              mdot_g_min=mdot_g_min)
        if not c["is_superheated"]:
            raise ValueError(
                f"T={c['T_K']:.2f} K at Pamb={c['Pamb_MPa']:g} MPa gives a "
                f"superheat of {c['Superheat_K']:+.2f} K, so the jet is not "
                f"flash-boiling and Ja_PZ={c['Ja_PZ']:.3g} is negative. The model "
                f"is conditioned on ln(Ja), which does not exist here -- raise T "
                f"above Tsat({c['Pamb_MPa']:g} MPa) or lower Pamb.")
        out = self.predict(ja=c["Ja_PZ"], oh=c["Oh"], d_mm=d_mm, **kw)
        out.physical = {k: c[k] for k in
                        ("T_K", "Pamb_MPa", "d_mm", "mdot_g_min", "Superheat_K",
                         "Rp", "v_m_s", "We", "Re", "DR")}
        return out

    def predict_many(self, conditions, n=12, seed=None, strict_domain=False):
        """One Prediction per condition dict. Seeds are offset per condition so
        two different conditions do not share the same latent draw."""
        return [self.predict(n=n, strict_domain=strict_domain,
                              seed=None if seed is None else int(seed) + i, **c)
                for i, c in enumerate(conditions)]


def load_model(run_name, device="cpu"):
    """Load a trained model by run name from the checkpoints directory.

    The path is built from THIS module's CHECKPOINTS_DIR rather than
    paths.checkpoint_file(), so that the directory it searches and the
    directory it lists in an error are always the same one. They were not:
    resolving through paths while listing from here produced
    "no checkpoint for run 'run' ... Available: run".
    """
    base = CHECKPOINTS_DIR
    path = os.path.join(base, run_name, "last.pt")
    if not os.path.exists(path):
        available = (sorted(d for d in os.listdir(base)
                            if os.path.exists(os.path.join(base, d, "last.pt")))
                     if os.path.isdir(base) else [])
        raise FileNotFoundError(
            f"no checkpoint for run {run_name!r} at {path}. "
            + (f"Available: {', '.join(available)}" if available
               else f"No checkpoints found under {base}."))
    return SprayModel.from_checkpoint(path, device=device)
