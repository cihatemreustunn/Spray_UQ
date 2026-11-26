"""
cvae step 10: the flagship qualitative figure for the paper. Run
LOCALLY (needs PyTorch). Uses the --no_holdout "production" model (trained
on all 42 experiments) for best visual fidelity -- this figure is about
showing what the model does, not about held-out accuracy (that's the
k-fold numbers from steps 04/09).

Panel A -- gallery: real avg frame | one generated sample | pixel-wise std
across k generated samples (uncertainty map), across the full condition
range (thin non-flashing jet -> transitional -> wide flashing cone). 3
columns instead of showing several near-identical generated samples side
by side -- the std map both compresses that redundancy AND adds
information the old layout didn't have (where the model is uncertain),
rather than just cutting panels for its own sake.

Panel B -- Ja sweep (within flashing, d fixed): continuously vary Ja at
fixed d=0.3mm, Oh at its typical value, and see whether the generated
width modulates smoothly with Ja or stays flat. Directly visualizes the
PCA finding that Ja barely correlates with the latent code -- if the
sweep looks flat, that's the same result made visible rather than left as
a correlation coefficient.

Panels B2 and C -- sweeps in the rig's own variables (T, Pamb, d) rather
than in a dimensionless group held artificially still. Ja and Oh are not
independent knobs: Oh = mu/sqrt(rho*sigma*d) is a fluid PROPERTY, a
one-to-one relabelling of the liquid temperature at fixed d and a d^-1/2
factor across d. In this dataset that makes ln Oh 94% between-diameter
variance (corr(ln Oh, ln d) = -0.97; empirical slope -0.475 against a
theoretical -0.5), so the obvious one-group-at-a-time sweeps are either
weak or impossible -- Oh alone at fixed d spans only +/-5%, and d alone at
fixed Oh asks, at d=0.2mm, for an Oh below anything ammonia reaches at that
nozzle over T in [230, 320] K. Both panels are therefore specified as
(T, Pamb, d) and the conditioning vector is computed from them, so every
frame corresponds to a state that exists:

  Panel B2 -- ambient-pressure sweep (T and d fixed): Ja alone moves and Oh
  is EXACTLY constant. The only sweep in which a single dimensionless group
  varies, and it is a knob the rig has.

  Panel C -- diameter sweep (T and Pamb fixed): Ja is constant and Oh
  follows d^-1/2, as it must. This is the panel that shows the
  flashing -> non-flashing transition, which the Stage 1 correlation --
  fitted on flashing experiments only -- cannot represent at all. The 0.25
  and 0.35mm nozzles do not exist in the data, so read the per-panel gap
  ratios rather than treating the middle as validated.

Every panel carries its distance from the training set (sprayvae.domain):
gap ratio > 1 means further from any training condition than the loneliest
training condition is from its own neighbour.

Usage: python 10_gallery_and_sweep.py --run_name cvae_final3_prod
Outputs (output/): step10_gallery.pdf, step10_ja_sweep.pdf,
                   step10_pamb_sweep.pdf, step10_d_sweep.pdf
"""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
FRAMES_DIR = os.path.join(HERE, "frames_z15mm")
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)

# repo root on sys.path so `sprayvae` imports regardless of where this script
# was launched from (not needed after `pip install -e .`).
import sys as _sys  # noqa: E402
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in _sys.path:
    _sys.path.insert(0, _REPO)
import sprayvae as cvae_mod
from sprayvae import load_checkpoint  # noqa: E402  # noqa: E402  (drop-in for the old importlib module object)


def load_model(run_name, device):
    ckpt_path = os.path.join(HERE, "checkpoints", run_name, "last.pt")
    ck = load_checkpoint(ckpt_path, device=device)
    model = ck.build_model(device)
    model.eval()
    print(f"loaded {ckpt_path}, epoch {ck.meta.epoch}, latent_dim={model.latent_dim}, "
          f"held-out at train time: {ck.meta.n_val_experiments} experiments")
    return model, ck.cond_mean, ck.cond_std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_name", type=str, default="cvae_production_ld4")
    ap.add_argument("--k", type=int, default=12,
                     help="number of generated samples per gallery condition, used to compute the "
                          "std-across-samples uncertainty map (only 1 representative sample and the "
                          "aggregate std map are actually displayed, not all k individually).")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, cond_mean, cond_std = load_model(args.run_name, device)
    nd = cvae_mod.load_nondim().set_index(["batch", "exp"])

    def generate(cond_raw, k, seed=None):
        cond_n = ((cond_raw - cond_mean) / cond_std).astype(np.float32)
        cond_t = torch.from_numpy(cond_n[None]).to(device).repeat(k, 1)
        g = torch.Generator(device=device)
        if seed is not None:
            g.manual_seed(seed)
        z = torch.randn(k, model.latent_dim, device=device, generator=g if seed is not None else None)
        with torch.no_grad():
            xh = model.decode(z, cond_t)
        return xh.cpu().numpy()[:, 0]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
    from plot_style import set_style, tex_safe, save_figure
    # Paper figures are shrunk to column/text width in LaTeX (the gallery to
    # ~0.4x), so text is set large here to land at ~8 pt in print.
    FONT_SCALE = 1.6
    set_style(scale=FONT_SCALE)
    run_name_safe = tex_safe(args.run_name)

    # ---------------- Panel A: gallery across the condition range ----------------
    # 3 rows (one representative condition per diameter group -- thin
    # non-flashing jet -> transitional -> wide flashing cone) x 3 columns
    # (real | one sample | std-across-k-samples uncertainty map). Each row
    # gets a brief (a)/(b)/(c) tag with just Ja/Oh/d -- no per-row column
    # labels or figure suptitle, kept minimal for a paper figure. The
    # colorbar uses its own dedicated axis (not ax=axes[:,2]) so the third
    # column's panels stay the same size as columns 1-2 instead of being
    # squeezed to make room for it.
    nd_r = nd.reset_index()
    picks = []
    for d, g in nd_r.groupby("d_mm"):
        med_ja = g.Ja_PZ.median()
        picks.append(g.iloc[(g.Ja_PZ - med_ja).abs().to_numpy().argmin()])  # closest-to-median-Ja per diameter
    fig, axes = plt.subplots(len(picks), 3, figsize=(6.6, 2.3 * len(picks)))
    std_im = None
    row_tags = []
    for row_i, r in enumerate(picks):
        b, e = int(r.batch), int(r.exp)
        cond_raw = r[cvae_mod.COND_COLS].values.astype(np.float32)
        avg = np.load(os.path.join(FRAMES_DIR, f"b{b}_n{e}.npy")).astype(np.float32).mean(axis=0) / 255.0
        samples = generate(cond_raw, args.k, seed=row_i)
        sample_std = samples.std(axis=0)
        letter = chr(97 + row_i)  # (a), (b), (c)
        row_tags.append(f"({letter})\n$Ja={r.Ja_PZ:.0f}$\n$Oh={r.Oh:.4f}$\n$d={r.d_mm}$mm")
        axes[row_i, 0].imshow(avg, cmap="gray")
        axes[row_i, 1].imshow(samples[0], cmap="gray")
        std_im = axes[row_i, 2].imshow(sample_std, cmap="magma")
        for ax in axes[row_i]:
            ax.axis("off")
    # column headers (once, above row 0) and row tags (once per row, in the
    # left margin) live in separate bands so they don't compete for space --
    # earlier version put both above row 0's axes and they overlapped.
    fig.tight_layout(rect=(0.10, 0.0, 0.88, 0.94))
    # two-line headers: on one line they overlap at paper font size
    for col, label in enumerate(["Ground\ntruth", "Generated\nsample", f"std across\n$k={args.k}$"]):
        pos = axes[0, col].get_position()
        fig.text((pos.x0 + pos.x1) / 2, pos.y1 + 0.015, label, ha="center", va="bottom",
                 multialignment="center", linespacing=1.2)
    for row_i, tag in enumerate(row_tags):
        pos = axes[row_i, 0].get_position()
        fig.text(pos.x0 - 0.02, (pos.y0 + pos.y1) / 2, tag, ha="right", va="center", linespacing=1.4)
    if std_im is not None:
        pos_top, pos_bot = axes[0, 2].get_position(), axes[-1, 2].get_position()
        cax = fig.add_axes((pos_top.x1 + 0.02, pos_bot.y0, 0.02, pos_top.y1 - pos_bot.y0))
        fig.colorbar(std_im, cax=cax, label="Generated pixel std")
    save_figure(fig, os.path.join(OUT, "step10_gallery.pdf"))
    print("saved step10_gallery.pdf")

    # ---------------- Panel B: Ja sweep, fixed d=0.3mm, fixed Oh ----------------
    flash03 = nd_r[(nd_r.d_mm == 0.3) & (nd_r.excluded == 0)]
    oh_fixed = flash03.Oh.median()
    ja_lo, ja_hi = flash03.Ja_PZ.min(), flash03.Ja_PZ.max()
    ja_values = np.linspace(ja_lo, ja_hi, 5)
    fig, axes = plt.subplots(1, len(ja_values), figsize=(2.2 * len(ja_values), 2.5))
    for i, ja in enumerate(ja_values):
        cond_raw = np.array([np.log(ja), np.log(oh_fixed), np.log(0.3)], dtype=np.float32)
        sample = generate(cond_raw, 1, seed=0)[0]
        axes[i].imshow(sample, cmap="gray")
        axes[i].set_title(f"$Ja={ja:.0f}$")
        axes[i].axis("off")
    fig.suptitle(f"Ja sweep, $d=0.3$mm fixed ($Oh={oh_fixed:.4f}$) -- within flashing regime [{run_name_safe}]")
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step10_ja_sweep.pdf"))
    print("saved step10_ja_sweep.pdf")

    # ---------------- Panels B2 and C: sweeps in (T, Pamb, d) ----------------
    # Specified in what the rig is actually set to, then converted, rather than
    # in a dimensionless group held still while its partner is dragged off the
    # property curve. See the module docstring for why: Oh is 94%
    # between-diameter variance here, so "vary Oh at fixed d" is a +/-5%
    # excursion and "vary d at fixed Oh" is, at d=0.2mm, physically unreachable.
    try:
        from sprayvae.conditions import ambient_pressure_from_ja, to_nondimensional
        from sprayvae.domain import domain_report
    except ImportError as exc:
        print(f"skipping the Pamb and d sweeps: both are specified in physical "
              f"units and need CoolProp for the conversion ({exc})")
        return

    # Domain reference: EVERY measured condition, not the excluded==0 subset.
    # `excluded` marks the 12 non-flashing d=0.4mm runs, which the width
    # correlation drops but the CVAE is trained on -- and domain.py's yardstick
    # (median gap 0.044, widest 1.237) is quoted for the full set, so scoring
    # against a subset would compare a distance with a spacing measured
    # somewhere else.
    train_pts = nd_r[cvae_mod.COND_COLS].values.astype(float)

    def phys_panel(ax, T_K, Pamb_MPa, d_mm, headline):
        """One sweep frame, generated from a physical state rather than a
        hand-picked (Ja, Oh) pair. Returns the (Ja, Oh) it worked out to."""
        q = to_nondimensional(T_K=T_K, Pamb_MPa=Pamb_MPa, d_mm=d_mm)
        ja, oh = float(q["Ja_PZ"]), float(q["Oh"])
        cond_raw = np.array([np.log(ja), np.log(oh), np.log(d_mm)], dtype=np.float32)
        ax.imshow(generate(cond_raw, 1, seed=0)[0], cmap="gray")
        title = f"{headline}\n$Ja={ja:.0f}$, $Oh={oh:.5f}$"
        gap = domain_report(cond_raw.astype(float), train_pts)["gap_ratio"]
        if gap is not None:
            title += f"\ngap ratio {gap:.2f}"
        ax.set_title(title, fontsize=8 * FONT_SCALE)
        ax.axis("off")
        return ja, oh

    T0 = float(flash03.T_K.median())
    P0 = float(flash03.Pamb_MPa.median())

    # --- Panel B2: ambient-pressure sweep, T and d fixed -> Ja alone moves ---
    # The top of the range is where Ja would drop below the lowest Ja this
    # nozzle was ever run at, solved for exactly, NOT the largest Pamb in the
    # table: that maximum belongs to warmer runs, and reusing it at this
    # temperature walks off the bottom of the Ja range (gap ratio > 2).
    p_lo = float(flash03.Pamb_MPa.min())
    p_hi = float(ambient_pressure_from_ja(float(flash03.Ja_PZ.min()), T0))
    p_values = np.linspace(p_lo, p_hi, 5)
    fig, axes = plt.subplots(1, len(p_values), figsize=(2.2 * len(p_values), 3.0))
    for ax, P in zip(axes, p_values):
        _, oh_const = phys_panel(ax, T0, P, 0.3, f"$P_{{amb}}={P:.3f}$MPa")
    fig.suptitle(f"Ambient-pressure sweep at $T={T0:.1f}$K, $d=0.3$mm: $Ja$ alone varies, "
                 f"$Oh={oh_const:.5f}$ exactly constant\n"
                 f"the only sweep in which one dimensionless group moves on its own -- "
                 f"and it is a knob the rig has [{run_name_safe}]")
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step10_pamb_sweep.pdf"))
    print("saved step10_pamb_sweep.pdf")

    # --- Panel C: diameter sweep, T and Pamb fixed -> Ja constant, Oh ~ d^-1/2 ---
    # The earlier version of this panel held Oh fixed at the 0.3mm value while
    # moving d, which is not a temperature change -- it is no state at all at
    # the small end (no T in [230, 320] K gives the 0.3mm Oh at d=0.2mm). Here
    # Oh is whatever the property curve says at each nozzle, so the panel shows
    # the diameter response the model actually has, coupling included.
    d_values = np.linspace(0.2, 0.4, 5)
    fig, axes = plt.subplots(1, len(d_values), figsize=(2.2 * len(d_values), 3.0))
    ja_const, ohs = None, []
    for ax, d in zip(axes, d_values):
        ja_const, oh = phys_panel(ax, T0, P0, d, f"$d={d:.2f}$mm")
        ohs.append(oh)
    fig.suptitle(f"Diameter sweep at $T={T0:.1f}$K, $Pamb={P0:.2f}$MPa: $Ja={ja_const:.0f}$ constant, "
                 f"$Oh$ follows $d^{{-1/2}}$ (${ohs[0]:.5f} \\rightarrow {ohs[-1]:.5f}$)\n"
                 f"crosses the flashing/non-flashing boundary; 0.25 and 0.35mm are "
                 f"interpolation, not data -- read the gap ratios [{run_name_safe}]")
    fig.tight_layout()
    save_figure(fig, os.path.join(OUT, "step10_d_sweep.pdf"))
    print("saved step10_d_sweep.pdf")


if __name__ == "__main__":
    main()
