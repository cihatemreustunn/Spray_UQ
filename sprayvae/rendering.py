"""Render a Prediction as a preview figure.

Extracted from __main__.py's `_write_png` so the CLI's `--png` flag and the
web UI (sprayvae/web.py) draw exactly the same figure from exactly the same
Prediction, instead of two hand-copied versions that can drift apart.

matplotlib is imported lazily, inside render_preview_figure, so importing
this module (or sprayvae.web) does not require matplotlib until a figure is
actually requested -- the same lazy-optional pattern __main__.py already
used for the CLI's --png flag.
"""
import io


def render_preview_figure(out):
    """out: a sprayvae.inference.Prediction. Returns a matplotlib Figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(out.n_samples, 6)
    fig, axes = plt.subplots(1, n + 1, figsize=(2.0 * (n + 1), 2.6))
    for i in range(n):
        axes[i].imshow(out.images[i], cmap="gray", vmin=0, vmax=1)
        axes[i].set_title(f"sample {i}", fontsize=9)
        axes[i].axis("off")
    ax = axes[-1]
    ax.plot(out.width_mean_mm, out.z_mm, lw=1.5)
    ax.fill_betweenx(out.z_mm, out.width_mean_mm - out.width_std_mm,
                      out.width_mean_mm + out.width_std_mm, alpha=0.3)
    ax.set_xlabel("W [mm]", fontsize=8)
    ax.set_ylabel("z [mm]", fontsize=8)
    ax.set_title("width", fontsize=9)
    c = out.conditions
    fig.suptitle(f"{out.run_name}   Ja={c['ja']:g}  Oh={c['oh']:g}  d={c['d_mm']:g} mm"
                 + ("   [EXTRAPOLATING]" if out.extrapolating else ""), fontsize=10)
    fig.tight_layout()
    return fig


def figure_to_png_bytes(fig, dpi=130):
    """A saved-to-disk PNG's bytes, without touching the filesystem -- for
    embedding in an HTML response or streaming back as a download."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    return buf.getvalue()
