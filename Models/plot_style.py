"""
Shared matplotlib style for every figure-producing script under Models/
(cvae/ and widthcorrelation/). Import and call set_style() once at the top
of a script, before any plt.subplots()/plt.figure() call:

    from plot_style import set_style
    set_style()                  # paper default -- dense multi-panel figures
    set_style(scale=1.4)         # bigger text, for a figure with few panels
    set_style(preset="talk")     # single-panel presentation figure, size~22
                                  # (matches the old rc('font', size=22) setup)

Design note: real LaTeX rendering (text.usetex=True, Computer Modern Roman
serif) when a working LaTeX install is actually detected on the machine --
this is what makes it a true "paper font," not an approximation. This is
checked automatically (a real one-time test render, not just "is `latex`
on PATH", since dvipng/ghostscript also have to work) and cached, so the
SAME scripts stay safe to run on an HPC cluster without LaTeX -- they
silently fall back to matplotlib's built-in 'cm' (Computer Modern)
mathtext font instead, which is close but not identical, rather than
crashing. Set the environment variable PLOT_STYLE_FORCE_MATHTEXT=1 to force
the fallback even when LaTeX is available (useful for a quick render if
your local LaTeX install is ever slow/broken).

Each script that imports this needs a couple of sys.path lines first,
since these are run as standalone scripts (`python 04_validate_gaussian.py`
from inside Models/cvae/), not as a package -- see any updated script for
the exact 3-line pattern.
"""
import os
import re
import shutil
import sys

import matplotlib as mpl


def _latex_available() -> bool:
    """Real check, not just `shutil.which("latex")` -- also confirms dvipng/
    ghostscript work by actually rendering a throwaway figure, since a LaTeX
    executable can be on PATH while the rest of the toolchain usetex needs
    is missing or broken. Cached at module level so this only costs a
    render once per process, not once per set_style() call."""
    if os.environ.get("PLOT_STYLE_FORCE_MATHTEXT") == "1":
        return False
    if shutil.which("latex") is None:
        return False
    orig = dict(mpl.rcParams)
    try:
        import matplotlib.pyplot as _plt
        mpl.rcParams["text.usetex"] = True
        fig = _plt.figure()
        fig.text(0.5, 0.5, r"$Ja$")
        fig.canvas.draw()
        _plt.close(fig)
        return True
    except Exception:
        return False
    finally:
        mpl.rcParams.update(orig)


LATEX_AVAILABLE = _latex_available()
if not LATEX_AVAILABLE:
    print("plot_style: real LaTeX rendering not available on this machine "
          "(either no `latex` on PATH, or the toolchain is incomplete -- e.g. "
          "missing dvipng/ghostscript or a LaTeX package) -- falling back to "
          "matplotlib's built-in Computer Modern mathtext font. If you expect "
          "real LaTeX here, check your install (on Windows/MiKTeX: open the "
          "MiKTeX Console and make sure 'install packages on the fly' is on, "
          "or `miktex packages install dvipng`).")

# colorblind-safe qualitative palette (Okabe-Ito), used consistently via
# axes.prop_cycle instead of each script picking its own tab:red/tab:blue
# ad hoc -- also exposed directly for scripts that need explicit colors
# (e.g. real vs. generated curves, baseline vs. model bars).
PALETTE = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # green
    "#CC79A7",  # pink
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#000000",  # black
]

DPI = 300  # raster content (imshow panels) inside the vector PDFs; see save_figure()


def tex_safe(s: str) -> str:
    """Escape LaTeX-special characters in a string that's going into a plot
    title/label as plain (non-math) text -- e.g. a run_name like
    'cvae_final3_prod' or 'cvae_sweep_ld5_fb0p02'. Every script in this repo
    embeds strings like that directly in titles/suptitles, and under real
    text.usetex=True a bare "_" (or #, %, &, {, }, ~, ^) outside math mode is
    a LaTeX syntax error, not a literal character -- this crashes the whole
    figure, not just the string, the moment usetex is actually active
    (invisible when testing with the mathtext fallback, which treats plain
    text literally -- exactly why this went unnoticed until real LaTeX was
    confirmed working). Safe/no-op when usetex is off."""
    if not mpl.rcParams.get("text.usetex", False):
        return s
    for ch, esc in [("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"),
                    ("&", r"\&"), ("#", r"\#"), ("{", r"\{"), ("}", r"\}"),
                    ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(ch, esc)
    return s


def set_style(scale: float = 1.0, preset: str = "paper") -> None:
    """
    preset: "paper" (base sizes tuned for multi-panel figures with several
            subplots -- most figures in this repo) or "talk" (matches the
            old single-panel presentation setup, base font size ~22).
    scale:  multiplies every font size on top of the preset, e.g.
            set_style(scale=1.3) for a figure with fewer panels than usual.
    """
    base = 22 if preset == "talk" else 11

    def s(mult):
        return round(base * mult * scale, 1)

    if LATEX_AVAILABLE:
        font_block = {
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
            "text.usetex": True,
        }
    else:
        font_block = {
            "font.family": "serif",
            "font.serif": ["CMU Serif", "Computer Modern Roman", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",             # real Computer Modern glyphs in $...$, no LaTeX needed
            "axes.formatter.use_mathtext": True,  # tick-label exponents also use cm, not the body font
            "text.usetex": False,
        }

    mpl.rcParams.update({
        **font_block,
        "font.size": s(1.0),
        "axes.titlesize": s(1.15),
        "axes.labelsize": s(1.05),
        "xtick.labelsize": s(0.9),
        "ytick.labelsize": s(0.9),
        "legend.fontsize": s(0.85),
        "legend.title_fontsize": s(0.9),
        "figure.titlesize": s(1.3),

        "axes.linewidth": 1.0,
        "lines.linewidth": 1.8,
        "lines.markersize": 6,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,

        "savefig.dpi": DPI,
        "figure.dpi": 100,                     # on-screen/preview only; savefig.dpi controls the file
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,

        "axes.prop_cycle": mpl.cycler(color=PALETTE),
    })


def _plain_text(s: str) -> str:
    """Best-effort LaTeX/mathtext -> plain text, for PDF metadata (which a PDF
    viewer shows verbatim, so '$Ja=21$' or 'cvae\\_final3' would read badly)."""
    s = s.replace("\\_", "_").replace("\\%", "%").replace("\\&", "&")
    s = s.replace("\\pm", "+/-").replace("\\rightarrow", "->").replace("\\propto", "~")
    s = re.sub(r"\\(?:mathrm|text|textbf|mathbf|mathit)\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\[a-zA-Z]+", "", s)
    s = s.replace("$", "").replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", s).strip()


def save_figure(fig, path, title=None, **kwargs):
    """Save `fig` as a 300-DPI PDF with its title moved into the PDF metadata.

    Every figure-producing script under Models/ saves through this, so paper
    figures come out ready to \\includegraphics without per-figure cleanup:

    - The extension is forced to .pdf (whatever `path` says), and dpi to DPI.
      Lines and text stay vector; only raster content such as imshow panels
      is rasterised, at 300 DPI.
    - The figure title is taken OFF the figure -- the caption carries it in a
      paper -- and written into the PDF's Title metadata instead, so the
      description a script used to print on the plot is not lost: it shows in
      any PDF viewer's document properties (and `pdfinfo file.pdf`). "Title"
      here means the suptitle, plus the axes title when the figure has only
      one axes. Per-panel titles of multi-panel figures (e.g. "Ja = 21" over
      each frame of a sweep) are panel labels, not figure titles, and stay.
    - `title=` adds an explicit description in front of whatever was found.
    - Subject records the output name and Creator the script that made it.

    The figure is modified in place (titles hidden), so call this last.
    Returns the path actually written.
    """
    root, _ = os.path.splitext(os.fspath(path))
    out = root + ".pdf"
    kwargs.pop("dpi", None)
    kwargs.pop("format", None)

    found = []
    sup = getattr(fig, "_suptitle", None)
    if sup is not None and sup.get_visible() and sup.get_text().strip():
        found.append(sup.get_text())
        sup.set_visible(False)
    axes = [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]
    if len(axes) == 1:
        for loc in ("left", "center", "right"):
            t = axes[0].get_title(loc=loc)
            if t.strip():
                found.append(t)
                axes[0].set_title("", loc=loc)
    if title:
        found.insert(0, title)

    name = os.path.basename(root)
    meta = {
        "Title": _plain_text(" | ".join(found)) or name,
        "Subject": name,
        "Creator": os.path.basename(sys.argv[0]) or "plot_style.save_figure",
    }
    fig.savefig(out, dpi=DPI, format="pdf", metadata=meta, **kwargs)
    return out
