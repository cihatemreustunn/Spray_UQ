"""Rendering a Prediction as a preview figure/PNG.

Written BEFORE the implementation. Extracted from __main__.py's `_write_png`
so the CLI's `--png` flag and the new web UI draw the exact same figure
instead of two copies that can drift -- see sprayvae/rendering.py.
"""
import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")

from sprayvae.inference import Prediction  # noqa: E402


def _prediction(n=3, extrapolating=False):
    rng = np.random.default_rng(0)
    imgs = rng.random((n, 128, 128)).astype(np.float32)
    w = rng.random((n, 128)).astype(np.float64) * 2 + 1
    return Prediction(
        images=imgs, z_mm=np.linspace(0.0, 25.0, 128), width_mm=w,
        width_mean_mm=w.mean(axis=0), width_std_mm=w.std(axis=0),
        pixel_std=imgs.std(axis=0), run_name="testrun",
        conditions={"ja": 60.0, "oh": 0.008, "d_mm": 0.3},
        extrapolating=extrapolating, out_of_domain=["Ja"] if extrapolating else [],
    )


def test_figure_has_one_panel_per_sample_plus_a_width_panel():
    from sprayvae.rendering import render_preview_figure
    fig = render_preview_figure(_prediction(n=4))
    assert len(fig.axes) == 5


def test_figure_caps_sample_panels_at_six():
    """_cmd_predict's old inline version capped at 6 so a n=64 request does not
    produce an unreadable 65-panel figure."""
    from sprayvae.rendering import render_preview_figure
    fig = render_preview_figure(_prediction(n=12))
    assert len(fig.axes) == 7


def test_figure_title_names_the_run_and_conditions():
    from sprayvae.rendering import render_preview_figure
    fig = render_preview_figure(_prediction(n=2))
    title = fig._suptitle.get_text()
    assert "testrun" in title and "Ja=60" in title


def test_figure_title_flags_extrapolation():
    from sprayvae.rendering import render_preview_figure
    fig = render_preview_figure(_prediction(n=2, extrapolating=True))
    assert "EXTRAPOLATING" in fig._suptitle.get_text()


def test_figure_to_png_bytes_produces_a_valid_png():
    from sprayvae.rendering import figure_to_png_bytes, render_preview_figure
    data = figure_to_png_bytes(render_preview_figure(_prediction(n=2)))
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(data) > 500
