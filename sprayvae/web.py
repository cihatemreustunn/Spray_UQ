"""FastAPI web UI for interactive predictions.

Optional -- requires `pip install sprayvae[web]`. A thin form-in/image-out
shell over sprayvae.inference: every piece of actual behaviour (domain
warnings, seed determinism, condition validation, width extraction) belongs
to SprayModel/Prediction and is tested in tests/test_inference.py. This
module's only job is turning an HTTP request into a predict() call and the
resulting Prediction into a rendered response.

    python -m sprayvae serve --run cvae_final3_prod
    (then open the printed http://.../ URL)

THE DOWNLOAD LINK IS SEEDED, NOT SESSION STATE
-----------------------------------------------
Predictions are deterministic given a seed (see test_predict_is_deterministic_
given_a_seed). So rather than caching a result server-side for a "download"
button to fetch later, the result page's download link simply carries the
same condition + the seed that was actually used (resolved server-side, even
when the user left the field blank) as a query string. /download re-runs
predict() with that exact seed and streams the PNG back. No server-side
session, no state to clean up, and the download is byte-identical to what
was shown -- see test_download_with_the_same_seed_reproduces_the_predict_result.
"""
import base64
import random

from fastapi import FastAPI, Form, Query
from fastapi.responses import HTMLResponse, Response

from .inference import load_model
from .rendering import figure_to_png_bytes, render_preview_figure

_SEED_MAX = 2**31 - 1


def _resolve_and_predict(model, *, ja, oh, T, Pamb, d, n, seed, mdot=None):
    """Validate the condition, resolve a seed, and run the prediction.

    Mirrors __main__.py's _cmd_predict validation (same either/or rule for
    ja/oh vs T/Pamb) -- kept as its own small check here rather than shared,
    since the two entry points render completely different responses around
    it (CLI stdout vs HTML/PNG).
    """
    nondim = ja is not None or oh is not None
    physical = T is not None or Pamb is not None
    if nondim and physical:
        raise ValueError("give either Ja/Oh or T/Pamb, not both -- they are the "
                          "same condition in different units")
    if physical and not (T is not None and Pamb is not None):
        raise ValueError("T and Pamb must be given together")
    if nondim and not (ja is not None and oh is not None):
        raise ValueError("Ja and Oh must be given together")
    if not nondim and not physical:
        raise ValueError("give the condition as Ja/Oh or as T/Pamb (temperature "
                          "in K, ambient pressure in MPa)")

    if seed is None:
        seed = random.randrange(_SEED_MAX)

    if physical:
        out = model.predict_from_conditions(T_K=T, Pamb_MPa=Pamb, d_mm=d,
                                             mdot_g_min=mdot, n=n, seed=seed)
    else:
        out = model.predict(ja=ja, oh=oh, d_mm=d, n=n, seed=seed)
    return out, seed


def _download_link(out, *, n, seed):
    c = out.conditions
    return (f"/download?ja={c['ja']:g}&oh={c['oh']:g}&d={c['d_mm']:g}"
            f"&n={n}&seed={seed}")


def _result_html(out, *, n, seed):
    png_b64 = base64.b64encode(figure_to_png_bytes(render_preview_figure(out))).decode()
    c = out.conditions
    warn = ""
    if out.extrapolating:
        warn = (f'<p style="color:#b00"><b>EXTRAPOLATING</b> outside the training '
                 f'domain in: {", ".join(out.out_of_domain)}. Predictions there are unvalidated.</p>')
    elif not out.domain_checked:
        warn = ('<p style="color:#b00">This checkpoint records no training domain, '
                'so extrapolation could not be checked.</p>')
    gap = (f"<p>distance to training data: {out.gap_ratio:.2f}x the widest "
           f"training gap</p>" if out.gap_ratio is not None else "")
    return f"""
<h2>{out.run_name}</h2>
<p>Ja={c['ja']:.4g}  Oh={c['oh']:.5g}  d={c['d_mm']:g} mm  (seed={seed})</p>
{warn}
{gap}
<img src="data:image/png;base64,{png_b64}" alt="predicted spray" style="max-width:100%">
<p><a href="{_download_link(out, n=n, seed=seed)}">Download PNG</a></p>
<p><a href="/">&larr; new prediction</a></p>
"""


_FORM_HTML = """
<h1>sprayvae -- {run_name}</h1>
<p>Generate spray images from injection conditions. Give either Ja &amp; Oh, or
T &amp; Pamb (not both) -- they are the same condition in different units.</p>
<form method="post" action="/predict">
  <fieldset>
    <legend>nondimensional</legend>
    Ja <input type="number" step="any" name="ja"><br>
    Oh <input type="number" step="any" name="oh"><br>
  </fieldset>
  <fieldset>
    <legend>physical</legend>
    T [K] <input type="number" step="any" name="T"><br>
    Pamb [MPa] <input type="number" step="any" name="Pamb"><br>
  </fieldset>
  d [mm] <input type="number" step="any" name="d" required><br>
  n samples <input type="number" name="n" value="12"><br>
  seed (optional) <input type="number" name="seed"><br>
  <button type="submit">predict</button>
</form>
"""


def create_app(run_name="cvae_final3_prod", device="cpu"):
    """Build the app with one model loaded once at startup -- not per request,
    since loading a checkpoint is the expensive part of every CLI invocation."""
    app = FastAPI(title="sprayvae")
    model = load_model(run_name, device=device)

    @app.get("/", response_class=HTMLResponse)
    def index():
        return _FORM_HTML.format(run_name=model.run_name)

    @app.post("/predict", response_class=HTMLResponse)
    def predict(ja: float = Form(None), oh: float = Form(None),
                T: float = Form(None), Pamb: float = Form(None),
                d: float = Form(...), n: int = Form(12), seed: int = Form(None)):
        try:
            out, resolved_seed = _resolve_and_predict(
                model, ja=ja, oh=oh, T=T, Pamb=Pamb, d=d, n=n, seed=seed)
        except ValueError as exc:
            return HTMLResponse(f"<p>error: {exc}</p>", status_code=400)
        return _result_html(out, n=n, seed=resolved_seed)

    @app.get("/download")
    def download(ja: float = Query(None), oh: float = Query(None),
                 T: float = Query(None), Pamb: float = Query(None),
                 d: float = Query(...), n: int = Query(12), seed: int = Query(None)):
        try:
            out, resolved_seed = _resolve_and_predict(
                model, ja=ja, oh=oh, T=T, Pamb=Pamb, d=d, n=n, seed=seed)
        except ValueError as exc:
            return HTMLResponse(f"<p>error: {exc}</p>", status_code=400)
        png = figure_to_png_bytes(render_preview_figure(out))
        name = f"spray_{out.run_name}_seed{resolved_seed}.png"
        return Response(png, media_type="image/png",
                         headers={"Content-Disposition": f'attachment; filename="{name}"'})

    return app
