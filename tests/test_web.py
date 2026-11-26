"""The FastAPI web UI: a thin form-in, image-out shell over SprayModel.

Written BEFORE the implementation. The UI must not re-derive any inference
logic -- every behaviour tested here (domain warnings, seed determinism,
condition validation) is already owned by sprayvae.inference and
tests/test_inference.py; this file only checks that the web layer wires a
form to it correctly and renders/streams back what it gets.

Requires the optional `web` extra (fastapi, uvicorn, python-multipart) and
httpx for the test client -- both dev-only, see requirements-dev.txt.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from sprayvae.checkpoint import ModelConfig, save_checkpoint  # noqa: E402
from sprayvae.model import CVAEEmbed  # noqa: E402

COND_MIN = np.array([np.log(50.0), np.log(0.003), np.log(0.2)])
COND_MAX = np.array([np.log(72.0), np.log(0.013), np.log(0.4)])


@pytest.fixture
def client(tmp_path):
    """A TestClient wired to a tiny, fast, throwaway checkpoint -- same
    fixture shape as tests/test_inference.py's `ckpt`, so the web layer is
    exercised against the same kind of model the rest of the suite trusts."""
    torch.manual_seed(0)
    cfg = ModelConfig(latent_dim=5, embed_dim=16)
    ckpt_dir = tmp_path / "checkpoints"
    p = ckpt_dir / "testrun" / "last.pt"
    save_checkpoint(p, model=CVAEEmbed(5, embed_dim=16), config=cfg, run_name="testrun",
                     epoch=1, cond_mean=(COND_MIN + COND_MAX) / 2,
                     cond_std=np.array([0.3, 0.5, 0.3]),
                     train_exps=[(1, 45), (1, 46)], val_exps=[], hyperparams={},
                     cond_min=COND_MIN, cond_max=COND_MAX)

    import sprayvae.inference as inf
    orig = inf.CHECKPOINTS_DIR
    inf.CHECKPOINTS_DIR = str(ckpt_dir)
    try:
        from sprayvae.web import create_app
        app = create_app(run_name="testrun", device="cpu")
        with TestClient(app) as c:
            yield c
    finally:
        inf.CHECKPOINTS_DIR = orig


# ------------------------------------------------------------------ index

def test_index_serves_a_form_naming_the_loaded_run(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "testrun" in r.text
    assert "<form" in r.text


# ---------------------------------------------------------------- predict

def test_predict_with_nondimensional_conditions_returns_an_embedded_image(client):
    r = client.post("/predict", data={"ja": "60.0", "oh": "0.008", "d": "0.3", "n": "3"})
    assert r.status_code == 200
    assert "data:image/png;base64," in r.text


def test_predict_with_physical_conditions_returns_an_embedded_image(client):
    pytest.importorskip("CoolProp")
    r = client.post("/predict", data={"T": "261.4", "Pamb": "0.1", "d": "0.2", "n": "3"})
    assert r.status_code == 200
    assert "data:image/png;base64," in r.text


def test_predict_rejects_both_nondimensional_and_physical(client):
    r = client.post("/predict", data={"ja": "60.0", "oh": "0.008", "T": "261.4",
                                       "Pamb": "0.1", "d": "0.3"})
    assert r.status_code == 400
    assert "not both" in r.text


def test_predict_rejects_neither_nondimensional_nor_physical(client):
    r = client.post("/predict", data={"d": "0.3"})
    assert r.status_code == 400


def test_predict_flags_extrapolation_in_the_response(client):
    """The validation results: a request outside the training domain must say so
    on the page, not just in a server-side warning nobody sees."""
    r = client.post("/predict", data={"ja": "200.0", "oh": "0.008", "d": "0.3", "n": "2"})
    assert r.status_code == 200
    assert "EXTRAPOLATING" in r.text or "extrapolat" in r.text.lower()


def test_predict_result_page_carries_a_download_link_with_the_resolved_seed(client):
    """Downloads regenerate deterministically from the same seed, so the seed
    actually used (even when the user left it blank) must be in the link --
    otherwise a blank-seed download would not match what was shown."""
    r = client.post("/predict", data={"ja": "60.0", "oh": "0.008", "d": "0.3", "n": "2"})
    assert r.status_code == 200
    assert "/download?" in r.text
    assert "seed=" in r.text


# --------------------------------------------------------------- download

def test_download_returns_a_png_attachment(client):
    r = client.get("/download", params={"ja": "60.0", "oh": "0.008", "d": "0.3",
                                         "n": "2", "seed": "1"})
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert "attachment" in r.headers["content-disposition"]
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_download_with_the_same_seed_reproduces_the_predict_result(client):
    """The whole point of round-tripping the seed through the download link:
    what you download must be what you were shown, not a fresh draw."""
    form = client.post("/predict", data={"ja": "60.0", "oh": "0.008", "d": "0.3",
                                          "n": "2", "seed": "7"})
    dl = client.get("/download", params={"ja": "60.0", "oh": "0.008", "d": "0.3",
                                          "n": "2", "seed": "7"})
    assert dl.status_code == 200
    # the PNG embedded in the page and the PNG downloaded separately must be
    # byte-identical renders of the same (seeded) prediction
    import base64
    import re
    b64 = re.search(r'data:image/png;base64,([A-Za-z0-9+/=]+)"', form.text).group(1)
    assert base64.b64decode(b64) == dl.content
