# Spray_UQ — generating ammonia flashing-spray images from injection conditions

![CI](https://github.com/cihatemreustunn/Spray_UQ/actions/workflows/ci.yml/badge.svg)

Code for a two-stage study of high-speed shadowgraphy of ammonia flashing sprays:

1. **Width correlation** (`Models/widthcorrelation/`) — per-frame spray width
   profiles W(z) are extracted by threshold-free Gaussian fitting of each image
   row, then correlated with nondimensional numbers (Jakob, Ohnesorge, Weber,
   Reynolds).
2. **Conditional VAE** (`Models/cvae/`, `sprayvae/`) — a conditional
   variational autoencoder that generates spray images directly from the
   injection condition (Ja, Oh, nozzle diameter d), validated against the
   Gaussian-fit widths from stage 1.

A trained model ships with the repository, so predictions work straight after
installation. The experimental image data are not distributed here.

## Installation

Requires Python 3.10+. Install PyTorch first (CPU-only shown; see
[pytorch.org](https://pytorch.org/get-started) for a CUDA build), then install
the package from a clone:

```
git clone https://github.com/cihatemreustunn/Spray_UQ.git
cd Spray_UQ
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[web]"        # drop [web] if you only need the command line
```

Install from a clone with `-e`: the trained model lives in
`Models/cvae/checkpoints/`, outside the Python package, and is found relative
to the package. If you install elsewhere, set `SPRAYVAE_CVAE_DIR` to the
`Models/cvae` folder.

## Generating sprays

### Command line

```
sprayvae predict --T 261.4 --Pamb 0.10 --d 0.20 --png spray.png
sprayvae predict --ja 56.8 --oh 0.00315 --d 0.20 --n 12 --seed 0 --save spray.npz
sprayvae info        # training domain of the bundled model
sprayvae list        # available checkpoints
```

The condition can be given in physical units (`--T` liquid temperature in K,
`--Pamb` ambient pressure in MPa) or as nondimensional numbers
(`--ja`/`--oh`); give one pair, not both. `--d` is the nozzle diameter in mm.
`python -m sprayvae ...` works the same way.

### Web interface

```
sprayvae serve
```

then open <http://127.0.0.1:8000/>, enter a condition, and the page shows
generated images, the width profile, and a PNG download.

### Docker

```
docker build -t sprayvae .
docker run -p 8000:8000 sprayvae
```

The image runs the web interface only (CPU inference).

### Python

```python
from sprayvae import load_model

model = load_model("cvae_final3_prod")
pred = model.predict(ja=56.8, oh=0.00315, d_mm=0.2, n=12, seed=0)
pred.images          # (n, 128, 128) generated frames
pred.width_mean_mm   # mean Gaussian-fit width per image row
pred.extrapolating   # True if the condition is outside the training domain

pred = model.predict_from_conditions(T_K=261.4, Pamb_MPa=0.10, d_mm=0.2)
```

### Training domain

The bundled model was trained on 58 experiments covering Ja ≈ 21–93,
Oh ≈ 0.0021–0.0032 and d = 0.2–0.4 mm (`sprayvae info` prints the details).
The model will answer for any condition, but every prediction reports whether
it lies outside that range and how far it is from the nearest measured
condition. Treat results far from measured conditions as unvalidated
extrapolation.

## Repository layout

```
sprayvae/                  installable package: model, inference, CLI, web UI,
                           checkpoint format, losses, width fitting, diagnostics
Models/widthcorrelation/   stage 1: geometry detection, Gaussian width fits,
                           statistics, nondimensional correlation
Models/cvae/               stage 2: frame preparation, training, validation,
                           calibration and interpretability analyses
Models/cvae/checkpoints/   the trained production model (cvae_final3_prod)
tests/                     pytest suite (no GPU or experimental data needed)
```

The research pipeline is a sequence of numbered scripts (`01_...py`,
`02_...py`, ...) run in order. Later scripts read the outputs of earlier
ones, and each script's docstring documents its command-line options.
Scripts with lettered variants (`03a`, `03a2`, `03a3`, ...) handle the three
experimental batches. Running stages 1 and 2 end to end requires the raw
shadowgraphy data, which is not part of this repository. Training needs a
GPU. Most analysis scripts run on CPU.

```
pip install -r requirements.txt     # full research stack (stages 1 and 2)
```

Training and evaluation log to a local MLflow store when `mlflow` is
installed, and fall back to file-only output otherwise.

## Development

```
pip install -r requirements.txt -r requirements-dev.txt
pytest tests/
ruff check .
```

Tests that need the experimental condition table skip automatically when it is
absent.

## License

MIT. See [LICENSE](LICENSE).
