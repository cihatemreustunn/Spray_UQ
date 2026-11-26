# Inference-only image: the web UI (`python -m sprayvae serve`), CPU-only,
# with the bundled cvae_final3_prod checkpoint baked in. Not for training --
# that needs the gitignored Batch */ data and, in practice, a GPU; use
# `pip install` (see README.md) for the CLI or library use instead.
FROM python:3.11-slim

# A container's stdout is a pipe, not a terminal, unless `docker run -t` is
# used -- so Python's default line-buffering (which only kicks in for a real
# tty) doesn't apply, and print()/log output can sit in a buffer indefinitely
# behind a long-running blocking call like uvicorn.run(). This is the
# standard fix, on top of the explicit flush=True already added at the one
# call site that bit us (sprayvae/__main__.py's _cmd_serve).
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# CPU-only torch first, from its own index -- otherwise pip would try to
# resolve a CUDA build from PyPI, which is both unnecessary here and much
# larger than this image needs to be.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md ./
COPY sprayvae ./sprayvae
COPY Models/cvae/checkpoints/cvae_final3_prod ./Models/cvae/checkpoints/cvae_final3_prod

RUN pip install --no-cache-dir ".[web]"

# sprayvae/paths.py resolves CVAE_DIR relative to the *installed* package's
# own location (site-packages after a normal, non-editable `pip install .`),
# not this build's /app -- so without this override, CHECKPOINTS_DIR would
# point inside site-packages, where the checkpoint COPY'd above was never
# placed, and `serve`/`predict` would fail with "no checkpoint for run
# 'cvae_final3_prod'". This is the override paths.py already supports for
# exactly this kind of relocation (see tests/test_smoke_train.py).
ENV SPRAYVAE_CVAE_DIR=/app/Models/cvae

EXPOSE 8000
CMD ["python", "-m", "sprayvae", "serve", "--host", "0.0.0.0", "--port", "8000"]
