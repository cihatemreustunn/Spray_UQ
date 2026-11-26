"""MLflow experiment tracking. Moved verbatim from the training script.

Optional throughout: every entry point degrades to file-only output when mlflow
is not installed, which is why HAS_MLFLOW is checked rather than assumed.
"""
import os

from .paths import EXPERIMENTS_DIR

try:
    import mlflow
    HAS_MLFLOW = True
except ImportError:
    mlflow = None          # always bound, so callers can `from .tracking import mlflow`
    HAS_MLFLOW = False

# SQLite-backed tracking store (NOT the old file:///...mlruns store) --
# MLflow's Model Registry (versioning/staging/promoting actual model
# artifacts, not just params/metrics) requires a database-backed backend;
# the plain file store is registry-incompatible and, as of MLflow 3.x, is
# in maintenance mode. A local SQLite file needs no server process, just
# this URI. See mlflow.org/docs/latest/self-hosting/architecture/backend-store/
MLFLOW_TRACKING_URI = "sqlite:///" + os.path.join(EXPERIMENTS_DIR, "mlflow.db").replace(os.sep, "/")
# artifact_location is set explicitly (absolute, file:// URI) at experiment
# creation time -- otherwise MLflow defaults new experiments' artifacts to
# ./mlruns relative to whatever directory the script happened to be run
# from, which would scatter checkpoints/plots depending on cwd instead of
# always landing in one place.
MLFLOW_ARTIFACT_ROOT = "file:///" + os.path.join(EXPERIMENTS_DIR, "mlartifacts").replace(os.sep, "/")
REGISTERED_MODEL_NAME = "cvae_widthgen"  # one shared registry name; every
# completed run (k-fold, diagnostic, production) becomes a new VERSION
# under this name, tagged with its run_name -- browse/compare/promote in
# the registry rather than hunting through checkpoints/ by hand.


def mlflow_start_or_resume(run_name, experiment="cvae"):
    """Find-or-create an MLflow run tagged with this run_name, so training
    (this script) and the later eval scripts (04_validate_gaussian.py,
    11_uncertainty_calibration.py) all log into the SAME run instead of each
    invocation scattering its metrics across separate, uncorrelated runs.
    Returns None (safe no-op for every call site) if mlflow isn't installed.
    """
    if not HAS_MLFLOW:
        return None
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name(experiment)
    if exp is None:
        client.create_experiment(experiment, artifact_location=MLFLOW_ARTIFACT_ROOT)
        exp = client.get_experiment_by_name(experiment)
    mlflow.set_experiment(experiment)
    existing = client.search_runs(
        exp.experiment_id, filter_string=f"tags.run_name = '{run_name}'", max_results=1
    ) if exp else []
    if existing:
        run = mlflow.start_run(run_id=existing[0].info.run_id)
    else:
        run = mlflow.start_run(run_name=run_name)
        mlflow.set_tag("run_name", run_name)
    return run
