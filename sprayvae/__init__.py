"""sprayvae -- the conditional VAE for ammonia spray image generation.

Stage 1 of the deployability work: everything the numbered pipeline scripts
share now lives here as an importable package, instead of being reached by
executing `02_train_conditional_vae_embed.py` through
`importlib.spec_from_file_location`. Seven scripts did that, each re-running the
whole training module -- argparse construction, MLflow setup and all -- as a
side effect of wanting one class.

The numbered scripts are unchanged as entry points: same order, same flags,
same outputs. Only where the shared code lives has changed.

Every name a script previously reached as `cvae_mod.<name>` is exported here, so
`import sprayvae as cvae_mod` is a drop-in replacement for the importlib block.

WHY THE EXPORTS ARE LAZY
------------------------
`calibration.py` and `width.py` are pure numpy/scipy. Eagerly re-exporting every
submodule here meant that `from sprayvae.calibration import calibration_metrics`
executed this file and therefore imported torch -- something the standalone
`calibration.py` never did.

That is not merely wasteful. On Windows, torch ships its own OpenMP runtime
(libiomp5md.dll) while conda's numpy uses MKL's; with both loaded in one
process, a BLAS call can abort the interpreter outright. It did: pytest died
with `Fatal Python error: Aborted` inside np.corrcoef in a numpy-only test that
had simply never loaded torch before.

PEP 562 module __getattr__ keeps `cvae_mod.CVAEEmbed` and
`from sprayvae import CVAEEmbed` working while importing torch only when
something actually asks for a torch-backed name.
"""
import importlib
import os

# Must precede any torch import. Every numbered script already sets this for
# itself; setting it here covers the tests and any future consumer, and puts the
# workaround in one place. It suppresses the duplicate-OpenMP abort described
# above -- the real cure is a single OpenMP runtime across torch and numpy in
# the environment, which is an environment change, not a code change.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

__version__ = "0.1.0"

# public name -> submodule providing it
_EXPORTS = {
    "CVAEEmbed": "model",
    "ModelConfig": "checkpoint",
    "Checkpoint": "checkpoint",
    "CheckpointMeta": "checkpoint",
    "save_checkpoint": "checkpoint",
    "load_checkpoint": "checkpoint",
    "migrate_checkpoint": "checkpoint",
    "SCHEMA_VERSION": "checkpoint",
    "SprayModel": "inference",
    "Prediction": "inference",
    "load_model": "inference",
    "SprayFramesEmbed": "data",
    "COND_COLS": "data",
    "load_nondim": "data",
    "pick_val_experiments": "data",
    "make_or_load_kfold_assignment": "data",
    "vae_losses": "losses",
    "ssim_map": "losses",
    "render_preview_figure": "rendering",
    "figure_to_png_bytes": "rendering",
    "create_app": "web",
    "calibration_metrics": "calibration",
    "shape_features": "distribution",
    "condition_mean": "distribution",
    "paired_comparison": "distribution",
    "frame_features": "distribution",
    "load_real_frames": "distribution",
    "load_real_features": "distribution",
    "real_feature_cache_path": "distribution",
    "feature_names": "distribution",
    "distribution_metrics": "distribution",
    "mmd2_unbiased": "distribution",
    "correlation_difference": "distribution",
    "marginal_distribution_difference": "distribution",
    "per_feature_distances": "distribution",
    "permutation_pvalue": "distribution",
    "median_bandwidth": "distribution",
    "standardise": "distribution",
    "to_nondimensional": "conditions",
    "from_nondimensional": "conditions",
    "saturation_properties": "conditions",
    "achievable_oh_range": "conditions",
    "temperature_from_oh": "conditions",
    "ambient_pressure_from_ja": "conditions",
    "fit_image_profile": "width",
    "fit_row": "width",
    "normalize_cond": "width",
    "PhysicsConfig": "physics",
    "WidthResidualHead": "physics",
    "physics_losses": "physics",
    "physics_ramp": "physics",
    "row_widths": "physics",
    "widths_by_z": "physics",
    "experiment_mean_widths": "physics",
    "compute_physics_stats": "data",
    "condition_domain": "data",
    "condition_points": "data",
    "domain_report": "domain",
    "training_gaps": "domain",
    "axis_scale": "domain",
    "nearest": "domain",
    "batch_losses": "training",
    "width_estimator_agreement": "diagnostics",
    "format_agreement_report": "diagnostics",
    "latent_attribution": "diagnostics",
    "format_attribution_report": "diagnostics",
    "fit_width_power_law": "diagnostics",
    "compare_power_laws": "diagnostics",
    "coupling_summary": "diagnostics",
    "traversal_coupling": "diagnostics",
    "mlflow_start_or_resume": "tracking",
    "HAS_MLFLOW": "tracking",
    "MLFLOW_TRACKING_URI": "tracking",
    "MLFLOW_ARTIFACT_ROOT": "tracking",
    "REGISTERED_MODEL_NAME": "tracking",
    "REPO_ROOT": "paths",
    "CVAE_DIR": "paths",
    "WIDTHCORR_DIR": "paths",
    "FRAMES_DIR": "paths",
    "OUT_DIR": "paths",
    "NONDIM_CSV": "paths",
    "CHECKPOINTS_DIR": "paths",
    "EXPERIMENTS_DIR": "paths",
    "checkpoint_dir": "paths",
    "checkpoint_file": "paths",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    """Resolve an export on first use, then cache it in globals()."""
    submodule = _EXPORTS.get(name)
    if submodule is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{submodule}", __name__), name)
    globals()[name] = value          # subsequent lookups skip this function
    return value


def __dir__():
    return sorted(set(__all__) | set(globals()))
