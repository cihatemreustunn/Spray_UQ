"""Typed model configuration and a versioned checkpoint format.

WHY
---
Three problems with the format this replaces:

  * Six scripts called `torch.load(..., weights_only=False)`. Unpickling is
    arbitrary code execution -- harmless while every .pt is one you made,
    a hole the moment a checkpoint arrives from a collaborator or a registry.
  * Hyperparameters lived in an untyped `state["args"]` dict, so renaming one
    broke six call sites at a dict lookup instead of at a schema boundary.
  * Nothing recorded what the run actually DID. The training-run history documents a
    production run submitted as `--no_holdout` whose env var had not reached the
    cluster: it trained on fold 0, kept the production run_name, crashed
    nothing, and was caught only because a gallery figure looked wrong.

BACKWARD COMPATIBILITY IS NOT OPTIONAL
--------------------------------------
23 checkpoints exist, and `cvae_final3_prod` is where the paper's numbers come
from. Legacy files are therefore read, not rejected -- but they are flagged as
having been unpickled, their run mode is inferred rather than trusted, and
`migrate_checkpoint()` converts them to the safe format.
"""
import datetime as _dt
import os
import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

# v2 adds cond_points: the training conditions themselves, not just their
# bounding box. A v1 file still loads; it simply cannot be distance-checked.
SCHEMA_VERSION = 2

# Checkpoints predating the --embed_dim flag have no such key; 64 was the
# hardcoded width at the time, so that is what those files mean.
LEGACY_EMBED_DIM = 64

MODE_NO_HOLDOUT = "no_holdout"
MODE_KFOLD = "kfold"
MODE_RANDOM_HOLDOUT = "random_holdout"


@dataclass(frozen=True)
class ModelConfig:
    """Everything needed to reconstruct the architecture. Frozen: a config that
    can be mutated after loading is a config that can silently disagree with
    the weights it came with."""
    latent_dim: int
    embed_dim: int = 64
    n_scalars: int = 3

    def build(self):
        from .model import CVAEEmbed
        return CVAEEmbed(self.latent_dim, n_scalars=self.n_scalars,
                          embed_dim=self.embed_dim)


@dataclass
class CheckpointMeta:
    """What the run was, as recorded at save time -- not as labelled."""
    run_name: str
    epoch: int
    mode: str
    n_train_experiments: int
    n_val_experiments: int
    schema_version: int = SCHEMA_VERSION
    mode_inferred: bool = False      # True for legacy files: reconstructed, not recorded
    created: str = ""
    torch_version: str = ""
    sprayvae_version: str = ""


@dataclass
class Checkpoint:
    config: ModelConfig
    meta: CheckpointMeta
    model_state: dict
    opt_state: dict = field(default_factory=dict)
    head_state: dict = None
    cond_mean: np.ndarray = None
    cond_std: np.ndarray = None
    train_exps: list = field(default_factory=list)
    val_exps: list = field(default_factory=list)
    hyperparams: dict = field(default_factory=dict)
    is_legacy: bool = False
    # Per-condition min/max over the TRAINING experiments, in the same ln space
    # the model is conditioned on. Stored so a deployed model can tell whether
    # it is extrapolating without needing the training CSV alongside it.
    # None for legacy checkpoints, which never recorded it.
    cond_min: np.ndarray = None
    cond_max: np.ndarray = None
    # The training conditions themselves, (n_train, 3) in the same ln space, in
    # train_exps order. The box above says whether a request is out of bounds;
    # these say how far from any actual measurement it is, which is the question
    # a user of a 56-point dataset actually needs answered. None for v1 and
    # legacy files -- migrate_checkpoint backfills both from train_exps.
    cond_points: np.ndarray = None

    def build_model(self, device="cpu"):
        model = self.config.build()
        model.load_state_dict(self.model_state)
        return model.to(device)


def _opt_payload(opt, opt_state):
    """Optimizer state to store, from either an optimizer or an extracted dict.

    Training holds the optimizer object; migration holds a dict it already read
    out of the source file, and had no way to pass it -- so migration dropped
    the optimizer entirely and an 18 MB file came out at 6 MB, silently unable
    to resume. Both routes now land here.
    """
    if opt is not None and opt_state is not None:
        raise ValueError("pass opt (an optimizer) or opt_state (its dict), not both")
    if opt is not None:
        return opt.state_dict()
    return dict(opt_state) if opt_state else {}


def _weights_only_safe(value, dropped):
    """Recursively keep only what torch.load(weights_only=True) can read back.

    A legacy checkpoint was unpickled to read, so its optimizer state may hold
    arbitrary objects. Carrying those into the new file would reintroduce the
    unsafe load the schema exists to eliminate, so they are dropped -- and
    counted, because a migration that quietly loses content is the failure mode
    this whole module is about.
    """
    if isinstance(value, torch.Tensor) or value is None:
        return value
    if isinstance(value, (int, float, bool, str, bytes)):
        return value
    if isinstance(value, np.ndarray):
        return torch.as_tensor(value)
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if not isinstance(k, (str, int, float, bool)):
                dropped.append(repr(k))
                continue
            kept = _weights_only_safe(v, dropped)
            if kept is not _DROP:
                out[k] = kept
        return out
    if isinstance(value, (list, tuple)):
        kept = [_weights_only_safe(v, dropped) for v in value]
        kept = [v for v in kept if v is not _DROP]
        return type(value)(kept) if isinstance(value, tuple) else kept
    dropped.append(type(value).__name__)
    return _DROP


class _Drop:
    """Sentinel: this value cannot be stored safely and was removed."""


_DROP = _Drop()


def _infer_mode(n_val, hyperparams):
    if n_val == 0:
        return MODE_NO_HOLDOUT
    return MODE_KFOLD if hyperparams.get("fold") is not None else MODE_RANDOM_HOLDOUT


def _as_pairs(seq):
    return [tuple(int(v) for v in item) for item in (seq or [])]


def save_checkpoint(path, *, model, config, run_name, epoch, cond_mean, cond_std,
                     train_exps, val_exps, hyperparams, opt=None, opt_state=None,
                     head=None,
                     mode=None, cond_min=None, cond_max=None, cond_points=None):
    """Write a checkpoint that `torch.load(weights_only=True)` can read.

    Everything is stored as tensors and primitives -- no numpy arrays, no
    pickled objects -- which is what makes the safe load possible.

    `mode` may be passed to assert what the run was; it is CHECKED against the
    data rather than believed. A run labelled no_holdout that has held-out
    experiments raises, because that combination is precisely the silent
    failure in the training-run history.
    """
    train_exps, val_exps = _as_pairs(train_exps), _as_pairs(val_exps)
    actual = _infer_mode(len(val_exps), hyperparams)
    if mode is not None and mode != actual:
        raise ValueError(
            f"run mode {mode!r} contradicts the data: {len(val_exps)} held-out "
            f"experiments and fold={hyperparams.get('fold')!r} describe {actual!r}. "
            f"This is a known failure mode -- a run submitted as "
            f"no_holdout that silently trained on a fold and kept the production "
            f"run_name. Refusing to save a checkpoint whose label disagrees with what "
            f"it did.")

    from . import __version__
    payload = {
        "schema_version": SCHEMA_VERSION,
        "config": asdict(config),
        "meta": {
            "run_name": str(run_name), "epoch": int(epoch), "mode": actual,
            "n_train_experiments": len(train_exps), "n_val_experiments": len(val_exps),
            "mode_inferred": False,
            "created": _dt.datetime.now().isoformat(timespec="seconds"),
            # str(): torch.__version__ is a TorchVersion object, and storing it
            # verbatim makes the file unreadable with weights_only=True -- which
            # would have quietly defeated the whole point of this format.
            "torch_version": str(torch.__version__),
            "sprayvae_version": str(__version__),
        },
        "model": model.state_dict(),
        "opt": _opt_payload(opt, opt_state),
        "head": head.state_dict() if head is not None else None,
        "cond_mean": torch.as_tensor(np.asarray(cond_mean, dtype=np.float64)),
        "cond_std": torch.as_tensor(np.asarray(cond_std, dtype=np.float64)),
        "train_exps": [list(t) for t in train_exps],
        "val_exps": [list(t) for t in val_exps],
        "hyperparams": {k: v for k, v in dict(hyperparams).items()
                        if isinstance(v, (int, float, str, bool, type(None)))},
    }
    # optional training domain, for the extrapolation check at inference
    if cond_min is not None and cond_max is not None:
        payload["cond_min"] = torch.as_tensor(np.asarray(cond_min, dtype=np.float64))
        payload["cond_max"] = torch.as_tensor(np.asarray(cond_max, dtype=np.float64))
    if cond_points is not None:
        pts = np.asarray(cond_points, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != len(np.asarray(cond_mean).ravel()):
            raise ValueError(
                f"cond_points has shape {pts.shape}; expected (n_experiments, "
                f"{len(np.asarray(cond_mean).ravel())}) matching cond_mean")
        if len(pts) != len(train_exps):
            raise ValueError(
                f"cond_points has {len(pts)} rows but train_exps has "
                f"{len(train_exps)} entries -- they are stored in the same order "
                f"so that a nearest neighbour can be named, and a mismatch would "
                f"attribute a condition to the wrong experiment")
        payload["cond_points"] = torch.as_tensor(pts)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    torch.save(payload, path)
    return path


def _load_legacy(state, path):
    args = dict(state.get("args", {}))
    cfg = ModelConfig(latent_dim=int(args["latent_dim"]),
                       embed_dim=int(args.get("embed_dim", LEGACY_EMBED_DIM)))
    val = _as_pairs(state.get("val_exps"))
    train = _as_pairs(state.get("train_exps"))
    actual = _infer_mode(len(val), args)

    if args.get("no_holdout") and len(val) > 0:
        warnings.warn(
            f"{os.path.basename(path)} is labelled no_holdout but has {len(val)} held-out "
            f"experiments -- the label contradicts the data. This is the mislabelled-run "
            f"failure; treat the run as {actual!r} and check the job log for "
            f"its self-reported mode before trusting any metric from it.",
            UserWarning, stacklevel=3)

    meta = CheckpointMeta(
        run_name=str(args.get("run_name", os.path.basename(os.path.dirname(str(path))))),
        epoch=int(state.get("epoch", -1)), mode=actual,
        n_train_experiments=len(train), n_val_experiments=len(val),
        mode_inferred=True, torch_version=str(torch.__version__))
    return Checkpoint(
        config=cfg, meta=meta, model_state=state["model"],
        opt_state=state.get("opt", {}) or {}, head_state=state.get("head"),
        cond_mean=_to_numpy(state.get("cond_mean")),
        cond_std=_to_numpy(state.get("cond_std")),
        train_exps=train, val_exps=val, hyperparams=args, is_legacy=True)


def _to_numpy(value, dtype=np.float64):
    """Tensor or array -> numpy on the host, whatever device it was loaded onto.

    torch.load(map_location=device) puts EVERY tensor in the payload on that
    device, the conditioning statistics included -- and np.asarray on a CUDA
    tensor raises "can't convert cuda:0 device type tensor to numpy" rather than
    transferring it. So on any machine with a working CUDA build,
    load_checkpoint(..., device="cuda") failed outright on its own first field.
    That went unnoticed because the scripts that load checkpoints have in
    practice been run on CPU (or on a node where torch fell back to CPU), while
    training -- which never loads -- is what ran on the GPU.

    .detach() before .cpu() because these are plain stored tensors, but a
    hand-built checkpoint could carry one that still requires grad, and .numpy()
    refuses that too.
    """
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().astype(dtype, copy=False)
    return np.asarray(value, dtype=dtype)


def load_checkpoint(path, device="cpu", allow_legacy=True):
    """Load either format. New files are read WITHOUT unpickling.

    allow_legacy=False refuses the unpickling path entirely, for a deployment
    that should only ever load its own migrated files.
    """
    try:
        state = torch.load(path, map_location=device, weights_only=True)
        legacy = "schema_version" not in state
    except Exception:
        # Not readable safely -- either a legacy file (numpy arrays are not
        # among the types weights_only permits) or something worse.
        state, legacy = None, True

    if not legacy:
        version = int(state["schema_version"])
        if version > SCHEMA_VERSION:
            raise ValueError(
                f"{path} uses checkpoint schema v{version}; this sprayvae understands "
                f"up to v{SCHEMA_VERSION}. Upgrade sprayvae rather than editing the file.")
        cfg = ModelConfig(**state["config"])
        meta = CheckpointMeta(**state["meta"])
        return Checkpoint(
            config=cfg, meta=meta, model_state=state["model"],
            opt_state=state.get("opt", {}) or {}, head_state=state.get("head"),
            cond_mean=_to_numpy(state["cond_mean"]),
            cond_std=_to_numpy(state["cond_std"]),
            train_exps=_as_pairs(state.get("train_exps")),
            val_exps=_as_pairs(state.get("val_exps")),
            hyperparams=dict(state.get("hyperparams", {})), is_legacy=False,
            cond_min=_to_numpy(state.get("cond_min")),
            cond_max=_to_numpy(state.get("cond_max")),
            cond_points=_to_numpy(state.get("cond_points")))

    if not allow_legacy:
        raise ValueError(
            f"{path} is a legacy checkpoint and allow_legacy=False. Convert it with "
            f"sprayvae.checkpoint.migrate_checkpoint() rather than enabling unpickling.")

    warnings.warn(
        f"{os.path.basename(str(path))} is a legacy checkpoint and had to be unpickled "
        f"(weights_only=False), which executes whatever the file contains. Safe for your "
        f"own files; not for one you did not produce. Convert with migrate_checkpoint().",
        UserWarning, stacklevel=2)
    raw = torch.load(path, map_location=device, weights_only=False)
    if "schema_version" in raw and int(raw["schema_version"]) > SCHEMA_VERSION:
        raise ValueError(
            f"{path} uses checkpoint schema v{raw['schema_version']}; this sprayvae "
            f"understands up to v{SCHEMA_VERSION}.")
    return _load_legacy(raw, str(path))


def migrate_checkpoint(src, dst, device="cpu", nondim=None):
    """Rewrite a legacy checkpoint in the safe, versioned format.

    Content-preserving: same weights, same conditioning statistics, same
    hyperparameters. What changes is that the result no longer needs unpickling
    and carries an explicit record of the run's mode.

    nondim : optional nondimensional table. Legacy checkpoints never recorded
        their training domain, but they do record which experiments they trained
        on -- so with the table the domain is RECOVERED and the migrated file can
        check its predictions for extrapolation. Without it the domain stays
        absent, which is the honest state: never invent one.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)   # the caller asked for this
        ck = load_checkpoint(src, device=device)

    payload_model = ck.config.build()
    payload_model.load_state_dict(ck.model_state)
    head = None
    if ck.head_state is not None:
        from .physics import WidthResidualHead
        head = WidthResidualHead(ck.config.latent_dim, n_scalars=ck.config.n_scalars)
        head.load_state_dict(ck.head_state)

    cond_min, cond_max, cond_points = ck.cond_min, ck.cond_max, ck.cond_points
    # Only when a table is EXPLICITLY supplied. Falling back to load_nondim()
    # here would make migration silently read the training CSV off disk, which
    # a deployment converting a checkpoint has no business doing -- and would
    # stamp a domain onto a file whose caller never asked for one.
    if (cond_min is None or cond_points is None) and nondim is not None and ck.train_exps:
        try:
            from .data import condition_points
            cond_points = condition_points(ck.train_exps, nondim)
            cond_min, cond_max = cond_points.min(axis=0), cond_points.max(axis=0)
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"could not reconstruct the training domain: {exc}",
                           UserWarning, stacklevel=2)
            cond_min = cond_max = cond_points = None

    # Carry the optimizer across so a migrated run can still be resumed. It has
    # to be filtered first: a legacy file was unpickled, so its optimizer state
    # may hold objects that would make the new file unreadable without
    # unpickling too -- which would defeat the migration.
    dropped = []
    opt_state = _weights_only_safe(ck.opt_state or {}, dropped)
    if opt_state is _DROP:
        opt_state = {}
    if dropped:
        warnings.warn(
            f"dropped {len(dropped)} unstorable optimizer entries while migrating "
            f"{os.path.basename(str(src))} ({', '.join(sorted(set(dropped))[:5])}): "
            f"they cannot be written to a file that loads without unpickling. The "
            f"weights are unaffected; resuming this run may need the original.",
            UserWarning, stacklevel=2)

    save_checkpoint(dst, model=payload_model, config=ck.config,
                     run_name=ck.meta.run_name, epoch=ck.meta.epoch,
                     cond_mean=ck.cond_mean, cond_std=ck.cond_std,
                     train_exps=ck.train_exps, val_exps=ck.val_exps,
                     hyperparams=ck.hyperparams, head=head, opt_state=opt_state,
                     cond_min=cond_min, cond_max=cond_max, cond_points=cond_points)
    return dst
