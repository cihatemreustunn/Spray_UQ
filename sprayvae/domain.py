"""How far outside its training set a requested condition really is.

    from sprayvae.domain import domain_report
    domain_report(np.log([64.2, 0.011, 1.5]), training_points)
    # {'distance': 9.7, 'gap_ratio': 12.4, 'nearest_index': 12, ...}

WHY A DISTANCE AND NOT A VERDICT
--------------------------------
The training domain has been recorded so far as an axis-aligned box (cond_min /
cond_max), and a box is a weak description of 56 scattered points. Two specific
failures:

  * It admits combinations that were never run. Flashing occurs only at
    d in {0.2, 0.3} mm and non-flashing only at d = 0.4 mm, with no overlap, so the box's corners mix a flashing Ja with a
    non-flashing diameter -- a condition the model has no evidence about.

  * It admits combinations that cannot exist. Oh's recorded floor comes from the
    d = 0.4 experiments and its ceiling from the d = 0.2 ones, so the corner
    (Oh = 0.0021, d = 0.2) corresponds to no ammonia state at any temperature.

So "inside the box" is necessary, not sufficient. What a user actually needs to
know is how far the question is from anything that was measured, and a distance
answers that continuously rather than flipping at a box face.

THE METRIC
----------
Standardise each ln axis by the training set's own spread, then take the
Euclidean distance to the nearest training condition. Standardising is what
makes the three axes comparable: ln d spans 0.69 in this data and ln Ja spans
1.49, so an unscaled metric would quietly treat a diameter excursion as half as
serious as it is.

The raw distance is then read against the training set's own leave-one-out
nearest-neighbour spacing, as

    gap_ratio = distance / max(training gaps)

A query scoring 1.0 sits as far from the data as the loneliest training point
sits from its own neighbour -- the largest hole the model was ever asked to
interpolate across. Above 1.0 it is being asked something no training point ever
stood in for. That threshold is measured from the data rather than chosen.

WHAT THIS IS NOT
----------------
It is not a convex hull test, so a query in a genuine interior void can still
score low, and one just outside a face of a well-sampled region scores like one
just inside. With 56 points in three dimensions a hull is buildable but brittle,
and a distance degrades more usefully than a boolean. It is also not a
calibrated error bar: turning gap_ratio into an expected width error needs the
leave-one-experiment-out sweep, which is analysis, not library code.
"""
import numpy as np

#: Axes whose training spread is below this (in ln units) are treated as having
#: no spread at all: the model saw one value, not a range. 1e-9 is far below any
#: real experimental variation and far above float noise in a std().
FLAT_AXIS_TOL = 1e-9


def _as_points(points):
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] == 0:
        raise ValueError(
            f"no training conditions to measure against (got shape {p.shape}). "
            f"A checkpoint that did not record them cannot be distance-checked; "
            f"migrate it with sprayvae.checkpoint.migrate_checkpoint().")
    return p


def axis_scale(points):
    """Per-axis standardisation factor: the training spread, or inf if flat.

    An axis with no spread is not scaled to something small -- it is closed. The
    model saw exactly one value there, so any other value is outside its
    evidence entirely, and inf is the honest weight.
    """
    p = _as_points(points)
    sd = p.std(axis=0)
    return np.where(sd > FLAT_AXIS_TOL, sd, np.inf)


def _standardise(values, scale):
    """values / scale, with 0/inf -> 0 so an exact match on a flat axis is free."""
    v = np.asarray(values, dtype=np.float64)
    out = np.zeros_like(v)
    finite = np.isfinite(scale)
    out[..., finite] = v[..., finite] / scale[finite]
    flat = ~finite
    if flat.any():
        # inf scale: zero deviation costs nothing, any deviation is unbounded.
        # np.where(v == 0, 0, inf) rather than inf * sign(|v|), which evaluates
        # inf * 0 = nan for the matching case and warns doing it.
        out[..., flat] = np.where(v[..., flat] == 0.0, 0.0, np.inf)
    return out


def nearest(query, points, scale=None):
    """(distance, index) of the closest training condition, in standardised units."""
    p = _as_points(points)
    q = np.asarray(query, dtype=np.float64)
    if q.shape != (p.shape[1],):
        raise ValueError(
            f"query has {q.shape} values but the training conditions have "
            f"{p.shape[1]} columns")
    if not np.all(np.isfinite(q)):
        raise ValueError(f"query must be finite, got {q!r}")
    s = axis_scale(p) if scale is None else np.asarray(scale, dtype=np.float64)
    d = np.linalg.norm(_standardise(p - q, s), axis=1)
    i = int(np.argmin(d))
    return float(d[i]), i


def training_gaps(points, scale=None):
    """Leave-one-out nearest-neighbour distance for each training condition.

    The yardstick: the largest of these is the widest hole the model was ever
    asked to interpolate across, so it is what an outside query is measured in.
    Repeated experiments at one condition legitimately give a gap of zero.
    """
    p = _as_points(points)
    s = axis_scale(p) if scale is None else np.asarray(scale, dtype=np.float64)
    n = len(p)
    if n < 2:
        return np.empty(0)
    d = np.linalg.norm(_standardise(p[:, None, :] - p[None, :, :], s), axis=2)
    np.fill_diagonal(d, np.inf)
    return d.min(axis=1)


def domain_report(query, points):
    """Distance from a condition to the training set, and what to read it against.

    gap_ratio is None -- not zero, not some default -- when the training set has
    fewer than two conditions or every gap is zero, because there is then no
    measured spacing to compare against and inventing one would be worse than
    saying so.
    """
    p = _as_points(points)
    s = axis_scale(p)
    distance, index = nearest(query, p, s)
    gaps = training_gaps(p, s)
    widest = float(gaps.max()) if len(gaps) else 0.0
    return {
        "distance": distance,
        "gap_ratio": (distance / widest) if widest > 0 else None,
        "widest_training_gap": widest if widest > 0 else None,
        # Context for the ratio. In this dataset the median gap is 0.044 and the
        # widest is 1.237 -- a 28x spread, caused by the flashing (d<=0.3) and
        # non-flashing (d=0.4) groups sitting far apart with nothing between.
        # Reading gap_ratio without that spread in view makes the yardstick look
        # tighter than it is.
        "median_training_gap": float(np.median(gaps)) if len(gaps) else None,
        "nearest_index": index,
        "nearest_point": p[index].copy(),
        "n_training_conditions": int(len(p)),
    }
