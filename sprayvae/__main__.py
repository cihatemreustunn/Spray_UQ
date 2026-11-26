"""Command line for the package: `python -m sprayvae ...`

Also installed as the `sprayvae` console script by `pip install`.

    python -m sprayvae predict --run cvae_final3_prod --ja 56.8 --oh 0.00315 --d 0.20
    python -m sprayvae predict --run cvae_final3_prod --T 261.4 --Pamb 0.10 --d 0.20
    python -m sprayvae predict ... --save out/spray.npz --png out/spray.png
    python -m sprayvae info --run cvae_final3_prod
    python -m sprayvae list
    python -m sprayvae serve --run cvae_final3_prod --port 8000   # needs the 'web' extra
"""
import argparse
import os
import sys
import warnings

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np


def _cmd_predict(args):
    from .inference import load_model
    nondim = args.ja is not None or args.oh is not None
    physical = args.T is not None or args.Pamb is not None
    if nondim and physical:
        raise ValueError("give either --ja/--oh or --T/--Pamb, not both -- they "
                         "are the same condition in different units")
    if physical and not (args.T is not None and args.Pamb is not None):
        raise ValueError("--T and --Pamb must be given together")
    if nondim and not (args.ja is not None and args.oh is not None):
        raise ValueError("--ja and --oh must be given together")
    if not nondim and not physical:
        raise ValueError("give the condition as --ja/--oh or as --T/--Pamb "
                         "(temperature in K, ambient pressure in MPa)")

    model = load_model(args.run, device=args.device)
    common = dict(n=args.n, seed=args.seed, strict_domain=args.strict_domain)
    if physical:
        out = model.predict_from_conditions(T_K=args.T, Pamb_MPa=args.Pamb,
                                             d_mm=args.d, mdot_g_min=args.mdot,
                                             **common)
        p = out.physical
        print(f"  T={p['T_K']:g} K, Pamb={p['Pamb_MPa']:g} MPa, d={p['d_mm']:g} mm"
              f"  ->  Ja_PZ={out.conditions['ja']:.4g}, Oh={out.conditions['oh']:.5g}"
              f"  (superheat {p['Superheat_K']:+.2f} K)")
    else:
        out = model.predict(ja=args.ja, oh=args.oh, d_mm=args.d, **common)
    print(out)
    # nanmean over an all-NaN profile is expected when a generated frame yields
    # no Gaussian fit; catch_warnings, not errstate -- errstate does not cover
    # numpy's "Mean of empty slice" RuntimeWarning, which was leaking the
    # warning text and its source line into the CLI's own output.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean_w = float(np.nanmean(out.width_mean_mm))
        spread = float(np.nanmean(out.width_std_mm))
    fitted = int(np.isfinite(out.width_mean_mm).sum())
    if np.isfinite(mean_w):
        print(f"  mean width over z>=0.5mm : {mean_w:.3f} mm  ({fitted}/128 rows fitted)")
        print(f"  sample-to-sample spread  : {spread:.3f} mm")
    else:
        print("  mean width               : no row yielded a Gaussian fit -- the "
              "generated frames are not plume-shaped. Check --run.")
    if out.gap_ratio is not None:
        where = (f"b{out.nearest_experiment[0]} n{out.nearest_experiment[1]}"
                 if out.nearest_experiment else "an unnamed experiment")
        verdict = ("well inside the measured conditions" if out.gap_ratio <= 0.5
                   else "near the edge of them" if out.gap_ratio <= 1.0
                   else "BEYOND any gap the training set spans")
        print(f"  distance to data            : {out.gap_ratio:.2f}x the widest "
              f"training gap -- {verdict}")
        print(f"  nearest measured condition  : {where}")
    elif out.domain_checked:
        print("  distance to data            : unknown -- this checkpoint records "
              "the domain's bounds but not the conditions themselves (schema v1)")

    if out.extrapolating:
        print(f"  WARNING: extrapolating in {', '.join(out.out_of_domain)} -- "
              f"this condition is outside the training domain.")
    elif not out.domain_checked:
        print("  WARNING: this checkpoint records no training domain, so no "
              "extrapolation check was possible.")

    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)) or ".", exist_ok=True)
        np.savez_compressed(args.save, images=out.images, z_mm=out.z_mm,
                             width_mm=out.width_mm, width_mean_mm=out.width_mean_mm,
                             width_std_mm=out.width_std_mm, pixel_std=out.pixel_std,
                             extrapolating=out.extrapolating,
                             conditions=np.array([out.conditions["ja"],
                                                   out.conditions["oh"],
                                                   out.conditions["d_mm"]]))
        print(f"  wrote {args.save}")
    if args.png:
        _write_png(out, args.png)
    return 0


def _write_png(out, path):
    try:
        from .rendering import render_preview_figure
    except ImportError as e:
        print(f"  (png skipped: {e})")
        return
    fig = render_preview_figure(out)
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    print(f"  wrote {path}")


def _cmd_info(args):
    from .inference import load_model
    m = load_model(args.run, device=args.device)
    print(m)
    print(f"  run_name       : {m.run_name}")
    print(f"  epoch          : {m.meta.epoch}")
    print(f"  mode           : {m.meta.mode}"
          + ("  (inferred from the file, not recorded)" if m.meta.mode_inferred else ""))
    print(f"  experiments    : {m.meta.n_train_experiments} train, "
          f"{m.meta.n_val_experiments} held out")
    print(f"  architecture   : latent_dim={m.config.latent_dim}, "
          f"embed_dim={m.config.embed_dim}")
    dom = m.domain
    if dom is None:
        print("  training domain: NOT RECORDED -- predictions cannot be checked "
              "for extrapolation")
    else:
        lo, hi = np.exp(dom[0]), np.exp(dom[1])
        for i, name in enumerate(("Ja", "Oh", "d_mm")):
            print(f"  domain {name:<8}: {lo[i]:.4g} to {hi[i]:.4g}")
        _print_physical_domain(lo, hi)
    _print_spacing(m)
    return 0


def _print_spacing(m):
    """How densely the training conditions actually fill that domain.

    The box is a bound; this is the sampling. A median gap far below the widest
    one means the conditions come in clusters with voids between them, and a
    request landing in a void is an extrapolation the box will not catch.
    """
    pts = getattr(m, "cond_points", None)
    if pts is None or len(pts) < 2:
        print("  spacing        : NOT RECORDED -- this checkpoint stores the "
              "domain's bounds but not the conditions themselves, so how far a "
              "request is from real data cannot be measured (schema v1)")
        return
    from .domain import training_gaps
    g = training_gaps(pts)
    print(f"  conditions     : {len(pts)} training experiments")
    print(f"  spacing        : median gap {np.median(g):.3f}, widest {g.max():.3f} "
          f"(training-spread units)")
    if g.max() > 5 * max(np.median(g), 1e-12):
        print(f"                   the widest gap is {g.max() / np.median(g):.0f}x "
              f"the median, so the conditions are clustered -- a request between "
              f"clusters is an extrapolation the box will not catch")


def _print_physical_domain(lo, hi):
    """The recorded domain restated in the units a user sets the rig in.

    Oh sets T at a given diameter and Ja then sets Pamb (sprayvae.conditions),
    so the domain can be reported physically -- but only where it is physically
    possible, and this is where the stored form of the domain shows its limits.

    It is an axis-aligned box: its Oh floor comes from the d=0.4 mm experiments
    and its ceiling from the d=0.2 mm ones. At either diameter one end of the
    recorded Oh interval corresponds to no ammonia state at all, so one end of
    the implied temperature range is not a bound the data supports -- it is just
    where the property table was cut off. Printing it as a range would overstate
    the domain by tens of kelvin, so a clipped end is reported as open instead,
    with the reason.
    """
    try:
        from .conditions import (achievable_oh_range, ambient_pressure_from_ja,
                                 temperature_from_oh)
    except ImportError as e:
        print(f"  (physical units unavailable: {e})")
        return
    print("  in physical units (Oh sets T at a given d; Ja then sets Pamb):")
    for d in sorted({float(lo[2]), float(hi[2])}):
        oh_lo, oh_hi = achievable_oh_range(d)
        c_lo, c_hi = max(lo[1], oh_lo), min(hi[1], oh_hi)
        if c_lo > c_hi:
            print(f"    d={d:.4g} mm : no ammonia state reaches the recorded Oh "
                  f"range here (this nozzle admits {oh_lo:.5g} to {oh_hi:.5g})")
            continue
        # low Oh <-> high T. A clipped end is not a bound the data implies.
        hot_open, cold_open = c_lo > lo[1], c_hi < hi[1]
        T_cold, T_hot = temperature_from_oh(c_hi, d), temperature_from_oh(c_lo, d)
        if hot_open and cold_open:                            # pragma: no cover
            print(f"    d={d:.4g} mm : both ends of the recorded Oh range are "
                  f"unreachable at this diameter")
            continue
        if hot_open:
            print(f"    d={d:.4g} mm : T >= {T_cold:.1f} K  -- open above: the "
                  f"recorded Oh floor {lo[1]:.5g} is unreachable at this diameter")
        elif cold_open:
            print(f"    d={d:.4g} mm : T <= {T_hot:.1f} K  -- open below: the "
                  f"recorded Oh ceiling {hi[1]:.5g} is unreachable at this diameter")
        else:
            press = []
            for T in (T_cold, T_hot):
                for ja in (lo[0], hi[0]):
                    try:
                        press.append(ambient_pressure_from_ja(ja, T))
                    except ValueError:
                        pass
            line = f"    d={d:.4g} mm : T {T_cold:.1f} to {T_hot:.1f} K"
            if press:
                line += f", Pamb {min(press):.4g} to {max(press):.4g} MPa"
            print(line)
    print("  NB: the domain is a per-axis box, so it admits (Ja, Oh, d) "
          "combinations that were never run -- and, as above, some that cannot "
          "exist. Treat it as a necessary check, not a sufficient one.")


def _display_host(host):
    """host, as shown to the user -- not what's passed to uvicorn.

    0.0.0.0 (and ::) mean "accept connections on every interface": the right
    thing to bind to inside a container (see Dockerfile's --host 0.0.0.0),
    and not an address a browser can open. Printing it verbatim sent a
    colleague to http://0.0.0.0:8000/, which their browser correctly
    refused to load; localhost is what's actually reachable from the host
    machine's own browser.
    """
    return "localhost" if host in ("0.0.0.0", "::") else host


def _cmd_serve(args):
    try:
        import uvicorn

        from .web import create_app
    except ImportError as e:
        raise ImportError(
            f"the web UI needs the 'web' extra (`pip install sprayvae[web]`): {e}") from e
    app = create_app(run_name=args.run, device=args.device)
    # flush=True: stdout is only line-buffered when it's a real terminal.
    # A container's stdout is a pipe unless `docker run -t` is used, so
    # without this the line sat in Python's buffer for the lifetime of the
    # (blocking, long-running) uvicorn.run() call below and never appeared
    # in `docker logs`/the console -- only uvicorn's own logger, which
    # flushes explicitly, was ever visible.
    print(f"  serving {args.run} at http://{_display_host(args.host)}:{args.port}/",
          flush=True)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_list(_args):
    from .paths import CHECKPOINTS_DIR
    if not os.path.isdir(CHECKPOINTS_DIR):
        print(f"no checkpoints directory: {CHECKPOINTS_DIR}")
        return 1
    runs = sorted(d for d in os.listdir(CHECKPOINTS_DIR)
                  if os.path.exists(os.path.join(CHECKPOINTS_DIR, d, "last.pt")))
    print(f"{len(runs)} checkpoints under {CHECKPOINTS_DIR}")
    for r in runs:
        print(f"  {r}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sprayvae",
                                  description="Conditional VAE for ammonia spray images")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("predict", help="generate sprays at one physical condition")
    p.add_argument("--run", default="cvae_final3_prod")
    p.add_argument("--ja", type=float, help="Jakob number (Ja_PZ)")
    p.add_argument("--oh", type=float, help="Ohnesorge number")
    p.add_argument("--T", type=float, metavar="K",
                    help="liquid temperature [K] -- with --Pamb, an alternative "
                         "to --ja/--oh in the units the rig is set in")
    p.add_argument("--Pamb", type=float, metavar="MPa",
                    help="ambient (chamber) pressure [MPa], used with --T")
    p.add_argument("--mdot", type=float, metavar="G_MIN",
                    help="mass flow [g/min] -- recorded with the result; it "
                         "does not enter Ja or Oh and cannot change the spray")
    p.add_argument("--d", type=float, required=True, help="nozzle diameter [mm]")
    p.add_argument("--n", type=int, default=12, help="samples to generate")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--strict_domain", action="store_true",
                    help="refuse instead of warning when outside the training domain")
    p.add_argument("--save", help="write the arrays to this .npz")
    p.add_argument("--png", help="write a preview figure here")
    p.set_defaults(func=_cmd_predict)

    p = sub.add_parser("info", help="what a checkpoint is and what it was trained on")
    p.add_argument("--run", default="cvae_final3_prod")
    p.add_argument("--device", default="cpu")
    p.set_defaults(func=_cmd_info)

    p = sub.add_parser("list", help="list available checkpoints")
    p.set_defaults(func=_cmd_list)

    p = sub.add_parser("serve", help="run the web UI (needs the 'web' extra)")
    p.add_argument("--run", default="cvae_final3_prod")
    p.add_argument("--device", default="cpu")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_cmd_serve)

    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, FileNotFoundError, ImportError) as exc:
        # A refused condition, a missing run or a missing optional dependency is
        # a user error, not a crash: report it on stderr and exit non-zero, so a
        # caller or a job script can act on it instead of parsing a traceback.
        # ImportError is here because --T/--Pamb needs CoolProp while the rest of
        # the CLI does not; an environment predating requirements.txt got a
        # 25-line traceback whose actionable line was the last one.
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
