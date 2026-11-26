"""pyproject.toml makes `pip install` (from the git URL, per README)
possible for users who only want predictions.

Written BEFORE pyproject.toml existed. Static checks only -- this does not
actually run `pip install .`, it parses the file and cross-checks it against
the real package, so a typo'd entry point or extra fails fast without a full
install/build round-trip.
"""
import importlib
import pathlib

try:
    import tomllib
except ImportError:  # Python < 3.11
    import tomli as tomllib

REPO = pathlib.Path(__file__).resolve().parent.parent
PYPROJECT = REPO / "pyproject.toml"


def _load():
    with open(PYPROJECT, "rb") as f:
        return tomllib.load(f)


def test_pyproject_exists_and_parses():
    assert PYPROJECT.exists(), "pyproject.toml is required for `pip install`"
    _load()  # raises on invalid TOML


def test_package_name_is_sprayvae():
    assert _load()["project"]["name"] == "sprayvae"


def test_base_dependencies_are_the_lean_inference_set_not_the_full_research_stack():
    """requirements.txt covers the whole research pipeline (scikit-learn,
    openpyxl, cairosvg, mlflow, ...). A colleague who just wants to run
    predictions should not need any of that -- only what sprayvae.inference
    and the CLI actually import (see sprayvae/conditions.py, width.py)."""
    deps = " ".join(_load()["project"]["dependencies"]).lower()
    for expected in ("numpy",):
        assert expected in deps, f"{expected} is imported by sprayvae.inference"
    for excluded in ("scikit-learn", "openpyxl", "cairosvg", "mlflow", "pandas"):
        assert excluded not in deps, (
            f"{excluded} is a research-pipeline dependency, not needed for inference "
            f"-- keep the base install lean (see requirements.txt for the full set)")


def test_web_extra_is_optional_not_a_base_dependency():
    """A CLI-only `pip install sprayvae` must not pull in a web framework --
    same optional-dependency pattern this repo already uses for mlflow."""
    data = _load()["project"]
    base_deps = " ".join(data["dependencies"]).lower()
    assert "fastapi" not in base_deps

    web_extra = " ".join(data["optional-dependencies"]["web"]).lower()
    assert "fastapi" in web_extra
    assert "uvicorn" in web_extra


def test_console_script_entry_point_resolves_to_a_real_callable():
    entry = _load()["project"]["scripts"]["sprayvae"]
    module_name, func_name = entry.split(":")
    mod = importlib.import_module(module_name)
    assert callable(getattr(mod, func_name))
