"""Every third-party module the codebase imports must be declared in
requirements.txt or requirements-dev.txt.

This is a STATIC check -- it parses import statements with `ast` rather than
importing anything, because the numbered pipeline scripts execute real work
at module level (reading CSVs, loading frames) and cannot be imported in CI.

It exists because four packages -- scikit-learn, CoolProp, openpyxl and
cairosvg -- were imported by Stage 1 scripts but never declared, so a fresh
clone could not run the width-correlation pipeline at all. CI stayed green
throughout: ruff is static, and pytest only ever touched the three pure
modules, so nothing imported the scripts that would have failed.
"""
import ast
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent

# import name -> distribution name on PyPI, where they differ
ALIASES = {
    "PIL": "pillow",
    "skimage": "scikit-image",
    "sklearn": "scikit-learn",
    "cv2": "opencv-python",
    "yaml": "pyyaml",
    # tomllib is stdlib only from Python 3.11; CI pins 3.10 (ci.yml), where it
    # is a third-party import satisfied by the tomli backport.
    "tomllib": "tomli",
}

# first-party modules that live next to their importers rather than on PyPI
# (Models/cvae/ and Models/widthcorrelation/ get their own dir on sys.path --
# see conftest.py for why)
FIRST_PARTY = {
    "losses", "calibration", "gaussian_fit", "plot_style",
    "step3a_geometry", "training", "latent", "inside", "sprayvae",
}


# only walk the source trees -- NOT the repo root, which also holds the
# multi-GB gitignored Batch */ capture directories that rglob would stat
# its way through on every test run.
SOURCE_ROOTS = ("sprayvae", "Models", "tests")


def _iter_source_files():
    for root in SOURCE_ROOTS:
        for path in (REPO / root).rglob("*.py"):
            parts = set(path.parts)
            if ".git" in parts or "__pycache__" in parts or ".venv" in parts:
                continue
            yield path


def _top_level_imports():
    """Top-level package name of every import across the repo."""
    names = {}
    for path in _iter_source_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="ignore"))
        except SyntaxError:  # pragma: no cover
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                # level > 0 is a relative import -- always first-party
                mods = [node.module] if node.module and node.level == 0 else []
            else:
                continue
            for m in mods:
                names.setdefault(m.split(".")[0], path.relative_to(REPO))
    return names


def _declared():
    text = ""
    for name in ("requirements.txt", "requirements-dev.txt"):
        f = REPO / name
        if f.exists():
            text += f.read_text(encoding="utf-8").lower()
    return text


def test_every_third_party_import_is_declared():
    declared = _declared()
    undeclared = {}
    for mod, where in _top_level_imports().items():
        if mod in sys.stdlib_module_names or mod in FIRST_PARTY:
            continue
        dist = ALIASES.get(mod, mod).lower()
        if dist not in declared:
            undeclared[mod] = f"{where} (needs '{dist}')"

    assert not undeclared, (
        "imported but not in requirements*.txt -- a fresh clone would fail:\n"
        + "\n".join(f"  {m}: {w}" for m, w in sorted(undeclared.items()))
    )


def test_no_absolute_sandbox_paths():
    """Figure/output scripts must write relative to the repo, not to an
    absolute path from whatever machine they were last edited on.
    """
    bad = []
    for path in _iter_source_files():
        if path.name == pathlib.Path(__file__).name:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for marker in ('"/home/', "'/home/", '"C:\\\\Users', '"/Users/'):
            if marker in text:
                bad.append(f"{path.relative_to(REPO)} contains {marker}")
    assert not bad, "absolute machine-specific paths:\n" + "\n".join(f"  {b}" for b in bad)
