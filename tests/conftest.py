"""Import paths for the test suite.

The shared, unit-tested code now lives in the `sprayvae` package at the repo
root, so that is what has to be importable (`pip install -e .` also does this).

Models/widthcorrelation/ stays on the path because `gaussian_fit.py` has not
been moved into the package yet: it is Stage 1 of the width-correlation
pipeline and is imported by scripts there by bare name.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HERE)

for _path in (_REPO_ROOT, os.path.join(_REPO_ROOT, "Models", "widthcorrelation")):
    if _path not in sys.path:
        sys.path.insert(0, _path)
