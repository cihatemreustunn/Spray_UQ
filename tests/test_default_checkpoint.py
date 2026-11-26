"""cvae_final3_prod ships with the repo so `pip install sprayvae` + `python -m sprayvae predict` or
`serve` works with zero extra setup for anyone who just cloned it --
unlike every other (larger, experiment-only) checkpoint under
Models/cvae/checkpoints/, which stays gitignored.

Written BEFORE the .gitignore exception was added: on an unmodified clone
this file is present on disk (nothing here deletes checkpoints) but
untracked, so `git ls-files` does not know about it and this test is red.
"""
import pathlib
import subprocess

REPO = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = "Models/cvae/checkpoints/cvae_final3_prod/last.pt"


def test_default_checkpoint_is_tracked_in_git():
    result = subprocess.run(
        ["git", "ls-files", "--error-unmatch", DEFAULT_CHECKPOINT],
        cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0, (
        f"{DEFAULT_CHECKPOINT} must be a .gitignore exception to "
        f"Models/cvae/checkpoints/ -- a fresh clone needs it for the CLI/web "
        f"UI to work without a separate download step. git says: {result.stderr}")


def test_default_checkpoint_exists_on_disk():
    assert (REPO / DEFAULT_CHECKPOINT).exists()
