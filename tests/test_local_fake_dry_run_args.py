"""Argument checks of ``scripts/local_fake_dry_run.py`` (no endpoint is started).

``--model-swap`` dry-runs the exploratory r5 path, whose comparison with r3 refuses any run
whose levels or sample indices differ from r3's.  The flag therefore implies r3's design
(levels-v2 and 3 samples; the pilot split, seed 20261121 and the five primary conditions are
fixed by the model-swap path) and refuses an explicit conflicting ``--levels`` or
``--samples`` before any compute is spent.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "local_fake_dry_run.py"


@pytest.fixture(scope="module")
def dry_run() -> ModuleType:
    """Import the script as a module without running ``main``."""
    spec = importlib.util.spec_from_file_location("local_fake_dry_run", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_model_swap_implies_the_r5_design_defaults(dry_run):
    args = dry_run.parse_args(["--model-swap"])
    assert args.levels.resolve() == (dry_run.REPO_ROOT / "results" / "levels-v2").resolve()
    assert args.samples == 3
    assert dry_run.SWAP_SEED == 20261121
    assert dry_run.model_swap.SWAP_CONDITIONS == ("B1", "H0", "H2", "H3", "DISCARD")


def test_model_swap_accepts_the_r5_design_given_explicitly(dry_run):
    args = dry_run.parse_args(["--model-swap", "--levels", "results/levels-v2", "--samples", "3"])
    assert args.samples == 3


@pytest.mark.parametrize(
    "extra",
    [["--levels", "results/levels"], ["--samples", "1"], ["--samples", "5"]],
)
def test_model_swap_refuses_a_conflicting_design(dry_run, extra, capsys):
    with pytest.raises(SystemExit):
        dry_run.parse_args(["--model-swap", *extra])
    assert "--model-swap" in capsys.readouterr().err


def test_other_modes_keep_their_defaults(dry_run):
    args = dry_run.parse_args([])
    assert args.levels is None
    assert args.samples == 1
    args = dry_run.parse_args(["--heldout", "--levels", "results/levels-v2", "--samples", "3"])
    assert args.samples == 3
