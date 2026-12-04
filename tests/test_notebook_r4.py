"""Static checks of the r4 held-out Colab notebook and its runbook section.

The notebook needs an A100 and vLLM, so these tests pin what can be checked offline. They
cover valid JSON with compiling cells, the preregistered plan as the default, the guarded
smoothing and ``runner final`` commands, the frozen detector (no refit), the smoke run on
pilot tasks only, and the absence of token literals.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from wishrec.harness.heldout import (
    FROZEN_DETECTOR,
    HELDOUT_CONDITIONS,
    HELDOUT_RUN_ID,
    HELDOUT_SAMPLES,
    HELDOUT_SEED,
)

NOTEBOOK = Path("notebooks/colab_a100_r4_heldout.ipynb")
PREREGISTRATION = Path("docs/preregistration-heldout.md")
RUNBOOK = Path("COLAB.md")


def _notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _code_cells() -> list[str]:
    return ["".join(cell["source"]) for cell in _notebook()["cells"] if cell["cell_type"] == "code"]


def _code() -> str:
    return "\n".join(_code_cells())


def test_notebook_is_valid_json_with_compiling_unexecuted_code_cells():
    notebook = _notebook()
    assert notebook["nbformat"] == 4
    for index, source in enumerate(_code_cells()):
        compile(source, f"r4-notebook-code-{index}", "exec")
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []


def test_defaults_are_the_preregistered_plan():
    code = _code()
    assert f'RUN_ID = "{HELDOUT_RUN_ID}"' in code
    conditions = ", ".join(f'"{name}"' for name in HELDOUT_CONDITIONS)
    assert f"CONDITIONS = [{conditions}]" in code
    assert f"SAMPLES = {HELDOUT_SAMPLES}" in code
    assert f"SEED = {HELDOUT_SEED}" in code
    assert f'PREREGISTRATION = "{PREREGISTRATION}"' in code
    detector_sha = hashlib.sha256(FROZEN_DETECTOR.read_bytes()).hexdigest()
    assert f'EXPECTED_DETECTOR_SHA256 = "{detector_sha}"' in code
    assert detector_sha in PREREGISTRATION.read_text(encoding="utf-8")


def test_the_run_goes_through_the_guarded_final_command():
    code = _code()
    final = code[code.index('"wishrec.harness.runner", "final"') :][:900]
    for marker in (
        '"--confirm-heldout"',
        '"--preregistration", PREREGISTRATION',
        '"--detector", DETECTOR_REL, "--detector-sha256", EXPECTED_DETECTOR_SHA256',
        '"--smoothed", SMOOTHED_REL',
        '"--conditions", *CONDITIONS',
        '"--seed", str(SEED)',
    ):
        assert marker in final, marker
    assert '"wishrec.harness.runner", "pilot"' not in code
    assert "--force" not in code


def test_heldout_smoothing_is_guarded_and_the_detector_is_never_refit():
    code = _code()
    smoothing = code[code.index('"--splits", "heldout"') - 300 :][:700]
    assert '"--confirm-heldout", "--preregistration", PREREGISTRATION' in smoothing
    assert "wishrec.detector.train" not in code
    assert 'DETECTOR_REL = "results/detector-smoothed-v2/model.json"' in code
    assert code.count("--splits") == 1


def test_the_smoke_run_uses_pilot_tasks_and_committed_smoothing():
    code = _code()
    smoke = code[code.index('"wishrec.harness.runner", "run"') :][:600]
    assert '"--split", "pilot"' in smoke
    assert '"--smoothed", PILOT_SMOOTHED_REL' in smoke
    assert '"--detector", DETECTOR_REL' in smoke
    assert 'PILOT_SMOOTHED_REL = "results/runs/r3-pilot/smoothing/wishes.jsonl"' in code
    assert Path("results/runs/r3-pilot/smoothing/wishes.jsonl").is_file()


def test_steps_run_in_order():
    code = _code()
    markers = [
        "check_preregistration(",
        '"wishrec.harness.endpoint_check"',
        '"wishrec.harness.runner", "run"',
        '"--splits", "heldout"',
        '"wishrec.harness.runner", "final"',
        '"wishrec.harness.report"',
        '"wishrec.analysis.heldout_confirmatory"',
        '"git", "checkout", "-B", RESULTS_BRANCH',
    ]
    positions = [code.index(marker) for marker in markers]
    assert positions == sorted(positions)


def test_results_never_touch_the_detector_or_pilot_artifacts():
    code = _code()
    assert "RESULT_PATHS = [RUN_DIR_REL, SMOKE_DIR_REL]" in code
    assert 'RESULTS_BRANCH = "results/r4-heldout"' in code
    assert '"--output", "results/detector' not in code
    assert '"--output", "results/runs/r3' not in code


def test_notebook_never_embeds_a_token_literal():
    text = NOTEBOOK.read_text(encoding="utf-8")
    for pattern in (r"ghp_[A-Za-z0-9]{20,}", r"github_pat_[A-Za-z0-9_]{20,}", r"hf_[A-Za-z]{30,}"):
        assert not re.search(pattern, text), pattern
    assert "print(GITHUB_TOKEN" not in text
    assert "print(HF_TOKEN" not in text


def test_runbook_has_the_r4_section():
    text = RUNBOOK.read_text(encoding="utf-8")
    section = text[text.index("## Held-out evaluation (r4)") :]
    for marker in (
        "notebooks/colab_a100_r4_heldout.ipynb",
        "docs/preregistration-heldout.md",
        "--confirm-heldout",
        "frozen",
        "4,500",
        "compute units",
        "results/r4-heldout",
        "local_fake_dry_run.py --heldout",
    ):
        assert marker in section, marker
