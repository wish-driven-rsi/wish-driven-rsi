"""Static checks of the exploratory r5 model-swap notebook, its runbook section and its plan.

The notebook needs an A100 and vLLM, so these tests pin what can be checked offline: valid
JSON with compiling, unexecuted cells; the r5 parameters (model, five conditions, r3's seed,
three shards, one per sample index, and the 50-unit compute cap); the frozen inputs (the
committed r3 smoothing and the
v2 detector, with no smoothing or refit step); the identity check that expects r3's endpoint
with only the model swapped; and the absence of token literals.  The last test runs the
``runner pilot`` command the notebook issues as a ``--dry-run`` and checks the resulting
config is r3's design with the 14B generator.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from wishrec.analysis.model_swap import SWAP_CONDITIONS
from wishrec.harness import runner

NOTEBOOK = Path("notebooks/colab_a100_r5_model_swap.ipynb")
RUNBOOK = Path("COLAB.md")
R3 = Path("results/runs/r3-pilot")
SMOOTHED = R3 / "smoothing" / "wishes.jsonl"
DETECTOR = Path("results/detector-smoothed-v2/model.json")
MODEL = "Qwen/Qwen3-14B-AWQ"
#: The r3 and r4 notebooks when r5 was added; r5 must not edit them.
FROZEN_NOTEBOOKS = {
    "notebooks/colab_a100_r3.ipynb": (
        "b27461c6843996d04587cc580bf6e2ec20fdb201eed7c57329ffd1c8cf201bb2"
    ),
    "notebooks/colab_a100_r4_heldout.ipynb": (
        "af23cd92d4497e580bcc6fbe085acac09dfd7ef6936394423de8a9bf493dd9a8"
    ),
}


def _notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _code_cells() -> list[str]:
    return ["".join(cell["source"]) for cell in _notebook()["cells"] if cell["cell_type"] == "code"]


def _code() -> str:
    return "\n".join(_code_cells())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_notebook_is_valid_json_with_compiling_unexecuted_code_cells():
    notebook = _notebook()
    assert notebook["nbformat"] == 4
    assert notebook["metadata"]["colab"]["gpuType"] == "A100"
    for index, source in enumerate(_code_cells()):
        compile(source, f"r5-notebook-code-{index}", "exec")
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []


def test_parameters_are_the_r5_design():
    code = _code()
    conditions = ", ".join(f'"{name}"' for name in SWAP_CONDITIONS)
    for line in (
        'RUN_ID = "r5-qwen14b"',
        f'MODEL = "{MODEL}"',
        'BASELINE_MODEL = "Qwen/Qwen3-8B-AWQ"',
        f"CONDITIONS = [{conditions}]",
        "PILOT_TASKS = 100",
        "SAMPLES = 3",
        "SEED = 20261121",
        "SMOKE_LIMIT = 3",
        "SHARDS = 3",
        "COMPUTE_UNIT_CAP = 50.0",
        "COMPUTE_UNITS_PER_GPU_HOUR = 13.0",
        'LEVELS_DIR = "results/levels-v2"',
        'VLLM_PIP_SPEC = "vllm==0.34.0"',
        "VLLM_MAX_MODEL_LEN = 16384",
        'VLLM_GPU_MEMORY_UTILIZATION = "0.90"',
        "ENABLE_NATIVE_TOOL_CALLS = False",
        'EXPECTED_TRANSPORT = "text"',
    ):
        assert line in code, line
    r3_config = json.loads((R3 / "manifest.json").read_text(encoding="utf-8"))["config"]
    assert r3_config["seed"] == 20261121
    assert r3_config["generator"]["model"] == "Qwen/Qwen3-8B-AWQ"


def test_frozen_inputs_are_pinned_and_never_rebuilt():
    code = _code()
    smoothing_sha = _sha256(SMOOTHED)
    detector_sha = _sha256(DETECTOR)
    assert f'EXPECTED_SMOOTHING_SHA256 = "{smoothing_sha}"' in code
    assert f'EXPECTED_DETECTOR_SHA256 = "{detector_sha}"' in code
    r3_config = json.loads((R3 / "manifest.json").read_text(encoding="utf-8"))["config"]
    assert r3_config["smoothing"]["sha256"] == smoothing_sha
    assert 'SMOOTHED_REL = f"{BASELINE_RUN_DIR_REL}/smoothing/wishes.jsonl"' in code
    assert 'BASELINE_RUN_DIR_REL = "results/runs/r3-pilot"' in code
    assert "wishrec.harness.smoothing" not in code
    assert "wishrec.detector.train" not in code


def test_r3_shard_hour_constant_is_derived_from_the_committed_r3_run():
    rows = [
        json.loads(line)
        for line in (R3 / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    total = sum(float(row["duration_s"]) for row in rows)
    five = sum(float(row["duration_s"]) for row in rows if row["condition"] in SWAP_CONDITIONS)
    shard_hours = json.loads((R3 / "gpu_time.json").read_text(encoding="utf-8"))[
        "pilot_shard_hours"
    ]
    expected = shard_hours * five / total
    match = re.search(r"R3_FIVE_CONDITION_SHARD_HOURS = ([0-9.]+)", _code())
    assert match is not None
    assert float(match.group(1)) == pytest.approx(expected, abs=0.001)


def test_the_run_and_smoke_commands_use_the_frozen_inputs_and_explicit_conditions():
    code = _code()
    pilot = code[code.index('"wishrec.harness.runner", "pilot"') :][:700]
    for marker in (
        '"--conditions", *CONDITIONS',
        '"--samples", str(SAMPLES), "--seed", str(SEED)',
        '"--shards", str(SHARDS), "--shard", str(shard)',
        '"--smoothed", SMOOTHED_REL, "--detector", DETECTOR_REL',
        '"--levels", LEVELS_DIR',
    ):
        assert marker in pilot, marker
    smoke = code[code.index('"wishrec.harness.runner", "run"') :][:600]
    for marker in (
        '"--split", "pilot"',
        '"--limit", str(SMOKE_LIMIT), "--samples", "1"',
        '"--conditions", *CONDITIONS, "--seed", str(SEED)',
        '"--smoothed", SMOOTHED_REL',
        '"--detector", DETECTOR_REL',
    ):
        assert marker in smoke, marker
    assert "--force" not in code
    assert '"final"' not in code
    assert '"--split", "heldout"' not in code
    assert "--confirm-heldout" not in code


def test_identity_check_expects_r3_with_only_the_model_swapped():
    code = _code()
    assert 'EXPECTED_GENERATOR = dict(baseline_config["generator"], model=MODEL)' in code
    assert 'EXPECTED_FRONTIER = dict(baseline_config["frontier"], model=MODEL)' in code
    assert "GENERATOR_IDENTITY != EXPECTED_GENERATOR" in code
    assert 'MODEL not in PROBE["models"]["models"]' in code
    assert "r2b_config" not in code


def test_compute_cap_stops_before_a_shard_that_would_exceed_it():
    code = _code()
    loop = code[code.index("for shard in range(SHARDS):") :]
    cap = loop.index('CAP_PROJECTION["projected_units"] > COMPUTE_UNIT_CAP')
    assert cap < loop.index('"wishrec.harness.runner", "pilot"')
    assert "break" in loop[cap : cap + 600]
    assert '"stopped_by_cap": CAP_STOPPED' in code


def test_steps_run_in_order():
    code = _code()
    markers = [
        "nvidia-smi",
        '"uv", "sync", "--frozen"',
        "wishrec.materialize",
        '"serve", MODEL',
        '"wishrec.harness.endpoint_check"',
        "EXPECTED_SMOOTHING_SHA256:",
        '"wishrec.harness.runner", "run"',
        '"wishrec.harness.runner", "pilot"',
        '"wishrec.harness.report"',
        '"wishrec.analysis.model_swap"',
        '"git", "checkout", "-B", RESULTS_BRANCH',
    ]
    positions = [code.index(marker) for marker in markers]
    assert positions == sorted(positions)


def test_results_never_touch_r3_r4_or_the_detector():
    code = _code()
    assert "RESULT_PATHS = [RUN_DIR_REL, SMOKE_DIR_REL, ANALYSIS_DIR_REL]" in code
    assert 'RESULTS_BRANCH = "results/r5-qwen14b"' in code
    assert 'ANALYSIS_DIR_REL = "results/analysis-r5"' in code
    assert '"--output", "results/detector' not in code
    assert '"--output", "results/runs/r3' not in code
    assert '"--output-dir", "results/analysis-r3' not in code
    for path, digest in FROZEN_NOTEBOOKS.items():
        assert _sha256(Path(path)) == digest, path


def test_notebook_never_embeds_a_token_literal():
    text = NOTEBOOK.read_text(encoding="utf-8")
    for pattern in (r"ghp_[A-Za-z0-9]{20,}", r"github_pat_[A-Za-z0-9_]{20,}", r"hf_[A-Za-z]{30,}"):
        assert not re.search(pattern, text), pattern
    assert "print(GITHUB_TOKEN" not in text
    assert "print(HF_TOKEN" not in text


def test_runbook_has_the_r5_section():
    text = RUNBOOK.read_text(encoding="utf-8")
    section = text[text.index("## Exploratory model swap (r5)") :]
    for marker in (
        "notebooks/colab_a100_r5_model_swap.ipynb",
        "not preregistered",
        MODEL,
        "1,500",
        "stakeholder",
        "self-check",
        "COMPUTE_UNIT_CAP",
        "compute units",
        "wishrec.analysis.model_swap",
        "local_fake_dry_run.py --model-swap",
    ):
        assert marker in section, marker


def test_pilot_dry_run_plan_is_r3_with_the_14b_generator(tmp_path, monkeypatch, capsys):
    """The notebook's ``runner pilot`` command, as a dry run, gives r3's design on 14B."""
    for name, value in {
        "VLLM_BASE_URL": "http://127.0.0.1:8000/v1",
        "VLLM_MODEL": MODEL,
        "VLLM_TOOL_MODE": "text",
        "VLLM_TEMPERATURE": "0.7",
        "VLLM_TOP_P": "0.95",
        "VLLM_ENABLE_THINKING": "false",
    }.items():
        monkeypatch.setenv(name, value)
    for name in ("VLLM_FRONTIER_BASE_URL", "VLLM_FRONTIER_MODEL"):
        monkeypatch.delenv(name, raising=False)
    argv = [
        "pilot",
        "--run-id",
        "r5-qwen14b",
        "--levels",
        "results/levels-v2",
        "--conditions",
        *SWAP_CONDITIONS,
        "--samples",
        "3",
        "--seed",
        "20261121",
        "--shards",
        "2",
        "--shard",
        "0",
        "--smoothed",
        str(SMOOTHED),
        "--detector",
        str(DETECTOR),
        "--output",
        str(tmp_path / "r5"),
        "--dry-run",
    ]
    assert runner.main(argv) == 0
    plan = json.loads(capsys.readouterr().out)
    config = plan["config"]
    r3_config = json.loads((R3 / "manifest.json").read_text(encoding="utf-8"))["config"]
    assert plan["units"] == 1500
    assert plan["shard"] == {"index": 0, "count": 2, "units": 750}
    assert config["conditions"] == list(SWAP_CONDITIONS)
    assert config["generator"] == dict(r3_config["generator"], model=MODEL)
    assert config["frontier"]["model"] == MODEL
    for field in ("task_keys", "seed", "sample_indices", "levels_tasks_sha256", "smoothing"):
        assert config[field] == r3_config[field], field
    assert config["detector"]["sha256"] == r3_config["detector"]["sha256"]
    assert not (tmp_path / "r5").exists()


def test_shards_equal_samples_so_a_cap_stop_leaves_complete_samples():
    """Units are ordered (condition, task, sample) and sharded by index % SHARDS.

    With SHARDS == SAMPLES each shard is exactly one sample index for every task and
    condition, so stopping at the compute cap after k shards leaves k complete samples.
    """
    samples, shards, conditions, tasks = 3, 3, 5, 100
    planned = [(c, t, s) for c in range(conditions) for t in range(tasks) for s in range(samples)]
    for shard in range(shards):
        assert {s for index, (_, _, s) in enumerate(planned) if index % shards == shard} == {shard}
