"""Static checks of the r3 (v2) Colab notebook and its runbook section.

The notebook cannot run in CI (it needs an A100 and vLLM), so these tests pin what can be
checked offline: valid JSON, compiling code cells, the step order, the v2 data and the
R2b serving parameters, and the absence of token literals.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

NOTEBOOK = Path("notebooks/colab_a100_r3.ipynb")
V1_NOTEBOOK = Path("notebooks/colab_a100_vllm.ipynb")
RUNBOOK = Path("COLAB.md")
LEVELS_V2 = Path("results/levels-v2")
R2B = Path("results/runs/r2b-pilot")
#: The v1 R2b notebook at the commit the r3 notebook was added; r3 must not edit it.
V1_NOTEBOOK_SHA256 = "a455cadab613e0a4afb7960bbbb4b392d0e16a6144e34ff67eeb084e81fcd996"


def _notebook() -> dict:
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def _sources() -> list[str]:
    return ["".join(cell["source"]) for cell in _notebook()["cells"]]


def _code() -> str:
    cells = _notebook()["cells"]
    return "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")


def test_notebook_is_valid_json_with_compiling_code_cells():
    notebook = _notebook()
    assert notebook["nbformat"] == 4
    assert len(notebook["cells"]) >= 20
    code_cells = [
        "".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"
    ]
    assert len(code_cells) >= 12
    for index, source in enumerate(code_cells):
        compile(source, f"r3-notebook-code-{index}", "exec")
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []  # committed unexecuted


def test_notebook_runs_every_r3_step_in_order():
    text = "\n".join(_sources())
    steps = (
        "nvidia-smi",
        'get_secret("GITHUB_TOKEN"',
        '"uv", "sync", "--frozen"',
        "wishrec.materialize",
        '"serve", MODEL',
        "wishrec.harness.endpoint_check",
        '"--limit", str(SMOKE_LIMIT)',
        "smoke run failed",
        '"--splits", "train", "pilot"',
        "wishrec.detector.train",
        "the --limit 3 smoke run has not passed",
        '"wishrec.harness.runner", "pilot"',
        "wishrec.harness.report",
        "wishrec.harness.bootstrap",
        "wishrec.analysis.source_baseline",
        "wishrec.analysis.nosolution_causes",
        '"push", "origin"',
        "/compare/",
    )
    positions = []
    for marker in steps:
        assert marker in text, marker
        positions.append(text.index(marker))
    assert positions == sorted(positions), "steps out of order"


def test_notebook_targets_the_v2_data_and_run_ids():
    code = _code()
    sha = hashlib.sha256((LEVELS_V2 / "tasks.jsonl").read_bytes()).hexdigest()
    for marker in (
        'LEVELS_DIR = "results/levels-v2"',
        'DERIVED_DIR = "data/derived/levels-v2"',
        'PARSE_PROTOCOL = "v2"',
        'VISIBLE_TESTS = "inputs_only"',
        f'EXPECTED_LEVELS_SHA256 = "{sha}"',
        'RUN_ID = "r3-pilot"',
        'SMOKE_RUN_ID = "r3-smoke"',
        'DETECTOR_RUN_ID = "r3"',
        'RESULTS_BRANCH = "results/r3-pilot"',
        '"--check-only"',
        '"--levels", LEVELS_DIR',
        "SAMPLES = 3",
        "SMOKE_LIMIT = 3",
        "PERSIST_TO_DRIVE = True",
    ):
        assert marker in code, marker
    manifest = json.loads((LEVELS_V2 / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["parsing"] == {"parse_protocol": "v2", "visible_tests": "inputs_only"}
    # Every runner and smoothing call reads the v2 levels.
    for command in ('"wishrec.harness.runner"', '"wishrec.harness.smoothing"'):
        for match in re.finditer(re.escape(command), code):
            window = code[match.start() : match.start() + 300]
            assert '"--levels", LEVELS_DIR' in window, window
    assert "--split heldout" not in code
    assert '"heldout"' in code  # only in the split-count check


def test_notebook_retries_failed_shards_and_vllm_loads():
    code = _code()
    # A shard is marked done only when its units are error-free.
    assert "MAX_SHARD_ATTEMPTS = 2" in code
    assert "if shard_errors == 0:" in code
    assert "not marked done" in code
    assert code.index("if shard_errors:") < code.index("SHARDS_LOG.open(")
    # A pinned vLLM that installs but cannot serve can be replaced by the fallback.
    assert "USE_VLLM_FALLBACK_NOW = False" in code
    assert "shutil.rmtree(VLLM_ENV)" in code


def test_notebook_never_writes_v1_artifacts():
    code = _code()
    assert 'DETECTOR_DIR_REL = "results/detector-smoothed-v2"' in code
    assert 'ANALYSIS_DIR_REL = "results/analysis-r3"' in code
    assert '"--output", "results/detector-smoothed"' not in code
    assert '"--output", "results/runs/r2b' not in code
    # R2b is read only: its manifest gives the pinned pilot keys and the serving identity.
    assert code.count("results/runs/r2b-pilot/manifest.json") == 1


def test_notebook_matches_the_r2b_serving_setup():
    code = _code()
    environment = json.loads((R2B / "environment.json").read_text(encoding="utf-8"))
    endpoint = json.loads((R2B / "endpoint.json").read_text(encoding="utf-8"))
    assert f'VLLM_PIP_SPEC = "vllm=={environment["vllm_version"]}"' in code
    assert f'MODEL = "{environment["model"]}"' in code
    assert f"VLLM_MAX_MODEL_LEN = {environment['max_model_len']}" in code
    assert 'VLLM_GPU_MEMORY_UTILIZATION = "0.90"' in code
    assert environment["native_tool_flags"] is False
    assert "ENABLE_NATIVE_TOOL_CALLS = False" in code
    assert f'EXPECTED_TRANSPORT = "{endpoint["selected_transport"]}"' in code
    assert 'VLLM_TEMPERATURE="0.7"' in code
    assert 'VLLM_TOP_P="0.95"' in code
    assert 'VLLM_ENABLE_THINKING="false"' in code
    assert 'r2b_config["generator"]' in code


def test_notebook_never_embeds_a_token_literal():
    text = "\n".join(_sources())
    for pattern in (
        r"ghp_[A-Za-z0-9]{20,}",
        r"github_pat_[A-Za-z0-9_]{20,}",
        r"hf_[A-Za-z0-9]{20,}",
        r"sk-[A-Za-z0-9]{20,}",
    ):
        assert not re.search(pattern, text), pattern
    assert "x-access-token:$" not in text
    assert "x-access-token@" not in text
    assert "print(GITHUB_TOKEN" not in text
    assert "print(HF_TOKEN" not in text
    assert "userdata.get(name)" in text


def test_the_v1_notebook_is_unchanged():
    digest = hashlib.sha256(V1_NOTEBOOK.read_bytes()).hexdigest()
    assert digest == V1_NOTEBOOK_SHA256


def test_runbook_has_the_r3_section():
    text = RUNBOOK.read_text(encoding="utf-8")
    assert "## r3 (v2) run" in text
    section = text[text.index("## r3 (v2) run") :]
    for marker in (
        "notebooks/colab_a100_r3.ipynb",
        "A100",
        "GITHUB_TOKEN",
        "HF_TOKEN",
        "Contents",
        "Drive",
        "PERSIST_TO_DRIVE",
        "4\u20135",  # en dash, as written in the runbook
        "compute unit",
        "--limit 3",
        "disconnect",
        "results/r3-pilot",
        "r3-pilot",
        "results/levels-v2",
        "vllm==0.34.0",
        "ALLOW_VLLM_FALLBACK",
        "USE_VLLM_FALLBACK_NOW",
        "marked done only when",
    ):
        assert marker in section, marker
