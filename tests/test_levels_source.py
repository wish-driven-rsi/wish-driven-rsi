"""Every harness step can target a levels artifact other than the v1 default.

The r3 pilot reads ``results/levels-v2`` and ``data/derived/levels-v2``; v1 stays the
default.  These tests use a tiny temporary levels directory (no derived data or network
needed) plus the committed v1/v2 manifests for the path resolution.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from fakes import FakeDetector, FakeEndpoint, generic_response
from wishrec.config import DERIVED_DIR, LEVELS_DIR, REPO_ROOT
from wishrec.harness import report, runner, smoothing
from wishrec.harness.conditions import resolve_conditions
from wishrec.harness.config import EndpointConfig
from wishrec.harness.llm import LLMClient
from wishrec.harness.models import LevelsSource, load_tasks, resolve_levels

V2_DIR = REPO_ROOT / "results" / "levels-v2"
DERIVED_TEST = "from solution import add\n"
_DERIVED_SHA256 = hashlib.sha256(DERIVED_TEST.encode("utf-8")).hexdigest()


def _record(key: str = "tmp/add", split: str = "pilot") -> dict:
    """A minimal kept-task record; derived-file hashes are omitted so none is checked."""
    return {
        "key": key,
        "source": "humanevalplus",
        "source_task_id": key.split("/")[-1],
        "entry_point": "add",
        "split": split,
        "stub": "def add(a, b):\n    pass\n",
        "fields": {
            "intent": "Add two integers.",
            "signature_types": "def add(a: int, b: int) -> int",
            "examples": "",
            "constraints": "",
            "error_behaviour": "",
        },
        "field_presence": {
            "intent": True,
            "signature_types": True,
            "examples": False,
            "constraints": False,
            "error_behaviour": False,
        },
        "levels": {"L0": "Add.", "L1": "Add.", "L2": "Add.", "L3": "Add two integers."},
        "visible_asserts": "assert add(1, 2) == 3",
        "visible_asserts_count": 1,
        "visible_test_sha256": _DERIVED_SHA256,
        "hidden_test_sha256": _DERIVED_SHA256,
        "canonical_sha256": "",
    }


def _levels_dir(tmp_path: Path, *, derived: bool = True, records: list[dict] | None = None) -> Path:
    """Write ``tasks.jsonl``, ``manifest.json`` and (optionally) derived tests under tmp."""
    levels = tmp_path / "levels-x"
    levels.mkdir()
    derived_dir = tmp_path / "derived-x"
    records = records or [_record()]
    (levels / "tasks.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    manifest = {"parsing": {"parse_protocol": "v2", "visible_tests": "inputs_only"}}
    if derived:
        manifest["artifacts"] = {"derived_dir": str(derived_dir)}
    (levels / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for record in records:
        task_dir = derived_dir / record["source"] / record["source_task_id"]
        task_dir.mkdir(parents=True)
        (task_dir / "visible_test.py").write_text(DERIVED_TEST, encoding="utf-8")
        (task_dir / "hidden_test.py").write_text(DERIVED_TEST, encoding="utf-8")
    return levels


def test_default_levels_are_the_committed_v1_artifact():
    levels = resolve_levels()
    assert levels.tasks_path == LEVELS_DIR / "tasks.jsonl"
    assert levels.manifest_path == LEVELS_DIR / "manifest.json"
    assert levels.derived_root == DERIVED_DIR
    assert levels.protocol == "v1"


def test_v2_levels_take_the_derived_dir_and_protocol_from_the_manifest():
    levels = resolve_levels(Path("results/levels-v2"))
    assert levels.tasks_path == V2_DIR / "tasks.jsonl"
    assert levels.derived_root == REPO_ROOT / "data" / "derived" / "levels-v2"
    assert levels.protocol == "v2"
    identity = levels.identity()
    manifest = json.loads((V2_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert identity["tasks_path"] == "results/levels-v2/tasks.jsonl"
    assert identity["manifest_path"] == "results/levels-v2/manifest.json"
    assert identity["derived_dir"] == "data/derived/levels-v2"
    assert identity["tasks_sha256"] == manifest["artifacts"]["tasks_sha256"]
    assert (
        identity["manifest_sha256"]
        == hashlib.sha256((V2_DIR / "manifest.json").read_bytes()).hexdigest()
    )
    assert identity["parse_protocol"] == "v2"
    assert identity["visible_tests"] == "inputs_only"


def test_a_tasks_jsonl_path_resolves_to_its_directory():
    assert resolve_levels(V2_DIR / "tasks.jsonl").tasks_path == V2_DIR / "tasks.jsonl"


def test_an_explicit_derived_dir_wins(tmp_path):
    levels = resolve_levels(V2_DIR, tmp_path / "elsewhere")
    assert levels.derived_root == tmp_path / "elsewhere"


def test_levels_without_a_derived_dir_must_name_one(tmp_path):
    directory = _levels_dir(tmp_path, derived=False)
    with pytest.raises(ValueError, match="--derived"):
        resolve_levels(directory)


def test_load_tasks_reads_records_and_derived_tests_from_another_levels_dir(tmp_path):
    levels = resolve_levels(_levels_dir(tmp_path))
    tasks = load_tasks(
        split="pilot", tasks_path=levels.tasks_path, derived_root=levels.derived_root
    )
    assert [task.key for task in tasks] == ["tmp/add"]
    assert tasks[0].visible_test == DERIVED_TEST


def test_runner_cli_selects_tasks_from_the_requested_levels(tmp_path, capsys):
    directory = _levels_dir(tmp_path)
    code = runner.main(
        [
            *("run", "--run-id", "levels-cli", "--levels", str(directory)),
            *("--conditions", "H0", "--dry-run"),
        ]
    )
    assert code == 0
    planned = json.loads(capsys.readouterr().out)
    assert planned["config"]["task_keys"] == ["tmp/add"]
    assert planned["levels"]["tasks_path"].endswith("levels-x/tasks.jsonl")


def _run(tmp_path: Path, levels: LevelsSource | None, **extra) -> dict:
    tasks = (
        load_tasks(split="pilot", tasks_path=levels.tasks_path, derived_root=levels.derived_root)
        if levels is not None
        else [_fake_task()]
    )
    return runner.run_units(
        tasks=tasks,
        conditions=resolve_conditions(["H0"]),
        run_id="levels-run",
        output_dir=tmp_path / "run",
        samples=1,
        workers=1,
        levels=levels,
        progress=lambda message: None,
        **extra,
    )


def _fake_task():
    from fakes import make_task

    return make_task()


def test_run_manifest_records_the_levels_it_used(tmp_path, monkeypatch):
    levels = resolve_levels(_levels_dir(tmp_path))
    with FakeEndpoint(handler=generic_response) as endpoint:
        monkeypatch.setenv("VLLM_BASE_URL", endpoint.base_url)
        monkeypatch.setenv("VLLM_TOOL_MODE", "auto")
        monkeypatch.setattr(runner, "load_default_detector", FakeDetector)
        result = _run(tmp_path, levels)
    recorded = result["manifest"]["levels"]
    assert recorded == levels.identity()
    assert recorded["tasks_sha256"] == hashlib.sha256(levels.tasks_path.read_bytes()).hexdigest()
    stored = json.loads((tmp_path / "run" / "manifest.json").read_text(encoding="utf-8"))
    assert stored["levels"] == recorded
    assert stored["level_manifest_sha256"] == runner.sha256_text(
        json.dumps(levels.manifest(), sort_keys=True)
    )


def test_default_run_records_the_v1_levels(tmp_path, monkeypatch):
    with FakeEndpoint(handler=generic_response) as endpoint:
        monkeypatch.setenv("VLLM_BASE_URL", endpoint.base_url)
        monkeypatch.setenv("VLLM_TOOL_MODE", "auto")
        monkeypatch.setattr(runner, "load_default_detector", FakeDetector)
        result = _run(tmp_path, None)
    assert result["manifest"]["levels"]["tasks_path"] == "results/levels/tasks.jsonl"


def test_resuming_a_run_on_other_levels_is_refused(tmp_path, monkeypatch):
    first = resolve_levels(_levels_dir(tmp_path))
    with FakeEndpoint(handler=generic_response) as endpoint:
        monkeypatch.setenv("VLLM_BASE_URL", endpoint.base_url)
        monkeypatch.setenv("VLLM_TOOL_MODE", "auto")
        monkeypatch.setattr(runner, "load_default_detector", FakeDetector)
        _run(tmp_path, first)
        # Same task keys and config, different levels content.
        changed = _record()
        changed["visible_asserts"] = "assert add(2, 2) == 4"
        other_root = tmp_path / "other"
        other_root.mkdir()
        second = resolve_levels(_levels_dir(other_root, records=[changed]))
        with pytest.raises(RuntimeError, match="levels"):
            _run(tmp_path, second)


def test_smoothing_cli_reads_and_records_the_requested_levels(tmp_path, monkeypatch):
    directory = _levels_dir(tmp_path, records=[_record("tmp/a"), _record("tmp/b", "train")])
    with FakeEndpoint(handler=generic_response) as endpoint:
        monkeypatch.setenv("VLLM_BASE_URL", endpoint.base_url)
        monkeypatch.setenv("VLLM_TOOL_MODE", "auto")
        code = smoothing.main(
            [
                *("--run-id", "levels-smooth", "--levels", str(directory)),
                *("--output", str(tmp_path / "smoothing"), "--workers", "1"),
            ]
        )
    assert code == 0
    manifest = json.loads((tmp_path / "smoothing" / "manifest.json").read_text())
    assert manifest["tasks_completed"] == 2
    assert manifest["levels"] == resolve_levels(directory).identity()


def test_report_reads_the_tasks_recorded_in_the_run_manifest(tmp_path):
    directory = _levels_dir(tmp_path)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text(
        json.dumps({"levels": resolve_levels(directory).identity()}), encoding="utf-8"
    )
    assert report.levels_tasks_path([run_dir]) == directory / "tasks.jsonl"


def test_report_defaults_to_v1_for_a_manifest_without_levels(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "manifest.json").write_text("{}", encoding="utf-8")
    assert report.levels_tasks_path([run_dir]) is None


def test_report_refuses_runs_on_different_levels(tmp_path):
    first = _levels_dir(tmp_path)
    other_root = tmp_path / "other"
    other_root.mkdir()
    changed = _record()
    changed["visible_asserts"] = "assert add(2, 2) == 4"
    second = _levels_dir(other_root, records=[changed])
    runs = []
    for name, directory in (("a", first), ("b", second)):
        run_dir = tmp_path / name
        run_dir.mkdir()
        (run_dir / "manifest.json").write_text(
            json.dumps({"levels": resolve_levels(directory).identity()}), encoding="utf-8"
        )
        runs.append(run_dir)
    with pytest.raises(ValueError, match="different levels"):
        report.levels_tasks_path(runs)


def _changed_levels(tmp_path: Path, name: str = "other") -> LevelsSource:
    """Levels with the same task key as ``_record()`` but different record content."""
    changed = _record()
    changed["visible_asserts"] = "assert add(2, 2) == 4"
    root = tmp_path / name
    root.mkdir()
    return resolve_levels(_levels_dir(root, records=[changed]))


def test_a_forced_shard_on_other_levels_drops_the_old_levels_units(tmp_path, monkeypatch):
    first = resolve_levels(_levels_dir(tmp_path))
    second = _changed_levels(tmp_path)

    def run(levels: LevelsSource, shard: int, **extra) -> dict:
        return runner.run_units(
            tasks=load_tasks(
                split="pilot", tasks_path=levels.tasks_path, derived_root=levels.derived_root
            ),
            conditions=resolve_conditions(["H0"]),
            run_id="levels-shards",
            output_dir=tmp_path / "run",
            samples=2,
            shard=shard,
            shards=2,
            levels=levels,
            progress=lambda message: None,
            **extra,
        )

    with FakeEndpoint(handler=generic_response) as endpoint:
        monkeypatch.setenv("VLLM_BASE_URL", endpoint.base_url)
        monkeypatch.setenv("VLLM_TOOL_MODE", "auto")
        monkeypatch.setattr(runner, "load_default_detector", FakeDetector)
        run(first, 0)
        assert run(first, 1)["summary"]["units"] == 2
        # Shard 1's unit was made from the first levels; it must not count for the second.
        result = run(second, 0, force=True)
    assert result["summary"]["units"] == 1
    assert result["manifest"]["status"] == "partial"
    results = (tmp_path / "run" / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(results) == 1


def test_report_refuses_a_legacy_v1_run_mixed_with_other_levels(tmp_path):
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "manifest.json").write_text("{}", encoding="utf-8")
    recorded = tmp_path / "recorded"
    recorded.mkdir()
    (recorded / "manifest.json").write_text(
        json.dumps({"levels": resolve_levels(_levels_dir(tmp_path)).identity()}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="different levels"):
        report.levels_tasks_path([legacy, recorded])


def test_report_accepts_a_legacy_run_beside_a_recorded_v1_run(tmp_path):
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "manifest.json").write_text("{}", encoding="utf-8")
    recorded = tmp_path / "recorded"
    recorded.mkdir()
    (recorded / "manifest.json").write_text(
        json.dumps({"levels": resolve_levels().identity()}), encoding="utf-8"
    )
    assert report.levels_tasks_path([legacy, recorded]) == LEVELS_DIR / "tasks.jsonl"


def _smooth(levels: LevelsSource, output: Path, base_url: str, *, force: bool = False) -> None:
    tasks = load_tasks(split="pilot", tasks_path=levels.tasks_path, require_derived=False)
    llm = LLMClient(EndpointConfig(base_url=base_url, model="fake"))
    smoothing.smooth_tasks(
        tasks, llm, output, levels=levels, force=force, progress=lambda message: None
    )


def test_smoothing_refuses_to_resume_records_made_from_other_levels(tmp_path):
    first = resolve_levels(_levels_dir(tmp_path))
    changed = _record()
    changed["levels"]["L3"] = changed["fields"]["intent"] = "Add two numbers."
    root = tmp_path / "other"
    root.mkdir()
    second = resolve_levels(_levels_dir(root, records=[changed]))
    output = tmp_path / "smoothing"
    with FakeEndpoint(handler=generic_response) as endpoint:
        _smooth(first, output, endpoint.base_url)
        with pytest.raises(RuntimeError, match="--force"):
            _smooth(second, output, endpoint.base_url)
        _smooth(second, output, endpoint.base_url, force=True)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["levels"]["tasks_sha256"] == second.identity()["tasks_sha256"]
    record = json.loads((output / "wishes.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert record["raw_wish"] == "Add two numbers."


def test_smoothing_refuses_other_levels_even_with_identical_wishes(tmp_path):
    first = resolve_levels(_levels_dir(tmp_path))
    second = _changed_levels(tmp_path)  # same L3 and split, different tasks.jsonl
    output = tmp_path / "smoothing"
    with FakeEndpoint(handler=generic_response) as endpoint:
        _smooth(first, output, endpoint.base_url)
        with pytest.raises(RuntimeError, match="--force"):
            _smooth(second, output, endpoint.base_url)


def test_an_interrupted_forced_switch_resumes_on_the_new_levels(tmp_path, monkeypatch):
    def two_tasks(content: str) -> list[dict]:
        records = [_record("tmp/a"), _record("tmp/b")]
        for record in records:
            record["visible_asserts"] = content
        return records

    first = resolve_levels(_levels_dir(tmp_path, records=two_tasks("assert add(1, 2) == 3")))
    root = tmp_path / "other"
    root.mkdir()
    second = resolve_levels(_levels_dir(root, records=two_tasks("assert add(2, 2) == 4")))
    output = tmp_path / "smoothing"
    real_smooth_one = smoothing._smooth_one
    calls = []

    def dies_on_the_second_call(task, llm):
        calls.append(task.key)
        if len(calls) == 2:
            raise SystemExit("session killed")  # bypasses the per-task error handling
        return real_smooth_one(task, llm)

    with FakeEndpoint(handler=generic_response) as endpoint:
        _smooth(first, output, endpoint.base_url)
        monkeypatch.setattr(smoothing, "_smooth_one", dies_on_the_second_call)
        tasks = load_tasks(split="pilot", tasks_path=second.tasks_path, require_derived=False)
        llm = LLMClient(EndpointConfig(base_url=endpoint.base_url, model="fake"))
        with pytest.raises(SystemExit):
            smoothing.smooth_tasks(
                tasks, llm, output, levels=second, force=True, workers=1, progress=print
            )
        monkeypatch.setattr(smoothing, "_smooth_one", real_smooth_one)
        # The one durable record belongs to the second levels, so a plain resume continues.
        _smooth(second, output, endpoint.base_url)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["levels"]["tasks_sha256"] == second.identity()["tasks_sha256"]
    assert manifest["tasks_completed"] == 2
