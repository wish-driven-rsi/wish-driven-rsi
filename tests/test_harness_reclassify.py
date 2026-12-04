"""Tests for ``wishrec.harness.reclassify``: legacy context-overflow units become context caps."""

from __future__ import annotations

import json
from pathlib import Path

from wishrec.harness import reclassify as reclassify_module
from wishrec.harness import runner
from wishrec.harness.reclassify import main, reclassify_run

OVERFLOW = (
    "BadRequestError: Error code: 400 - This model's maximum context length is 16384 tokens. "
    "However, your prompt contains at least 16385 input tokens, which exceeds this limit even "
    "without any output tokens. Please reduce the length of the input prompt. "
    "(parameter=input_tokens, value=16385)"
)
CONNECTION = "APIConnectionError: Connection error."
SELF_CHECK_OVERFLOW = f"self_check {OVERFLOW}"
CONFIG = {
    "run_id": "legacy",
    "conditions": ["H0", "H3", "H4"],
    "task_keys": ["t/a"],
    "sample_indices": [0, 1],
    "harness_source_hash": "pre-fix-hash",
}


def _unit(condition: str, sample: int, *, api_error: str = "", passed: bool = False) -> dict:
    trace: list[dict] = [{"event": "no_call_feedback", "turn": 1, "reason": "no_call"}]
    if api_error and not api_error.startswith("self_check"):
        trace.append({"event": "api_error", "error": api_error})
    if api_error.startswith("self_check"):
        trace.append({"event": "self_check_error", "error": api_error[11:]})
    if api_error:
        trace.append({"event": "api_error_final", "error": api_error})
    return {
        "condition": condition,
        "task_key": "t/a",
        "sample_index": sample,
        "status": "complete",
        "config_hash": "digest",
        "pass": passed,
        "bucket": "None" if passed else "NoSolution",
        "turns": 9,
        "turn_cap_hit": False,
        "questions": 0,
        "final_solution": "def f():\n    pass\n",
        "evaluation": {"pass": passed, "bucket": "None" if passed else "NoSolution"},
        "trace_events": trace,
        "totals": {"input_tokens": 1, "output_tokens": 1},
        "api_error": api_error,
    }


def _unit_path(run: Path, condition: str, sample: int) -> Path:
    return run / "units" / condition / str(sample) / "t__a.json"


def _write_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    units = {
        ("H0", 0): _unit("H0", 0, passed=True),
        ("H0", 1): _unit("H0", 1, api_error=OVERFLOW),
        ("H3", 0): _unit("H3", 0, api_error=SELF_CHECK_OVERFLOW),
        ("H4", 0): _unit("H4", 0, api_error=CONNECTION),
    }
    for (condition, sample), unit in units.items():
        path = _unit_path(run, condition, sample)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(unit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest = {
        "run_id": "legacy",
        "config": CONFIG,
        "config_hash": "digest",
        "planned_units": 6,
        "units_planned": 6,
        "units_completed": 1,
        "status": "partial",
        # Planned order is condition x task x sample: H0/1 is index 1 (shard 1 of 2),
        # H4/0 is index 4 (shard 0 of 2).
        "shards": [
            {"index": 0, "count": 2, "errors": 1},
            {"index": 1, "count": 2, "errors": 1},
        ],
        "errors": [f"H0/t/a/1: {OVERFLOW}", f"H4/t/a/0: {CONNECTION}"],
    }
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return run


def _snapshot(run: Path) -> dict[str, bytes]:
    files = (path for path in run.rglob("*") if path.is_file())
    return {str(path.relative_to(run)): path.read_bytes() for path in files}


def test_reclassify_rewrites_a_legacy_overflow_unit_with_provenance(tmp_path):
    run = _write_run(tmp_path)
    before = json.loads(_unit_path(run, "H0", 1).read_text(encoding="utf-8"))

    result = reclassify_run(run)

    assert result["reclassified"] == ["H0/1/t/a"]
    after = json.loads(_unit_path(run, "H0", 1).read_text(encoding="utf-8"))
    assert after["api_error"] == ""
    assert after["context_cap_hit"] is True
    provenance = after["reclassified"]
    assert provenance["from"] == "api_error"
    assert provenance["api_error"] == OVERFLOW
    assert "budget cap" in provenance["reason"]
    assert provenance["at"]
    assert after["trace_events"][:-1] == before["trace_events"]
    event = after["trace_events"][-1]
    assert event["event"] == "context_cap_hit"
    assert event["turns"] == 9
    assert "maximum context length" in event["error"]
    # Nothing else in the unit changes.
    changed = {"api_error", "context_cap_hit", "reclassified", "trace_events"}
    assert {key: value for key, value in after.items() if key not in changed} == {
        key: value for key, value in before.items() if key not in changed
    }


def test_reclassify_leaves_other_api_errors_untouched(tmp_path):
    run = _write_run(tmp_path)
    connection = _unit_path(run, "H4", 0).read_bytes()
    self_check = _unit_path(run, "H3", 0).read_bytes()
    reclassify_run(run)
    assert _unit_path(run, "H4", 0).read_bytes() == connection
    assert _unit_path(run, "H3", 0).read_bytes() == self_check


def test_reclassify_rebuilds_results_and_fixes_the_manifest(tmp_path):
    run = _write_run(tmp_path)
    reclassify_run(run)

    rows = [json.loads(line) for line in (run / "results.jsonl").read_text().splitlines()]
    assert [(row["condition"], row["sample_index"]) for row in rows] == [("H0", 0), ("H0", 1)]
    assert rows[1]["context_cap_hit"] is True
    assert rows[1]["api_error"] == ""
    # Same records and format the runner writes, from the manifest's config and hash.
    expected = runner._stored_unit_records(run, CONFIG, "digest")
    assert rows == [runner._compact(record) for record in expected]

    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"] == CONFIG
    assert manifest["config_hash"] == "digest"
    assert manifest["errors"] == [f"H4/t/a/0: {CONNECTION}"]
    assert [shard["errors"] for shard in manifest["shards"]] == [1, 0]
    assert manifest["units_completed"] == 2
    assert manifest["status"] == "partial"
    assert [entry["unit"] for entry in manifest["reclassified_units"]] == ["H0/1/t/a"]
    assert manifest["reclassified_units"][0]["api_error"] == OVERFLOW


def test_reclassify_is_idempotent(tmp_path):
    run = _write_run(tmp_path)
    reclassify_run(run)
    first = _snapshot(run)
    result = reclassify_run(run)
    assert result["reclassified"] == []
    assert _snapshot(run) == first


def test_reclassify_dry_run_writes_nothing(tmp_path, capsys):
    run = _write_run(tmp_path)
    before = _snapshot(run)
    result = reclassify_run(run, dry_run=True)
    assert result["reclassified"] == ["H0/1/t/a"]
    assert _snapshot(run) == before

    assert main([str(run), "--dry-run"]) == 0
    assert _snapshot(run) == before
    output = capsys.readouterr().out
    assert "H0/1/t/a" in output
    assert "dry run" in output


def test_reclassify_cli_reports_the_rewrite(tmp_path, capsys):
    run = _write_run(tmp_path)
    assert main([str(run)]) == 0
    output = capsys.readouterr().out
    assert "reclassified 1 unit" in output
    assert json.loads(_unit_path(run, "H0", 1).read_text(encoding="utf-8"))["context_cap_hit"]


def test_reclassify_refuses_a_directory_without_a_manifest(tmp_path, capsys):
    assert main([str(tmp_path)]) == 2
    assert "manifest.json" in capsys.readouterr().err


def test_reclassify_ignores_units_outside_the_manifest_configuration(tmp_path):
    run = _write_run(tmp_path)
    stale = _unit("H0", 0, api_error=OVERFLOW)
    stale["config_hash"] = "old-digest"
    other_sample = _unit("H0", 5, api_error=OVERFLOW)
    other_task = {**_unit("H0", 0, api_error=OVERFLOW), "task_key": "t/zzz"}
    other_condition = _unit("H9", 0, api_error=OVERFLOW)
    paths = []
    for name, unit in {
        "stale": stale,
        "sample": other_sample,
        "task": other_task,
        "cond": other_condition,
    }.items():
        path = run / "units" / "extra" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(unit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        paths.append(path)
    before = {path: path.read_bytes() for path in paths}

    result = reclassify_run(run)

    assert result["reclassified"] == ["H0/1/t/a"]
    assert {path: path.read_bytes() for path in paths} == before
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    assert [entry["unit"] for entry in manifest["reclassified_units"]] == ["H0/1/t/a"]


def test_reclassify_second_run_rebuilds_a_result_missing_from_results_jsonl(tmp_path):
    run = _write_run(tmp_path)
    reclassify_run(run)
    results = run / "results.jsonl"
    rows = results.read_text(encoding="utf-8").splitlines()
    results.write_text("\n".join(rows[:1]) + "\n", encoding="utf-8")

    result = reclassify_run(run)

    assert result["reclassified"] == []
    assert len(results.read_text(encoding="utf-8").splitlines()) == len(rows)
    assert result["missing"] == []


def test_reclassify_second_run_writes_nothing_on_a_consistent_run(tmp_path):
    run = _write_run(tmp_path)
    reclassify_run(run)
    stamps = {p: p.stat().st_mtime_ns for p in run.rglob("*") if p.is_file()}
    contents = _snapshot(run)
    reclassify_run(run)
    assert {p: p.stat().st_mtime_ns for p in run.rglob("*") if p.is_file()} == stamps
    assert _snapshot(run) == contents


def test_reclassify_fails_when_a_converted_unit_cannot_be_read_back(tmp_path, monkeypatch, capsys):
    run = _write_run(tmp_path)
    original = reclassify_module._stored_unit_records

    def drop_reclassified(output_dir, config, digest):
        return [u for u in original(output_dir, config, digest) if not u.get("reclassified")]

    monkeypatch.setattr(reclassify_module, "_stored_unit_records", drop_reclassified)

    assert main([str(run)]) == 1
    assert "H0/1/t/a" in capsys.readouterr().err
    # The migration is already on disk, so a rerun with a healthy reader repairs results.
    monkeypatch.undo()
    assert main([str(run)]) == 0
    rows = (run / "results.jsonl").read_text(encoding="utf-8").splitlines()
    assert any('"context_cap_hit": true' in row for row in rows)
