"""Build flags for the v2 levels: ``--protocol`` and ``--validated-from``.

The builds here run the real parser, selection, split and artifact writers on the pinned raw
rows; only the network and the (slow, environment-dependent) validation are replaced by fakes.
That makes the central promises checkable offline:

- a default v1 rebuild writes the committed ``tasks.jsonl`` and ``stats.json`` byte for byte,
  and a manifest with the committed structure;
- a v2 build records the parser protocol, the split version and the validated key set;
- ``--validated-from`` rebuilds a v2 output exactly, without running validation.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from wishrec import build
from wishrec.config import LEVELS_DIR
from wishrec.datasets import load_raw_rows
from wishrec.parse import ParsedTask, parse_task
from wishrec.validate import ValidationResult

#: Manifest fields that differ between two otherwise identical builds.
VOLATILE_MANIFEST_FIELDS = ("created_at", "git", "environment")


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _committed_validation() -> tuple[dict[str, ValidationResult], dict]:
    """Per-task validation outcomes recorded in the committed v1 manifest."""
    manifest = _load(LEVELS_DIR / "manifest.json")
    failures = {
        item["key"]: ValidationResult(
            ok=False,
            stage=item["stage"],
            exception=item["exception"],
            missing_library=item["missing_library"],
            detail=item.get("detail", ""),
        )
        for item in manifest["exclusions"]
        if item["stage"] != "parse"
    }
    return failures, manifest["validation"]


def _patch_environment(monkeypatch: pytest.MonkeyPatch, cache: Path) -> None:
    """Replace the network step; the pinned raw rows come from the committed data/raw."""
    monkeypatch.setattr(build, "CACHE_DIR", cache)
    monkeypatch.setattr(build, "download_sources", lambda force=False: [])


def _fail_every_tenth(tasks: list[ParsedTask]) -> dict[str, ValidationResult]:
    """Deterministic fake validation: every tenth task (by key order) fails its hidden test."""
    results = {}
    for index, task in enumerate(sorted(tasks, key=lambda item: item.key)):
        if index % 10 == 9:
            results[task.key] = ValidationResult(ok=False, stage="hidden", exception="TypeError")
        else:
            results[task.key] = ValidationResult(ok=True)
    return results


def _fake_validate_all(tasks: list[ParsedTask], **_: Any) -> tuple[dict, dict]:
    results = _fail_every_tenth(tasks)
    passed = sum(1 for result in results.values() if result.ok)
    summary = {"attempted": len(tasks), "passed": passed, "failed": len(tasks) - passed}
    return results, summary


def _forbid_validation(tasks: list[ParsedTask], **_: Any) -> tuple[dict, dict]:
    raise AssertionError("validation must not run when --validated-from is given")


@pytest.fixture(scope="module")
def v1_build(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A default (v1) rebuild with the committed validation outcomes."""
    out = tmp_path_factory.mktemp("v1") / "levels"
    failures, summary = _committed_validation()

    def validate_all(tasks: list[ParsedTask], **_: Any) -> tuple[dict, dict]:
        return {
            task.key: failures.get(task.key, ValidationResult(ok=True)) for task in tasks
        }, dict(summary)

    with pytest.MonkeyPatch.context() as monkeypatch:
        _patch_environment(monkeypatch, out.parent / "cache")
        monkeypatch.setattr(build, "validate_all", validate_all)
        assert build.main(["--out", str(out)]) == 0
    return out


@pytest.fixture(scope="module")
def v2_build(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A v2 build (parser v2 plus split v2) with a fake validation."""
    out = tmp_path_factory.mktemp("v2") / "levels"
    with pytest.MonkeyPatch.context() as monkeypatch:
        _patch_environment(monkeypatch, out.parent / "cache")
        monkeypatch.setattr(build, "validate_all", _fake_validate_all)
        code = build.main(["--out", str(out), "--protocol", "v2", "--split-version", "2"])
    assert code in (0, 2)  # 2 only if the fake pool is short of the target
    return out


@pytest.fixture(scope="module")
def v2_rebuild(tmp_path_factory: pytest.TempPathFactory, v2_build: Path) -> Path:
    """The v2 build repeated from its own manifest with validation switched off."""
    out = tmp_path_factory.mktemp("v2-again") / "levels"
    with pytest.MonkeyPatch.context() as monkeypatch:
        _patch_environment(monkeypatch, out.parent / "cache")
        monkeypatch.setattr(build, "validate_all", _forbid_validation)
        code = build.main(
            [
                "--out",
                str(out),
                "--protocol",
                "v2",
                "--split-version",
                "2",
                "--validated-from",
                str(v2_build / "manifest.json"),
            ]
        )
    assert code in (0, 2)
    return out


# --- --protocol ---------------------------------------------------------------------------


def _run_until_parsed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, argv: list[str]) -> dict:
    """Run ``build.main`` with a fake parser and stop once validation is reached."""
    seen: dict = {}

    def fake_parse_all(rows: dict, *, visible_tests: str, protocol: str) -> tuple[list, list]:
        seen["protocol"] = protocol
        seen["visible_tests"] = visible_tests
        task = SimpleNamespace(key="humanevalplus/HumanEval/0", source="humanevalplus")
        return [task], []

    def stop(tasks: list, **_: Any) -> tuple[dict, dict]:
        raise _StopError

    _patch_environment(monkeypatch, tmp_path / "cache")
    monkeypatch.setattr(build, "load_raw_rows", dict)
    monkeypatch.setattr(build, "_parse_all", fake_parse_all)
    monkeypatch.setattr(build, "validate_all", stop)
    with pytest.raises(_StopError):
        build.main(["--out", str(tmp_path / "out"), *argv])
    return seen


class _StopError(Exception):
    pass


def test_protocol_flag_defaults_to_v1(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert _run_until_parsed(monkeypatch, tmp_path, [])["protocol"] == "v1"


def test_protocol_flag_is_passed_to_parsing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert _run_until_parsed(monkeypatch, tmp_path, ["--protocol", "v2"])["protocol"] == "v2"


def test_protocol_flag_rejects_unknown_protocols(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        build.main(["--out", str(tmp_path / "out"), "--protocol", "v3"])


# --- default v1 rebuild -------------------------------------------------------------------


def test_default_rebuild_reproduces_the_committed_tasks_byte_for_byte(v1_build: Path) -> None:
    assert (v1_build / "tasks.jsonl").read_bytes() == (LEVELS_DIR / "tasks.jsonl").read_bytes()


def test_default_rebuild_reproduces_the_committed_stats_byte_for_byte(v1_build: Path) -> None:
    assert (v1_build / "stats.json").read_bytes() == (LEVELS_DIR / "stats.json").read_bytes()


def test_default_rebuild_manifest_has_no_v2_fields(v1_build: Path) -> None:
    manifest = _load(v1_build / "manifest.json")
    assert "parse_protocol" not in manifest["parsing"]
    assert "validated_task_keys" not in manifest
    assert manifest["split"]["split_version"] == 1


def test_default_rebuild_manifest_matches_the_committed_one(v1_build: Path) -> None:
    rebuilt = _load(v1_build / "manifest.json")
    committed = _load(LEVELS_DIR / "manifest.json")
    for field in (*VOLATILE_MANIFEST_FIELDS, "artifacts", "sources"):
        rebuilt.pop(field)
        committed.pop(field)
    # Manifests written before split versions existed carry no version; v1 is implied.
    assert rebuilt["split"].pop("split_version") == 1
    committed["split"].pop("split_version", None)
    assert rebuilt == committed


# --- v2 build manifest --------------------------------------------------------------------


def test_v2_manifest_records_the_protocol_and_the_split_version(v2_build: Path) -> None:
    manifest = _load(v2_build / "manifest.json")
    assert manifest["parsing"]["parse_protocol"] == "v2"
    assert manifest["parsing"]["visible_tests"] == "inputs_only"
    assert manifest["split"]["split_version"] == 2


def test_v2_manifest_records_the_validated_key_set(v2_build: Path) -> None:
    manifest = _load(v2_build / "manifest.json")
    keys = manifest["validated_task_keys"]
    assert keys == sorted(set(keys))
    assert len(keys) == manifest["counts"]["valid"]
    kept = {item["key"] for item in _records(v2_build)}
    assert kept <= set(keys)
    failed = {item["key"] for item in manifest["exclusions"] if item["stage"] != "parse"}
    assert not failed & set(keys)


def _records(directory: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (directory / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
    ]


def test_v2_build_uses_the_v2_parser(v2_build: Path) -> None:
    rows = {str(row["task_id"]): row for row in load_raw_rows()["mbppplus"]}
    records = [item for item in _records(v2_build) if item["source"] == "mbppplus"]
    assert records
    for record in records:
        expected = parse_task("mbppplus", rows[record["source_task_id"]], protocol="v2")
        assert record["fields"]["intent"] == expected.fields["intent"]
        assert "http" not in record["fields"]["intent"]


# --- --validated-from ---------------------------------------------------------------------


def test_validated_from_rebuilds_the_same_tasks_without_validating(
    v2_build: Path, v2_rebuild: Path
) -> None:
    assert (v2_rebuild / "tasks.jsonl").read_bytes() == (v2_build / "tasks.jsonl").read_bytes()


def test_validated_from_rebuilds_the_same_stats(v2_build: Path, v2_rebuild: Path) -> None:
    first = _load(v2_build / "stats.json")
    again = _load(v2_rebuild / "stats.json")
    # Only the validation block differs: it describes where the outcomes came from.
    first.pop("validation")
    again.pop("validation")
    assert first == again


def test_validated_from_records_where_the_outcomes_came_from(
    v2_build: Path, v2_rebuild: Path
) -> None:
    again = _load(v2_rebuild / "manifest.json")
    source = _load(v2_build / "manifest.json")
    assert again["validation"]["reused_from"]["sha256"] == build.sha256_text(
        (v2_build / "manifest.json").read_text(encoding="utf-8")
    )
    assert again["validated_task_keys"] == source["validated_task_keys"]
    assert again["exclusions"] == source["exclusions"]


def _manifest(**overrides: Any) -> dict:
    manifest: dict[str, Any] = {
        "parsing": {"visible_tests": "inputs_only", "parse_protocol": "v2"},
        "split": {"split_version": 2},
        "parser_version": build.PARSER_VERSION,
        "validator_version": build.VALIDATOR_VERSION,
        "sources": [{"name": "humanevalplus", "sha256": "aa"}],
        "validated_task_keys": ["humanevalplus/HumanEval/0"],
        "validation": {"attempted": 2},
        "exclusions": [
            {
                "key": "humanevalplus/HumanEval/1",
                "source": "humanevalplus",
                "source_task_id": "HumanEval/1",
                "stage": "hidden",
                "exception": "TypeError",
                "missing_library": "",
                "reason": "TypeError",
            }
        ],
    }
    manifest.update(overrides)
    return manifest


def _write(tmp_path: Path, manifest: dict) -> Path:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def _load_validated(tmp_path: Path, manifest: dict, **kwargs: Any) -> dict:
    options: dict[str, Any] = {
        "protocol": "v2",
        "split_version": 2,
        "visible_tests": "inputs_only",
    }
    options.update(kwargs)
    return build.load_validated_manifest(_write(tmp_path, manifest), **options)


def test_validated_manifest_loads_when_it_matches(tmp_path: Path) -> None:
    assert _load_validated(tmp_path, _manifest())["validated_task_keys"]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"protocol": "v1"}, "protocol"),
        ({"split_version": 1}, "split version"),
        ({"visible_tests": "full"}, "visible"),
    ],
)
def test_validated_manifest_must_match_the_requested_build(
    tmp_path: Path, kwargs: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _load_validated(tmp_path, _manifest(), **kwargs)


def test_validated_manifest_without_keys_is_rejected(tmp_path: Path) -> None:
    manifest = _manifest()
    del manifest["validated_task_keys"]
    with pytest.raises(ValueError, match="validated_task_keys"):
        _load_validated(tmp_path, manifest)


def test_a_manifest_that_predates_protocols_is_v1(tmp_path: Path) -> None:
    manifest = _manifest(parsing={"visible_tests": "inputs_only"}, split={})
    with pytest.raises(ValueError, match="protocol"):
        _load_validated(tmp_path, manifest)


def _tasks(*keys: str) -> list[Any]:
    return [
        SimpleNamespace(key=key, source=key.split("/")[0], source_task_id=key.split("/", 1)[1])
        for key in keys
    ]


def test_reuse_validation_splits_valid_and_failed_tasks() -> None:
    parsed = _tasks("humanevalplus/HumanEval/0", "humanevalplus/HumanEval/1")
    valid, failed, summary = build.reuse_validation(_manifest(), parsed)
    assert [task.key for task in valid] == ["humanevalplus/HumanEval/0"]
    assert [item["key"] for item in failed] == ["humanevalplus/HumanEval/1"]
    assert failed[0]["stage"] == "hidden"
    assert summary["attempted"] == 2


def test_reuse_validation_rejects_a_validated_key_that_no_longer_parses() -> None:
    manifest = _manifest(validated_task_keys=["humanevalplus/HumanEval/0", "mbppplus/9"])
    parsed = _tasks("humanevalplus/HumanEval/0", "humanevalplus/HumanEval/1")
    with pytest.raises(ValueError, match="mbppplus/9"):
        build.reuse_validation(manifest, parsed)


def test_reuse_validation_rejects_a_parsed_task_the_manifest_does_not_cover() -> None:
    parsed = _tasks("humanevalplus/HumanEval/0", "humanevalplus/HumanEval/1", "mbppplus/2")
    with pytest.raises(ValueError, match="mbppplus/2"):
        build.reuse_validation(_manifest(), parsed)


def test_validated_from_cli_rejects_a_mismatched_manifest(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_environment(monkeypatch, tmp_path / "cache")
    monkeypatch.setattr(build, "validate_all", _forbid_validation)
    path = _write(tmp_path, _manifest())
    with pytest.raises(ValueError, match="protocol"):
        # The manifest is v2/v2 but the build asks for the default v1 parser.
        build.main(["--out", str(tmp_path / "out"), "--validated-from", str(path)])


def test_makefile_levels_v2_target_builds_into_its_own_directories() -> None:
    root = Path(__file__).resolve().parents[1]
    plain = subprocess.run(
        ["make", "-n", "levels-v2"], cwd=root, capture_output=True, text=True, check=True
    ).stdout
    for flag in (
        "--protocol v2",
        "--split-version 2",
        "--out results/levels-v2",
        "--derived data/derived/levels-v2",
    ):
        assert flag in plain
    assert "--validated-from" not in plain
    reused = subprocess.run(
        ["make", "-n", "levels-v2", "VALIDATED_FROM=results/levels-v2/manifest.json"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert '--validated-from "results/levels-v2/manifest.json"' in reused


def test_makefile_levels_target_stays_v1() -> None:
    root = Path(__file__).resolve().parents[1]
    plain = subprocess.run(
        ["make", "-n", "levels"], cwd=root, capture_output=True, text=True, check=True
    ).stdout
    assert "--protocol" not in plain
    assert "levels-v2" not in plain


_SOURCES = [{"name": "humanevalplus", "sha256": "aa"}]


def test_validated_inputs_accept_the_same_sources_and_versions(tmp_path: Path) -> None:
    build.check_validated_inputs(_manifest(), _SOURCES, path=tmp_path)


@pytest.mark.parametrize(
    ("overrides", "sources", "message"),
    [
        ({}, [{"name": "humanevalplus", "sha256": "bb"}], "source files"),
        ({}, [], "source files"),
        ({"parser_version": "0.0.1"}, _SOURCES, "parser_version"),
        ({"validator_version": "0.0.1"}, _SOURCES, "validator_version"),
        ({"parser_version": None}, _SOURCES, "parser_version"),
    ],
)
def test_validated_inputs_must_match_sources_and_versions(
    tmp_path: Path, overrides: dict, sources: list, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build.check_validated_inputs(_manifest(**overrides), sources, path=tmp_path)
