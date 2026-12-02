from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from wishrec import build
from wishrec.config import DERIVED_DIR, LEVELS_DIR


class _StopBuildError(Exception):
    pass


def test_build_passes_the_cli_timeouts_to_validation(monkeypatch, tmp_path: Path):
    task = SimpleNamespace(key="humanevalplus/HumanEval/0", source="humanevalplus")
    seen: dict = {}

    def fake_validate_all(tasks, **kwargs):
        seen.update(kwargs)
        raise _StopBuildError

    monkeypatch.setattr(build, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(build, "download_sources", lambda force=False: [])
    monkeypatch.setattr(build, "load_raw_rows", dict)
    monkeypatch.setattr(build, "_parse_all", lambda rows, visible_tests, protocol: ([task], []))
    monkeypatch.setattr(build, "validate_all", fake_validate_all)

    with pytest.raises(_StopBuildError):
        build.main(
            ["--out", str(tmp_path / "out"), "--visible-timeout", "7", "--hidden-timeout", "9"]
        )
    assert seen["visible_timeout"] == 7.0
    assert seen["hidden_timeout"] == 9.0


def test_derived_dir_follows_out_unless_given():
    assert build.resolve_derived_dir(LEVELS_DIR, None) == DERIVED_DIR
    scratch = Path("/scratch/levels")
    assert build.resolve_derived_dir(scratch, None) == scratch / "derived"
    explicit = Path("/elsewhere/derived")
    assert build.resolve_derived_dir(scratch, explicit) == explicit
    assert build.resolve_derived_dir(LEVELS_DIR, explicit) == explicit


def _write_tasks(path: Path, splits: dict[str, str]) -> None:
    path.write_text(
        "".join(json.dumps({"key": key, "split": split}) + "\n" for key, split in splits.items()),
        encoding="utf-8",
    )


def test_split_guard_refuses_to_change_a_committed_split(tmp_path: Path):
    tasks = tmp_path / "tasks.jsonl"
    _write_tasks(tasks, {"a": "train", "b": "heldout"})
    moved = [{"key": "a", "split": "heldout"}, {"key": "b", "split": "train"}]

    with pytest.raises(RuntimeError, match="held-out"):
        build.check_split_unchanged(tasks, moved, allow_resplit=False)
    build.check_split_unchanged(tasks, moved, allow_resplit=True)


def test_split_guard_rejects_a_changed_task_set(tmp_path: Path):
    tasks = tmp_path / "tasks.jsonl"
    _write_tasks(tasks, {"a": "train", "b": "heldout"})
    with pytest.raises(RuntimeError, match="--allow-resplit"):
        build.check_split_unchanged(
            tasks,
            [{"key": "a", "split": "train"}, {"key": "c", "split": "heldout"}],
            allow_resplit=False,
        )


def test_split_guard_accepts_an_identical_or_new_split(tmp_path: Path):
    tasks = tmp_path / "tasks.jsonl"
    same = [{"key": "a", "split": "train"}, {"key": "b", "split": "heldout"}]
    build.check_split_unchanged(tasks, same, allow_resplit=False)  # no file yet
    _write_tasks(tasks, {"a": "train", "b": "heldout"})
    build.check_split_unchanged(tasks, same, allow_resplit=False)


def test_committed_levels_pass_the_split_guard_against_themselves():
    tasks = LEVELS_DIR / "tasks.jsonl"
    records = [json.loads(line) for line in tasks.read_text(encoding="utf-8").splitlines()]
    build.check_split_unchanged(tasks, records, allow_resplit=False)


def _write_manifest(directory: Path, split_version: int | None) -> None:
    split = {} if split_version is None else {"split_version": split_version}
    (directory / "manifest.json").write_text(json.dumps({"split": split}), encoding="utf-8")


def test_split_guard_treats_a_manifest_without_a_version_as_v1(tmp_path: Path):
    tasks = tmp_path / "tasks.jsonl"
    same = [{"key": "a", "split": "train"}, {"key": "b", "split": "heldout"}]
    _write_tasks(tasks, {"a": "train", "b": "heldout"})
    _write_manifest(tmp_path, None)
    build.check_split_unchanged(tasks, same, allow_resplit=False)
    build.check_split_unchanged(tasks, same, allow_resplit=False, split_version=1)


def test_split_guard_refuses_a_version_change_even_when_assignments_match(tmp_path: Path):
    tasks = tmp_path / "tasks.jsonl"
    same = [{"key": "a", "split": "train"}, {"key": "b", "split": "heldout"}]
    _write_tasks(tasks, {"a": "train", "b": "heldout"})
    _write_manifest(tmp_path, 1)
    with pytest.raises(RuntimeError, match="split version"):
        build.check_split_unchanged(tasks, same, allow_resplit=False, split_version=2)
    build.check_split_unchanged(tasks, same, allow_resplit=True, split_version=2)


def test_split_guard_compares_assignments_within_a_version(tmp_path: Path):
    tasks = tmp_path / "tasks.jsonl"
    _write_tasks(tasks, {"a": "train", "b": "heldout"})
    _write_manifest(tmp_path, 2)
    moved = [{"key": "a", "split": "heldout"}, {"key": "b", "split": "train"}]
    with pytest.raises(RuntimeError, match="held-out"):
        build.check_split_unchanged(tasks, moved, allow_resplit=False, split_version=2)
    same = [{"key": "a", "split": "train"}, {"key": "b", "split": "heldout"}]
    build.check_split_unchanged(tasks, same, allow_resplit=False, split_version=2)


def test_committed_manifest_is_v1_for_the_guard():
    assert build.committed_split_version(LEVELS_DIR / "tasks.jsonl") == 1


def _run_build_until_assign(monkeypatch, tmp_path: Path, argv: list[str]) -> dict:
    """Run ``build.main`` with fakes up to ``assign_splits`` and return what it received."""
    task = SimpleNamespace(
        key="humanevalplus/HumanEval/0",
        source="humanevalplus",
        source_task_id="HumanEval/0",
    )
    seen: dict = {}

    def fake_assign(tasks, **kwargs):
        seen["assign"] = kwargs
        raise _StopBuildError

    def fake_select(tasks, **kwargs):
        seen["select"] = kwargs
        return list(tasks), {"shortfall": 0}

    monkeypatch.setattr(build, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(build, "download_sources", lambda force=False: [])
    monkeypatch.setattr(build, "load_raw_rows", dict)
    monkeypatch.setattr(build, "_parse_all", lambda rows, visible_tests, protocol: ([task], []))
    monkeypatch.setattr(
        build,
        "validate_all",
        lambda tasks, **kwargs: ({task.key: SimpleNamespace(ok=True)}, {}),
    )
    monkeypatch.setattr(build, "select_kept", fake_select)
    monkeypatch.setattr(build, "assign_splits", fake_assign)
    with pytest.raises(_StopBuildError):
        build.main(["--out", str(tmp_path / "out"), *argv])
    return seen


def test_split_version_flag_defaults_to_v1(monkeypatch, tmp_path: Path):
    seen = _run_build_until_assign(monkeypatch, tmp_path, [])
    assert seen["assign"]["split_version"] == 1
    assert seen["select"]["split_version"] == 1


def test_split_version_flag_is_passed_to_selection_and_assignment(monkeypatch, tmp_path: Path):
    seen = _run_build_until_assign(monkeypatch, tmp_path, ["--split-version", "2"])
    assert seen["assign"]["split_version"] == 2
    assert seen["select"]["split_version"] == 2


def test_split_version_flag_rejects_unknown_versions(tmp_path: Path):
    with pytest.raises(SystemExit):
        build.main(["--out", str(tmp_path / "out"), "--split-version", "3"])


def test_split_stats_record_the_version_for_the_manifest():
    info = {
        "split_version": 2,
        "split_by_source": {},
        "split_sizes": {"train": 1},
        "algorithm": "x",
        "heldout_untouched": "y",
        "pilot_disjoint": True,
    }
    stats = build.make_split_stats({"train": [object()]}, info, seed=5)
    assert stats["split_version"] == 2
    assert stats["seed"] == 5
    assert stats["counts"] == {"train": 1, "evolution": 0, "heldout": 0, "pilot": 0}


def test_v1_split_stats_omit_the_version_so_stats_json_stays_unchanged():
    info = {
        "split_version": 1,
        "split_by_source": {},
        "split_sizes": {"train": 1},
        "algorithm": "x",
        "heldout_untouched": "y",
        "pilot_disjoint": True,
    }
    assert "split_version" not in build.make_split_stats({}, info, seed=5)
