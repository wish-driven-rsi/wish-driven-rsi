"""``--pinned-pilot``: the build keeps a fixed set of tasks in the pilot split.

The end-to-end tests run the real parser over the pinned raw rows with a fake validation
(every tenth task fails), pinning the committed v1 pilot, so some pinned tasks are dropped.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from wishrec import build
from wishrec.config import LEVELS_DIR, SPLIT_ORDER
from wishrec.parse import ParsedTask
from wishrec.validate import ValidationResult

V2_ARGS = ["--protocol", "v2", "--split-version", "2"]


def _records(directory: Path) -> list[dict]:
    text = (directory / "tasks.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


def _fake_validate_all(tasks: list[ParsedTask], **_: Any) -> tuple[dict, dict]:
    """Every tenth task (by key order) fails its hidden test."""
    results = {}
    for index, task in enumerate(sorted(tasks, key=lambda item: item.key)):
        failed = index % 10 == 9
        results[task.key] = (
            ValidationResult(ok=False, stage="hidden", exception="TypeError")
            if failed
            else ValidationResult(ok=True)
        )
    passed = sum(1 for result in results.values() if result.ok)
    return results, {"attempted": len(tasks), "passed": passed, "failed": len(tasks) - passed}


def _run(out: Path, extra: list[str]) -> int:
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(build, "CACHE_DIR", out.parent / "cache")
        monkeypatch.setattr(build, "download_sources", lambda force=False: [])
        monkeypatch.setattr(build, "validate_all", _fake_validate_all)
        return build.main(["--out", str(out), *V2_ARGS, *extra])


def _v1_pilot_keys() -> list[str]:
    return sorted(
        record["key"]
        for record in (
            json.loads(line)
            for line in (LEVELS_DIR / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
        )
        if record["split"] == "pilot"
    )


# --- loading the pinned keys ------------------------------------------------------------


def test_load_pinned_pilot_takes_the_pilot_records_of_a_tasks_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "tasks.jsonl"
    rows = [
        {"key": "a/2", "split": "pilot"},
        {"key": "a/1", "split": "heldout"},
        {"key": "a/3", "split": "pilot"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    assert build.load_pinned_pilot(path)[0] == ["a/2", "a/3"]


def test_load_pinned_pilot_reads_a_plain_key_list(tmp_path: Path) -> None:
    path = tmp_path / "keys.txt"
    path.write_text("# pilot\nb/2\n\n  b/1  \n", encoding="utf-8")
    assert build.load_pinned_pilot(path)[0] == ["b/1", "b/2"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "no pinned"),
        ('{"key": "a/1", "split": "train"}\n', "no pinned"),
        ("a/1\na/1\n", "duplicate"),
        ('{"key": "a/1"}\n', "split"),
    ],
)
def test_load_pinned_pilot_rejects_bad_files(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "bad"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        build.load_pinned_pilot(path)


def test_pinned_pilot_needs_split_version_two(tmp_path: Path) -> None:
    keys = tmp_path / "keys.txt"
    keys.write_text("a/1\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        build.main(["--out", str(tmp_path / "out"), "--pinned-pilot", str(keys)])


# --- end to end ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pinned_build(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A v2 build that pins the committed v1 pilot (some tasks fail the fake validation)."""
    out = tmp_path_factory.mktemp("pinned") / "levels"
    code = _run(out, ["--pinned-pilot", str(LEVELS_DIR / "tasks.jsonl")])
    assert code in (0, 2)
    return out


def test_valid_pinned_tasks_are_in_the_pilot_and_nowhere_else(pinned_build: Path) -> None:
    manifest = json.loads((pinned_build / "manifest.json").read_text(encoding="utf-8"))
    block = manifest["split"]["pinned_pilot"]
    dropped = {item["key"] for item in block["dropped"]}
    split_of = {record["key"]: record["split"] for record in _records(pinned_build)}
    kept_pinned = [key for key in _v1_pilot_keys() if key not in dropped]
    assert kept_pinned
    assert {split_of[key] for key in kept_pinned} == {"pilot"}
    pilot = {key for key, split in split_of.items() if split == "pilot"}
    assert set(kept_pinned) <= pilot
    assert len(pilot) == 100
    assert block["kept"] == len(kept_pinned)
    assert block["backfilled"] == 100 - len(kept_pinned)
    assert block["requested"] == 100


def test_invalid_pinned_tasks_are_reported_with_a_reason(pinned_build: Path) -> None:
    manifest = json.loads((pinned_build / "manifest.json").read_text(encoding="utf-8"))
    block = manifest["split"]["pinned_pilot"]
    assert block["dropped"], "the fake validation fails every tenth task, so some pins drop"
    assert {item["reason"] for item in block["dropped"]} <= {
        "parse failure",
        "validation failure",
        "not in pool",
    }
    split_of = {record["key"]: record["split"] for record in _records(pinned_build)}
    for item in block["dropped"]:
        # A dropped pin never reaches the dataset at all (it failed to parse or validate).
        assert item["key"] not in split_of
    assert block["requested"] == block["kept"] + len(block["dropped"])


def test_manifest_records_the_pinned_file_and_its_hash(pinned_build: Path) -> None:
    manifest = json.loads((pinned_build / "manifest.json").read_text(encoding="utf-8"))
    block = manifest["split"]["pinned_pilot"]
    source = LEVELS_DIR / "tasks.jsonl"
    assert block["source"] == "results/levels/tasks.jsonl"
    assert block["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    stats = json.loads((pinned_build / "stats.json").read_text(encoding="utf-8"))
    assert stats["splits"]["pinned_pilot"] == block


def test_pinned_build_is_deterministic(pinned_build: Path, tmp_path: Path) -> None:
    again = tmp_path / "again"
    assert _run(again, ["--pinned-pilot", str(LEVELS_DIR / "tasks.jsonl")]) in (0, 2)
    assert _records(again) == _records(pinned_build)


def test_no_pinned_key_is_heldout_and_the_split_sizes_are_exact(pinned_build: Path) -> None:
    records = _records(pinned_build)
    heldout = {record["key"] for record in records if record["split"] == "heldout"}
    assert heldout.isdisjoint(_v1_pilot_keys())
    sizes = {split: sum(r["split"] == split for r in records) for split in SPLIT_ORDER}
    assert sizes["pilot"] == 100
    assert sum(sizes.values()) == len(records)


def test_unknown_pinned_keys_are_dropped_as_not_in_pool(tmp_path: Path) -> None:
    keys = tmp_path / "keys.txt"
    keys.write_text("humanevalplus/HumanEval/0\nhumanevalplus/NoSuchTask/1\n", encoding="utf-8")
    out = tmp_path / "out"
    assert _run(out, ["--pinned-pilot", str(keys)]) in (0, 2)
    block = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["split"]["pinned_pilot"]
    reasons = {item["key"]: item["reason"] for item in block["dropped"]}
    assert reasons["humanevalplus/NoSuchTask/1"] == "not in pool"
    assert block["requested"] == 2


def test_build_without_pins_has_no_pinned_block(tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert _run(out, []) in (0, 2)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert "pinned_pilot" not in manifest["split"]


def test_pinned_hash_is_of_the_input_even_when_the_build_overwrites_it(
    pinned_build: Path, tmp_path: Path
) -> None:
    """Pinning ``<out>/tasks.jsonl`` itself records the hash of the file as it was read."""
    out = tmp_path / "out"
    out.mkdir()
    pinned = out / "tasks.jsonl"
    pinned.write_bytes((LEVELS_DIR / "tasks.jsonl").read_bytes())
    original = hashlib.sha256(pinned.read_bytes()).hexdigest()
    assert _run(out, ["--pinned-pilot", str(pinned), "--allow-resplit"]) in (0, 2)
    block = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["split"]["pinned_pilot"]
    assert hashlib.sha256(pinned.read_bytes()).hexdigest() != original
    assert block["sha256"] == original


def test_manifest_repo_state_is_read_before_the_build_writes_its_outputs(tmp_path: Path) -> None:
    """The build's own untracked outputs must not make its manifest say ``dirty``."""
    out = tmp_path / "out"
    seen: dict[str, bool] = {}

    def fake_repo_state() -> dict[str, Any]:
        seen["outputs_existed"] = (out / "tasks.jsonl").exists() or (out / "derived").exists()
        return {"branch": "b", "commit": "c", "dirty": False}

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(build, "git_info", fake_repo_state)
        assert _run(out, []) in (0, 2)
    assert seen == {"outputs_existed": False}
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["git"] == {"branch": "b", "commit": "c", "dirty": False}
