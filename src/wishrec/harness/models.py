"""Development-task view shared by the ReAct loop, runner and tests.

The committed ``results/levels/tasks.jsonl`` carries the five fields, L0-L3, the stub and
the visible-test assertions, but deliberately not the hidden suite or the canonical
solution.  Those are materialized by ``make levels`` in the gitignored
``data/derived/levels/<source>/<task_id>/`` directory and their SHA-256 is checked against
the committed record before a task is used.

:class:`LevelsSource` names which levels artifact a step reads.  The default is the
committed v1 ``results/levels`` with ``data/derived/levels``; ``resolve_levels`` points every
step at another artifact such as ``results/levels-v2`` (derived tests in
``data/derived/levels-v2``, read from that manifest's ``artifacts.derived_dir``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import FIELD_KEYS, LEVELS, REPO_ROOT
from .config import (
    DERIVED_TASKS_DIR,
    LEVEL_MANIFEST_PATH,
    LEVEL_TASKS_PATH,
    read_jsonl,
    sha256_file,
)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _safe_task_id(source_task_id: str) -> str:
    return "".join(
        character if character.isalnum() or character in "-_." else "_"
        for character in str(source_task_id)
    )


def derived_task_dir(source: str, source_task_id: str, root: Path | None = None) -> Path:
    """Return the gitignored directory holding a task's derived tests and solution."""
    return (root or DERIVED_TASKS_DIR) / source / _safe_task_id(source_task_id)


@dataclass
class Task:
    """One kept task, with the derived test files required by the harness."""

    key: str
    source: str
    source_task_id: str
    entry_point: str
    split: str
    stub: str
    fields: dict[str, str]
    field_presence: dict[str, bool]
    levels: dict[str, str]
    visible_asserts: str
    visible_asserts_count: int
    visible_test: str
    hidden_test: str
    hidden_test_sha256: str
    canonical_solution: str = ""
    canonical_sha256: str = ""
    requirements: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    record: dict = field(default_factory=dict, repr=False)

    @property
    def wish(self) -> str:
        """The L3 wish shown to the agent."""
        return self.levels["L3"]

    @property
    def expected_visible_cases(self) -> int:
        """Number of visible test cases, defaulting to the milestone's three."""
        return int(self.visible_asserts_count or 3)

    @classmethod
    def from_record(cls, record: dict, *, derived_root: Path | None = None) -> Task:
        """Build a task from its committed record and hash-checked derived files.

        Raises if the derived files are missing or do not match the recorded SHA-256, or
        if the record's fields and levels are inconsistent.
        """
        directory = derived_task_dir(record["source"], record["source_task_id"], root=derived_root)
        visible_path = directory / "visible_test.py"
        hidden_path = directory / "hidden_test.py"
        canonical_path = directory / "canonical_solution.py"
        if not visible_path.is_file() or not hidden_path.is_file():
            raise FileNotFoundError(
                f"derived tests for {record['key']} are missing at {directory}; "
                "run `make levels` to materialize them"
            )
        visible = visible_path.read_text(encoding="utf-8")
        hidden = hidden_path.read_text(encoding="utf-8")
        canonical = canonical_path.read_text(encoding="utf-8") if canonical_path.is_file() else ""
        expected_visible = record.get("visible_test_sha256")
        expected_hidden = record.get("hidden_test_sha256")
        expected_canonical = record.get("canonical_sha256")
        if expected_visible and _digest(visible) != expected_visible:
            raise RuntimeError(
                f"visible test hash mismatch for {record['key']}; rerun `make levels`"
            )
        if expected_hidden and _digest(hidden) != expected_hidden:
            raise RuntimeError(
                f"hidden test hash mismatch for {record['key']}; rerun `make levels`"
            )
        if expected_canonical and canonical and _digest(canonical) != expected_canonical:
            raise RuntimeError(
                f"canonical solution hash mismatch for {record['key']}; rerun `make levels`"
            )
        missing_fields = set(FIELD_KEYS) - set(record["fields"])
        if missing_fields:
            raise ValueError(f"{record['key']}: missing fields {sorted(missing_fields)}")
        if set(record["levels"]) != set(LEVELS):
            raise ValueError(f"{record['key']}: unexpected level set")
        if record["levels"]["L3"] != record["fields"]["intent"].strip():
            raise ValueError(f"{record['key']}: L3 is not exactly the intent field")
        return cls(
            key=record["key"],
            source=record["source"],
            source_task_id=str(record["source_task_id"]),
            entry_point=record["entry_point"],
            split=record["split"],
            stub=record["stub"],
            fields=dict(record["fields"]),
            field_presence={field: bool(record["field_presence"][field]) for field in FIELD_KEYS},
            levels=dict(record["levels"]),
            visible_asserts=record["visible_asserts"],
            visible_asserts_count=int(record["visible_asserts_count"]),
            visible_test=visible,
            hidden_test=hidden,
            hidden_test_sha256=record["hidden_test_sha256"],
            canonical_solution=canonical,
            canonical_sha256=record["canonical_sha256"],
            requirements=list(record.get("requirements") or []),
            meta=dict(record.get("meta") or {}),
            record=record,
        )


def load_manifest(path: Path | None = None) -> dict:
    """Read the committed level manifest (or the JSON file at ``path``)."""
    manifest_path = path or LEVEL_MANIFEST_PATH
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _repo_relative(path: Path) -> str:
    """Return ``path`` relative to the repository root when inside it, else absolute.

    Recorded identities must not carry a machine-specific home directory, so in-repo paths
    are stored repository-relative.
    """
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def _from_repo(path: Path) -> Path:
    """Resolve a relative path against the repository root (manifests store them so)."""
    return path if path.is_absolute() else REPO_ROOT / path


@dataclass(frozen=True)
class LevelsSource:
    """One levels artifact: its task records, its manifest and its derived tests.

    ``tasks_path`` is the committed ``tasks.jsonl``, ``manifest_path`` the ``manifest.json``
    beside it and ``derived_root`` the gitignored directory with the hash-checked visible
    and hidden tests the harness executes.
    """

    tasks_path: Path
    manifest_path: Path
    derived_root: Path

    def manifest(self) -> dict[str, Any]:
        """Return the parsed levels manifest."""
        return load_manifest(self.manifest_path)

    @property
    def protocol(self) -> str:
        """Parser protocol the records were built with; v1 manifests do not record it."""
        parsing = self.manifest().get("parsing") or {}
        return str(parsing.get("parse_protocol") or "v1")

    def identity(self) -> dict[str, Any]:
        """Paths and SHA-256s that identify this artifact in a run manifest."""
        parsing = self.manifest().get("parsing") or {}
        return {
            "tasks_path": _repo_relative(self.tasks_path),
            "tasks_sha256": sha256_file(self.tasks_path),
            "manifest_path": _repo_relative(self.manifest_path),
            "manifest_sha256": sha256_file(self.manifest_path),
            "derived_dir": _repo_relative(self.derived_root),
            "parse_protocol": str(parsing.get("parse_protocol") or "v1"),
            "visible_tests": parsing.get("visible_tests"),
        }


def resolve_levels(levels: Path | None = None, derived: Path | None = None) -> LevelsSource:
    """Return the levels artifact a step should read.

    ``levels`` is a levels directory (or its ``tasks.jsonl``); ``None`` keeps the committed
    v1 default.  ``derived`` overrides the derived-test root; otherwise a non-default
    artifact's root comes from its manifest's ``artifacts.derived_dir``, so v2 records are
    never checked against v1 derived tests.
    """
    if levels is None:
        return LevelsSource(
            tasks_path=LEVEL_TASKS_PATH,
            manifest_path=LEVEL_MANIFEST_PATH,
            derived_root=Path(derived) if derived is not None else DERIVED_TASKS_DIR,
        )
    path = Path(levels)
    # A command-line path is relative to the working directory, like every other CLI path.
    directory = (path.parent if path.suffix == ".jsonl" else path).resolve()
    source = LevelsSource(
        tasks_path=directory / "tasks.jsonl",
        manifest_path=directory / "manifest.json",
        derived_root=DERIVED_TASKS_DIR,
    )
    if derived is not None:
        return LevelsSource(source.tasks_path, source.manifest_path, Path(derived))
    recorded = (source.manifest().get("artifacts") or {}).get("derived_dir")
    if not recorded:
        raise ValueError(
            f"{source.manifest_path} records no artifacts.derived_dir; pass --derived "
            "with the directory holding this artifact's derived tests"
        )
    return LevelsSource(source.tasks_path, source.manifest_path, _from_repo(Path(recorded)))


def load_tasks(
    *,
    split: str | None = None,
    keys: list[str] | None = None,
    limit: int | None = None,
    tasks_path: Path | None = None,
    derived_root: Path | None = None,
    require_derived: bool = True,
) -> list[Task]:
    """Load kept tasks, optionally filtered by split/key.

    ``require_derived=False`` is for detector-only or planning paths that need the
    committed record but not the hidden tests; the returned task then has empty test
    sources and must not be used to generate or evaluate code.
    """
    records = read_jsonl(tasks_path or LEVEL_TASKS_PATH)
    selected: list[dict] = []
    wanted = set(keys) if keys else None
    for record in records:
        if split is not None and record["split"] != split:
            continue
        if wanted is not None and record["key"] not in wanted:
            continue
        selected.append(record)
    selected.sort(key=lambda record: record["key"])
    if limit is not None:
        selected = selected[:limit]
    if not require_derived:
        return [_task_without_derived(record) for record in selected]
    tasks = [Task.from_record(record, derived_root=derived_root) for record in selected]
    if wanted is not None:
        found = {task.key for task in tasks}
        missing = wanted - found
        if missing:
            raise KeyError(f"task keys not found: {sorted(missing)}")
    return tasks


def _task_without_derived(record: dict) -> Task:
    return Task(
        key=record["key"],
        source=record["source"],
        source_task_id=str(record["source_task_id"]),
        entry_point=record["entry_point"],
        split=record["split"],
        stub=record["stub"],
        fields=dict(record["fields"]),
        field_presence={field: bool(record["field_presence"][field]) for field in FIELD_KEYS},
        levels=dict(record["levels"]),
        visible_asserts=record["visible_asserts"],
        visible_asserts_count=int(record["visible_asserts_count"]),
        visible_test="",
        hidden_test="",
        hidden_test_sha256=record["hidden_test_sha256"],
        canonical_sha256=record["canonical_sha256"],
        requirements=list(record.get("requirements") or []),
        meta=dict(record.get("meta") or {}),
        record=record,
    )


__all__ = [
    "LevelsSource",
    "Task",
    "derived_task_dir",
    "load_manifest",
    "load_tasks",
    "resolve_levels",
]
