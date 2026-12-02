"""Offline guard: re-parsing the committed raw data reproduces the committed records.

Every kept record in ``results/levels/tasks.jsonl`` was built by parsing a pinned raw
file in the committed visible-tests mode and then assigning a split. Parsing is
deterministic and offline, so rebuilding each record (with its committed split) must
give back exactly the committed JSON. This pins the parser and level builder against
any change that would silently alter the data the rest of the study depends on.
"""

from __future__ import annotations

import json
from typing import Any

from wishrec.artifacts import task_record
from wishrec.config import DEFAULT_VISIBLE_TESTS, LEVELS_DIR
from wishrec.datasets import load_raw_rows
from wishrec.parse import parse_task


def _canonical(record: dict[str, Any]) -> str:
    return json.dumps(record, sort_keys=True, ensure_ascii=False)


def test_reparsing_committed_raw_files_reproduces_committed_records() -> None:
    committed: dict[str, dict[str, Any]] = {}
    with (LEVELS_DIR / "tasks.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            committed[record["key"]] = record
    assert len(committed) == 1100

    rebuilt: dict[str, str] = {}
    for source, rows in load_raw_rows().items():
        for row in rows:
            key = f"{source}/{row.get('task_id', '')}"
            if key not in committed:
                continue
            task = parse_task(source, row, visible_tests=DEFAULT_VISIBLE_TESTS)
            assert task.key == key
            rebuilt[key] = _canonical(task_record(task, committed[key]["split"]))

    assert rebuilt.keys() == committed.keys()
    mismatched = [key for key in committed if rebuilt[key] != _canonical(committed[key])]
    assert not mismatched, f"{len(mismatched)} records differ, e.g. {mismatched[:5]}"
