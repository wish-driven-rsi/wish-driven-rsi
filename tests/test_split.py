import hashlib
import json
from types import SimpleNamespace

import pytest

from wishrec.config import LEVELS_DIR, SPLIT_SEED
from wishrec.split import (
    DEFAULT_SPLIT_VERSION,
    SPLIT_VERSIONS,
    apportion,
    assign_splits,
    select_kept,
    split_targets,
)


def make_tasks(counts: dict[str, int]) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(source=source, source_task_id=f"{index:04d}", key=f"{source}/{index:04d}")
        for source, count in counts.items()
        for index in range(count)
    ]


def test_apportion_is_exact_and_deterministic():
    first = apportion(10, {"a": 1, "b": 1, "c": 1})
    second = apportion(10, {"a": 1, "b": 1, "c": 1})
    assert first == second
    assert sum(first.values()) == 10
    assert first == {"a": 4, "b": 3, "c": 3}


def test_apportion_respects_caps():
    allocation = apportion(5, {"a": 10, "b": 1}, caps={"a": 0, "b": 10})
    assert allocation == {"a": 0, "b": 5}


def test_split_targets_sum_to_total():
    for total in (0, 1, 7, 100, 1000, 1100):
        targets = split_targets(total)
        assert sum(targets.values()) == total
        assert set(targets) == {"train", "evolution", "heldout", "pilot"}
    assert split_targets(1100) == {
        "train": 500,
        "evolution": 200,
        "heldout": 300,
        "pilot": 100,
    }


def test_select_kept_uses_all_small_sources_and_samples_bigcodebench():
    tasks = make_tasks({"humanevalplus": 20, "mbppplus": 40, "bigcodebench": 100})
    kept, info = select_kept(tasks, target=120, seed=20261121)
    assert len(kept) == 120
    assert info["shortfall"] == 0
    assert info["kept_counts"] == {
        "humanevalplus": 20,
        "mbppplus": 40,
        "bigcodebench": 60,
    }
    assert info["unused_counts"]["bigcodebench"] == 40
    again, _ = select_kept(tasks, target=120, seed=20261121)
    assert [task.key for task in kept] == [task.key for task in again]


def test_select_kept_reports_shortfall_without_inventing_tasks():
    tasks = make_tasks({"humanevalplus": 20, "mbppplus": 40, "bigcodebench": 100})
    kept, info = select_kept(tasks, target=200, seed=20261121)
    assert len(kept) == 160
    assert info["shortfall"] == 40
    assert info["kept_counts"] == {
        "humanevalplus": 20,
        "mbppplus": 40,
        "bigcodebench": 100,
    }


def test_assign_splits_is_exact_stratified_and_disjoint():
    tasks = make_tasks({"humanevalplus": 110, "mbppplus": 330, "bigcodebench": 660})
    assigned, info = assign_splits(tasks, seed=20261121)
    assert {split: len(items) for split, items in assigned.items()} == {
        "train": 500,
        "evolution": 200,
        "heldout": 300,
        "pilot": 100,
    }
    keys = [task.key for items in assigned.values() for task in items]
    assert len(keys) == len(set(keys)) == 1100
    for source in ("humanevalplus", "mbppplus", "bigcodebench"):
        total = sum(1 for items in assigned.values() for task in items if task.source == source)
        assert total == info["split_by_source"]["train"].get(source, 0) + info["split_by_source"][
            "evolution"
        ].get(source, 0) + info["split_by_source"]["heldout"].get(source, 0) + info[
            "split_by_source"
        ]["pilot"].get(source, 0)
    assert info["split_by_source"]["train"] == {
        "humanevalplus": 50,
        "mbppplus": 150,
        "bigcodebench": 300,
    }
    again, _ = assign_splits(tasks, seed=20261121)
    for split in assigned:
        assert {task.key for task in assigned[split]} == {task.key for task in again[split]}


def test_assign_splits_pilot_is_disjoint_from_heldout():
    tasks = make_tasks({"humanevalplus": 10, "mbppplus": 10, "bigcodebench": 80})
    assigned, _ = assign_splits(tasks, seed=1)
    pilot = {task.key for task in assigned["pilot"]}
    heldout = {task.key for task in assigned["heldout"]}
    assert pilot.isdisjoint(heldout)


# --- split version 2: stable per-task assignment ---------------------------------------

COUNTS = {"humanevalplus": 110, "mbppplus": 330, "bigcodebench": 660}


def _split_of(assigned: dict[str, list]) -> dict[str, str]:
    return {task.key: split for split, items in assigned.items() for task in items}


def _moved(before: dict[str, str], after: dict[str, str]) -> int:
    """Count tasks present in both maps whose split differs."""
    return sum(1 for key in after if key in before and before[key] != after[key])


def test_default_split_version_is_one_and_versions_are_declared():
    assert DEFAULT_SPLIT_VERSION == 1
    assert SPLIT_VERSIONS == (1, 2)


def test_unknown_split_version_is_rejected():
    tasks = make_tasks({"humanevalplus": 4, "mbppplus": 4, "bigcodebench": 12})
    with pytest.raises(ValueError, match="split_version"):
        assign_splits(tasks, split_version=3)
    with pytest.raises(ValueError, match="split_version"):
        select_kept(tasks, target=10, split_version=0)


def test_v1_is_the_default_and_keeps_the_shuffle_algorithm():
    tasks = make_tasks(COUNTS)
    default, _ = assign_splits(tasks, seed=20261121)
    explicit, info = assign_splits(tasks, seed=20261121, split_version=1)
    assert _split_of(default) == _split_of(explicit)
    assert info["split_version"] == 1
    assert "seeded per-source shuffle" in info["algorithm"]


def test_v1_reproduces_the_committed_split_from_the_committed_task_set():
    """The committed tasks.jsonl is exactly what v1 assigns to its own task set."""
    records = [
        json.loads(line)
        for line in (LEVELS_DIR / "tasks.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    tasks = [
        SimpleNamespace(source=r["source"], source_task_id=r["source_task_id"], key=r["key"])
        for r in records
    ]
    assigned, _ = assign_splits(tasks, seed=SPLIT_SEED, split_version=1)
    assert _split_of(assigned) == {r["key"]: r["split"] for r in records}


def test_v2_is_deterministic_and_input_order_independent():
    tasks = make_tasks(COUNTS)
    first, info = assign_splits(tasks, seed=20261121, split_version=2)
    second, _ = assign_splits(list(reversed(tasks)), seed=20261121, split_version=2)
    assert _split_of(first) == _split_of(second)
    assert info["split_version"] == 2
    assert "sha256" in info["algorithm"]
    other_seed, _ = assign_splits(tasks, seed=7, split_version=2)
    assert _split_of(other_seed) != _split_of(first)


def test_v2_order_matches_the_recorded_hash_preimage():
    """The recorded algorithm string must let a reader reproduce the per-source order."""
    tasks = make_tasks({"humanevalplus": 10, "mbppplus": 10, "bigcodebench": 80})
    assigned, info = assign_splits(tasks, seed=3, split_version=2)
    assert "sha256(seed:source:split:task_key)" in info["algorithm"]
    source = "bigcodebench"
    expected = sorted(
        (t for t in tasks if t.source == source),
        key=lambda t: hashlib.sha256(f"3:{source}:split:{t.key}".encode()).hexdigest(),
    )
    train = [t.key for t in expected if t.key in {a.key for a in assigned["train"]}]
    # The first train-quota tasks of the hash order are exactly the source's train tasks.
    quota = info["split_by_source"]["train"][source]
    assert train == [t.key for t in expected[:quota]]


def test_v2_keeps_counts_stratification_and_disjointness():
    tasks = make_tasks(COUNTS)
    assigned, info = assign_splits(tasks, seed=20261121, split_version=2)
    assert {split: len(items) for split, items in assigned.items()} == {
        "train": 500,
        "evolution": 200,
        "heldout": 300,
        "pilot": 100,
    }
    keys = [task.key for items in assigned.values() for task in items]
    assert len(keys) == len(set(keys)) == 1100
    assert info["split_by_source"]["train"] == {
        "humanevalplus": 50,
        "mbppplus": 150,
        "bigcodebench": 300,
    }
    pilot = {task.key for task in assigned["pilot"]}
    assert pilot.isdisjoint({task.key for task in assigned["heldout"]})


def test_v2_differs_from_v1():
    tasks = make_tasks(COUNTS)
    v1, _ = assign_splits(tasks, seed=20261121, split_version=1)
    v2, _ = assign_splits(tasks, seed=20261121, split_version=2)
    assert _split_of(v1) != _split_of(v2)


def test_v2_removing_one_task_moves_at_most_one_task_per_boundary():
    """Proven bound: with unchanged quotas, one removal moves <= 3 tasks.

    Each source is one fixed total order (the sha256 key).  Deleting the element at
    position p shifts every later element up one place, so across each of the three
    boundaries between consecutive splits at most one later element crosses it, and
    sources not containing the removed task are untouched.  Removing a train task from
    a 1,100-task pool keeps every other source's quotas unchanged here, so the bound is
    exactly 3.  Contrast with v1, whose shuffle reorders the whole source.
    """
    tasks = make_tasks(COUNTS)
    base, _ = assign_splits(tasks, seed=20261121, split_version=2)
    base_map = _split_of(base)
    victim = next(task for task in tasks if base_map[task.key] == "train")
    reduced = [task for task in tasks if task.key != victim.key]
    after, _ = assign_splits(reduced, seed=20261121, split_version=2)
    assert _moved(base_map, _split_of(after)) <= 3


def test_v2_single_removal_stays_far_below_v1_across_the_pool():
    """Every 7th single-task removal moves a bounded handful of tasks under v2.

    Removing a task can shift largest-remainder quotas (a quota change moves a boundary),
    so this asserts a ceiling of 3 boundaries x 3 sources = 9 rather than the proven
    per-source-order bound.  Observed over all 1,100 single removals the worst case is 3.  v1
    moves 74 tasks when one task is dropped (contrast, asserted below).
    """
    tasks = make_tasks(COUNTS)
    base_map = _split_of(assign_splits(tasks, seed=20261121, split_version=2)[0])
    worst = 0
    for index in range(0, len(tasks), 7):
        reduced = tasks[:index] + tasks[index + 1 :]
        after_map = _split_of(assign_splits(reduced, seed=20261121, split_version=2)[0])
        worst = max(worst, _moved(base_map, after_map))
    assert worst <= 3 * len(COUNTS)

    v1_base = _split_of(assign_splits(tasks, seed=20261121, split_version=1)[0])
    v1_after = _split_of(assign_splits(tasks[1:], seed=20261121, split_version=1)[0])
    assert _moved(v1_base, v1_after) > worst


def test_v2_select_kept_is_stable_when_an_unused_task_is_removed():
    tasks = make_tasks({"humanevalplus": 20, "mbppplus": 40, "bigcodebench": 100})
    kept, _ = select_kept(tasks, target=120, seed=1, split_version=2)
    kept_keys = {task.key for task in kept}
    unused = next(task for task in tasks if task.key not in kept_keys)
    reduced = [task for task in tasks if task.key != unused.key]
    again, info = select_kept(reduced, target=120, seed=1, split_version=2)
    assert {task.key for task in again} == kept_keys
    assert info["shortfall"] == 0


def test_v2_select_kept_removing_a_kept_task_swaps_in_one_replacement():
    tasks = make_tasks({"humanevalplus": 20, "mbppplus": 40, "bigcodebench": 100})
    kept, _ = select_kept(tasks, target=120, seed=1, split_version=2)
    victim = next(task for task in kept if task.source == "bigcodebench")
    reduced = [task for task in tasks if task.key != victim.key]
    again, _ = select_kept(reduced, target=120, seed=1, split_version=2)
    assert len({task.key for task in again} - {task.key for task in kept}) == 1
