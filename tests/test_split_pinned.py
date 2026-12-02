"""Split v2 with a pinned pilot: pinned tasks go to the pilot and nowhere else."""

from types import SimpleNamespace

import pytest

from wishrec.split import assign_splits, classify_pinned, select_kept

SEED = 20261121
COUNTS = {"humanevalplus": 110, "mbppplus": 330, "bigcodebench": 660}


def make_tasks(counts: dict[str, int]) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(source=source, source_task_id=f"{index:04d}", key=f"{source}/{index:04d}")
        for source, count in counts.items()
        for index in range(count)
    ]


def _split_of(assigned: dict[str, list]) -> dict[str, str]:
    return {task.key: split for split, items in assigned.items() for task in items}


def _moved(before: dict[str, str], after: dict[str, str]) -> int:
    return sum(1 for key in after if key in before and before[key] != after[key])


def _pin(tasks: list[SimpleNamespace], per_source: dict[str, int]) -> set[str]:
    """Pick the first ``per_source[source]`` task keys (sorted) of each source."""
    pinned: set[str] = set()
    for source, count in per_source.items():
        pinned.update(sorted(task.key for task in tasks if task.source == source)[:count])
    return pinned


V1_PILOT_MIX = {"humanevalplus": 12, "mbppplus": 34, "bigcodebench": 54}


def test_pinned_tasks_land_in_pilot_and_nowhere_else():
    tasks = make_tasks(COUNTS)
    pinned = _pin(tasks, V1_PILOT_MIX)
    assigned, info = assign_splits(tasks, seed=SEED, split_version=2, pinned_pilot=pinned)
    where = _split_of(assigned)
    assert {where[key] for key in pinned} == {"pilot"}
    assert {task.key for task in assigned["pilot"]} == pinned
    assert info["pinned_pilot"] == {"pinned": 100, "backfilled": 0}
    for split in ("train", "evolution", "heldout"):
        assert pinned.isdisjoint(task.key for task in assigned[split])
    assert {split: len(items) for split, items in assigned.items()} == info["split_sizes"]
    assert info["split_sizes"] == {"train": 500, "evolution": 200, "heldout": 300, "pilot": 100}
    assert sum(len(items) for items in assigned.values()) == len(tasks)


def test_pinned_pilot_counts_appear_in_split_by_source():
    tasks = make_tasks(COUNTS)
    _, info = assign_splits(
        tasks, seed=SEED, split_version=2, pinned_pilot=_pin(tasks, V1_PILOT_MIX)
    )
    assert info["split_by_source"]["pilot"] == V1_PILOT_MIX
    for source, count in COUNTS.items():
        assert sum(by_source[source] for by_source in info["split_by_source"].values()) == count


def test_partial_pin_is_backfilled_by_the_stable_hash_order():
    tasks = make_tasks(COUNTS)
    pinned = _pin(tasks, {"humanevalplus": 5, "bigcodebench": 20})
    assigned, info = assign_splits(tasks, seed=SEED, split_version=2, pinned_pilot=pinned)
    assert info["pinned_pilot"] == {"pinned": 25, "backfilled": 75}
    assert len(assigned["pilot"]) == 100
    assert pinned <= {task.key for task in assigned["pilot"]}
    again, _ = assign_splits(
        list(reversed(tasks)), seed=SEED, split_version=2, pinned_pilot=sorted(pinned)
    )
    assert _split_of(again) == _split_of(assigned)


def test_pin_never_leaks_into_heldout_even_when_hash_order_would_put_it_there():
    tasks = make_tasks(COUNTS)
    plain = assign_splits(tasks, seed=SEED, split_version=2)[0]
    pinned = {task.key for task in plain["heldout"][:20]}
    assigned, _ = assign_splits(tasks, seed=SEED, split_version=2, pinned_pilot=pinned)
    assert pinned.isdisjoint(task.key for task in assigned["heldout"])
    assert pinned <= {task.key for task in assigned["pilot"]}


def test_unpinned_assignment_is_unchanged_by_the_new_parameter():
    tasks = make_tasks(COUNTS)
    plain = assign_splits(tasks, seed=SEED, split_version=2)
    explicit = assign_splits(tasks, seed=SEED, split_version=2, pinned_pilot=None)
    assert _split_of(plain[0]) == _split_of(explicit[0])
    assert plain[1] == explicit[1]
    assert "pinned_pilot" not in plain[1]


def test_v1_assignment_is_unchanged_by_the_new_parameter():
    tasks = make_tasks(COUNTS)
    assert _split_of(assign_splits(tasks, seed=SEED, split_version=1)[0]) == _split_of(
        assign_splits(tasks, seed=SEED, split_version=1, pinned_pilot=None)[0]
    )


def test_empty_pinned_set_backfills_the_whole_pilot():
    tasks = make_tasks(COUNTS)
    assigned, info = assign_splits(tasks, seed=SEED, split_version=2, pinned_pilot=set())
    assert len(assigned["pilot"]) == 100
    assert info["pinned_pilot"] == {"pinned": 0, "backfilled": 100}


def test_pinned_pilot_requires_split_version_two():
    tasks = make_tasks(COUNTS)
    with pytest.raises(ValueError, match="split_version 2"):
        assign_splits(tasks, seed=SEED, split_version=1, pinned_pilot={tasks[0].key})
    with pytest.raises(ValueError, match="split_version 2"):
        select_kept(tasks, target=100, seed=SEED, split_version=1, pinned={tasks[0].key})


def test_pinned_keys_must_exist_and_fit_the_pilot():
    tasks = make_tasks(COUNTS)
    with pytest.raises(ValueError, match="not among"):
        assign_splits(tasks, seed=SEED, split_version=2, pinned_pilot={"nope/0001"})
    too_many = {task.key for task in tasks[:101]}
    with pytest.raises(ValueError, match="exceed the pilot size"):
        assign_splits(tasks, seed=SEED, split_version=2, pinned_pilot=too_many)


def test_stability_holds_for_non_pinned_tasks_under_a_pinned_pilot():
    """Removing one non-pinned task moves a bounded handful of other tasks."""
    tasks = make_tasks(COUNTS)
    pinned = _pin(tasks, V1_PILOT_MIX)
    base = _split_of(assign_splits(tasks, seed=SEED, split_version=2, pinned_pilot=pinned)[0])
    worst = 0
    for index in range(0, len(tasks), 11):
        if tasks[index].key in pinned:
            continue
        reduced = tasks[:index] + tasks[index + 1 :]
        after = _split_of(
            assign_splits(reduced, seed=SEED, split_version=2, pinned_pilot=pinned)[0]
        )
        assert all(after[key] == "pilot" for key in pinned)
        worst = max(worst, _moved(base, after))
    assert worst <= 3 * len(COUNTS)


def test_select_kept_always_keeps_valid_pinned_tasks():
    tasks = make_tasks({"humanevalplus": 20, "mbppplus": 40, "bigcodebench": 100})
    plain, _ = select_kept(tasks, target=120, seed=1, split_version=2)
    plain_keys = {task.key for task in plain}
    # Pin BigCodeBench tasks the plain selection leaves out.
    unused = sorted(
        task.key for task in tasks if task.source == "bigcodebench" and task.key not in plain_keys
    )[:5]
    kept, info = select_kept(tasks, target=120, seed=1, split_version=2, pinned=unused)
    kept_keys = {task.key for task in kept}
    assert len(kept) == 120
    assert set(unused) <= kept_keys
    assert info["shortfall"] == 0
    assert info["pinned_kept"] == 5
    assert info["kept_counts"] == {"humanevalplus": 20, "mbppplus": 40, "bigcodebench": 60}
    assert info["pool_counts"] == {"humanevalplus": 20, "mbppplus": 40, "bigcodebench": 100}
    assert len(kept_keys - plain_keys) == 5


def test_select_kept_skips_pinned_keys_that_are_not_valid():
    tasks = make_tasks({"humanevalplus": 20, "mbppplus": 40, "bigcodebench": 100})
    kept, info = select_kept(
        tasks, target=120, seed=1, split_version=2, pinned=["bigcodebench/9999"]
    )
    plain, _ = select_kept(tasks, target=120, seed=1, split_version=2)
    assert {task.key for task in kept} == {task.key for task in plain}
    assert info["pinned_kept"] == 0


def test_classify_pinned_reports_each_drop_reason():
    exclusions = [
        {"key": "a/1", "stage": "parse", "reason": "no intent"},
        {"key": "a/2", "stage": "hidden", "reason": "TypeError"},
    ]
    kept, dropped = classify_pinned(
        ["a/3", "a/1", "a/2", "a/4", "a/0"], valid_keys={"a/0", "a/3"}, exclusions=exclusions
    )
    assert kept == ["a/0", "a/3"]
    assert dropped == [
        {"key": "a/1", "reason": "parse failure", "detail": "no intent"},
        {"key": "a/2", "reason": "validation failure", "detail": "TypeError"},
        {"key": "a/4", "reason": "not in pool", "detail": ""},
    ]
