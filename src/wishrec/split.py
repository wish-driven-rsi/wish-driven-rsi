"""Deterministic task selection and the source-stratified 500/200/300 + 100 split."""

from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from collections.abc import Collection
from typing import Any, Protocol

from .config import (
    SOURCE_ORDER,
    SPLIT_ORDER,
    SPLIT_SEED,
    SPLIT_SIZES,
    TARGET_TASKS,
)

# Split algorithm versions.  Version 1 shuffles each source's pool with a seeded RNG (the
# committed R0 split) and is kept exactly so the committed artifacts stay reproducible.
# Version 2 orders each source by a per-task sha256 key, so adding or removing one task
# only shifts the tasks after it in that source's order (see ``assign_splits``).
SPLIT_VERSIONS: tuple[int, ...] = (1, 2)
DEFAULT_SPLIT_VERSION = 1


def _check_version(split_version: int) -> None:
    """Reject split versions this module does not implement."""
    if split_version not in SPLIT_VERSIONS:
        raise ValueError(
            f"unknown split_version {split_version!r}; expected one of {SPLIT_VERSIONS}"
        )


class _Keyed(Protocol):
    """Anything with a stable string ``key`` (a parsed task)."""

    @property
    def key(self) -> str: ...


def _stable_order[T: _Keyed](tasks: list[T], seed: int, scope: str) -> list[T]:
    """Order ``tasks`` by ``sha256(f"{seed}:{scope}:{task.key}")`` (ties by task key).

    The sort key depends only on the task itself, so it never changes when other tasks
    are added to or removed from the pool.
    """

    def sort_key(task: T) -> tuple[str, str]:
        digest = hashlib.sha256(f"{seed}:{scope}:{task.key}".encode()).hexdigest()
        return digest, task.key

    return sorted(tasks, key=sort_key)


def _natural_key(text: str) -> tuple:
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text))


def _sorted_pool(tasks: list) -> list:
    return sorted(tasks, key=lambda task: _natural_key(task.source_task_id))


def apportion(
    total: int, weights: dict[str, int], caps: dict[str, int] | None = None
) -> dict[str, int]:
    """Largest-remainder apportionment of ``total`` over weighted buckets.

    ``caps`` limits each bucket (used for the per-split source quotas).  Ties are broken
    by bucket name so the result is deterministic.
    """
    if total < 0:
        raise ValueError("total must be non-negative")
    names = list(weights)
    weight_sum = sum(weights.values())
    if weight_sum <= 0:
        raise ValueError("weights must sum to a positive number")
    cap_map = dict.fromkeys(names, total) if caps is None else dict(caps)
    if sum(cap_map.values()) < total:
        raise ValueError("caps cannot hold the requested total")
    exact = {name: total * weights[name] / weight_sum for name in names}
    allocation = {name: min(int(exact[name]), cap_map[name]) for name in names}
    remainder = total - sum(allocation.values())
    # Fractional parts after flooring; tied buckets are ordered by name.
    order = sorted(
        names,
        key=lambda name: (-(exact[name] - int(exact[name])), name),
    )
    while remainder > 0:
        progressed = False
        for name in order:
            if allocation[name] < cap_map[name]:
                allocation[name] += 1
                remainder -= 1
                progressed = True
                if remainder == 0:
                    break
        if not progressed:
            raise ValueError("could not apportion total within caps")
    return allocation


def select_kept(
    valid_tasks: list,
    *,
    target: int = TARGET_TASKS,
    seed: int = SPLIT_SEED,
    split_version: int = DEFAULT_SPLIT_VERSION,
    pinned: Collection[str] = (),
) -> tuple[list, dict]:
    """Keep every valid HumanEval+/MBPP+ task and sample BigCodeBench up to ``target``.

    ``split_version`` 1 draws the sample with a seeded shuffle (the committed behaviour);
    version 2 takes the lowest per-task sha256 keys, so removing one unused task never
    changes the kept set and removing a kept one swaps in exactly one replacement.

    HumanEval+ and MBPP+ are small, hand-written benchmark families; using all of them
    avoids throwing away scarce real tasks, and BigCodeBench fills the remainder.  The
    BigCodeBench sample is a seeded uniform sample.  If the valid pool cannot reach the
    target, all valid tasks are kept and the exact shortfall is reported rather than
    inventing tasks.

    ``pinned`` (split version 2 only) lists task keys that are always kept when they are
    valid; keys that are not among ``valid_tasks`` are skipped (the caller reports them).
    Pinned tasks count towards ``target`` and the rest of the selection is drawn from the
    non-pinned tasks in the usual order, so it depends on the pins only through the slots
    they occupy.
    """
    _check_version(split_version)
    if pinned and split_version != 2:
        raise ValueError("pinned tasks require split_version 2")
    pinned_keys = set(pinned)
    forced = [task for task in valid_tasks if task.key in pinned_keys]
    if len(forced) > target:
        raise ValueError(f"{len(forced)} pinned tasks exceed the target of {target}")
    valid_tasks = [task for task in valid_tasks if task.key not in pinned_keys]
    by_source: dict[str, list] = defaultdict(list)
    for task in valid_tasks:
        by_source[task.source].append(task)
    for source in by_source:
        if source not in SOURCE_ORDER:
            raise ValueError(f"unknown source {source!r}")

    small = []
    for source in ("humanevalplus", "mbppplus"):
        small.extend(_sorted_pool(by_source.get(source, [])))
    bigcodebench = _sorted_pool(by_source.get("bigcodebench", []))

    def ordered(pool: list, scope: str) -> list:
        """Return the pool in selection order: v1 seeded shuffle, v2 stable per-task hash."""
        if split_version == 2:
            return _stable_order(pool, seed, f"kept:{scope}")
        shuffled = list(pool)
        random.Random(f"{seed}:kept:{scope}").shuffle(shuffled)
        return shuffled

    budget = target - len(forced)
    if len(small) >= budget:
        kept = forced + ordered(small, "small")[:budget]
        shortfall = 0
    else:
        kept = forced + list(small)
        need = target - len(kept)
        if len(bigcodebench) >= need:
            kept.extend(ordered(bigcodebench, "bigcodebench")[:need])
            shortfall = 0
        else:
            kept.extend(bigcodebench)
            shortfall = target - len(kept)

    kept = sorted(kept, key=lambda task: task.key)
    for task in forced:
        by_source[task.source].append(task)
    pool_counts = {source: len(by_source.get(source, [])) for source in SOURCE_ORDER}
    kept_counts = {
        source: sum(1 for task in kept if task.source == source) for source in SOURCE_ORDER
    }
    unused_counts = {source: pool_counts[source] - kept_counts[source] for source in SOURCE_ORDER}
    info = {
        "selection_seed": seed,
        "target_tasks": target,
        "policy": (
            "retain all valid HumanEval+ and MBPP+ tasks; fill the target with a seeded "
            "uniform BigCodeBench sample; never invent tasks to cover a shortfall"
        ),
        "pool_counts": pool_counts,
        "kept_counts": kept_counts,
        "unused_counts": unused_counts,
        "unused_task_keys": {
            source: sorted(
                task.key
                for task in by_source.get(source, [])
                if task.key not in {kept_task.key for kept_task in kept}
            )
            for source in SOURCE_ORDER
        },
        "shortfall": shortfall,
    }
    if pinned_keys:
        info["pinned_kept"] = len(forced)
    return kept, info


def split_targets(total: int, sizes: dict[str, int] = SPLIT_SIZES) -> dict[str, int]:
    """Split sizes for ``total`` tasks; exact when total matches the milestone sizes."""
    weights = {name: sizes[name] for name in SPLIT_ORDER}
    return apportion(total, weights)


def assign_splits(
    tasks: list,
    *,
    sizes: dict[str, int] = SPLIT_SIZES,
    seed: int = SPLIT_SEED,
    split_version: int = DEFAULT_SPLIT_VERSION,
    pinned_pilot: Collection[str] | None = None,
) -> tuple[dict[str, list], dict]:
    """Assign each task to exactly one of the milestone splits.

    Allocation is sequential: each split's size is spread over the remaining per-source
    pools in proportion to their remaining size (largest remainder, capped by each
    pool), so every split is source-stratified and the totals are exact.  Each source's
    order is consumed front-to-back, making assignment deterministic and the splits
    disjoint.

    ``split_version`` selects that order.  Version 1 is a seeded per-source shuffle, so
    adding or removing one task reorders the whole source.  Version 2 sorts each source
    by ``sha256(f"{seed}:{source}:split:{task.key}")``: a task's position depends only on the
    tasks that sort before it, so with unchanged quotas removing one task moves at most
    one task across each of the three split boundaries of its source.

    ``pinned_pilot`` (split version 2 only) lists task keys that go to the pilot split and
    nowhere else.  They are removed from the pool first; the sequential allocation then
    fills train, evolution and held-out from the remaining tasks, and the pilot is topped
    up to its size with whatever the other splits leave, i.e. the tail of each source's
    stable hash order, so the backfill is deterministic.  Every pinned key must be one of
    ``tasks`` and there can be no more of them than the pilot size.  Because the pinned
    tasks leave their sources' pools before the other splits are apportioned, a source that
    is over-represented among the pinned keys gets proportionally fewer train, evolution
    and held-out tasks than it would unpinned.  An empty set still uses this algorithm (the
    whole pilot is then backfilled); ``None`` is the unpinned algorithm.
    """
    _check_version(split_version)
    if not tasks:
        raise ValueError("no tasks to split")
    pinned_keys = set(pinned_pilot) if pinned_pilot is not None else None
    if pinned_keys is not None and split_version != 2:
        raise ValueError("pinned pilot tasks require split_version 2")
    targets = split_targets(len(tasks), sizes)
    pool_targets = dict(targets)
    pinned_tasks: list = []
    if pinned_keys is not None:
        pinned_tasks = [task for task in tasks if task.key in pinned_keys]
        missing = sorted(pinned_keys - {task.key for task in pinned_tasks})
        if missing:
            raise ValueError(f"pinned pilot keys not among the tasks: {missing[:5]}")
        if len(pinned_tasks) > targets["pilot"]:
            raise ValueError(
                f"{len(pinned_tasks)} pinned pilot tasks exceed the pilot size {targets['pilot']}"
            )
        pool_targets["pilot"] = targets["pilot"] - len(pinned_tasks)
        tasks = [task for task in tasks if task.key not in pinned_keys]
    order_by_source: dict[str, list] = {}
    for source in SOURCE_ORDER:
        pool = [task for task in tasks if task.source == source]
        if split_version == 2:
            order_by_source[source] = _stable_order(pool, seed, f"{source}:split")
        else:
            pool = _sorted_pool(pool)
            rng = random.Random(f"{seed}:{source}:split")
            rng.shuffle(pool)
            order_by_source[source] = pool
    remaining = {source: len(order_by_source[source]) for source in SOURCE_ORDER}
    consumed = dict.fromkeys(SOURCE_ORDER, 0)
    assigned: dict[str, list] = {name: [] for name in SPLIT_ORDER}
    by_source: dict[str, dict[str, int]] = {name: {} for name in SPLIT_ORDER}
    for split in SPLIT_ORDER:
        size = pool_targets[split]
        # A fully pinned pilot leaves nothing to backfill (and no pool weight to apportion).
        quotas = (
            apportion(size, remaining, caps=remaining) if size else dict.fromkeys(SOURCE_ORDER, 0)
        )
        for source in SOURCE_ORDER:
            count = quotas[source]
            if count:
                start = consumed[source]
                assigned[split].extend(order_by_source[source][start : start + count])
                consumed[source] += count
                remaining[source] -= count
            by_source[split][source] = count
    backfilled = len(assigned["pilot"])
    for task in pinned_tasks:
        assigned["pilot"].append(task)
        by_source["pilot"][task.source] += 1
    if sum(len(assigned[split]) for split in SPLIT_ORDER) != len(tasks) + len(pinned_tasks):
        raise AssertionError("split lost tasks")
    if any(remaining.values()):
        raise AssertionError(f"split left tasks unassigned: {remaining}")
    for split in SPLIT_ORDER:
        if len(assigned[split]) != targets[split]:
            raise AssertionError(
                f"{split}: {len(assigned[split])} tasks, expected {targets[split]}"
            )
    algorithm = (
        "per-source order by sha256(seed:source:split:task_key); sequential largest-remainder "
        "allocation of each split size over the remaining source pools, capped by each pool"
        if split_version == 2
        else "seeded per-source shuffle; sequential largest-remainder allocation of each "
        "split size over the remaining source pools, capped by each pool"
    )
    info: dict[str, Any] = {
        "split_seed": seed,
        "split_version": split_version,
        "split_sizes": targets,
        "split_by_source": by_source,
        "algorithm": algorithm,
        "heldout_untouched": "held-out tasks are never assigned to train, evolution or pilot",
        "pilot_disjoint": True,
    }
    if pinned_keys is not None:
        info["algorithm"] = (
            f"{algorithm}; pinned pilot tasks are assigned to the pilot and removed from the "
            "pool first, so the other splits are apportioned over the non-pinned pools"
        )
        info["pinned_pilot"] = {"pinned": len(pinned_tasks), "backfilled": backfilled}
    return assigned, info


def classify_pinned(
    pinned_keys: Collection[str], valid_keys: Collection[str], exclusions: list[dict[str, Any]]
) -> tuple[list[str], list[dict[str, str]]]:
    """Split ``pinned_keys`` into those valid under this build and the dropped ones.

    Returns ``(valid pinned keys sorted, dropped)`` where each dropped entry is
    ``{"key", "reason", "detail"}``.  ``reason`` is ``parse failure`` or ``validation
    failure`` when the build recorded an exclusion for the key at that stage, and
    ``not in pool`` when the key is not a task of the current source datasets at all.
    ``detail`` carries the recorded exclusion reason, if any.
    """
    valid = set(valid_keys)
    excluded = {item["key"]: item for item in exclusions}
    kept = sorted(key for key in pinned_keys if key in valid)
    dropped: list[dict[str, str]] = []
    for key in sorted(set(pinned_keys) - valid):
        item = excluded.get(key)
        if item is None:
            dropped.append({"key": key, "reason": "not in pool", "detail": ""})
        else:
            reason = "parse failure" if item["stage"] == "parse" else "validation failure"
            dropped.append({"key": key, "reason": reason, "detail": str(item.get("reason", ""))})
    return kept, dropped
