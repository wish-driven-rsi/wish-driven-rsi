"""Compare parser protocols offline on the pinned raw files (no build, no network).

For each protocol this prints how many tasks parse per source, which HumanEval+ tasks
the v1 intent check rejects and how v2 treats them, and how many L3 wishes still carry
text from a field that the levels mark as deleted:

* ``field leak``: an item of the constraints, error-behaviour or examples field (one
  line, minus its ``- `` bullet, with at least two words) appears verbatim in the intent;
* ``example call``: the intent contains a call of the entry point followed by a result
  marker such as ``==``, ``->``, ``=>`` or ``➞``, i.e. an I/O example.

The L3 wish is exactly the intent, so both are checked on the intent text.  Nothing is
written; parsing all three sources under two protocols takes a few minutes, mostly
BigCodeBench, which ``--sources`` can skip.

Usage::

    uv run --frozen python scripts/parse_protocol_stats.py
    uv run --frozen python scripts/parse_protocol_stats.py --sources humanevalplus mbppplus
"""

from __future__ import annotations

import argparse
import re
from collections import Counter

from wishrec.config import DEFAULT_VISIBLE_TESTS, PARSE_PROTOCOLS, SOURCE_ORDER
from wishrec.datasets import load_raw_rows
from wishrec.parse import ParsedTask, ParseError, ParseProtocol, parse_task

#: The protocols compared, typed for ``parse_task``; must match the configured ones.
PROTOCOLS: tuple[ParseProtocol, ...] = ("v1", "v2")

#: Deleted-in-L3 fields whose items are searched for inside the intent.
LEAK_FIELDS = ("constraints", "error_behaviour", "examples")

#: Leaking task keys are listed when there are at most this many.
LIST_AT_MOST = 15

#: Parse outcome per task key: the parsed task, or the ``ParseError`` message.
Outcome = ParsedTask | str


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def leaked_fields(task: ParsedTask) -> list[str]:
    """Return the deleted fields that have an item appearing verbatim in the intent."""
    intent = _normalise(task.fields["intent"])
    leaked = []
    for name in LEAK_FIELDS:
        for line in task.fields.get(name, "").splitlines():
            item = _normalise(re.sub(r"^\s*-\s+", "", line))
            if len(item.split()) >= 2 and item in intent:
                leaked.append(name)
                break
    return leaked


def has_example_call(task: ParsedTask) -> bool:
    """Whether the intent contains ``entry(...)`` followed by a result marker."""
    pattern = rf"\b{re.escape(task.entry_point)}\s*\(.*?\)\s*(?:==|=>|->|➞|→|=)"
    return re.search(pattern, task.fields["intent"]) is not None


def parse_all(
    rows: dict[str, list[dict]], sources: list[str], protocol: ParseProtocol
) -> dict[str, Outcome]:
    """Parse every row of ``sources`` under ``protocol``; map task key to its outcome."""
    outcomes: dict[str, Outcome] = {}
    for source in sources:
        for row in rows[source]:
            key = f"{source}/{row.get('task_id', '')}"
            try:
                outcomes[key] = parse_task(
                    source, row, visible_tests=DEFAULT_VISIBLE_TESTS, protocol=protocol
                )
            except ParseError as exc:
                outcomes[key] = str(exc)
    return outcomes


def _report(protocol: str, sources: list[str], outcomes: dict[str, Outcome]) -> None:
    parsed = {key: out for key, out in outcomes.items() if isinstance(out, ParsedTask)}
    print(f"== protocol {protocol}: {len(parsed)} parsed of {len(outcomes)}")
    for source in sources:
        total = sum(key.startswith(f"{source}/") for key in outcomes)
        ok = sum(key.startswith(f"{source}/") for key in parsed)
        print(f"  {source}: {ok} parsed, {total - ok} rejected")
    leaks: Counter[str] = Counter()
    leak_tasks: set[str] = set()
    calls = 0
    calls_without_examples = []
    for key, task in parsed.items():
        names = leaked_fields(task)
        leaks.update(names)
        if names:
            leak_tasks.add(key)
        if has_example_call(task):
            calls += 1
            leak_tasks.add(key)
            if not task.fields["examples"].strip():
                calls_without_examples.append(key)
    present = Counter(
        name for task in parsed.values() for name in LEAK_FIELDS if task.fields_present[name]
    )
    print(f"  L3 wishes carrying deleted-field text: {len(leak_tasks)}")
    if len(leak_tasks) <= LIST_AT_MOST:
        print(f"      {', '.join(sorted(leak_tasks))}")
    for name in LEAK_FIELDS:
        print(f"    {name}: {leaks[name]} leaked of {present[name]} present")
    print(f"    example calls in intent: {calls} ({len(calls_without_examples)} with no examples)")
    if calls_without_examples:
        print(f"      {', '.join(sorted(calls_without_examples))}")


def main() -> None:
    """Parse the pinned raw files under every protocol and print the comparison."""
    if PROTOCOLS != PARSE_PROTOCOLS:
        raise RuntimeError(f"update PROTOCOLS {PROTOCOLS} to match {PARSE_PROTOCOLS}")
    parser = argparse.ArgumentParser(description="Compare parser protocols offline.")
    parser.add_argument("--sources", nargs="+", choices=SOURCE_ORDER, default=list(SOURCE_ORDER))
    args = parser.parse_args()
    sources: list[str] = args.sources
    rows = load_raw_rows()
    results: dict[str, dict[str, Outcome]] = {}
    for protocol in PROTOCOLS:
        results[protocol] = parse_all(rows, sources, protocol)
        _report(protocol, sources, results[protocol])
    if "humanevalplus" in sources:
        print("== HumanEval+ tasks whose intent v1 rejects")
        for key, outcome in results["v1"].items():
            if not key.startswith("humanevalplus/") or not isinstance(outcome, str):
                continue
            if "intent" not in outcome:
                continue
            after = results["v2"][key]
            status = "parses" if isinstance(after, ParsedTask) else f"rejected: {after[:60]}"
            print(f"  {key}: v2 {status}")
    changed = sum(
        isinstance(results["v1"][key], ParsedTask)
        and isinstance(results["v2"][key], ParsedTask)
        and results["v1"][key] != results["v2"][key]
        for key in results["v1"]
    )
    print(f"== tasks parsed by both protocols whose v2 parse differs: {changed}")


if __name__ == "__main__":
    main()
