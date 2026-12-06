"""Where the full specification's advantage over the plain wish loop comes from on BigCodeBench.

**Exploratory, post hoc.**  This analysis was written after the confirmatory held-out
analysis was complete and merged; nothing here was preregistered and none of it changes a
confirmatory decision.  It answers a reviewer-style question: the clarification audit
(``results/analysis-r3/clarification.md``) found that much of BigCodeBench's deleted L0
content (signature fields, ``Requirements:`` lists of imports) is already visible in the
stub and the visible tests, yet B1 - H0 is large on BigCodeBench.  So which information did
B1 have that H0 lacked, on the tasks where B1 wins?

For each run (the r3 development pilot and the r4 held-out run) the analysis reads the
committed unit traces, restricted to BigCodeBench tasks, and:

1. **Gap decomposition.**  Task-level pass@1 for B1, H0 and H3 under the run's cap rule
   (``final_workspace`` for the pilot, as reported in the paper; ``preregistered`` for the
   held-out run, where a capped unit is a failure).  B1 - H0 with the shared paired
   task-level bootstrap, split into the *B1-advantage* tasks (B1 task mean > H0's), the
   H0-advantage tasks and ties.
2. **Failure classification.**  Every H0 unit scored as a failure on a B1-advantage task is
   parsed: the ``unittest`` blocks in ``hidden_output_tail`` give, per failing hidden test,
   the hidden-test source line(s) and the final exception message.  Each failing test is put
   in one category by fixed, ordered keyword rules (:data:`FAILURE_RULES`), and the unit gets
   the most frequent category of its failing tests.  The evidence text of a failing test (its
   hidden-test source lines and the test side of its failure message, without the leading
   exception name) is searched for checkable literals with the clarification audit's
   :func:`~wishrec.analysis.clarification.extract_literals` and
   :func:`~wishrec.analysis.clarification.literal_in`.  The test side excludes what H0
   produced: for an ``assertEqual``-family ``first != second`` message only the expected
   operand (chosen from the assertion's arguments, :func:`expected_operand`) and its diff
   lines count, and a mock report's ``Actual:`` line is dropped; any literal that occurs in
   that actual text is excluded even if the test side also contains it
   (:meth:`FailedTest.evidence_literals`).  Crash and other non-comparison messages are
   kept whole.  A literal is *L0-only* when it occurs in L0 but not in what H0 saw (the
   first user message of the H0 unit: smoothed wish, stub and visible tests); *missing* when
   it is L0-only and also absent from the failing H0 unit's own final solution (H0 did not
   produce it); and *decisive* when it is missing and a passing B1 solution of the same
   task contains it (B1 had it and wrote it).  Decisive literals present in the raw L3 wish
   are counted separately: those were lost when the wish was smoothed, not by deleting a
   field.
   The same funnel is computed on H0 failures on the other BigCodeBench tasks (ties and
   H0-advantage tasks) as a control.
3. **L0 fields and clarification.**  Each decisive literal is mapped to the L0 field(s)
   whose text contains it (the four deleted categories, plus intent), and compared with H3
   on the same task: did the detector ask about a carrying field, did any stakeholder answer
   contain the literal, did the H3 solution contain it, and how often did H3 pass.

Limits (also printed in the Markdown): ``hidden_output_tail`` keeps only the last
:data:`TAIL_CHARS` characters, so early failing tests of long outputs are cut; only literals
the clarification audit can extract are checked (exception names, multi-digit numbers,
quoted strings of 2-60 characters), so single digits, unquoted identifiers and structural
expectations are invisible to the literal test; a decisive literal is a detected
co-occurrence (information B1 had and H0 lacked), not proof that it caused the failure, and
the counts can contain false positives and miss false negatives; the category rules are a
transparent heuristic, not a validated classifier; the generator samples at temperature 0.7.

Run with ``python -m wishrec.analysis.bigcodebench_gap``.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np

from ..harness.bootstrap import BOOTSTRAP_SEED, RESAMPLES, bootstrap_indices, paired_interval
from . import dumps_deterministic, round_or_none, sha256_file
from .clarification import (
    CATEGORIES,
    UnitKey,
    _ci,
    _clip,
    _pct,
    _pp,
    _quote_inline,
    extract_literals,
    flatten_literals,
    is_refusal,
    literal_in,
    load_specs,
    load_units,
    units_digest,
)
from .heldout_confirmatory import CAP_FIELDS, CapRule, load_capped_task_means

#: Task-key prefix of the source this analysis restricts to.
SOURCE_PREFIX = "bigcodebench/"
#: Conditions whose unit traces are read.
UNIT_CONDITIONS: tuple[str, ...] = ("B1", "H0", "H3")
DEFAULT_TASKS = Path("results/levels-v2/tasks.jsonl")
OUTPUT_DIR = Path("results/analysis-bigcodebench")
OUTPUT_STEM = "bigcodebench_gap"
#: A checkable literal as ``(kind, value)``, the clarification audit's convention.
Literal = tuple[str, str]
#: Length of the stored ``hidden_output_tail`` (the harness keeps the last 3000 characters).
TAIL_CHARS = 3000
#: Characters of verbatim evidence kept per example.
EXAMPLE_CHARS = 220


@dataclass(frozen=True)
class RunSpec:
    """One committed run to analyse, with the cap rule its headline numbers use."""

    name: str
    path: Path
    cap_rule: CapRule


DEFAULT_RUNS: tuple[RunSpec, ...] = (
    RunSpec("r3-pilot", Path("results/runs/r3-pilot"), "final_workspace"),
    RunSpec("r4-heldout", Path("results/runs/r4-heldout"), "preregistered"),
)


# --------------------------------------------------------------------------------------
# Parsing the hidden-test output
# --------------------------------------------------------------------------------------

_SEPARATOR = re.compile(r"^={20,}$", re.MULTILINE)
_HEADER = re.compile(r"^(FAIL|ERROR): (\S+)")
#: A full unittest header, ``FAIL: test_x (module.Class.test_x)``, for a leading block.
_LEADING_HEADER = re.compile(r"^(?:FAIL|ERROR): \S+ \([\w.]+\)$")
_DASH = re.compile(r"^-{20,}$")
_FRAME = re.compile(r'^\s*File "([^"]+)", line \d+, in (\S+)')
_EXCEPTION_LINE = re.compile(r"^([A-Za-z_][\w.]*)(?::\s?(.*))?$")
_CARETS = frozenset("~^ ")


@dataclass(frozen=True)
class FailedTest:
    """One failing or erroring hidden test, parsed from the ``unittest`` output.

    ``source_lines`` are the source lines of the ``hidden_test.py`` frames (the assertion
    or the call that raised); ``exception`` is the final exception's name and ``message`` its
    text (multi-line for diffs and mock-call reports, with ``? `` diff hints dropped);
    ``raised_in_solution`` marks an exception raised in a ``solution.py`` frame below the
    last hidden-test frame.
    """

    kind: str
    test: str
    doc: str
    source_lines: tuple[str, ...]
    exception: str
    message: str
    raised_in_solution: bool

    def evidence(self) -> str:
        """Text searched for expected literals: hidden-test source lines and message.

        The message contributes only its test-side text: for a ``!=`` comparison, the
        expected operand, its diff lines and any custom message; otherwise every message
        line except a mock report's ``Actual:`` line (see :func:`split_message`).
        """
        expected, _ = split_message(self)
        return "\n".join((*self.source_lines, expected))

    def actual(self) -> str:
        """Text of the value(s) the solution produced, as reported in the message."""
        return split_message(self)[1]

    def evidence_literals(self) -> frozenset[Literal]:
        """Literals of :meth:`evidence` that do not occur in :meth:`actual`.

        A literal that the solution's own output contains was produced by H0, so it is
        not information H0 lacked; this drops it even where the solution builds the value
        at run time and its source does not contain it.
        """
        actual = self.actual()
        return frozenset(
            lit
            for lit in flatten_literals(extract_literals(self.evidence()))
            if not literal_in(lit[1], lit[0], actual)
        )


def _parse_block(block: str) -> FailedTest | None:
    """Parse one ``FAIL:``/``ERROR:`` block; ``None`` for a header-less (truncated) block."""
    lines = block.strip("\n").splitlines()
    if not lines:
        return None
    header = _HEADER.match(lines[0])
    if header is None:
        return None
    index = 1
    doc: list[str] = []
    while index < len(lines) and not _DASH.match(lines[index]):
        doc.append(lines[index].strip())
        index += 1
    body = lines[index + 1 :]

    source: list[str] = []
    frames: list[tuple[int, str]] = []
    in_hidden = False
    for position, line in enumerate(body):
        frame = _FRAME.match(line)
        if frame:
            frames.append((position, frame.group(1)))
            in_hidden = frame.group(1).endswith("hidden_test.py")
            continue
        if in_hidden and line.startswith("    ") and not set(line.strip()) <= _CARETS:
            source.append(line.strip())
        elif not line.startswith(" "):
            in_hidden = False

    exception, message_lines = "", []
    start = frames[-1][0] + 1 if frames else 0
    for position in range(start, len(body)):
        line = body[position]
        if not line.strip() or line.startswith(" "):
            continue
        match = _EXCEPTION_LINE.match(line.split(":", 1)[0])
        if match and ":" in line:
            exception = match.group(1)
            message_lines.append(line.split(":", 1)[1].strip())
        elif match:
            exception = match.group(1)
        else:
            message_lines.append(line)
        for rest in body[position + 1 :]:
            if _DASH.match(rest) or rest.startswith(("Ran ", "FAILED (")):
                break
            if rest.startswith("? "):
                continue
            message_lines.append(rest)
        break

    last_hidden = max((pos for pos, path in frames if path.endswith("hidden_test.py")), default=-1)
    raised_in_solution = any(
        pos > last_hidden and path.endswith("solution.py") for pos, path in frames
    )
    return FailedTest(
        kind=header.group(1),
        test=header.group(2),
        doc=" ".join(doc).strip(),
        source_lines=tuple(source),
        exception=exception,
        message="\n".join(message_lines).strip(),
        raised_in_solution=raised_in_solution,
    )


def _leading_block(segment: str) -> str | None:
    """Return the text before the first separator if it is a complete block, else ``None``.

    The stored tail is the last :data:`TAIL_CHARS` characters of the output, cut without
    regard to separators.  A cut exactly at a ``FAIL:``/``ERROR:`` header, or inside the
    last few ``=`` of a separator line (too short to match :data:`_SEPARATOR`), leaves a
    complete block in front of the first full separator.  It is kept only when its first
    line (after such a ``=`` fragment) is a unittest header ``KIND: test (id)`` followed by
    the dashed rule, so header-less traceback fragments and cut headers are still dropped.
    """
    lines = segment.splitlines()
    if lines and lines[0] and set(lines[0]) == {"="}:
        lines = lines[1:]
    if not lines or not _LEADING_HEADER.match(lines[0]):
        return None
    rule = next((i for i, line in enumerate(lines) if _DASH.match(line)), None)
    return "\n".join(lines) if rule is not None else None


def parse_hidden_tail(tail: str | None) -> list[FailedTest]:
    """Parse every complete ``FAIL:``/``ERROR:`` block of a ``unittest`` output tail.

    Blocks follow a separator line; the text before the first separator is parsed too
    when it is a complete block cut at its header (see :func:`_leading_block`).
    """
    if not tail:
        return []
    blocks = _SEPARATOR.split(tail)
    leading = _leading_block(blocks[0])
    candidates = ([leading] if leading is not None else []) + blocks[1:]
    parsed = (_parse_block(block) for block in candidates)
    return [item for item in parsed if item is not None]


#: ``assertEqual``-family methods whose failure message is ``first != second``.
_EQUAL_ASSERTS = frozenset(
    {
        "assertEqual",
        "assertEquals",
        "assertListEqual",
        "assertTupleEqual",
        "assertDictEqual",
        "assertSetEqual",
        "assertSequenceEqual",
        "assertMultiLineEqual",
        "assertAlmostEqual",
        "assertAlmostEquals",
    }
)
#: A call of one of :data:`_EQUAL_ASSERTS` in a hidden-test source line.
_EQUAL_CALL = re.compile(r"\.(?:" + "|".join(sorted(_EQUAL_ASSERTS)) + r")\(")
#: First message line of an ``assertEqual``-family failure: ``[Lists differ: ]a != b``.
_INEQUALITY = re.compile(r"^(?:[A-Z][a-z]+ differ: )?(?P<first>.*?) != (?P<second>.*)$")
#: ``assertAlmostEqual``'s tolerance suffix, which is neither operand.
_TOLERANCE = re.compile(r" within \S+ (?:places|delta) \(.*\)$")
#: A mock report's line with the calls the code under test actually made.
#: First line of an ``assert_called_with``-family failure message.
_MOCK_REPORT = re.compile(
    r"^(?:expected call not found|Calls not found|Expected: |Expected '.*' to be called)"
)
_MOCK_ACTUAL = re.compile(r"^\s*Actual(?: call)?:")


def _equal_assert_args(source_lines: Sequence[str]) -> list[ast.expr] | None:
    """Positional ``first, second`` arguments of the last ``assertEqual``-family call.

    Each hidden-test source line is parsed on its own, then together with the lines after
    it (a statement spread over several lines).  A traceback shows only the first line of
    a multi-line call, so a line that does not parse is retried with one or two closing
    parentheses.  ``None`` when no line parses to such a call with two positional
    arguments.
    """
    for start in range(len(source_lines) - 1, -1, -1):
        for end in range(start + 1, len(source_lines) + 1):
            text = "\n".join(source_lines[start:end]).strip()
            tree = None
            for closing in ("", ")", "))"):
                try:
                    tree = ast.parse(text + closing)
                except SyntaxError:
                    continue
                break
            if tree is None:
                continue
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in _EQUAL_ASSERTS
                    and len(node.args) >= 2
                ):
                    return list(node.args[:2])
            break
    return None


def _is_constant(node: ast.expr) -> bool:
    """Whether ``node`` is a plain literal (``'x'``, ``3``, ``(1, 2)``, ``['a']``, ...)."""
    try:
        ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return False
    return True


def _mentions(node: ast.expr, pattern: re.Pattern[str]) -> bool:
    """Whether any name or attribute in ``node`` matches ``pattern``."""
    for sub in ast.walk(node):
        name = (
            sub.id
            if isinstance(sub, ast.Name)
            else sub.attr
            if isinstance(sub, ast.Attribute)
            else ""
        )
        if name and pattern.search(name):
            return True
    return False


_EXPECTED_NAME = re.compile(r"expect", re.IGNORECASE)
_UNDER_TEST = re.compile(r"^task_func$")


def expected_operand(source_lines: Sequence[str]) -> int:
    """Index (0 or 1) of the expected operand of the failing ``assertEqual``-family call.

    unittest reports ``first != second`` in argument order, so the operand the solution
    produced is decided by the assertion's arguments, in order: the only literal argument
    is the expected one; else the only argument named like ``expected``; else the argument
    that does not call ``task_func``; else the hidden tests' ``assertEqual(actual,
    expected)`` convention (the second).
    """
    args = _equal_assert_args(source_lines)
    if args is None:
        return 1
    for test, wanted in (
        (_is_constant, True),
        (lambda node: _mentions(node, _EXPECTED_NAME), True),
        (lambda node: _mentions(node, _UNDER_TEST), False),
    ):
        hits = [test(node) for node in args]
        if hits.count(wanted) == 1:
            return hits.index(wanted)
    return 1


def split_message(test: FailedTest) -> tuple[str, str]:
    """Split a failure message into test-side (expected) and solution-side (actual) text.

    For an ``assertEqual``-family failure whose first line is ``first != second``, the
    operand chosen by :func:`expected_operand` and its ``ndiff`` lines (``- `` for the first,
    ``+ `` for the second) are expected text, a custom ``: msg`` suffix is test text, and
    the other operand, its diff lines and the unchanged ``  `` diff lines (also produced by
    the solution) are actual text; other summary lines (``First differing element``, element
    reprs) repeat the operands and are dropped.  Otherwise the whole message is expected
    text except mock reports' ``Actual:`` lines.
    """
    lines = test.message.splitlines()
    expected: list[str] = []
    actual: list[str] = []
    # Only a genuine assertion failure reports ``first != second``; a crash whose message
    # merely contains ``!=`` (e.g. ``ValueError("'rows' != 'cols'")``) is not an equality diff.
    genuine = test.exception == "AssertionError" and not test.raised_in_solution
    match = _INEQUALITY.match(lines[0]) if lines and genuine else None
    if match is None or not any(_EQUAL_CALL.search(line) for line in test.source_lines):
        # Only a genuine mock assertion report has an ``Actual:`` line the solution made; a
        # crash message that happens to contain one is test-visible evidence.
        mock_report = genuine and _MOCK_REPORT.match(lines[0] if lines else "") is not None
        for line in lines:
            (actual if mock_report and _MOCK_ACTUAL.match(line) else expected).append(line)
        return "\n".join(expected), "\n".join(actual)
    first, second = match.group("first"), match.group("second")
    second, _, custom = second.partition(" : ")
    second = _TOLERANCE.sub("", second)
    operands = (first, second)
    want = expected_operand(test.source_lines)
    expected.append(operands[want])
    actual.append(operands[1 - want])
    if custom:
        expected.append(custom)
    markers = ("- ", "+ ")
    for line in lines[1:]:
        if line.startswith(markers[want]):
            expected.append(line[2:])
        elif line.startswith((markers[1 - want], "  ")):
            actual.append(line[2:])
    return "\n".join(expected), "\n".join(actual)


# --------------------------------------------------------------------------------------
# Classifying a failing test
# --------------------------------------------------------------------------------------

#: Failure categories in priority order (the first matching rule wins).
FAILURE_CATEGORIES: tuple[str, ...] = (
    "error_behaviour",
    "solution_crash",
    "return_type_structure",
    "output_format_naming",
    "library_call_detail",
    "computed_values",
    "other",
)
#: Unit-level category for failures without a parsed hidden-test block.
NO_PARSED_FAILURE = "no_parsed_failure"
UNIT_CATEGORIES: tuple[str, ...] = (*FAILURE_CATEGORIES, NO_PARSED_FAILURE)

_ERROR_SOURCE = re.compile(r"assertRaises|assertWarns|\.exception\b|pytest\.raises")
_ERROR_MESSAGE = re.compile(r"\bnot raised\b|\bnot triggered\b")
_ERROR_TEST = re.compile(
    r"invalid|error|exception|raise|malformed|nonexist|non_exist|bad_input|wrong_type",
    re.IGNORECASE,
)
_STRUCTURE = re.compile(
    r"assertIsInstance|isinstance\(|\btype\(|\blen\(|\.shape\b|\bdtypes?\b|"
    r"is not an instance of|has no attribute|not subscriptable|cannot unpack|"
    r"values to unpack|is not iterable|unhashable|has no len|NoneType|unexpectedly None"
)
_NAMING = re.compile(
    r"get_title|get_[xyz]label|get_label|get_legend|legend|get_text|get_[xy]ticklabels|"
    r"get_[xy]lim|get_[xy]ticks|get_color|get_marker|get_linestyle|"
    r"\.columns\b|\bcolumns?\b|\.name\b|\.keys\(\)|strftime|startswith|endswith|assertRegex|"
    r"assertMultiLineEqual"
)
_STRING_COMPARE = re.compile(
    r"""^(?:'[^'\n]*'|"[^"\n]*") != (?:'[^'\n]*'|"[^"\n]*")$|not found in '|not found in \""""
)
_LIBRARY = re.compile(
    r"assert_called|assert_any_call|assert_not_called|assert_has_calls|call_count|"
    r"expected call not found|mock_calls|Expected '.*' to be called"
)

#: Ordered (category, predicate description) pairs, for the report.
FAILURE_RULES: tuple[tuple[str, str], ...] = (
    (
        "error_behaviour",
        (
            "assertRaises/assertWarns or `.exception` in the hidden source, 'not raised' in the "
            "message, or a test name about invalid input/errors/exceptions"
        ),
    ),
    ("solution_crash", "a non-assertion exception raised in a solution.py frame"),
    (
        "return_type_structure",
        (
            "isinstance/type/len/shape/dtype checks, a None return, or attribute, subscript and "
            "unpacking errors"
        ),
    ),
    (
        "output_format_naming",
        (
            "plot titles, labels, legends, limits, ticks, colours and markers; column names, keys, "
            "string formats; a string-vs-string comparison; a KeyError on a quoted key"
        ),
    ),
    ("library_call_detail", "mock call expectations (assert_called_with, call_count, ...)"),
    ("computed_values", "any other failed assertion (values, collections, frames differ)"),
    ("other", "anything else"),
)


def classify_failure(test: FailedTest) -> str:
    """Return the :data:`FAILURE_CATEGORIES` label of one failing hidden test."""
    source = "\n".join(test.source_lines)
    first_line = test.message.splitlines()[0] if test.message else ""
    if (
        _ERROR_SOURCE.search(source)
        or _ERROR_MESSAGE.search(test.message)
        or _ERROR_TEST.search(test.test)
    ):
        return "error_behaviour"
    if test.raised_in_solution and test.exception != "AssertionError":
        return "solution_crash"
    if _STRUCTURE.search(source) or _STRUCTURE.search(test.message):
        return "return_type_structure"
    if (
        _NAMING.search(source)
        or _STRING_COMPARE.search(first_line)
        or (test.exception == "KeyError" and first_line[:1] in {"'", '"'})
    ):
        return "output_format_naming"
    if _LIBRARY.search(source) or _LIBRARY.search(test.message):
        return "library_call_detail"
    if test.exception == "AssertionError" or test.exception.endswith("AssertionError"):
        return "computed_values"
    return "other"


def unit_category(tests: Sequence[FailedTest]) -> str:
    """Most frequent failing-test category of a unit (ties by rule order)."""
    if not tests:
        return NO_PARSED_FAILURE
    counts = Counter(classify_failure(test) for test in tests)
    return min(counts, key=lambda name: (-counts[name], FAILURE_CATEGORIES.index(name)))


# --------------------------------------------------------------------------------------
# Literal provenance
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class LiteralProvenance:
    """Where each evidence literal of a failing H0 unit occurs.

    ``evidence`` are all literals of the failing tests' evidence; ``in_l0`` those in L0;
    ``l0_only`` those in L0 but not in what H0 saw; ``missing`` those also absent from the
    H0 unit's final solution; ``decisive`` the missing literals that a passing B1 solution
    of the same task contains; ``smoothed_away`` the decisive literals that the raw L3 wish
    contains (lost by smoothing the wish, not by deleting a field).
    """

    evidence: tuple[Literal, ...]
    in_l0: tuple[Literal, ...]
    l0_only: tuple[Literal, ...]
    missing: tuple[Literal, ...]
    decisive: tuple[Literal, ...]
    smoothed_away: tuple[Literal, ...]


def literal_provenance(
    tests: Sequence[FailedTest],
    *,
    l0: str,
    visible: str,
    h0_solution: str,
    b1_passing_solutions: Sequence[str],
    raw_l3: str = "",
) -> LiteralProvenance:
    """Classify the literals of ``tests``' evidence by where they occur (see the module doc)."""
    found: set[Literal] = set()
    for test in tests:
        found.update(test.evidence_literals())
    evidence = tuple(sorted(found))
    in_l0 = tuple(lit for lit in evidence if literal_in(lit[1], lit[0], l0))
    l0_only = tuple(lit for lit in in_l0 if not literal_in(lit[1], lit[0], visible))
    missing = tuple(lit for lit in l0_only if not literal_in(lit[1], lit[0], h0_solution))
    decisive = tuple(
        lit
        for lit in missing
        if any(literal_in(lit[1], lit[0], solution) for solution in b1_passing_solutions)
    )
    smoothed_away = tuple(lit for lit in decisive if literal_in(lit[1], lit[0], raw_l3))
    return LiteralProvenance(evidence, in_l0, l0_only, missing, decisive, smoothed_away)


#: L0 fields a decisive literal is mapped to: the four deleted categories plus intent.
FIELDS: tuple[str, ...] = ("intent", *CATEGORIES)


def carrying_fields(literal: Literal, fields: Mapping[str, str]) -> list[str]:
    """L0 fields (in :data:`FIELDS` order) whose text contains ``literal``."""
    kind, value = literal
    return [name for name in FIELDS if literal_in(value, kind, fields.get(name, ""))]


def _format_literal(literal: Literal) -> str:
    """Render a literal as ``kind:value`` (the clarification audit's convention)."""
    return f"{literal[0]}:{literal[1]}"


# --------------------------------------------------------------------------------------
# Per-run analysis
# --------------------------------------------------------------------------------------


def unit_scored_pass(unit: Mapping[str, Any], cap_rule: str) -> bool:
    """Return a unit's pass@1 under ``cap_rule`` (capped units fail under ``preregistered``)."""
    passed = bool(unit.get("pass_at_1", unit.get("pass")))
    if cap_rule == "preregistered" and any(bool(unit.get(name)) for name in CAP_FIELDS):
        return False
    return passed


def load_wish_fields(tasks_path: Path, keys: Iterable[str]) -> dict[str, dict[str, str]]:
    """Return ``{task: {"L3": raw L3 wish, "intent": L0 intent field}}`` for ``keys``."""
    wanted = set(keys)
    found: dict[str, dict[str, str]] = {}
    for line in tasks_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record["key"] in wanted:
                found[str(record["key"])] = {
                    "L3": str(record["levels"]["L3"]),
                    "intent": str(record["fields"].get("intent") or ""),
                }
    missing = sorted(wanted - set(found))
    if missing:
        raise ValueError(f"{tasks_path}: no record for {missing[:3]}")
    return found


def _bootstrap_block(differences: Sequence[float]) -> dict[str, Any]:
    """Mean of task-level differences with the shared percentile bootstrap interval."""
    values = np.asarray(list(differences), dtype=float)
    if values.size == 0:
        return {"tasks": 0, "mean": None, "ci95": None}
    low, high = paired_interval(values, bootstrap_indices(values.size, RESAMPLES, BOOTSTRAP_SEED))
    return {
        "tasks": int(values.size),
        "mean": round_or_none(float(values.mean())),
        "ci95": [round_or_none(low), round_or_none(high)],
    }


def _mean(values: Sequence[float]) -> float | None:
    """Arithmetic mean, ``None`` for an empty sequence."""
    return round_or_none(sum(values) / len(values)) if values else None


def _rate(numerator: int, denominator: int) -> float | None:
    """``numerator / denominator``, ``None`` when the denominator is zero."""
    return round_or_none(numerator / denominator) if denominator else None


@dataclass
class _Funnel:
    """Counters for the literal funnel over a set of failing H0 units."""

    units: int = 0
    parsed: int = 0
    truncated_tail: int = 0
    with_literal: int = 0
    in_l0: int = 0
    l0_only: int = 0
    missing: int = 0
    b1_passes_task: int = 0
    decisive: int = 0
    smoothed_away: int = 0
    tasks: set[str] = field(default_factory=set)
    missing_tasks: set[str] = field(default_factory=set)
    decisive_tasks: set[str] = field(default_factory=set)

    def add(
        self,
        task: str,
        tests: Sequence[FailedTest],
        prov: LiteralProvenance,
        *,
        tail: str,
        b1_passes: bool,
    ) -> None:
        """Count one failing H0 unit."""
        self.units += 1
        self.tasks.add(task)
        self.parsed += bool(tests)
        self.truncated_tail += len(tail) >= TAIL_CHARS
        self.with_literal += bool(prov.evidence)
        self.in_l0 += bool(prov.in_l0)
        self.l0_only += bool(prov.l0_only)
        self.missing += bool(prov.missing)
        self.b1_passes_task += b1_passes
        self.decisive += bool(prov.decisive)
        self.smoothed_away += bool(prov.smoothed_away)
        if prov.missing:
            self.missing_tasks.add(task)
        if prov.decisive:
            self.decisive_tasks.add(task)

    def as_dict(self) -> dict[str, Any]:
        """Serialise the counters."""
        return {
            "units": self.units,
            "tasks": len(self.tasks),
            "parsed_units": self.parsed,
            "truncated_tail_units": self.truncated_tail,
            "units_with_evidence_literal": self.with_literal,
            "units_with_literal_in_l0": self.in_l0,
            "units_with_l0_only_literal": self.l0_only,
            "units_with_missing_literal": self.missing,
            "missing_rate": _rate(self.missing, self.units),
            "units_on_tasks_where_b1_passes": self.b1_passes_task,
            "units_with_decisive_literal": self.decisive,
            "decisive_rate": _rate(self.decisive, self.units),
            "decisive_rate_where_b1_passes": _rate(self.decisive, self.b1_passes_task),
            "units_with_smoothed_away_literal": self.smoothed_away,
            "tasks_with_missing_literal": len(self.missing_tasks),
            "tasks_with_decisive_literal": len(self.decisive_tasks),
        }


def _h3_profile(
    task: str,
    literal: Literal,
    fields: Sequence[str],
    h3_units: Sequence[Mapping[str, Any]],
    cap_rule: str,
) -> dict[str, Any]:
    """Profile what H3's detector asked and was answered about one decisive literal."""
    asked = answered = answer_has = solution_has = 0
    for unit in h3_units:
        questions = list(unit.get("detector_questions") or [])
        on_field = [q for q in questions if q.get("category") in fields]
        asked += bool(on_field)
        answered += any(not is_refusal(q.get("answer")) for q in on_field)
        answer_has += any(
            not is_refusal(q.get("answer"))
            and literal_in(literal[1], literal[0], str(q.get("answer")))
            for q in questions
        )
        solution_has += literal_in(literal[1], literal[0], unit.get("final_solution") or "")
    return {
        "task_key": task,
        "literal": _format_literal(literal),
        "fields": list(fields),
        "h3_units": len(h3_units),
        "h3_units_asked_field": asked,
        "h3_units_field_answered": answered,
        "h3_units_answer_has_literal": answer_has,
        "h3_units_solution_has_literal": solution_has,
        "h3_passes": sum(unit_scored_pass(unit, cap_rule) for unit in h3_units),
    }


def analyse_run(run: RunSpec, tasks_path: Path) -> dict[str, Any]:
    """Run the exploratory gap analysis on one committed run directory."""
    capped = load_capped_task_means(run.path / "results.jsonl", cap_rule=run.cap_rule)
    means = capped.task_means
    tasks = sorted(task for task in means["B1"] if task.startswith(SOURCE_PREFIX))
    if not tasks:
        raise ValueError(f"{run.path}: no {SOURCE_PREFIX} tasks")
    task_set = set(tasks)
    all_units = load_units(run.path / "units", UNIT_CONDITIONS)
    by_task: dict[str, dict[str, list[tuple[UnitKey, dict]]]] = {
        condition: {} for condition in UNIT_CONDITIONS
    }
    for condition, per in all_units.items():
        for key in sorted(per):
            if key[0] in task_set:
                by_task[condition].setdefault(key[0], []).append((key, per[key]))
    specs = load_specs(
        tasks_path, {key: unit for key, unit in all_units["H0"].items() if key[0] in task_set}
    )
    wish_fields = load_wish_fields(tasks_path, tasks)
    # The per-unit cap rule must reproduce the results.jsonl task means.
    for condition in UNIT_CONDITIONS:
        for task in tasks:
            scores = [unit_scored_pass(u, run.cap_rule) for _, u in by_task[condition][task]]
            if abs(sum(scores) / len(scores) - means[condition][task]) > 1e-9:
                raise ValueError(f"{run.name}: unit traces disagree with results for {task}")

    diffs = {task: means["B1"][task] - means["H0"][task] for task in tasks}
    advantage = [task for task in tasks if diffs[task] > 0]
    h0_advantage = [task for task in tasks if diffs[task] < 0]
    n = len(tasks)
    gap = {
        "tasks": n,
        "pass_at_1": {
            condition: _mean([means[condition][task] for task in tasks])
            for condition in UNIT_CONDITIONS
        },
        "B1_minus_H0": _bootstrap_block([diffs[task] for task in tasks]),
        "b1_advantage_tasks": len(advantage),
        "h0_advantage_tasks": len(h0_advantage),
        "tied_tasks": n - len(advantage) - len(h0_advantage),
        "contribution_b1_advantage": round_or_none(sum(diffs[t] for t in advantage) / n),
        "contribution_h0_advantage": round_or_none(sum(diffs[t] for t in h0_advantage) / n),
        "b1_advantage_tasks_with_novel_l0_literal": sum(
            bool(specs[task].novel_literals(None)) for task in advantage
        ),
    }

    advantage_set = set(advantage)
    funnels = {"b1_advantage": _Funnel(), "control": _Funnel()}
    unit_counts: Counter[str] = Counter()
    unit_decisive: Counter[str] = Counter()
    test_counts: Counter[str] = Counter()
    category_tasks: dict[str, set[str]] = {name: set() for name in UNIT_CATEGORIES}
    no_parse_reasons: Counter[str] = Counter()
    decisive_by_task: dict[str, set[Literal]] = {}
    smoothed: set[tuple[str, Literal]] = set()
    literal_categories: dict[tuple[str, Literal], set[str]] = {}
    candidates: list[dict[str, Any]] = []
    for task in tasks:
        spec = specs[task]
        b1_passing = [
            str(unit.get("final_solution") or "")
            for _, unit in by_task["B1"][task]
            if unit_scored_pass(unit, run.cap_rule)
        ]
        group = "b1_advantage" if task in advantage_set else "control"
        for key, unit in by_task["H0"][task]:
            if unit_scored_pass(unit, run.cap_rule):
                continue
            tail = str(unit.get("hidden_output_tail") or "")
            tests = parse_hidden_tail(tail)
            prov = literal_provenance(
                tests,
                l0=spec.l0,
                visible=spec.context,
                h0_solution=str(unit.get("final_solution") or ""),
                b1_passing_solutions=b1_passing,
                raw_l3=wish_fields[task]["L3"],
            )
            funnels[group].add(task, tests, prov, tail=tail, b1_passes=bool(b1_passing))
            if group != "b1_advantage":
                continue
            category = unit_category(tests)
            unit_counts[category] += 1
            category_tasks[category].add(task)
            if not tests:
                reason = str(unit.get("bucket") or "unknown")
                if bool(unit.get("pass_at_1", unit.get("pass"))):
                    reason = "capped (hidden tests passed)"
                no_parse_reasons[reason] += 1
            test_counts.update(classify_failure(test) for test in tests)
            if not prov.decisive:
                continue
            unit_decisive[category] += 1
            decisive_by_task.setdefault(task, set()).update(prov.decisive)
            smoothed.update((task, literal) for literal in prov.smoothed_away)
            for literal in prov.decisive:
                literal_categories.setdefault((task, literal), set()).update(
                    classify_failure(test) for test in tests if literal in test.evidence_literals()
                )
            # Example candidate: the first failing test carrying a decisive literal.
            test = next(
                t for t in tests if any(lit in t.evidence_literals() for lit in prov.decisive)
            )
            candidates.append(
                {
                    "unit": f"{run.name}:H0/{key[1]}/{task}",
                    "task_key": task,
                    "category": classify_failure(test),
                    "test": test.test,
                    "source": _clip(" | ".join(test.source_lines), EXAMPLE_CHARS),
                    "message": _clip(test.message, EXAMPLE_CHARS),
                    "decisive_literals": [
                        _format_literal(lit)
                        for lit in prov.decisive
                        if lit in test.evidence_literals()
                    ],
                }
            )

    # L0 field mapping and H3 comparison over unique (task, decisive literal) pairs.
    field_counts: Counter[str] = Counter()
    literal_rows: list[dict[str, Any]] = []
    for task in sorted(decisive_by_task):
        h3_units = [unit for _, unit in by_task["H3"][task]]
        task_fields = {**specs[task].fields, "intent": wish_fields[task]["intent"]}
        for literal in sorted(decisive_by_task[task]):
            fields = carrying_fields(literal, task_fields)
            field_counts.update(fields or ["(no single field)"])
            row = _h3_profile(task, literal, fields, h3_units, run.cap_rule)
            row["in_raw_l3"] = (task, literal) in smoothed
            row["failure_categories"] = sorted(literal_categories[(task, literal)])
            literal_rows.append(row)

    decisive_tasks = sorted(decisive_by_task)
    missing_tasks = funnels["b1_advantage"].missing_tasks
    gap["contribution_tasks_with_missing_literal"] = round_or_none(
        sum(diffs[t] for t in missing_tasks) / n
    )
    gap["contribution_tasks_with_decisive_literal"] = round_or_none(
        sum(diffs[t] for t in decisive_tasks) / n
    )
    per_task = {
        task: [row for row in literal_rows if row["task_key"] == task] for task in decisive_tasks
    }
    h3_summary = {
        "tasks": len(decisive_tasks),
        "literals": len(literal_rows),
        "literals_in_raw_l3": sum(row["in_raw_l3"] for row in literal_rows),
        "literals_by_field": dict(sorted(field_counts.items())),
        "literals_by_kind": dict(
            sorted(Counter(row["literal"].split(":", 1)[0] for row in literal_rows).items())
        ),
        "literals_field_asked_any_sample": sum(r["h3_units_asked_field"] > 0 for r in literal_rows),
        "literals_field_answered_any_sample": sum(
            r["h3_units_field_answered"] > 0 for r in literal_rows
        ),
        "literals_in_any_answer": sum(r["h3_units_answer_has_literal"] > 0 for r in literal_rows),
        "literals_in_any_h3_solution": sum(
            r["h3_units_solution_has_literal"] > 0 for r in literal_rows
        ),
        "tasks_field_asked": sum(
            any(r["h3_units_asked_field"] for r in rows) for rows in per_task.values()
        ),
        "tasks_answer_has_literal": sum(
            any(r["h3_units_answer_has_literal"] for r in rows) for rows in per_task.values()
        ),
        "pass_at_1_on_these_tasks": {
            condition: _mean([means[condition][task] for task in decisive_tasks])
            for condition in UNIT_CONDITIONS
        },
    }
    examples: list[dict[str, Any]] = []
    for item in sorted(
        candidates, key=lambda c: (FAILURE_CATEGORIES.index(c["category"]), c["unit"])
    ):
        if any(
            e["category"] == item["category"] or e["task_key"] == item["task_key"] for e in examples
        ):
            continue
        rows = per_task[item["task_key"]]
        chosen = [r for r in rows if r["literal"] in item["decisive_literals"]]
        examples.append(
            {
                **item,
                "fields": sorted({f for r in chosen for f in r["fields"]}),
                "in_raw_l3": any(r["in_raw_l3"] for r in chosen),
                "h3_units_asked_field": max(r["h3_units_asked_field"] for r in chosen),
                "h3_units_answer_has_literal": max(
                    r["h3_units_answer_has_literal"] for r in chosen
                ),
                "h3_passes": chosen[0]["h3_passes"],
                "h3_units": chosen[0]["h3_units"],
                "b1_passes": sum(
                    unit_scored_pass(u, run.cap_rule) for _, u in by_task["B1"][item["task_key"]]
                ),
            }
        )

    return {
        "run": run.name,
        "cap_rule": run.cap_rule,
        "gap": gap,
        "funnel": {name: funnel.as_dict() for name, funnel in funnels.items()},
        "failure_categories": {
            "units": {name: unit_counts[name] for name in UNIT_CATEGORIES},
            "unit_tasks": {name: len(category_tasks[name]) for name in UNIT_CATEGORIES},
            "units_with_decisive_literal": {name: unit_decisive[name] for name in UNIT_CATEGORIES},
            "failing_tests": {name: test_counts[name] for name in FAILURE_CATEGORIES},
            "no_parsed_failure_reasons": dict(sorted(no_parse_reasons.items())),
        },
        "h3": h3_summary,
        "decisive_literals": literal_rows,
        "examples": examples,
        "inputs": {
            "results": {
                "path": (run.path / "results.jsonl").as_posix(),
                "sha256": sha256_file(run.path / "results.jsonl"),
            },
            "units": {
                "path": (run.path / "units").as_posix(),
                "conditions": list(UNIT_CONDITIONS),
                "sha256": units_digest(run.path / "units", UNIT_CONDITIONS),
            },
        },
    }


def analyse(runs: Sequence[RunSpec], tasks_path: Path) -> dict[str, Any]:
    """Run :func:`analyse_run` on every run and attach the shared settings."""
    return {
        "status": "exploratory, post hoc (not preregistered)",
        "source": SOURCE_PREFIX.rstrip("/"),
        "settings": {
            "bootstrap_resamples": RESAMPLES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "tail_chars": TAIL_CHARS,
            "visible_text": (
                "first user message of the sample-0 H0 unit (smoothed wish, stub, visible tests)"
            ),
            "failure_rules": [{"category": name, "rule": rule} for name, rule in FAILURE_RULES],
        },
        "runs": {run.name: analyse_run(run, tasks_path) for run in runs},
        "tasks": {"path": tasks_path.as_posix(), "sha256": sha256_file(tasks_path)},
    }


# --------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------

LIMITS = (
    (
        "Exploratory and post hoc: written after the confirmatory analysis; no decision depends "
        "on it. The B1-advantage tasks are selected on the outcome (B1 > H0), so their pass rates "
        "overstate the gap there and would regress towards the mean in a new sample."
    ),
    (
        f"`hidden_output_tail` keeps only the last {TAIL_CHARS} characters: early failing tests "
        "of long outputs are cut, and a unit with no complete block counts as no parsed failure."
    ),
    (
        "Only literals the clarification audit extracts are tested (exception names, numbers "
        "other than single digits, quoted strings of 2-60 characters; strings exact and "
        "case-sensitive). Single digits, unquoted identifiers, shapes, dtypes and values the "
        "hidden test computes are invisible to it. The decisive counts are detected literal "
        "co-occurrences, consistent with (not proof of) a failure from missing information; "
        "they can include false positives (the literal is incidental to the failure) and miss "
        "information-driven failures the literal test cannot see (false negatives), so a unit "
        "without a decisive literal may still have failed for lack of information."
    ),
    (
        "Evidence literals come from the failing test's hidden-test source lines and the test "
        "side of its message: for an assertEqual-family `!=` message the expected operand (taken "
        "from the assertion's arguments: the literal one, else one named like `expected`, else "
        "the one not calling `task_func`, else the second), and any literal also in H0's actual "
        "operand or a mock `Actual:` line is dropped. Source lines can carry input values "
        "rather than checked ones, and crash messages are kept whole."
    ),
    (
        "A decisive literal is information in L0 that H0 neither saw nor wrote and that B1's "
        "passing code wrote; it is not proof that the literal caused the failure (a unit can "
        "fail other tests too). Requiring it in a passing B1 solution also drops genuine cases "
        "that B1 handled without writing the literal."
    ),
    (
        "The failure categories are fixed keyword rules on the hidden-test source line, message "
        "and test name, not a validated classifier; a unit takes its most frequent category."
    ),
    (
        "Samples are drawn at temperature 0.7, so a single unit's failure is noisy; per-task "
        "counts are over three samples, and the subsets are small."
    ),
)


def _category_label(name: str) -> str:
    """Human-readable category name."""
    return name.replace("_", " ")


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render the report as concise Markdown tables, examples and method limits."""
    runs = report["runs"]
    names = list(runs)
    lines = [
        "# Where B1's advantage over H0 comes from on BigCodeBench",
        "",
        (
            "**Exploratory, post hoc analysis** (not preregistered; written after the confirmatory "
            "held-out analysis was merged). Generated by "
            "`python -m wishrec.analysis.bigcodebench_gap` from committed unit traces (offline, "
            "deterministic). The pilot uses final-workspace scoring (as in the paper's pilot "
            "tables), the held-out run the preregistered rule (a capped unit is a failure)."
        ),
        "",
        "## 1. The gap on BigCodeBench",
        "",
        (
            "| run | tasks | B1 | H0 | H3 | B1 - H0 [95% CI] | tasks B1 > H0 / B1 < H0 / tie "
            "| contribution of B1 > H0 / B1 < H0 tasks | B1 > H0 tasks with a novel L0 literal |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in names:
        gap = runs[name]["gap"]
        pa = gap["pass_at_1"]
        lines.append(
            f"| {name} | {gap['tasks']} | {_pct(pa['B1'])} | {_pct(pa['H0'])} | {_pct(pa['H3'])} "
            f"| {_ci(gap['B1_minus_H0'])} | {gap['b1_advantage_tasks']} / "
            f"{gap['h0_advantage_tasks']} / {gap['tied_tasks']} | "
            f"{_pp(gap['contribution_b1_advantage'])} / {_pp(gap['contribution_h0_advantage'])} "
            f"| {gap['b1_advantage_tasks_with_novel_l0_literal']} of {gap['b1_advantage_tasks']} |"
        )
    lines += [
        "",
        (
            "Contribution = the summed task differences of the group divided by all BigCodeBench "
            "tasks (the two add up to the gap, up to rounding). A novel L0 literal is any L0 "
            "literal absent from the H0 prompt (the clarification audit's measure)."
        ),
        "",
        "## 2. Why H0 fails on the B1-advantage tasks",
        "",
        (
            "Each H0 unit scored as a failure on a B1 > H0 task gets the most frequent category of "
            "its failing hidden tests. A literal of a failing test's evidence (hidden-test source "
            "lines and the test side of the failure message, without the value H0 produced) is "
            "*L0-only* if it is in L0 but not in the H0 prompt "
            "(smoothed wish, stub, visible tests), *missing* if it is also absent from that H0 "
            "unit's solution, and *decisive* if it is missing and a passing B1 solution of the "
            "same task contains it."
        ),
        "",
        "| category | " + " | ".join(f"{n}: units (tasks) | {n}: decisive" for n in names) + " |",
        "| --- | " + " | ".join("--- | ---" for _ in names) + " |",
    ]
    for category in UNIT_CATEGORIES:
        cells = []
        for name in names:
            fc = runs[name]["failure_categories"]
            cells.append(
                f"{fc['units'][category]} ({fc['unit_tasks'][category]}) | "
                f"{fc['units_with_decisive_literal'][category]}"
            )
        lines.append(f"| {_category_label(category)} | " + " | ".join(cells) + " |")
    totals = []
    for name in names:
        fc = runs[name]["failure_categories"]
        totals.append(
            f"{sum(fc['units'].values())} | {sum(fc['units_with_decisive_literal'].values())}"
        )
    lines.append("| **all** | " + " | ".join(totals) + " |")
    lines.append("")
    for name in names:
        reasons = runs[name]["failure_categories"]["no_parsed_failure_reasons"]
        if reasons:
            text = ", ".join(f"{k} {v}" for k, v in reasons.items())
            lines.append(f"- {name}, no parsed failure: {text}.")
    lines += ["", "Rules, in priority order (first match wins):", ""]
    for item in report["settings"]["failure_rules"]:
        lines.append(f"- {_category_label(item['category'])}: {item['rule']}.")
    lines += [
        "",
        "### Literal funnel: B1-advantage tasks against the other BigCodeBench tasks",
        "",
        (
            "Units are failing H0 units. *Decisive* needs a passing B1 unit on the task, so its "
            "rate is also given over the units on tasks where B1 passes at least once."
        ),
        "",
        (
            "| run | H0 failures on | units (tasks) | parsed | tail cut | in L0 | L0-only "
            "| missing | on tasks where B1 passes | decisive (of those) | decisive literal also in "
            "raw L3 | decisive tasks |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in names:
        for group, label in (("b1_advantage", "B1 > H0 tasks"), ("control", "other tasks")):
            f = runs[name]["funnel"][group]
            lines.append(
                f"| {name} | {label} | {f['units']} ({f['tasks']}) | {f['parsed_units']} | "
                f"{f['truncated_tail_units']} | {f['units_with_literal_in_l0']} | "
                f"{f['units_with_l0_only_literal']} | {f['units_with_missing_literal']} | "
                f"{f['units_on_tasks_where_b1_passes']} | {f['units_with_decisive_literal']} "
                f"({_pct(f['decisive_rate_where_b1_passes'])}) | "
                f"{f['units_with_smoothed_away_literal']} | {f['tasks_with_decisive_literal']} |"
            )
    lines += [
        "",
        "## 3. Which L0 field carried it, and what H3 asked",
        "",
        (
            "Unique (task, decisive literal) pairs on the B1-advantage tasks. A literal can sit in "
            "more than one field; intent is not a detector category. H3 counts are over the three "
            "H3 units of the task (any sample)."
        ),
        "",
        (
            "| run | tasks | literals | kinds | by L0 field | also in raw L3 | field asked "
            "| field answered | literal in an answer | literal in an H3 solution "
            "| pass@1 B1 / H0 / H3 on these tasks | gap contribution, pp (tasks with a missing "
            "literal) |"
        ),
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name in names:
        h3 = runs[name]["h3"]
        gap = runs[name]["gap"]
        by_field = ", ".join(f"{k} {v}" for k, v in h3["literals_by_field"].items()) or "—"
        kinds = ", ".join(f"{k} {v}" for k, v in h3["literals_by_kind"].items()) or "—"
        pa = h3["pass_at_1_on_these_tasks"]
        lines.append(
            f"| {name} | {h3['tasks']} | {h3['literals']} | {kinds} | {by_field} | "
            f"{h3['literals_in_raw_l3']} | {h3['literals_field_asked_any_sample']} | "
            f"{h3['literals_field_answered_any_sample']} | {h3['literals_in_any_answer']} | "
            f"{h3['literals_in_any_h3_solution']} | "
            f"{_pct(pa['B1'])} / {_pct(pa['H0'])} / {_pct(pa['H3'])} | "
            f"{_pp(gap['contribution_tasks_with_decisive_literal'])} of "
            f"{_pp(gap['B1_minus_H0']['mean'])} "
            f"({_pp(gap['contribution_tasks_with_missing_literal'])}, "
            f"{runs[name]['funnel']['b1_advantage']['tasks_with_missing_literal']} tasks) |"
        )
    lines += ["", "## 4. Examples (verbatim, clipped)", ""]
    for name in names:
        for item in runs[name]["examples"]:
            raw = " (also in the raw L3 wish)" if item["in_raw_l3"] else ""
            lines.append(
                f"- `{item['unit']}` (`{item['test']}`, {_category_label(item['category'])}): "
                f"source {_quote_inline(item['source'])}; message "
                f"{_quote_inline(item['message'])}. Decisive: "
                f"{', '.join(f'`{lit}`' for lit in item['decisive_literals'])} in L0 field(s) "
                f"{', '.join(item['fields']) or '(none)'}{raw}. B1 passed "
                f"{item['b1_passes']}/{item['h3_units']}; H3 asked a carrying field in "
                f"{item['h3_units_asked_field']}/{item['h3_units']} units, an answer carried "
                f"the literal in {item['h3_units_answer_has_literal']}, H3 passed "
                f"{item['h3_passes']}/{item['h3_units']}."
            )
    lines += ["", "## Method limits", ""]
    lines += [f"- {text}" for text in LIMITS]
    inputs = "; ".join(
        f"`{runs[n]['inputs']['results']['path']}` (sha256 "
        f"`{runs[n]['inputs']['results']['sha256']}`)"
        for n in names
    )
    lines += [
        "",
        (
            f"Inputs: `{report['tasks']['path']}` (sha256 `{report['tasks']['sha256']}`); "
            f"{inputs}; unit digests in the JSON."
        ),
        "",
    ]
    return "\n".join(lines)


def run(runs: Sequence[RunSpec], tasks_path: Path, output_dir: Path) -> dict[str, Any]:
    """Run the analysis and write ``bigcodebench_gap.json`` and ``.md`` to ``output_dir``."""
    report = analyse(runs, tasks_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{OUTPUT_STEM}.json").write_text(dumps_deterministic(report), encoding="utf-8")
    (output_dir / f"{OUTPUT_STEM}.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def _run_spec(value: str) -> RunSpec:
    """Parse ``NAME=PATH:CAP_RULE`` from the command line."""
    try:
        name, rest = value.split("=", 1)
        path, rule = rest.rsplit(":", 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected NAME=PATH:CAP_RULE, got {value!r}") from exc
    if rule not in ("final_workspace", "preregistered"):
        raise argparse.ArgumentTypeError(f"unknown cap rule {rule!r}")
    return RunSpec(name, Path(path), cast(CapRule, rule))


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument(
        "--run",
        dest="runs",
        type=_run_spec,
        action="append",
        help="NAME=PATH:CAP_RULE (repeatable; default: the r3 pilot and the r4 held-out run)",
    )
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)
    run(args.runs or list(DEFAULT_RUNS), args.tasks, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
