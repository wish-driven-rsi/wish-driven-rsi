"""Tests for the exploratory BigCodeBench gap analysis: parsing, classification, literals."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wishrec.analysis import bigcodebench_gap as bg

R3_RUN = Path("results/runs/r3-pilot")
R4_RUN = Path("results/runs/r4-heldout")
V2_TASKS = Path("results/levels-v2/tasks.jsonl")
COMMITTED = Path("results/analysis-bigcodebench")

SEP = "=" * 70
DASH = "-" * 70

#: A unittest output tail: a cut first block, a missing exception, a solution crash, a
#: string comparison with diff hints and a mock-call failure.
TAIL = f"""ck (most recent call last):
  File "/tmp/x/hidden_test.py", line 9, in test_cut
    self.assertEqual(a, b)
AssertionError: 1 != 2

{SEP}
ERROR: test_empty (hidden_test.TestCases.test_empty)
{DASH}
Traceback (most recent call last):
  File "/tmp/x/hidden_test.py", line 30, in test_empty
    df, ax = task_func([])
             ^^^^^^^^^^^^^
  File "/tmp/x/solution.py", line 12, in task_func
    first = data[0]
            ~~~~^^^
IndexError: list index out of range

{SEP}
FAIL: test_invalid_keys (hidden_test.TestCases.test_invalid_keys)
Test that a ValueError is raised.
{DASH}
Traceback (most recent call last):
  File "/tmp/x/hidden_test.py", line 53, in test_invalid_keys
    with self.assertRaises(ValueError):
AssertionError: ValueError not raised

{SEP}
FAIL: test_title (hidden_test.TestCases.test_title)
{DASH}
Traceback (most recent call last):
  File "/tmp/x/hidden_test.py", line 14, in test_title
    self.assertEqual(ax.get_title(), 'Sales Report')
AssertionError: 'Histogram' != 'Sales Report'
- Histogram
+ Sales Report
? ++

{SEP}
FAIL: test_call (hidden_test.TestCases.test_call)
{DASH}
Traceback (most recent call last):
  File "/tmp/x/hidden_test.py", line 52, in test_call
    handler.send_error.assert_called_with(400, 'Invalid JSON')
  File "/usr/lib/python3.12/unittest/mock.py", line 944, in assert_called_with
    raise AssertionError(_error_message()) from cause
AssertionError: expected call not found.
Expected: mock(400, 'Invalid JSON')
  Actual: mock(400, 'Bad request')

{DASH}
Ran 6 tests in 0.010s

FAILED (failures=3, errors=1)"""


def _failed(**fields) -> bg.FailedTest:
    base = {
        "kind": "FAIL",
        "test": "test_case_1",
        "doc": "",
        "source_lines": ("self.assertEqual(result, expected)",),
        "exception": "AssertionError",
        "message": "3 != 4",
        "raised_in_solution": False,
    }
    base.update(fields)
    return bg.FailedTest(**base)


# ---- parsing ---------------------------------------------------------------------------


def test_parse_hidden_tail_reads_complete_blocks_only():
    tests = bg.parse_hidden_tail(TAIL)
    assert [t.test for t in tests] == ["test_empty", "test_invalid_keys", "test_title", "test_call"]
    crash, raises, title, call = tests
    assert crash.kind == "ERROR"
    assert crash.source_lines == ("df, ax = task_func([])",)
    assert crash.exception == "IndexError"
    assert crash.message == "list index out of range"
    assert crash.raised_in_solution
    assert raises.doc == "Test that a ValueError is raised."
    assert raises.message == "ValueError not raised"
    assert not raises.raised_in_solution
    # "? " diff hints are dropped, the diff body is kept
    assert title.message == "'Histogram' != 'Sales Report'\n- Histogram\n+ Sales Report"
    assert call.source_lines == ("handler.send_error.assert_called_with(400, 'Invalid JSON')",)
    assert call.message.endswith("Actual: mock(400, 'Bad request')")
    assert "Ran 6 tests" not in call.message


def test_parse_hidden_tail_handles_empty_and_unstructured_output():
    assert bg.parse_hidden_tail(None) == []
    assert bg.parse_hidden_tail("") == []
    assert bg.parse_hidden_tail("SyntaxError: invalid syntax") == []


@pytest.mark.parametrize(
    "prefix",
    ["", "=" * 7 + "\n"],
    ids=["cut-at-header", "cut-in-separator"],
)
def test_parse_hidden_tail_reads_a_complete_leading_block(prefix):
    # The stored tail is the last 3000 characters, not aligned to a separator: a cut that
    # lands exactly on a header, or inside the last 19 "=" of a separator, leaves a complete
    # block before the first full separator line.
    head = (
        "FAIL: test_title (hidden_test.TestCases.test_title)\n"
        f"{DASH}\n"
        "Traceback (most recent call last):\n"
        '  File "/tmp/x/hidden_test.py", line 14, in test_title\n'
        "    self.assertEqual(ax.get_title(), 'Sales Report')\n"
        "AssertionError: 'Histogram' != 'Sales Report'\n\n"
    )
    tail = prefix + head + TAIL[TAIL.index(SEP) :]
    tests = bg.parse_hidden_tail(tail)
    assert [t.test for t in tests][:2] == ["test_title", "test_empty"]
    assert tests[0].message == "'Histogram' != 'Sales Report'"
    assert len(tests) == 5


def test_parse_hidden_tail_rejects_leading_fragments():
    # header-less traceback fragments and a cut header ("AIL: ...") are still dropped
    assert bg.parse_hidden_tail("AIL: test_x (hidden_test.TestCases.test_x)\n" + DASH) == []
    # a leading header line without its dashed rule is not a unittest block
    assert bg.parse_hidden_tail("ERROR: something went wrong\nmore output") == []


# ---- classification --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fields", "category"),
    [
        ({"source_lines": ("with self.assertRaises(KeyError):",)}, "error_behaviour"),
        ({"message": "ValueError not raised"}, "error_behaviour"),
        ({"test": "test_invalid_input", "exception": "TypeError"}, "error_behaviour"),
        (
            {"kind": "ERROR", "exception": "IndexError", "raised_in_solution": True},
            "solution_crash",
        ),
        ({"source_lines": ("self.assertIsInstance(ax, plt.Axes)",)}, "return_type_structure"),
        ({"message": "'tuple' object has no attribute 'columns'"}, "return_type_structure"),
        ({"source_lines": ("self.assertEqual(ax.get_title(), 'A')",)}, "output_format_naming"),
        ({"message": "'Histogram' != 'Sales Report'"}, "output_format_naming"),
        ({"exception": "KeyError", "message": "'Category'"}, "output_format_naming"),
        (
            {"source_lines": ("mock_get.assert_called_once_with('http://x')",)},
            "library_call_detail",
        ),
        ({}, "computed_values"),
        ({"exception": "TypeError", "message": "unsupported operand"}, "other"),
    ],
)
def test_classify_failure(fields, category):
    assert bg.classify_failure(_failed(**fields)) == category


def test_unit_category_majority_then_rule_order():
    crash = _failed(kind="ERROR", exception="IndexError", raised_in_solution=True)
    values = _failed()
    raises = _failed(message="ValueError not raised")
    assert bg.unit_category([]) == bg.NO_PARSED_FAILURE
    assert bg.unit_category([values, values, raises]) == "computed_values"
    # a tie goes to the earlier rule
    assert bg.unit_category([values, crash]) == "solution_crash"
    assert bg.unit_category([crash, raises]) == "error_behaviour"


# ---- literal provenance ----------------------------------------------------------------


def test_literal_provenance_funnel():
    tests = [
        _failed(
            source_lines=("self.assertEqual(ax.get_title(), 'Sales Report')",),
            message="'Histogram' != 'Sales Report'",
        ),
        _failed(source_lines=("with self.assertRaises(ValueError):",), message=""),
        _failed(source_lines=("self.assertEqual(df['Total'].sum(), 150)",), message="140 != 150"),
    ]
    l0 = (
        "Returns a plot titled 'Sales Report' and 'Histogram' bins.\n"
        "Raises ValueError if empty. 'Total' column. Example total 150."
    )
    visible = "## Wish\n\nPlot sales.\n\nself.assertIn('Total', df.columns)"
    prov = bg.literal_provenance(
        tests,
        l0=l0,
        visible=visible,
        h0_solution="ax.set_title('Histogram')\nraise ValueError('x')",
        b1_passing_solutions=["ax.set_title('Sales Report')", "pass"],
        raw_l3="Plot sales as 'Sales Report'.",
    )
    # the actual operands H0 produced ('Histogram', 140) are not evidence
    assert set(prov.evidence) == {
        ("exception", "ValueError"),
        ("number", "150"),
        ("string", "Sales Report"),
        ("string", "Total"),
    }
    # 'Total' is visible; the others are L0-only
    assert ("string", "Total") not in prov.l0_only
    assert set(prov.l0_only) == {
        ("exception", "ValueError"),
        ("number", "150"),
        ("string", "Sales Report"),
    }
    # H0 wrote ValueError itself
    assert set(prov.missing) == {("number", "150"), ("string", "Sales Report")}
    # only 'Sales Report' is in a passing B1 solution; it is also in the raw L3
    assert prov.decisive == (("string", "Sales Report"),)
    assert prov.smoothed_away == (("string", "Sales Report"),)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        # literal expected argument, either order
        ("self.assertEqual(ax.get_title(), 'Sales Report')", "'Histogram' != 'Sales Report'"),
        ("self.assertEqual('Sales Report', ax.get_title())", "'Sales Report' != 'Histogram'"),
        # named expected argument, either order
        ("self.assertEqual(title, expected_title)", "'Histogram' != 'Sales Report'"),
        ("self.assertEqual(expected, task_func(data))", "'Sales Report' != 'Histogram'"),
        # the call under test is the actual argument
        ("self.assertEqual(want, task_func(data).get_title())", "'Sales Report' != 'Histogram'"),
        # no cue: the hidden tests' assertEqual(actual, expected) convention
        ("self.assertEqual(title, want)", "'Histogram' != 'Sales Report'"),
        # a multi-line call: the traceback shows only its first line
        ("self.assertListEqual(names, expected_names,", "['Histogram'] != ['Sales Report']"),
        ("self.assertAlmostEqual(", "'Histogram' != 'Sales Report' within 7 places (1 difference)"),
        # sequence prefix, diff lines and a custom message
        (
            "self.assertListEqual(names, ['Sales Report'])",
            (
                "Lists differ: ['Histogram'] != ['Sales Report'] : 'Titles' differ\n\n"
                "First differing element 0:\n'Histogram'\n'Sales Report'\n\n"
                "- ['Histogram']\n+ ['Sales Report']"
            ),
        ),
    ],
)
def test_evidence_literals_exclude_the_actual_operand(source, message):
    test = _failed(source_lines=(source,), message=message)
    literals = test.evidence_literals()
    assert ("string", "Sales Report") in literals
    assert ("string", "Histogram") not in literals


def test_evidence_keeps_a_non_assertion_inequality_message():
    # a crash message that happens to contain "!=" is not an assertEqual report
    test = _failed(
        source_lines=("result = task_func(data)",),
        exception="ValueError",
        message="shapes (5,4) and (5,16) not aligned: 'rows' != 'cols'",
    )
    assert {("string", "rows"), ("string", "cols")} <= test.evidence_literals()


def test_evidence_literals_exclude_actual_mock_calls():
    test = _failed(
        source_lines=("handler.send_error.assert_called_with(400, 'Invalid JSON')",),
        message="expected call not found.\nExpected: mock(400, 'Invalid JSON')\n"
        "  Actual: mock(400, 'Bad request')",
    )
    literals = test.evidence_literals()
    assert ("string", "Invalid JSON") in literals
    assert ("string", "Bad request") not in literals
    assert ("number", "400") not in literals  # H0 produced it too


def test_evidence_literals_exclude_actual_calls_of_assert_has_calls():
    # Mock.assert_has_calls reports start with "Calls not found." and list the actual calls.
    test = _failed(
        source_lines=("handler.write.assert_has_calls([call('header'), call('body')])",),
        message="Calls not found.\nExpected: [call('header'), call('body')]\n"
        "  Actual: [call('head'), call('payload')]",
    )
    literals = test.evidence_literals()
    assert ("string", "header") in literals
    assert ("string", "payload") not in literals


def test_solution_crash_with_an_actual_line_keeps_its_literals():
    test = _failed(
        kind="ERROR",
        exception="ValueError",
        raised_in_solution=True,
        message="Actual: 'rows' != 'cols'",
    )
    assert {("string", "rows"), ("string", "cols")} <= test.evidence_literals()


def test_literal_provenance_ignores_an_actual_value_built_at_run_time():
    # H0 builds 'Histogram' at run time, so its source does not contain the literal; the
    # value is what H0 produced, not information it lacked, and must not become decisive.
    tests = [
        _failed(
            source_lines=("self.assertEqual(ax.get_title(), 'Sales Report')",),
            message="'Histogram' != 'Sales Report'\n- Histogram\n+ Sales Report",
        )
    ]
    prov = bg.literal_provenance(
        tests,
        l0="Title 'Sales Report'; the 'Histogram' bins.",
        visible="Plot sales.",
        h0_solution="ax.set_title('Hist' + 'ogram')",
        b1_passing_solutions=["ax.set_title('Sales Report')  # 'Histogram' bins"],
    )
    assert prov.evidence == (("string", "Sales Report"),)
    assert prov.decisive == (("string", "Sales Report"),)


def test_carrying_fields_and_scored_pass():
    fields = {
        "intent": "Draw 'Sales Report'.",
        "signature_types": "Returns Axes",
        "examples": ">>> ax.get_title()\n'Sales Report'",
        "constraints": "",
        "error_behaviour": "ValueError if empty",
    }
    assert bg.carrying_fields(("string", "Sales Report"), fields) == ["intent", "examples"]
    assert bg.carrying_fields(("exception", "ValueError"), fields) == ["error_behaviour"]
    assert bg.carrying_fields(("number", "42"), fields) == []
    capped = {"pass_at_1": True, "turn_cap_hit": True, "context_cap_hit": False}
    assert bg.unit_scored_pass(capped, "final_workspace")
    assert not bg.unit_scored_pass(capped, "preregistered")
    assert not bg.unit_scored_pass({"pass": False}, "final_workspace")


# ---- tiny end-to-end run ---------------------------------------------------------------

TASK_A = "bigcodebench/BigCodeBench/1"
TASK_B = "bigcodebench/BigCodeBench/2"
TASK_M = "mbpp/Mbpp/3"
TITLE_TAIL = f"""F
{SEP}
FAIL: test_title (hidden_test.TestCases.test_title)
{DASH}
Traceback (most recent call last):
  File "/tmp/x/hidden_test.py", line 14, in test_title
    self.assertEqual(ax.get_title(), 'Sales Report')
AssertionError: 'Histogram' != 'Sales Report'

{DASH}
Ran 1 test in 0.010s

FAILED (failures=1)"""


def _prompt(task: str) -> str:
    return f"## Task\n\n## Wish\n\nPlot sales for {task}.\n\n## Starting file\n\nstub"


def _unit(condition: str, task: str, sample: int, passed: bool, **fields) -> dict:
    unit = {
        "condition": condition,
        "task_key": task,
        "sample_index": sample,
        "pass": passed,
        "pass_at_1": passed,
        "turn_cap_hit": False,
        "context_cap_hit": False,
        "bucket": "None" if passed else "AssertionError",
        "final_solution": "def task_func(): pass",
        "hidden_output_tail": "",
        "detector_questions": [],
        "messages": [{"role": "user", "content": _prompt(task)}],
    }
    unit.update(fields)
    return unit


def _toy_run(tmp_path: Path) -> tuple[Path, Path]:
    run = tmp_path / "run"
    records = [
        {
            "key": task,
            "source": task.split("/")[0],
            "levels": {
                "L0": "Intent:\nPlot sales.\n\nExamples:\n>>> ax.get_title()\n'Sales Report'",
                "L3": "Plot sales.",
            },
            "fields": {
                "intent": "Plot sales.",
                "signature_types": "Returns Axes",
                "examples": ">>> ax.get_title()\n'Sales Report'",
                "constraints": "",
                "error_behaviour": "",
            },
            "field_presence": {
                "signature_types": True,
                "examples": True,
                "constraints": False,
                "error_behaviour": False,
            },
        }
        for task in (TASK_A, TASK_B, TASK_M)
    ]
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    question = {"category": "examples", "question": "Example?", "answer": "Title 'Sales Report'."}
    units = []
    for sample in (0, 1):
        # task A: B1 passes and writes the title; H0 fails on it; H3 is told and passes once
        units.append(
            _unit("B1", TASK_A, sample, True, final_solution="ax.set_title('Sales Report')")
        )
        units.append(_unit("H0", TASK_A, sample, False, hidden_output_tail=TITLE_TAIL))
        units.append(_unit("H3", TASK_A, sample, sample == 0, detector_questions=[question]))
        # task B: everything passes (a tie); the MBPP task is ignored
        for condition in ("B1", "H0", "H3"):
            units.append(_unit(condition, TASK_B, sample, True))
            units.append(_unit(condition, TASK_M, sample, False))
    rows = []
    for unit in units:
        path = (
            run
            / "units"
            / unit["condition"]
            / str(unit["sample_index"])
            / (unit["task_key"].replace("/", "__") + ".json")
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(unit), encoding="utf-8")
        rows.append(
            {
                key: unit[key]
                for key in (
                    "condition",
                    "task_key",
                    "sample_index",
                    "pass",
                    "pass_at_1",
                    "turn_cap_hit",
                    "context_cap_hit",
                )
            }
        )
    (run / "results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    return run, tasks_path


def test_analyse_tiny_run_end_to_end(tmp_path):
    run, tasks_path = _toy_run(tmp_path)
    out = tmp_path / "out"
    report = bg.run([bg.RunSpec("toy", run, "preregistered")], tasks_path, out)
    toy = report["runs"]["toy"]
    gap = toy["gap"]
    assert gap["tasks"] == 2
    assert gap["B1_minus_H0"]["mean"] == 0.5
    assert (gap["b1_advantage_tasks"], gap["h0_advantage_tasks"], gap["tied_tasks"]) == (1, 0, 1)
    assert gap["contribution_tasks_with_decisive_literal"] == 0.5
    funnel = toy["funnel"]["b1_advantage"]
    assert funnel["units"] == 2
    assert funnel["units_with_decisive_literal"] == 2
    assert toy["failure_categories"]["units"]["output_format_naming"] == 2
    (row,) = toy["decisive_literals"]
    assert row["literal"] == "string:Sales Report"
    assert row["fields"] == ["examples"]
    assert row["h3_units_asked_field"] == 2
    assert row["h3_units_answer_has_literal"] == 2
    assert row["h3_passes"] == 1
    assert toy["h3"]["pass_at_1_on_these_tasks"] == {"B1": 1.0, "H0": 0.0, "H3": 0.5}
    assert len(toy["examples"]) == 1
    markdown = (out / "bigcodebench_gap.md").read_text(encoding="utf-8")
    assert "Exploratory, post hoc" in markdown
    assert "## Method limits" in markdown
    first = (out / "bigcodebench_gap.json").read_bytes()
    bg.main(
        ["--run", f"toy={run}:preregistered", "--tasks", str(tasks_path), "--output-dir", str(out)]
    )
    assert (out / "bigcodebench_gap.json").read_bytes() == first


def test_run_spec_parsing():
    spec = bg._run_spec("a=results/runs/x:final_workspace")
    assert spec == bg.RunSpec("a", Path("results/runs/x"), "final_workspace")
    with pytest.raises(Exception, match="cap rule"):
        bg._run_spec("a=results/runs/x:sometimes")


@pytest.mark.skipif(
    not (R3_RUN.exists() and R4_RUN.exists()), reason="committed pilot/held-out runs not present"
)
def test_committed_report_regenerates_exactly(tmp_path):
    bg.run(bg.DEFAULT_RUNS, V2_TASKS, tmp_path)
    for name in ("bigcodebench_gap.json", "bigcodebench_gap.md"):
        assert (tmp_path / name).read_text(encoding="utf-8") == (COMMITTED / name).read_text(
            encoding="utf-8"
        )


def test_split_message_ignores_crash_messages_containing_inequality():
    """A ``ValueError("'rows' != 'cols'")`` raised by the solution is not an equality failure."""
    crash = _failed(
        kind="ERROR",
        source_lines=("self.assertEqual(task_func(data), expected)",),
        exception="ValueError",
        message="'rows' != 'cols'",
        raised_in_solution=True,
    )
    expected, actual = bg.split_message(crash)
    assert "'rows'" in expected
    assert actual == ""
