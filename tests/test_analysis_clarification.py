"""Tests for the clarification analysis: deterministic text measures and a tiny run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from wishrec.analysis import clarification as cl

R3_RUN = Path("results/runs/r3-pilot")
V2_TASKS = Path("results/levels-v2/tasks.jsonl")
COMMITTED_JSON = Path("results/analysis-r3/clarification.json")
COMMITTED_MD = Path("results/analysis-r3/clarification.md")


# ---- text measures -------------------------------------------------------------------


def test_content_tokens_drops_stopwords_headers_and_single_letters():
    tokens = cl.content_tokens("Returns: the DataFrame x with 0 rows and n_cols columns")
    assert tokens == frozenset({"dataframe", "0", "rows", "n_cols", "columns"})
    assert cl.content_tokens(None) == frozenset()


def test_token_recall_is_none_for_an_empty_target():
    assert cl.token_recall(frozenset({"a1"}), frozenset()) is None
    assert cl.token_recall(frozenset({"a1", "b2"}), frozenset({"a1", "c3"})) == 0.5


def test_extract_literals_kinds_and_filters():
    text = (
        "1. Raise ValueError when n > 10 or KeyError.\n"
        "Return 'ok' for 2.5, but 'x' is a column; \"hello world\" too."
    )
    literals = cl.extract_literals(text)
    assert literals["exception"] == ["KeyError", "ValueError"]
    # single digits (the "1." enumerator) are dropped; decimals and multi-digit kept
    assert literals["number"] == ["10", "2.5"]
    # one-character strings are dropped
    assert literals["string"] == ["hello world", "ok"]


def test_extract_literals_ignores_apostrophes_inside_words():
    assert cl.extract_literals("the function's output isn't sorted")["string"] == []


def test_literal_in_respects_boundaries():
    assert cl.literal_in("10", "number", "x = 10\n")
    assert not cl.literal_in("10", "number", "x = 100")
    assert not cl.literal_in("1.5", "number", "x = 1.55")
    assert cl.literal_in("HTTPError", "exception", "except requests.HTTPError:")
    assert not cl.literal_in("Error", "exception", "except ValueError:")
    assert cl.literal_in("ok", "string", 'return "ok"')
    assert not cl.literal_in("ok", "string", None)
    with pytest.raises(ValueError, match="unknown literal kind"):
        cl.literal_in("x", "bogus", "x")


def test_is_refusal():
    assert cl.is_refusal(None)
    assert cl.is_refusal("  ")
    assert cl.is_refusal(" That is not specified. ")
    assert not cl.is_refusal("It returns a list.")


@pytest.mark.parametrize(
    ("question", "primary"),
    [
        ("Should the function raise an error if the file is missing?", "error_behaviour"),
        ("What is the expected output for n=1?", "examples"),
        ("Can the input list be empty?", "constraints"),
        ("What type should the function return?", "signature_types"),
        ("What is the formula for the nth nonagonal number?", "intent"),
        ("Is this about cats?", None),
    ],
)
def test_classify_question_primary_label(question, primary):
    labels = cl.classify_question(question)
    assert (labels[0] if labels else None) == primary


def test_extract_wish_and_normalise_code():
    message = "## Task\n\n## Wish\n\nAdd two numbers.\n\n## Starting file (solution.py)\n\n..."
    assert cl.extract_wish(message) == "Add two numbers."
    assert cl.extract_wish("no wish here") == ""
    assert cl.normalise_code("x = 1   \n\n") == cl.normalise_code("x = 1")
    assert cl.normalise_code(None) == ""


def test_is_library_only():
    assert cl.is_library_only("Requirements:\n- pandas\n- random.shuffle")
    assert not cl.is_library_only("Notes:\n- Columns are shuffled.\n\nRequirements:\n- pandas")
    assert not cl.is_library_only("")


# ---- answer audit --------------------------------------------------------------------


def _spec(**overrides):
    fields = {
        "signature_types": "Args:\n- n (int): count\n\nReturns:\n- list: squares",
        "examples": ">>> task_func(3)\n[0, 1, 4]\n>>> task_func(12)[-1]\n121",
        "constraints": "",
        "error_behaviour": "- ValueError if n is negative",
    }
    fields.update(overrides.pop("fields", {}))
    values = {
        "key": "toy/1",
        "source": "toy",
        "l0": "Intent:\nSquares.\n\n" + "\n\n".join(v for v in fields.values() if v),
        "fields": fields,
        "presence": {name: bool(value) for name, value in fields.items()},
        "wish": "Return the squares below n.",
        "context": "## Wish\n\nReturn the squares below n.\n\ndef task_func(n):\n    pass",
    }
    values.update(overrides)
    return cl.TaskSpec(**values)


def test_audit_answer_detects_novel_literal_and_coverage():
    spec = _spec()
    row = cl.audit_answer("task_func(12)[-1] returns 121.", "Give an example.", "examples", spec)
    assert not row["refusal"]
    assert row["field_present"]
    assert set(row["literal_hits"]) == {"number:121", "number:12"}
    assert row["informative"]
    assert row["unsupported_literals"] == []


def test_audit_answer_flags_literals_absent_from_l0_and_question():
    spec = _spec()
    row = cl.audit_answer(
        "Raise TypeError for 3.5 and return 'none'.", "What on bad input?", "error_behaviour", spec
    )
    assert set(row["unsupported_literals"]) == {"exception:TypeError", "number:3.5", "string:none"}
    assert not row["informative"]
    # a literal echoed from the question is not counted as invented
    echoed = cl.audit_answer("Yes, 404 too.", "What about 404?", "error_behaviour", spec)
    assert echoed["unsupported_literals"] == []


def test_audit_answer_refusal_and_absent_field():
    spec = _spec()
    refused = cl.audit_answer(cl.NOT_SPECIFIED, "Edge cases?", "constraints", spec)
    assert refused["refusal"]
    assert not refused["field_present"]
    assert not refused["informative"]
    assert not refused["substantive_absent_field"]
    invented = cl.audit_answer("Lists must be sorted.", "Edge cases?", "constraints", spec)
    assert invented["substantive_absent_field"]
    assert invented["recall_context"] is None


def test_audit_answer_without_category_uses_every_deleted_field():
    spec = _spec()
    row = cl.audit_answer("Raises ValueError when negative.", "What if n < 0?", None, spec)
    assert "exception:ValueError" in row["literal_hits"]
    assert row["informative"]
    assert not row["substantive_absent_field"]


# ---- tiny end-to-end run --------------------------------------------------------------


def _write_unit(root: Path, condition: str, task: str, sample: int, **fields) -> None:
    unit = {
        "condition": condition,
        "task_key": task,
        "sample_index": sample,
        "pass": False,
        "pass_at_1": False,
        "final_solution": "",
        "detector_questions": [],
        "tools": {"questions": []},
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": f"## Task\n\n## Wish\n\nSquares of {task}.\n\n## End"},
        ],
    }
    unit.update(fields)
    path = root / "units" / condition / str(sample) / (task.replace("/", "__") + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(unit), encoding="utf-8")


def _toy_run(tmp_path: Path) -> tuple[Path, Path]:
    run = tmp_path / "run"
    tasks = ["toy/1", "toy/2"]
    records = [
        {
            "key": task,
            "source": "toy",
            "levels": {"L0": "Squares.\n>>> task_func(12)\n121\nValueError if negative"},
            "fields": {
                "signature_types": "Returns: list",
                "examples": ">>> task_func(12)\n121",
                "constraints": "Requirements:\n- math",
                "error_behaviour": "ValueError if negative",
            },
            "field_presence": dict.fromkeys(cl.CATEGORIES, True),
        }
        for task in tasks
    ]
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    question = {
        "category": "error_behaviour",
        "question": "What on invalid input?",
    }
    rows = []
    for task in tasks:
        good = task == "toy/1"
        answer = "Raise ValueError if negative." if good else cl.NOT_SPECIFIED
        h3_solution = "def f(n):\n    raise ValueError" if good else "def f(n): pass"
        _write_unit(run, "H0", task, 0, final_solution="def f(n): pass")
        _write_unit(
            run, "H2", task, 0, tools={"questions": [{"question": "Empty?", "answer": answer}]}
        )
        _write_unit(
            run,
            "H3",
            task,
            0,
            detector_questions=[{**question, "answer": answer}],
            final_solution=h3_solution,
            **{"pass": good, "pass_at_1": good},
        )
        _write_unit(
            run,
            "DISCARD",
            task,
            0,
            detector_questions=[{**question, "answer": None}],
            final_solution="def f(n): pass",
        )
        for condition, passed in (("B1", True), ("H0", False), ("H3", good), ("DISCARD", False)):
            rows.append(
                {"condition": condition, "task_key": task, "sample_index": 0, "pass": passed}
            )
    (run / "results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    (run / "summary.json").write_text(json.dumps({"by_category": {}}), encoding="utf-8")
    return run, tasks_path


def test_analyse_tiny_run_end_to_end(tmp_path):
    run, tasks_path = _toy_run(tmp_path)
    report = cl.run(run, tasks_path, tmp_path / "out")
    assert report["tasks"] == 2
    assert report["question_profile"]["H3"]["categories"] == {"error_behaviour": 2}
    assert report["question_profile"]["DISCARD"]["same_questions_as_h3_units"] == 2
    h3 = report["answer_fidelity"]["H3"]["overall"]
    assert h3["answers"] == 2
    assert h3["refusals"] == 1
    assert h3["informative"] == 1
    take = report["uptake"]
    assert take["literal_uptake"]["exception"] == {
        "literals": 1,
        "in_h3_solution": 1,
        "in_discard_solution": 0,
        "in_h0_solution": 0,
        "h3_rate": 1.0,
        "discard_rate": 0.0,
        "h0_rate": 0.0,
    }
    assert take["task_groups"] == {"informative": 1, "not_informative": 1}
    assert take["pass_conditional"]["informative"]["H3_minus_DISCARD"]["mean"] == 1.0
    assert take["paired_units"]["h3_only"] == 1
    gap = report["gap"]
    assert gap["all"]["B1_minus_H0"]["mean"] == 1.0
    assert gap["by_category"]["error_behaviour"]["asked"]["tasks"] == 2
    assert report["answer_fidelity"]["fields"]["constraints"]["library_list_only"] == 2
    # rerunning is byte-identical
    first = (tmp_path / "out" / "clarification.json").read_bytes()
    cl.main(
        ["--run-dir", str(run), "--tasks", str(tasks_path), "--output-dir", str(tmp_path / "out")]
    )
    assert (tmp_path / "out" / "clarification.json").read_bytes() == first
    assert "## Limitations" in (tmp_path / "out" / "clarification.md").read_text(encoding="utf-8")


@pytest.mark.skipif(not R3_RUN.exists(), reason="committed r3 pilot not present")
def test_committed_report_matches_the_committed_pilot(tmp_path):
    cl.run(R3_RUN, V2_TASKS, tmp_path)
    assert (tmp_path / "clarification.json").read_text(
        encoding="utf-8"
    ) == COMMITTED_JSON.read_text(encoding="utf-8")
    assert (tmp_path / "clarification.md").read_text(encoding="utf-8") == COMMITTED_MD.read_text(
        encoding="utf-8"
    )


def test_extract_literals_finds_bare_exception_and_warning_names():
    literals = cl.extract_literals("Raise Exception or Warning, not ValueError.")
    assert literals["exception"] == ["Exception", "ValueError", "Warning"]


def test_literal_in_number_sign_handling():
    assert not cl.literal_in("10", "number", "returns -10")
    assert not cl.literal_in("1.5", "number", "(-1.5)")
    assert cl.literal_in("-10", "number", "returns -10")
    assert not cl.literal_in("-10", "number", "returns 10")
    assert cl.literal_in("10", "number", "range 1-10")
    assert cl.literal_in("10", "number", "-5 and 10")
