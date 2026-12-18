from __future__ import annotations

import json

import pytest

from fakes import (
    SOLUTION,
    FakeDetector,
    FakeLLM,
    make_task,
    text_result,
    tool_result,
)
from wishrec.harness.conditions import get_condition
from wishrec.harness.llm import ChatResult, ToolCall
from wishrec.harness.loop import _assistant_message, run_direct_unit, run_repl_unit, run_unit


def test_h0_writes_runs_visible_tests_and_passes_hidden(tmp_path):
    llm = FakeLLM(
        [
            tool_result("write_file", {"path": "solution.py", "content": SOLUTION}),
            tool_result("run_visible_tests", {}),
            text_result("done"),
        ]
    )
    result = run_repl_unit(make_task(), get_condition("H0"), llm)
    assert result["pass"] is True
    assert result["bucket"] == "None"
    assert result["turns"] == 3
    assert result["solution_written"] is True
    assert result["questions"] == 0
    assert result["final_solution"] == SOLUTION
    assert result["tools"]["visible_runs"][0]["ok"] is True


def test_h0_without_a_written_solution_is_no_solution():
    llm = FakeLLM([tool_result("read_error", {}), text_result("I could not do it")])
    result = run_repl_unit(make_task(), get_condition("H0"), llm)
    assert result["pass"] is False
    assert result["bucket"] == "NoSolution"
    assert result["solution_written"] is False


def test_turn_cap_is_twelve_and_is_recorded():
    llm = FakeLLM([tool_result("read_error", {}) for _ in range(20)])
    result = run_repl_unit(make_task(), get_condition("H0"), llm)
    assert result["turns"] == 12
    assert result["turn_cap_hit"] is True
    assert result["pass"] is False
    assert any(event["event"] == "turn_cap_hit" for event in result["trace_events"])


def test_h1_can_write_acceptance_tests():
    llm = FakeLLM(
        [
            tool_result(
                "write_file",
                {"path": "acceptance_tests.py", "content": "assert add(1, 2) == 3"},
            ),
            tool_result("write_file", {"path": "solution.py", "content": SOLUTION}),
            text_result("done"),
        ]
    )
    result = run_repl_unit(make_task(), get_condition("H1"), llm)
    assert result["pass"] is True
    assert result["tools"]["calls"][0]["name"] == "write_file"
    assert "acceptance_tests.py" in result["tools"]["calls"][0]["result"]


def test_h2_question_budget_is_five_and_extra_questions_are_rejected():
    responses = []
    for index in range(5):
        responses.append(tool_result("ask_stakeholder", {"question": f"question {index}?"}))
        responses.append(text_result(f"answer {index}"))
    responses.append(tool_result("ask_stakeholder", {"question": "question 6?"}))
    responses.append(tool_result("write_file", {"path": "solution.py", "content": SOLUTION}))
    responses.append(text_result("done"))
    llm = FakeLLM(responses)
    result = run_repl_unit(make_task(), get_condition("H2"), llm)
    assert result["questions"] == 5
    assert len(result["follow_up_questions"]) == 5
    assert result["follow_up_questions"][0]["answer"] == "answer 0"
    assert result["questions"] <= 5
    assert result["pass"] is True
    calls = [call for call in result["tools"]["calls"] if call["name"] == "ask_stakeholder"]
    assert calls[-1]["ok"] is False
    assert "budget" in calls[-1]["result"]


def test_h3_asks_detector_questions_and_uses_the_answers():
    llm = FakeLLM(
        [
            text_result("Inputs are integers."),
            text_result("Raise ValueError for non-integers."),
            tool_result("write_file", {"path": "solution.py", "content": SOLUTION}),
            text_result("done"),
        ]
    )
    result = run_repl_unit(make_task(), get_condition("H3"), llm, detector=FakeDetector())
    assert result["questions"] == 2
    assert len(result["detector_questions"]) == 2
    assert result["detector_questions"][0]["answer"] == "Inputs are integers."
    assert result["follow_up_questions"] == []
    assert result["pass"] is True
    assert result["self_check"] is not None


def test_h3_without_a_detector_is_an_explicit_error():
    with pytest.raises(ValueError, match="requires a trained detector"):
        run_repl_unit(make_task(), get_condition("H3"), FakeLLM([]), detector=None)


def test_discard_asks_the_same_questions_but_withholds_the_answers():
    llm = FakeLLM(
        [
            text_result("Inputs are integers."),
            text_result("Raise ValueError."),
            tool_result("write_file", {"path": "solution.py", "content": SOLUTION}),
            text_result("done"),
        ]
    )
    result = run_repl_unit(make_task(), get_condition("DISCARD"), llm, detector=FakeDetector())
    assert result["questions"] == 2
    assert all(item["answer"] is None for item in result["detector_questions"])
    prompt = json.dumps(result["messages"])
    assert "Inputs are integers." not in prompt
    assert "Raise ValueError." not in prompt
    assert "Question about constraints?" in prompt


def test_h3_self_check_can_repair_the_solution():
    bad = "def add(a, b):\n    return None\n"
    llm = FakeLLM(
        [
            text_result("Inputs are integers."),
            text_result("Return the sum."),
            tool_result("write_file", {"path": "solution.py", "content": bad}),
            text_result("done"),
            tool_result("write_file", {"path": "solution.py", "content": SOLUTION}),
        ]
    )
    result = run_repl_unit(make_task(), get_condition("H3"), llm, detector=FakeDetector())
    assert result["self_check"]["wrote"] is True
    assert result["pass"] is True
    assert result["final_solution"] == SOLUTION


def test_b2_uses_five_direct_samples_and_reports_pass_at_1():
    llm = FakeLLM([text_result("```python\n" + SOLUTION + "```") for _ in range(5)])
    result = run_direct_unit(make_task(), get_condition("B2"), llm)
    assert result["turns"] == 5
    assert len(result["samples"]) == 5
    assert result["pass_at_1"] is True
    assert result["pass"] is True
    assert result["questions"] == 0
    assert all(sample["pass"] for sample in result["samples"])


def test_b2_samples_draw_disjoint_seeds_across_sample_indices():
    # The runner passes seed=base+sample_index; B2's five draws per unit must not reuse
    # another unit's seeds, or the three samples per task repeat the same generations.
    base = 1000
    seeds_by_sample = []
    for sample_index in range(3):
        llm = FakeLLM([text_result("```python\n" + SOLUTION + "```") for _ in range(5)])
        result = run_direct_unit(
            make_task(),
            get_condition("B2"),
            llm,
            seed=base + sample_index,
            sample_index=sample_index,
        )
        assert result["seed"] == base + sample_index
        draws = [call["seed"] for call in llm.calls]
        assert draws == [sample["seed"] for sample in result["samples"]]
        seeds_by_sample.append(draws)
    all_draws = [seed for draws in seeds_by_sample for seed in draws]
    assert len(set(all_draws)) == len(all_draws) == 15
    assert seeds_by_sample[0][0] == base


def test_b3_is_one_call_on_the_wish_only():
    llm = FakeLLM([text_result("```python\n" + SOLUTION + "```")])
    result = run_direct_unit(make_task(), get_condition("B3"), llm)
    assert result["turns"] == 1
    assert result["pass"] is True
    prompt = json.dumps(llm.calls[0]["messages"])
    assert "Visible tests" not in prompt
    assert "Inputs are integers." not in prompt
    assert "Add two integers." in prompt
    assert llm.calls[0]["temperature"] == 0.7


def test_api_error_is_recorded_and_does_not_crash_the_unit():
    class Failing:
        def chat(self, *args, **kwargs):
            raise RuntimeError("connection refused")

    result = run_repl_unit(make_task(), get_condition("H0"), Failing())
    assert result["status"] == "complete"
    assert result["pass"] is False
    assert "connection refused" in result["api_error"]
    assert any(event["event"] == "api_error" for event in result["trace_events"])


CONTEXT_OVERFLOW = (
    "Error code: 400 - This model's maximum context length is 16384 tokens. However, your "
    "prompt contains at least 16385 input tokens, which exceeds this limit even without any "
    "output tokens."
)


class BadRequestError(Exception):
    """Mimics the name and message of ``openai.BadRequestError`` from vLLM."""


def _overflow(messages, kwargs):
    raise BadRequestError(CONTEXT_OVERFLOW)


def test_context_overflow_ends_the_loop_as_a_budget_cap_and_evaluates_the_workspace():
    llm = FakeLLM(
        [
            tool_result("write_file", {"path": "solution.py", "content": SOLUTION}),
            tool_result("run_visible_tests", {}),
            _overflow,
        ]
    )
    result = run_repl_unit(make_task(), get_condition("H0"), llm)
    assert result["api_error"] == ""
    assert result["context_cap_hit"] is True
    assert result["turn_cap_hit"] is False
    assert result["turns"] == 2
    assert result["pass"] is True
    assert result["evaluation"]["pass"] is True
    assert result["final_solution"] == SOLUTION
    events = [event for event in result["trace_events"] if event["event"] == "context_cap_hit"]
    assert len(events) == 1
    assert events[0]["turns"] == 2
    assert "maximum context length" in events[0]["error"]
    assert events[0]["error"].startswith("BadRequestError: ")
    assert not any(event["event"].startswith("api_error") for event in result["trace_events"])
    # The loop stopped at the overflow: no further generator call was made.
    assert len(llm.calls) == 3


def test_context_overflow_without_a_solution_is_scored_no_solution():
    llm = FakeLLM([text_result("Let me think.") for _ in range(3)] + [_overflow])
    result = run_repl_unit(make_task(), get_condition("H0"), llm)
    assert result["api_error"] == ""
    assert result["context_cap_hit"] is True
    assert result["turns"] == 3
    assert result["pass"] is False
    assert result["bucket"] == "NoSolution"
    assert result["evaluation"]


def test_context_cap_error_in_the_trace_is_truncated():
    def huge(messages, kwargs):
        raise BadRequestError(CONTEXT_OVERFLOW + " x" * 5000)

    result = run_repl_unit(make_task(), get_condition("H0"), FakeLLM([huge]))
    event = next(event for event in result["trace_events"] if event["event"] == "context_cap_hit")
    assert result["context_cap_hit"] is True
    assert len(event["error"]) <= 1000


def test_other_generator_errors_still_set_api_error_not_the_context_cap():
    def bad_request(messages, kwargs):
        raise BadRequestError("Error code: 400 - Invalid 'messages' parameter")

    result = run_repl_unit(make_task(), get_condition("H0"), FakeLLM([bad_request]))
    assert "Invalid 'messages'" in result["api_error"]
    assert result["context_cap_hit"] is False
    assert not any(event["event"] == "context_cap_hit" for event in result["trace_events"])


def test_every_unit_records_context_cap_hit_false_by_default():
    loop = run_repl_unit(make_task(), get_condition("H0"), FakeLLM([text_result("done")]))
    assert loop["context_cap_hit"] is False
    direct = run_direct_unit(
        make_task(), get_condition("B2"), FakeLLM([text_result(f"```python\n{SOLUTION}```")])
    )
    assert direct["context_cap_hit"] is False


def test_run_unit_dispatches_to_loop_and_direct_conditions():
    loop = run_unit(
        make_task(),
        get_condition("H0"),
        FakeLLM([text_result("done")]),
    )
    direct = run_unit(
        make_task(),
        get_condition("B3"),
        FakeLLM([text_result("```python\n" + SOLUTION + "```")]),
    )
    assert loop["condition"] == "H0"
    assert direct["condition"] == "B3"
    assert "samples" not in loop
    assert "samples" in direct


def test_hidden_test_is_evaluated_in_a_fresh_workspace():
    """The loop's workspace never receives hidden_test.py; evaluation writes it separately."""
    llm = FakeLLM(
        [
            tool_result("write_file", {"path": "solution.py", "content": SOLUTION}),
            text_result("done"),
        ]
    )
    result = run_repl_unit(make_task(), get_condition("H0"), llm)
    tool_calls = [call["name"] for call in result["tools"]["calls"]]
    assert "hidden_test.py" not in json.dumps(result["tools"])
    assert result["pass"] is True
    assert tool_calls == ["write_file"]


def test_bucket_classifies_assertion_failures():
    llm = FakeLLM(
        [
            tool_result(
                "write_file",
                {"path": "solution.py", "content": "def add(a, b):\n    return 0\n"},
            ),
            text_result("done"),
        ]
    )
    result = run_repl_unit(make_task(), get_condition("H0"), llm)
    assert result["pass"] is False
    assert result["bucket"] == "AssertionError"
    assert "AssertionError" in result["hidden_output_tail"]


# --- Loop termination: only an explicit finish ends the loop (review C1) -----------------


def _text_client(endpoint):
    from wishrec.harness.config import EndpointConfig
    from wishrec.harness.llm import LLMClient

    return LLMClient(EndpointConfig(base_url=endpoint.base_url, tool_mode="text"))


def _write(content=SOLUTION):
    from fakes import text_response

    return text_response(
        json.dumps({"tool": "write_file", "arguments": {"path": "solution.py", "content": content}})
    )


def _feedback_messages(result):
    return [
        message["content"]
        for message in result["messages"]
        if message.get("role") == "user" and "No tool call" in (message.get("content") or "")
    ]


def test_text_transport_malformed_json_gets_feedback_and_the_loop_continues():
    from fakes import FakeEndpoint, text_response

    broken = '{"tool": "write_file", "arguments": {"path": "solution.py" "content": "x"}}'
    with FakeEndpoint(
        [text_response(broken), _write(), text_response('{"tool": "finish"}')]
    ) as endpoint:
        result = run_repl_unit(make_task(), get_condition("H0"), _text_client(endpoint))
    assert result["pass"] is True
    assert result["solution_written"] is True
    assert result["turns"] == 3
    assert [item["reason"] for item in result["no_call_feedback"]] == ["json_error"]
    feedback = _feedback_messages(result)
    assert len(feedback) == 1
    assert "Expecting ',' delimiter" in feedback[0]
    assert '{"tool": "finish"}' in feedback[0]


def test_prose_replies_get_feedback_until_the_turn_cap():
    from fakes import FakeEndpoint, text_response

    with FakeEndpoint(
        handler=lambda request: text_response("Let's implement the function correctly.")
    ) as endpoint:
        result = run_repl_unit(make_task(), get_condition("H0"), _text_client(endpoint))
    assert result["turns"] == 12
    assert result["turn_cap_hit"] is True
    assert result["bucket"] == "NoSolution"
    assert len(result["no_call_feedback"]) == 12
    assert {item["reason"] for item in result["no_call_feedback"]} == {"no_call"}


def test_truncated_reply_gets_feedback_instead_of_ending_the_loop():
    from wishrec.harness.llm import ChatResult

    truncated = ChatResult(
        content="def add(a, b):\n    return a +",
        tool_calls=[],
        model="fake",
        usage={"input_tokens": 10, "output_tokens": 1600, "total_tokens": 1610},
        transport="native",
        finish_reason="length",
    )
    llm = FakeLLM(
        [
            truncated,
            tool_result("write_file", {"path": "solution.py", "content": SOLUTION}),
            text_result("done"),
        ]
    )
    result = run_repl_unit(make_task(), get_condition("H0"), llm)
    assert result["pass"] is True
    assert result["turns"] == 3
    assert [item["reason"] for item in result["no_call_feedback"]] == ["truncated"]
    assert "token limit" in _feedback_messages(result)[0]


def test_explicit_text_finish_ends_the_loop_immediately():
    from fakes import FakeEndpoint, text_response

    with FakeEndpoint([_write(), text_response('{"tool": "finish"}')]) as endpoint:
        result = run_repl_unit(make_task(), get_condition("H0"), _text_client(endpoint))
        assert len(endpoint.requests) == 2
    assert result["turns"] == 2
    assert result["turn_cap_hit"] is False
    assert result["no_call_feedback"] == []


def test_native_reply_without_tool_calls_still_ends_the_loop():
    llm = FakeLLM(
        [
            tool_result("write_file", {"path": "solution.py", "content": SOLUTION}),
            text_result("All done."),
        ]
    )
    result = run_repl_unit(make_task(), get_condition("H0"), llm)
    assert result["turns"] == 2
    assert result["no_call_feedback"] == []
    assert len(llm.calls) == 2


# --- Finish guard: finishing on the unchanged stub is refused (issue #6) -----------------


def _refusals(result):
    from wishrec.harness.prompts import FINISH_REFUSED_FEEDBACK

    return [
        message
        for message in result["messages"]
        if message.get("role") == "user" and message.get("content") == FINISH_REFUSED_FEEDBACK
    ]


def test_text_finish_on_the_unchanged_stub_is_refused_and_the_loop_continues():
    from fakes import FakeEndpoint, text_response

    finish = text_response('{"tool": "finish"}')
    with FakeEndpoint([finish, _write(), finish]) as endpoint:
        result = run_repl_unit(make_task(), get_condition("H0"), _text_client(endpoint))
    assert result["turns"] == 3
    assert result["pass"] is True
    assert result["finish_refused"] == 1
    assert len(_refusals(result)) == 1
    assert any(event["event"] == "finish_refused" for event in result["trace_events"])
    assert result["no_call_feedback"] == []


def test_finish_after_write_file_ends_the_loop_without_refusal():
    llm = FakeLLM(
        [
            tool_result("write_file", {"path": "solution.py", "content": SOLUTION}),
            text_result("done"),
        ]
    )
    result = run_repl_unit(make_task(), get_condition("H0"), llm)
    assert result["turns"] == 2
    assert result["finish_refused"] == 0
    assert _refusals(result) == []


def test_refused_finishes_count_toward_the_turn_cap():
    llm = FakeLLM([text_result("done") for _ in range(20)])
    result = run_repl_unit(make_task(), get_condition("H0"), llm)
    assert result["turns"] == 12
    assert result["turn_cap_hit"] is True
    assert result["finish_refused"] == 12
    assert result["bucket"] == "NoSolution"
    # No feedback after the final turn: the cap ends the episode.
    assert len(_refusals(result)) == 11


def test_native_no_call_stop_on_the_stub_is_refused():
    llm = FakeLLM(
        [
            text_result("I am finished."),
            tool_result("write_file", {"path": "solution.py", "content": SOLUTION}),
            text_result("done"),
        ]
    )
    result = run_repl_unit(make_task(), get_condition("H0"), llm)
    assert result["turns"] == 3
    assert result["finish_refused"] == 1
    assert result["pass"] is True


def test_rewriting_the_stub_unchanged_is_still_refused():
    task = make_task()
    llm = FakeLLM(
        [
            tool_result("write_file", {"path": "solution.py", "content": task.stub}),
            text_result("done"),
            tool_result("write_file", {"path": "solution.py", "content": SOLUTION}),
            text_result("done"),
        ]
    )
    result = run_repl_unit(task, get_condition("H0"), llm)
    assert result["finish_refused"] == 1
    assert result["turns"] == 4


def test_finish_refused_feedback_is_the_prompt_constant():
    from wishrec.harness.prompts import FINISH_REFUSED_FEEDBACK

    assert "solution.py" in FINISH_REFUSED_FEEDBACK
    assert "unchanged" in FINISH_REFUSED_FEEDBACK
    assert "visible tests" in FINISH_REFUSED_FEEDBACK
    llm = FakeLLM([])
    result = run_repl_unit(make_task(), get_condition("H0"), llm)
    assert _refusals(result)


class _ConfiguredLLM(FakeLLM):
    """A scripted client carrying configured sampling settings, like ``LLMClient``."""

    temperature = 0.3
    top_p = 0.5


def test_repl_loop_honours_configured_sampling():
    llm = _ConfiguredLLM([text_result("done")])
    run_repl_unit(make_task(), get_condition("H0"), llm)
    assert llm.calls[0]["temperature"] == 0.3
    assert llm.calls[0]["top_p"] == 0.5


def test_b2_and_b3_honour_configured_sampling():
    for name in ("B2", "B3"):
        llm = _ConfiguredLLM([text_result("```python\n" + SOLUTION + "```") for _ in range(5)])
        run_direct_unit(make_task(), get_condition(name), llm)
        assert {call["temperature"] for call in llm.calls} == {0.3}
        assert {call["top_p"] for call in llm.calls} == {0.5}


def test_default_sampling_matches_the_constants_without_env(monkeypatch):
    from wishrec.harness.config import GENERATOR_TEMPERATURE, GENERATOR_TOP_P, generator_config
    from wishrec.harness.llm import LLMClient

    monkeypatch.delenv("VLLM_TEMPERATURE", raising=False)
    monkeypatch.delenv("VLLM_TOP_P", raising=False)
    client = LLMClient(generator_config())
    assert (client.temperature, client.top_p) == (GENERATOR_TEMPERATURE, GENERATOR_TOP_P)
    assert (GENERATOR_TEMPERATURE, GENERATOR_TOP_P) == (0.7, 0.95)
    llm = FakeLLM([text_result("done")])
    run_repl_unit(make_task(), get_condition("H0"), llm)
    assert (llm.calls[0]["temperature"], llm.calls[0]["top_p"]) == (0.7, 0.95)


def test_assistant_message_replays_extra_content_only_when_present():
    """Truthy ``extra_content`` is echoed on its tool call; empty or None adds no key."""
    extra = {"google": {"thought_signature": "sig"}}
    result = ChatResult(
        content="",
        tool_calls=[
            ToolCall(id="a", name="write_file", arguments="{}", extra_content=extra),
            ToolCall(id="b", name="run_tests", arguments="{}"),
            ToolCall(id="c", name="run_tests", arguments="{}", extra_content={}),
        ],
        model="m",
        usage={},
    )
    calls = _assistant_message(result)["tool_calls"]
    assert calls[0]["extra_content"] == extra
    assert "extra_content" not in calls[1]
    assert "extra_content" not in calls[2]
