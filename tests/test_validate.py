import contextlib
import os
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import wishrec.validate as validate_module
from wishrec.validate import (
    ValidationResult,
    environment_fingerprint,
    validate_task,
)

PASSING_SOLUTION = "def double(x):\n    return x * 2\n"
PASSING_VISIBLE = (
    "from solution import double\n"
    "assert double(2) == 4\nassert double(3) == 6\nassert double(4) == 8\n"
)
PASSING_HIDDEN = (
    "from solution import double\n"
    "assert double(5) == 10\nassert double(6) == 12\nassert double(7) == 14\n"
)


def make_task(**overrides):
    values = {
        "key": "test/task/1",
        "source": "humanevalplus",
        "canonical_solution": PASSING_SOLUTION,
        "visible_test": PASSING_VISIBLE,
        "hidden_test": PASSING_HIDDEN,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(validate_module, "CACHE_DIR", tmp_path / "cache")


def test_passing_task_is_validated_and_cached():
    task = make_task()
    first = validate_task(task, use_cache=True)
    assert first.ok
    assert first.stage == "ok"
    assert first.cached is False
    second = validate_task(task, use_cache=True)
    assert second.ok
    assert second.cached is True


def test_visible_failure_is_reported_before_hidden():
    task = make_task(visible_test="from solution import double\nassert double(1) == 3\n")
    result = validate_task(task, use_cache=False)
    assert not result.ok
    assert result.stage == "visible"
    assert result.exception == "AssertionError"
    assert result.hidden_seconds == 0.0


def test_hidden_failure_is_reported():
    task = make_task(hidden_test="from solution import double\nassert double(1) == 3\n")
    result = validate_task(task, use_cache=False)
    assert not result.ok
    assert result.stage == "hidden"
    assert result.exception == "AssertionError"


def test_missing_library_is_classified():
    task = make_task(
        hidden_test="import definitely_missing_module_xyz\nfrom solution import double\n"
    )
    result = validate_task(task, use_cache=False)
    assert not result.ok
    assert result.stage == "hidden"
    assert result.exception == "ModuleNotFoundError"
    assert result.missing_library == "definitely_missing_module_xyz"


def test_timeout_is_reported():
    task = make_task(
        visible_test="import time\ntime.sleep(5)\n",
        hidden_test=PASSING_HIDDEN,
    )
    result = validate_task(task, visible_timeout=0.2, use_cache=False)
    assert not result.ok
    assert result.stage == "visible"
    assert result.exception == "Timeout"


def test_bigcodebench_runs_as_unittest_class():
    task = make_task(
        key="bigcodebench/test",
        source="bigcodebench",
        visible_test=(
            "from solution import double\n"
            "import unittest\n"
            "class TestCases(unittest.TestCase):\n"
            "    def test_a(self):\n"
            "        self.assertEqual(double(1), 2)\n"
            "    def test_b(self):\n"
            "        self.assertEqual(double(2), 4)\n"
            "    def test_c(self):\n"
            "        self.assertEqual(double(3), 6)\n"
        ),
        hidden_test=(
            "from solution import double\n"
            "import unittest\n"
            "class TestCases(unittest.TestCase):\n"
            "    def test_a(self):\n"
            "        self.assertEqual(double(4), 8)\n"
        ),
    )
    result = validate_task(task, use_cache=False)
    assert result.ok


def test_environment_fingerprint_is_stable():
    assert environment_fingerprint() == environment_fingerprint()
    assert len(environment_fingerprint()) == 64


def test_result_dict_is_json_serialisable():
    result = ValidationResult(ok=True, visible_seconds=0.1, hidden_seconds=0.2)
    data = result.to_dict()
    assert data["ok"] is True
    assert "cached" not in data


SLOW_VISIBLE = "import time\ntime.sleep(0.6)\n" + PASSING_VISIBLE


def test_cached_timeout_is_not_reused_under_a_longer_timeout():
    task = make_task(visible_test=SLOW_VISIBLE)
    short = validate_task(task, visible_timeout=0.2, use_cache=True)
    assert short.exception == "Timeout"
    longer = validate_task(task, visible_timeout=10.0, use_cache=True)
    assert longer.cached is False
    assert longer.ok


def test_validate_all_threads_the_timeouts(monkeypatch):
    seen: list[dict] = []

    def fake_validate_task(task, **kwargs):
        seen.append(kwargs)
        return ValidationResult(ok=True)

    monkeypatch.setattr(validate_module, "validate_task", fake_validate_task)
    validate_module.validate_all(
        [make_task()], workers=1, visible_timeout=1.5, hidden_timeout=2.5, progress_every=1
    )
    assert seen[0]["visible_timeout"] == 1.5
    assert seen[0]["hidden_timeout"] == 2.5


_SPAWN_GRANDCHILD = """
import subprocess, sys
child = subprocess.Popen(
    [sys.executable, "-c", "import time; time.sleep(60)"],
    {kwargs},
)
open(sys.argv[1], "w").write(str(child.pid))
{tail}
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A reaped-by-nobody orphan stays a zombie; it is not running.  The entry can vanish
    # between the probe above and this read, which also means the process is gone.
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        # Gone, unless this platform has no procfs at all (the kill probe said alive).
        return not Path("/proc/self").exists()
    return state != "Z"


def _wait_dead(pid: int, seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return not _alive(pid)


def test_run_does_not_hang_on_a_detached_grandchild_holding_the_pipes(tmp_path, monkeypatch):
    monkeypatch.setattr(validate_module, "_KILL_GRACE_SECONDS", 0.5)
    pid_file = tmp_path / "pid"
    script = _SPAWN_GRANDCHILD.format(
        kwargs="start_new_session=True", tail="import time; time.sleep(60)"
    )
    started = time.monotonic()
    try:
        ok, _output, reason, _seconds = validate_module._run(
            [sys.executable, "-c", script, str(pid_file)], tmp_path, timeout=1.0
        )
        elapsed = time.monotonic() - started
    finally:
        if pid_file.exists():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(pid_file.read_text()), signal.SIGKILL)
    assert not ok
    assert reason == "timeout"
    assert elapsed < 10.0


def test_run_kills_background_children_after_a_successful_run(tmp_path):
    pid_file = tmp_path / "pid"
    script = _SPAWN_GRANDCHILD.format(
        kwargs="stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL", tail="print('done')"
    )
    ok, output, reason, _seconds = validate_module._run(
        [sys.executable, "-c", script, str(pid_file)], tmp_path, timeout=30.0
    )
    pid = int(pid_file.read_text())
    try:
        assert ok, output
        assert reason == ""
        assert _wait_dead(pid), "background child survived a successful validation run"
    finally:
        if _alive(pid):
            os.kill(pid, signal.SIGKILL)
