"""Guards of the preregistered held-out run (``runner final`` and held-out smoothing)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fakes import FakeDetector, FakeEndpoint, generic_response, make_task, text_response
from wishrec.harness import heldout, runner
from wishrec.harness import smoothing as harness_smoothing
from wishrec.harness.conditions import resolve_conditions
from wishrec.harness.config import EndpointConfig, sha256_file
from wishrec.harness.llm import LLMClient
from wishrec.harness.models import resolve_levels

LEVELS = resolve_levels(Path("results/levels-v2"))
RUN_ID = "r4-test"


def _detector(tmp_path: Path) -> Path:
    path = tmp_path / "detector" / "model.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"labels": ["constraints"], "threshold": 0.5}), encoding="utf-8")
    return path


def _prereg(tmp_path: Path, detector: Path, *, run_id: str = RUN_ID, name: str = "pre.md") -> Path:
    path = tmp_path / name
    path.write_text(
        "\n".join(
            [
                f"# Preregistration (run `{run_id}`)",
                f"levels `{sha256_file(LEVELS.tasks_path)}`",
                f"detector `{sha256_file(detector)}`",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _heldout_task(index: int = 0):
    return make_task(key=f"test/add-{index}", source_task_id=str(index), split="heldout")


def _smoothing(tmp_path: Path, tasks, prereg: Path | None) -> Path:
    directory = tmp_path / "smoothing"
    directory.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "task_key": task.key,
            "split": task.split,
            "raw_wish": task.levels["L3"],
            "smoothed_wish": f"Please: {task.levels['L3']}",
            "fallback": False,
        }
        for task in tasks
    ]
    (directory / "wishes.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    manifest: dict = {"complete": True}
    if prereg is not None:
        manifest["preregistration"] = heldout.preregistration_identity(prereg)
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return directory / "wishes.jsonl"


@pytest.fixture
def endpoint(monkeypatch):
    with FakeEndpoint(handler=generic_response) as server:
        monkeypatch.setenv("VLLM_BASE_URL", server.base_url)
        monkeypatch.setenv("VLLM_API_KEY", "EMPTY")
        monkeypatch.setenv("VLLM_MODEL", "Qwen/Qwen3-8B-AWQ")
        monkeypatch.setenv("VLLM_TOOL_MODE", "auto")
        monkeypatch.setenv("VLLM_TIMEOUT", "10")
        monkeypatch.setenv("VLLM_MAX_RETRIES", "1")
        monkeypatch.setattr(runner, "load_detector", lambda path: FakeDetector())
        yield server


def _final_kwargs(tmp_path: Path, **overrides):
    detector = _detector(tmp_path)
    prereg = _prereg(tmp_path, detector)
    tasks = [_heldout_task()]
    values = {
        "tasks": tasks,
        "conditions": resolve_conditions(["H0", "H3"]),
        "run_id": RUN_ID,
        "output_dir": tmp_path / "run",
        "preregistration": prereg,
        "detector_path": detector,
        "detector_sha256": sha256_file(detector),
        "smoothing_path": _smoothing(tmp_path, tasks, prereg),
        "levels": LEVELS,
        "samples": 1,
        "progress": lambda message: None,
    }
    values.update(overrides)
    return values


def test_run_units_refuses_heldout_tasks_without_a_preregistration(tmp_path):
    with pytest.raises(ValueError, match="preregistration"):
        runner.run_units(
            tasks=[_heldout_task()],
            conditions=resolve_conditions(["H0"]),
            run_id="sneaky",
            output_dir=tmp_path / "run",
            progress=lambda message: None,
        )
    assert not (tmp_path / "run" / "manifest.json").exists()


def test_final_records_the_preregistration_and_detector_in_the_manifest(tmp_path, endpoint):
    kwargs = _final_kwargs(tmp_path)
    result = runner.run_final(**kwargs)
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text(encoding="utf-8"))
    prereg_sha = sha256_file(kwargs["preregistration"])
    assert manifest["config"]["preregistration"]["sha256"] == prereg_sha
    assert manifest["preregistration"]["sha256"] == prereg_sha
    assert manifest["config"]["split"] == "heldout"
    assert manifest["detector_file_sha256"] == kwargs["detector_sha256"]
    assert manifest["status"] == "complete"
    assert result["summary"]["units"] == 2


def test_final_resumes_with_the_same_config_and_refuses_force(tmp_path, endpoint):
    kwargs = _final_kwargs(tmp_path)
    runner.run_final(**kwargs)
    requests = len(endpoint.requests)
    again = runner.run_final(**kwargs)
    assert again["manifest"]["units_skipped"] == 2
    assert len(endpoint.requests) == requests
    with pytest.raises(RuntimeError, match="--force"):
        runner.run_final(**kwargs, force=True)


def test_final_refuses_a_different_config_on_an_existing_run_dir(tmp_path, endpoint):
    kwargs = _final_kwargs(tmp_path)
    runner.run_final(**kwargs)
    kwargs["conditions"] = resolve_conditions(["H0"])
    with pytest.raises(RuntimeError, match="different config"):
        runner.run_final(**kwargs)
    with pytest.raises(RuntimeError, match="--force"):
        runner.run_final(**kwargs, force=True)


def test_final_refuses_a_changed_preregistration_on_resume(tmp_path, endpoint):
    kwargs = _final_kwargs(tmp_path)
    runner.run_final(**kwargs)
    kwargs["preregistration"].write_text(
        kwargs["preregistration"].read_text(encoding="utf-8") + "edited\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="smoothing"):
        runner.run_final(**kwargs)


def test_final_refuses_a_detector_hash_mismatch(tmp_path):
    kwargs = _final_kwargs(tmp_path, detector_sha256="0" * 64)
    with pytest.raises(ValueError, match="detector"):
        runner.run_final(**kwargs)


def test_final_refuses_a_preregistration_that_does_not_name_the_inputs(tmp_path):
    kwargs = _final_kwargs(tmp_path)
    kwargs["preregistration"].write_text("# nothing pinned\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not name"):
        runner.run_final(**kwargs)


def test_final_refuses_a_missing_preregistration(tmp_path):
    kwargs = _final_kwargs(tmp_path, preregistration=tmp_path / "missing.md")
    with pytest.raises(ValueError, match="preregistration"):
        runner.run_final(**kwargs)


def test_final_refuses_non_heldout_tasks(tmp_path):
    kwargs = _final_kwargs(tmp_path, tasks=[make_task(split="pilot")])
    with pytest.raises(ValueError, match="held-out"):
        runner.run_final(**kwargs)


def test_final_refuses_smoothing_made_for_another_preregistration(tmp_path):
    kwargs = _final_kwargs(tmp_path)
    other = _prereg(tmp_path, kwargs["detector_path"], name="other.md")
    other.write_text(other.read_text(encoding="utf-8") + "other\n", encoding="utf-8")
    kwargs["smoothing_path"] = _smoothing(tmp_path, kwargs["tasks"], other)
    with pytest.raises(ValueError, match="smoothing"):
        runner.run_final(**kwargs)


def _cli(tmp_path: Path, *extra: str) -> list[str]:
    detector = _detector(tmp_path)
    prereg = _prereg(tmp_path, detector)
    return [
        "final",
        "--run-id",
        RUN_ID,
        "--levels",
        "results/levels-v2",
        "--preregistration",
        str(prereg),
        "--detector",
        str(detector),
        "--detector-sha256",
        sha256_file(detector),
        "--smoothed",
        str(_smoothing(tmp_path, [_heldout_task()], prereg)),
        "--output",
        str(tmp_path / "run"),
        *extra,
    ]


def test_cli_final_requires_the_confirm_flag(tmp_path):
    with pytest.raises(SystemExit, match="--confirm-heldout"):
        runner.main(_cli(tmp_path))


@pytest.mark.parametrize("flag", ["--preregistration", "--detector", "--detector-sha256"])
def test_cli_final_requires_the_preregistration_and_detector(tmp_path, flag):
    argv = _cli(tmp_path, "--confirm-heldout")
    index = argv.index(flag)
    del argv[index : index + 2]
    with pytest.raises(SystemExit):
        runner.main(argv)


def test_cli_final_dry_run_defaults_to_the_preregistered_plan(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "load_tasks", lambda **kwargs: [_heldout_task()])
    code = runner.main(_cli(tmp_path, "--confirm-heldout", "--dry-run"))
    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["config"]["conditions"] == list(heldout.HELDOUT_CONDITIONS)
    assert plan["config"]["sample_indices"] == [0, 1, 2]
    assert plan["config"]["seed"] == heldout.HELDOUT_SEED
    assert plan["config"]["preregistration"]["sha256"]
    assert not (tmp_path / "run" / "manifest.json").exists()


@pytest.mark.parametrize("command", ["run", "smoke"])
def test_pilot_paths_still_refuse_the_heldout_split(command):
    with pytest.raises(SystemExit, match="held-out"):
        runner.main([command, "--run-id", "x", "--split", "heldout", "--dry-run"])


def test_smoothing_cli_refuses_heldout_without_confirmation():
    with pytest.raises(SystemExit, match="held-out"):
        harness_smoothing.main(["--run-id", "x", "--splits", "heldout"])


def test_smoothing_cli_refuses_mixing_heldout_with_other_splits(tmp_path):
    detector = _detector(tmp_path)
    prereg = _prereg(tmp_path, detector)
    argv = ["--run-id", RUN_ID, "--levels", "results/levels-v2", "--splits", "heldout", "pilot"]
    argv += ["--confirm-heldout", "--preregistration", str(prereg)]
    with pytest.raises(SystemExit, match="only"):
        harness_smoothing.main(argv)


def test_smooth_tasks_refuses_heldout_without_a_preregistration(tmp_path):
    with pytest.raises(ValueError, match="preregistration"):
        harness_smoothing.smooth_tasks(
            [_heldout_task()], object(), tmp_path / "smoothing", progress=lambda message: None
        )


def test_heldout_smoothing_records_the_preregistration(tmp_path):
    detector = _detector(tmp_path)
    prereg = _prereg(tmp_path, detector)
    identity = heldout.preregistration_identity(prereg)

    def handler(payload):
        return text_response("Please add two integers.")

    with FakeEndpoint(handler=handler, model="fake") as server:
        client = LLMClient(EndpointConfig(base_url=server.base_url, model="fake", timeout=10))
        harness_smoothing.smooth_tasks(
            [_heldout_task()],
            client,
            tmp_path / "smoothing",
            levels=LEVELS,
            preregistration=identity,
            progress=lambda message: None,
        )
    manifest = json.loads((tmp_path / "smoothing" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["preregistration"] == identity
    assert manifest["splits_requested"] == ["heldout"]


def test_committed_preregistration_names_the_frozen_inputs():
    detector = Path("results/detector-smoothed-v2/model.json")
    heldout.check_preregistration(
        Path("docs/preregistration-heldout.md"),
        run_id=heldout.HELDOUT_RUN_ID,
        levels_sha256=sha256_file(LEVELS.tasks_path),
        detector_sha256=sha256_file(detector),
    )


def test_preregistration_requires_the_complete_run_id(tmp_path):
    """A preregistration for run ``r4-test`` must not accept the run id ``r4`` or ``test``."""
    detector = _detector(tmp_path)
    prereg = _prereg(tmp_path, detector)
    kwargs = {"levels_sha256": sha256_file(LEVELS.tasks_path)}
    assert heldout.check_preregistration(prereg, run_id=RUN_ID, **kwargs)
    for partial in ("r4", "test", "r4-tes", "4-test"):
        with pytest.raises(ValueError, match="run id"):
            heldout.check_preregistration(prereg, run_id=partial, **kwargs)
