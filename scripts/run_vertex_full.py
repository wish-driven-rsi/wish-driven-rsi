#!/usr/bin/env python3
"""Run the full nine-condition pilot against Gemini on Vertex AI (no Docker isolation).

Built so the run can start the moment a gcloud account with access to the project exists on
this machine.  It mirrors the Codex `vertex.py` runner (same project, model, endpoint, budget
meter) but relies on the harness's own subprocess isolation for evaluation instead of Docker
(no Docker on this laptop).  It refreshes the OAuth token in-process and is resumable via the
same run-id.

Usage:
  PYTHONPATH=src python scripts/run_vertex_full.py [--workers N] [--credits USD]
  (run from the repository root; gcloud must be authenticated, see --help)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
PROJECT = "wdp-515117"
DEFAULT_MODEL = "google/gemini-3.8-flash"
URL = f"https://aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/global/endpoints/openapi/"
RUN_NAME = "r3-vertex-carbon"
MODELS = {
    "google/gemini-4-neon": (3.00, 15.00),
    "google/gemini-4-hydrogen": (1.50, 7.50),
    "google/gemini-4-carbon": (4.00, 20.00),
    "google/gemini-4-argon": (4.00, 20.00),
    "google/gemini-3.8-flash": (0.75, 3.75),
    "google/gemini-3.7-flash": (0.75, 3.75),
    "google/gemini-3.5-flash": (1.50, 9.00),
    "google/gemini-3.1-pro-preview": (1.25, 10.00),
}
CONDITIONS = ["B1", "H0", "H1", "H2", "H3", "H4", "B2", "B3", "DISCARD"]
DEFAULT_GCLOUD = Path.home() / "Downloads/A-/google-cloud-sdk/bin/gcloud"


def gcloud_path() -> str:
    """Locate the gcloud executable (default SDK path first, then the login shell PATH)."""
    if DEFAULT_GCLOUD.exists():
        return str(DEFAULT_GCLOUD)
    found = subprocess.run(
        ["bash", "-lc", "command -v gcloud"], capture_output=True, text=True, check=False
    )
    if found.returncode == 0 and found.stdout.strip():
        return found.stdout.strip()
    raise SystemExit("gcloud not found; install the Google Cloud SDK and authenticate.")


def gcloud(*args: str, config_dir: str | None = None) -> str:
    """Run a gcloud command and return stripped stdout; raise RuntimeError on failure."""
    env = dict(os.environ)
    env.setdefault("CLOUDSDK_PYTHON", sys.executable)
    if config_dir:
        env["CLOUDSDK_CONFIG"] = config_dir
    out = subprocess.run(
        [gcloud_path(), *args], capture_output=True, text=True, timeout=90, env=env, check=False
    )
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip() or out.stdout.strip() or "gcloud failed")
    return out.stdout.strip()


def find_config_dir() -> str | None:
    """Return a gcloud config dir that has a credentialed account, if any."""
    candidates = [
        "",
        str(
            Path.home()
            / "Documents/Codex/2026-12-17/the-full-nine-condition-gemini-run/work/gcloud"
        ),
    ]
    for cand in candidates:
        try:
            lines = gcloud(
                "auth",
                "list",
                "--filter=status:ACTIVE",
                "--format=value(account)",
                config_dir=cand or None,
            ).splitlines()
        except (RuntimeError, OSError, subprocess.SubprocessError):
            lines = []  # unusable config dir: treated as "no active account"
        if any(line.strip() for line in lines):
            return cand  # "" means the default ~/.config/gcloud
    return None


class Halt(BaseException):
    """Bypass the harness's exception-to-failure conversion when the budget is hit."""


# Default prices per 1M tokens; overridden per model in main().
PRICE_IN_MICRO = 4
PRICE_OUT_MICRO = 20


class Vertex:
    """Lazy OpenAI client: refreshes the gcloud token, paces requests, retries 401/429.

    The first full run showed two failure modes to guard against:
    * the access token returned by gcloud can be a cached token close to expiry, and the
      harness treats 401 as a fatal unit error; refresh often and refresh+retry on 401;
    * 40 workers can burst past the 250 RPM quota for gemini-3.8-flash, producing a 429
      storm; a rolling-window limiter keeps the request rate under the quota.
    """

    def __init__(
        self,
        config_dir: str | None,
        budget_usd: float | None = None,
        model: str = DEFAULT_MODEL,
        rpm: int = 170,
    ) -> None:
        self.config_dir = config_dir
        self.model = model
        self.auth_lock = threading.Lock()
        self.client: Any = None
        self.updated = 0.0
        self.sdk: Any = __import__("openai")
        self.price_in: float = PRICE_IN_MICRO
        self.price_out: float = PRICE_OUT_MICRO
        self.limit_micro = int((budget_usd if budget_usd is not None else 95.0) * 1_000_000)
        self.spent_micro = 0
        self.requests = 0
        self.rpm = rpm
        self._rate_lock = threading.Lock()
        # Fixed-window (calendar-minute) limiter: Vertex's RPM quota counts per minute, so a
        # rolling window can still burst across a minute boundary and trip the quota.
        self._window = -1
        self._window_count = 0
        self._refresh_interval = 240.0
        # LLMClient does client.chat.completions.create(**kwargs); make that chain hit create().
        self.chat = self
        self.completions = self

    def _wait_slot(self) -> None:
        while True:
            with self._rate_lock:
                now = time.time()
                window = int(now // 60)
                if window != self._window:
                    self._window = window
                    self._window_count = 0
                if self._window_count < self.rpm:
                    self._window_count += 1
                    return
                wait = 60.0 - (now % 60.0) + 0.05
            time.sleep(max(min(wait, 30.0), 0.05))

    def refresh(self, force: bool = False) -> OpenAI:
        """Return the OpenAI client, minting a fresh gcloud token when stale or forced."""
        with self.auth_lock:
            if (
                force
                or self.client is None
                or time.monotonic() - self.updated > self._refresh_interval
            ):
                token = gcloud("auth", "print-access-token", config_dir=self.config_dir or None)
                if not token:
                    raise RuntimeError("empty gcloud access token")
                self.client = self.sdk.OpenAI(
                    api_key=token, base_url=URL, max_retries=0, timeout=180
                )
                self.updated = time.monotonic()
            return cast("OpenAI", self.client)

    def create(self, **kw: object) -> object:
        """Rate-limited, budget-metered chat.completions.create with 401/429 retries."""
        if "seed" in kw or "extra_body" in kw:
            raise RuntimeError(f"unexpected provider field in request: {sorted(kw)}")
        auth_failures = 0
        rate_failures = 0
        while True:
            if self.spent_micro > self.limit_micro:
                raise Halt(
                    f"budget ceiling reached ({self.spent_micro / 1e6:.2f} USD > "
                    f"{self.limit_micro / 1e6:.2f} USD)"
                )
            self._wait_slot()
            try:
                client = self.refresh()
                response = client.chat.completions.create(**cast("dict[str, Any]", kw))
            except self.sdk.AuthenticationError:
                auth_failures += 1
                if auth_failures > 4:
                    raise
                self.refresh(force=True)
                time.sleep(2.0 * auth_failures)
                continue
            except self.sdk.RateLimitError:
                rate_failures += 1
                if rate_failures > 6:
                    raise
                time.sleep(min(6.0 * rate_failures + random.random() * 2.0, 45.0))
                continue
            usage = getattr(response, "usage", None)
            if usage is not None:
                prompt = int(getattr(usage, "prompt_tokens", 0) or 0)
                completion = int(getattr(usage, "completion_tokens", 0) or 0)
                total = int(getattr(usage, "total_tokens", 0) or 0)
                completion = max(completion, total - prompt)
                price_in = getattr(self, "price_in", PRICE_IN_MICRO)
                price_out = getattr(self, "price_out", PRICE_OUT_MICRO)
                self.spent_micro += price_in * prompt + price_out * completion
                self.requests += 1
                if self.requests % 100 == 0:
                    print(
                        f"[vertex] {self.requests} requests, "
                        f"~{self.spent_micro / 1e6:.2f} USD estimated",
                        flush=True,
                    )
            return response


def main() -> int:
    """Run the nine-condition pilot against Vertex; return a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=28)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    parser.add_argument("--conditions", nargs="+", default=CONDITIONS)
    parser.add_argument("--run-id", default="r3-vertex-gemini")
    parser.add_argument(
        "--credits",
        type=float,
        default=None,
        help="optional token-cost ceiling in USD (rough guard)",
    )
    parser.add_argument(
        "--rpm",
        type=int,
        default=170,
        help="requests-per-minute cap (fixed calendar-minute window)",
    )
    parser.add_argument(
        "--eval-conc",
        type=int,
        default=4,
        help="max concurrent evaluation subprocesses (memory guard)",
    )
    parser.add_argument(
        "--gen-max",
        type=int,
        default=8192,
        help="generator/self-check output cap (thinking tokens included)",
    )
    parser.add_argument("--stake-max", type=int, default=4096, help="stakeholder output cap")
    parser.add_argument(
        "--direct-max", type=int, default=16384, help="B2/B3 direct-sample output cap"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_dir = find_config_dir()
    if config_dir is None:
        print("No authenticated gcloud account found.", file=sys.stderr)
        print(
            "Run:  " + gcloud_path() + " auth login   (account with access to " + PROJECT + ")",
            file=sys.stderr,
        )
        return 2
    print(f"gcloud config: {config_dir or '~/.config/gcloud'}")
    print(
        "account:",
        gcloud(
            "auth",
            "list",
            "--filter=status:ACTIVE",
            "--format=value(account)",
            config_dir=config_dir or None,
        ),
    )
    print(
        "project:",
        gcloud("config", "get-value", "project", config_dir=config_dir or None)
        or "(unset, using " + PROJECT + ")",
    )

    # Caps must be in place before the harness modules import their constants.
    os.environ["PYTHONPATH"] = str(ROOT / "src")
    # Shared pre-warmed matplotlib font cache (macOS system_profiler is otherwise re-run
    # inside every evaluation subprocess, which is slow and memory-hungry).
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/sa_mplcache")  # noqa: S108  # fixed shared path is the intended cross-process cache
    os.environ["WISHREC_GENERATOR_MAX_TOKENS"] = str(args.gen_max)
    os.environ["WISHREC_STAKEHOLDER_MAX_TOKENS"] = str(args.stake_max)
    os.environ["WISHREC_DIRECT_MAX_TOKENS"] = str(args.direct_max)

    # Token refresh keeps the client honest; LLMClient picks the client through this hook.
    sys.path.insert(0, str(ROOT / "src"))
    from wishrec.harness import bootstrap, report, runner
    from wishrec.harness import config as config_mod
    from wishrec.harness import loop as loop_mod
    from wishrec.harness import stakeholder as stakeholder_mod
    from wishrec.harness.llm import LLMClient

    # Also patch the imported names in case modules were loaded before the env was read.
    config_mod.GENERATOR_MAX_TOKENS = args.gen_max
    config_mod.STAKEHOLDER_MAX_TOKENS = args.stake_max
    cast("Any", config_mod).DIRECT_MAX_TOKENS = args.direct_max
    loop_mod.GENERATOR_MAX_TOKENS = args.gen_max
    cast("Any", loop_mod).DIRECT_MAX_TOKENS = args.direct_max
    cast("Any", stakeholder_mod).STAKEHOLDER_MAX_TOKENS = args.stake_max

    # Evaluation subprocesses are the memory-heavy part (numpy/pandas/matplotlib imports);
    # cap how many run at once while model calls stay concurrent.
    from wishrec.harness import execution as execution_mod

    _eval_sem = __import__("threading").Semaphore(max(1, args.eval_conc))
    _orig_run: Callable[..., execution_mod.RunResult] = execution_mod._run

    def _limited_run(*a: object, **kw: object) -> execution_mod.RunResult:
        with _eval_sem:
            return _orig_run(*a, **kw)

    execution_mod._run = _limited_run

    # Pass the shared matplotlib cache to evaluation subprocesses without editing the
    # harness files (the run's config hash includes the harness source).
    _orig_scrubbed_env = execution_mod.scrubbed_env

    def _scrubbed_env(workspace: Path) -> dict[str, str]:
        env = _orig_scrubbed_env(workspace)
        if os.environ.get("MPLCONFIGDIR"):
            env["MPLCONFIGDIR"] = os.environ["MPLCONFIGDIR"]
        return env

    execution_mod.scrubbed_env = _scrubbed_env
    for prefix in ("VLLM_", "VLLM_FRONTIER_"):
        os.environ[prefix + "BASE_URL"] = URL
        os.environ[prefix + "API_KEY"] = "vertex-oauth"
        os.environ[prefix + "MODEL"] = args.model
        os.environ[prefix + "TOOL_MODE"] = "native"
        os.environ[prefix + "SEND_SEED"] = "false"
        os.environ[prefix + "ENABLE_THINKING"] = "none"
        os.environ[prefix + "TEMPERATURE"] = "0.7"
        os.environ[prefix + "TOP_P"] = "0.95"
        os.environ[prefix + "TIMEOUT"] = "180"
        os.environ[prefix + "MAX_RETRIES"] = "3"

    price_in, price_out = MODELS[args.model]
    vertex = Vertex(config_dir, args.credits, args.model, rpm=args.rpm)
    vertex.price_in, vertex.price_out = price_in, price_out
    vertex.refresh()  # fail early if the token/project cannot be used
    cast("Any", LLMClient)._openai = lambda _self: vertex

    run_dir = ROOT / "results" / "runs" / args.run_id
    cmd = [
        "--run-id",
        args.run_id,
        "--split",
        "pilot",
        "--limit",
        str(args.limit),
        "--samples",
        str(args.samples),
        "--workers",
        str(args.workers),
        "--conditions",
        *args.conditions,
        "--smoothed",
        str(ROOT / "results/runs/r2b-pilot/smoothing/wishes.jsonl"),
        "--detector",
        str(ROOT / "results/runs/r2b-pilot/detector-smoothed/model.json"),
    ]
    if args.dry_run:
        cmd.append("--dry-run")
    print("running:", " ".join(cmd))
    try:
        rc = runner.main(["run", *cmd])
    except Halt as exc:
        print(f"stopped: {exc}", file=sys.stderr)
        print(
            f"spent ~{vertex.spent_micro / 1e6:.2f} USD over {vertex.requests} requests; "
            "resume with a higher --credits",
            file=sys.stderr,
        )
        return 3

    if args.dry_run or rc != 0:
        return rc
    summary = json.loads((run_dir / "summary.json").read_text())
    if not summary.get("complete"):
        print("run incomplete; re-run the same command to resume:", (run_dir / "summary.json"))
        return 1
    report.main([str(run_dir), "--output", str(run_dir / "analysis")])
    bootstrap.main(
        [str(run_dir / "results.jsonl"), "--summary", str(run_dir / "analysis/summary.json")]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
