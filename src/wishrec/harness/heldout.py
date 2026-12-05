"""Guards and frozen settings of the preregistered held-out evaluation (r4).

The 300 v2 ``heldout`` tasks are used exactly once, by the final evaluation described in
``docs/preregistration-heldout.md``.  The pilot paths (``runner smoke/pilot/run`` and the
default smoothing CLI) keep refusing the held-out split.  The only ways in are
``python -m wishrec.harness.runner final`` and ``python -m wishrec.harness.smoothing
--splits heldout``, both behind ``--confirm-heldout`` and ``--preregistration``.

A preregistration is accepted only when the file exists and names, verbatim, the run id
(as a complete backtick-delimited identifier, the way the preregistration writes it), the
SHA-256 of the levels ``tasks.jsonl`` and (for the run) the SHA-256 of the detector
``model.json`` it is used with.  Its SHA-256 then enters the run config, so the
preregistration cannot change between shards without the runner refusing to resume.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import sha256_file

HELDOUT_SPLIT = "heldout"
#: Preregistered run identity and plan (``docs/preregistration-heldout.md``).
HELDOUT_RUN_ID = "r4-heldout"
HELDOUT_CONDITIONS: tuple[str, ...] = ("B1", "H0", "H2", "H3", "DISCARD")
HELDOUT_SAMPLES = 3
#: A second generator seed, distinct from the pilot's 20261121.
HELDOUT_SEED = 20261204
DEFAULT_PREREGISTRATION = Path("docs/preregistration-heldout.md")
#: The frozen v2 detector; the held-out run never refits it.
FROZEN_DETECTOR = Path("results/detector-smoothed-v2/model.json")


def preregistration_identity(path: Path) -> dict[str, str]:
    """Return ``{"name", "sha256"}`` for a preregistration file; raise if it is missing."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"preregistration {path} does not exist")
    return {"name": path.name, "sha256": sha256_file(path)}


def check_preregistration(
    path: Path,
    *,
    run_id: str,
    levels_sha256: str,
    detector_sha256: str | None = None,
) -> dict[str, str]:
    """Refuse a preregistration that does not name this run's id and frozen inputs.

    Returns the preregistration identity on success.
    """
    identity = preregistration_identity(path)
    text = Path(path).read_text(encoding="utf-8")
    # The run id must appear as a complete, backtick-delimited identifier, the way the
    # preregistration writes it ("run `r4-heldout`"): a bare substring test would let a file
    # naming `r4-test` accept the run id "r4".  The SHA-256s are full 64-hex-digit values,
    # so plain membership already compares them in full.
    required = {"run id": f"`{run_id}`", "levels tasks SHA-256": levels_sha256}
    if detector_sha256 is not None:
        required["detector model.json SHA-256"] = detector_sha256
    missing = [
        f"{label} {value}"
        for label, value in required.items()
        if not value.strip("`") or value not in text
    ]
    if missing:
        raise ValueError(
            f"preregistration {path} does not name {', '.join(missing)}; the held-out run "
            "uses only the inputs its preregistration pins"
        )
    return identity


def check_smoothing_preregistration(
    manifest: Mapping[str, Any], identity: Mapping[str, str], *, source: str
) -> None:
    """Refuse held-out smoothed wishes made under another (or no) preregistration."""
    recorded = manifest.get("preregistration")
    if not isinstance(recorded, Mapping) or recorded.get("sha256") != identity.get("sha256"):
        raise ValueError(
            f"held-out smoothing {source} was not made under this preregistration "
            f"(recorded {recorded!r}, expected sha256 {identity.get('sha256')}); smooth the "
            "held-out wishes with --confirm-heldout --preregistration first"
        )


__all__ = [
    "DEFAULT_PREREGISTRATION",
    "FROZEN_DETECTOR",
    "HELDOUT_CONDITIONS",
    "HELDOUT_RUN_ID",
    "HELDOUT_SAMPLES",
    "HELDOUT_SEED",
    "HELDOUT_SPLIT",
    "check_preregistration",
    "check_smoothing_preregistration",
    "preregistration_identity",
]
