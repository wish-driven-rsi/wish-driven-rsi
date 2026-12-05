"""Paper figures generated from the committed pilot bootstrap artifacts.

Three vector PDFs are written for ``paper/main.tex``.  The figure numbers below are this
module's own: the paper shows the held-out plot first, then the v1/v2 plot, and puts the
per-condition pass@1 plot in its appendix.

``pass_at_1_r3.pdf`` (Figure 1)
    pass@1 for each of the nine conditions of the v2 run (``results/runs/r3-pilot``) with a
    95% task-level percentile bootstrap interval.  ``bootstrap.json`` records only the
    paired *contrasts*, so the per-condition intervals are recomputed here from the run's
    ``results.jsonl`` with :mod:`wishrec.harness.bootstrap`'s own functions and the
    resample count, seed and alpha recorded in ``bootstrap.json``.  The results file must
    hash to the ``results_sha256`` that ``bootstrap.json`` recorded, and every recomputed
    point estimate must equal the recorded one, so the figure cannot drift from the
    artifact.  Conditions are ordered reference (B1 ceiling, H0 wish loop), non-dialogue
    loop variants (H1, H4), clarification (H2, H3, H3^-) and baselines (B2, B3), and the
    B1 and H0 levels are drawn as vertical lines.

``contrasts_v1_v2.pdf`` (Figure 2)
    the paired contrasts recorded in both runs' ``bootstrap.json`` (v1 = R2b, v2 = r3),
    as a forest plot in percentage points: per contrast, the v1 interval above the v2
    interval, plus each run's difference and 95% interval printed in value columns (the
    figure replaces the paper's former contrast table).  Filled markers and bold values
    mean the interval excludes zero.  The answers contrast is drawn in the preregistered
    direction ``H3-DISCARD``; both runs recorded ``DISCARD-H3``, which
    :func:`contrast_estimates` negates (difference and both interval limits), exactly, for
    percentile intervals over a shared resample matrix.

``contrasts_heldout.pdf`` (Figure 3)
    the four preregistered primary contrasts P1-P4 (``B1-H0``, ``H3-H0``, ``H2-H0`` and
    ``H3-DISCARD``) on the 100 development-pilot tasks (r3 ``bootstrap.json``) above the same
    contrasts on the 300 held-out tasks (r4 ``confirmatory.json``, preregistered cap rule),
    in the same forest-plot layout, with the pilot's answers contrast negated as in Figure 2.

Every plotted number is read from (or recomputed and checked against) a committed artifact;
nothing is typed by hand.  Fonts are STIX (a Times clone that ships with matplotlib, so the
output does not depend on system fonts) and are embedded as TrueType; the PDFs carry no
creation date, so regenerating them from the same inputs is reproducible.

Run from the repository root (or ``make figures``)::

    PYTHONPATH=src uv run python -m wishrec.analysis.figures
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ..harness.bootstrap import bootstrap_indices, load_task_means, paired_interval
from . import sha256_file

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    from matplotlib.typing import RcKeyType

#: Default inputs and output directory, relative to the repository root.
DEFAULT_V2_BOOTSTRAP = Path("results/runs/r3-pilot/bootstrap.json")
DEFAULT_V1_BOOTSTRAP = Path("results/runs/r2b-pilot/bootstrap.json")
DEFAULT_CONFIRMATORY = Path("results/runs/r4-heldout/confirmatory.json")
DEFAULT_OUTPUT_DIR = Path("paper/figures")

#: Output file names.
CONDITIONS_FIGURE = "pass_at_1_r3.pdf"
CONTRASTS_FIGURE = "contrasts_v1_v2.pdf"
HELDOUT_FIGURE = "contrasts_heldout.pdf"
# The figures label every interval "95%"; artifacts must use this two-sided alpha.
FIGURE_ALPHA = 0.05

#: Paper names for internal condition ids (matplotlib mathtext); others are used verbatim.
PAPER_NAMES: Mapping[str, str] = {"DISCARD": "H3$^{-}$"}

#: Short descriptions shown next to each condition in Figure 1 (cf. Table 1 of the paper).
DESCRIPTIONS: Mapping[str, str] = {
    "B1": "full specification",
    "H0": "plain wish loop",
    "H1": "tests first",
    "H4": "sibling functions",
    "H2": "generic questions",
    "H3": "targeted questions",
    "DISCARD": "answers withheld",
    "B2": "direct sample",
    "B3": "one call",
}

#: Figure 1 groups in display order: (group id, member conditions).  Groups are separated by
#: a gap and drawn in their own colour and marker; the paper's caption names them.
CONDITION_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("reference", ("B1", "H0")),
    ("loop", ("H1", "H4")),
    ("clarification", ("H2", "H3", "DISCARD")),
    ("baseline", ("B2", "B3")),
)

#: Figure 2 contrasts in display order: every condition against H0, then the targeted ones.
CONTRAST_ORDER: tuple[str, ...] = (
    "B1-H0",
    "H1-H0",
    "H2-H0",
    "H3-H0",
    "H4-H0",
    "B2-H0",
    "H3-H2",
    "H3-H4",
    "H3-DISCARD",
)

#: Figure 3 rows: the preregistered primary family in its P1-P4 order.
PRIMARY_ORDER: tuple[str, ...] = ("B1-H0", "H3-H0", "H2-H0", "H3-DISCARD")

#: Cap rule the primary held-out analysis must use (preregistration section 5).
PRIMARY_CAP_RULE = "preregistered"

#: Okabe-Ito colour-blind-safe palette.
OKABE_ITO: Mapping[str, str] = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#7F7F7F",
}

#: Colour and marker per Figure 1 group; markers keep groups apart in greyscale too.
GROUP_STYLE: Mapping[str, tuple[str, str]] = {
    "reference": (OKABE_ITO["black"], "D"),
    "loop": (OKABE_ITO["orange"], "s"),
    "clarification": (OKABE_ITO["blue"], "o"),
    "baseline": (OKABE_ITO["green"], "^"),
}

#: Colour and marker per run in Figures 2 and 3.
RUN_STYLE: Mapping[str, tuple[str, str]] = {
    "v1": (OKABE_ITO["vermilion"], "s"),
    "v2": (OKABE_ITO["blue"], "o"),
    "pilot": (OKABE_ITO["grey"], "s"),
    "heldout": (OKABE_ITO["blue"], "o"),
}

#: Column headings for the runs in Figures 2 and 3.
RUN_LABELS: Mapping[str, str] = {
    "v1": "v1 (R2b), squares",
    "v2": "v2 (r3), circles",
    "pilot": "pilot, 100 tasks",
    "heldout": "held-out, 300 tasks",
}

#: NeurIPS 2019 text width in inches; Figure 2 spans it.
TEXT_WIDTH_IN = 5.5

#: Figure 1 size in inches: about 60% of the text width, leaving room for a side caption.
CONDITIONS_SIZE_IN = (3.3, 1.7)

#: Matplotlib settings shared by both figures.
RC_PARAMS: dict[RcKeyType, Any] = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.0,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 0.0,
    "lines.linewidth": 1.0,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
}


@dataclass(frozen=True)
class ConditionEstimate:
    """One condition's pass@1 with its task-level bootstrap interval (proportions)."""

    condition: str
    group: str
    pass_at_1: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class ContrastEstimate:
    """One paired contrast ``a - b`` from ``bootstrap.json`` (proportions)."""

    name: str
    a: str
    b: str
    difference: float
    ci_low: float
    ci_high: float
    excludes_zero: bool


def paper_name(condition: str) -> str:
    """Return the paper's name for an internal condition id (``DISCARD`` is H3^-)."""
    return PAPER_NAMES.get(condition, condition)


def contrast_label(contrast: ContrastEstimate) -> str:
    """Return a contrast label in paper naming joined by a minus sign, e.g. H3^- minus H3."""
    return f"{paper_name(contrast.a)} \N{MINUS SIGN} {paper_name(contrast.b)}"


def condition_order() -> tuple[str, ...]:
    """Return the Figure 1 condition order, flattened from :data:`CONDITION_GROUPS`."""
    return tuple(name for _, members in CONDITION_GROUPS for name in members)


def condition_group(condition: str) -> str:
    """Return the Figure 1 group id of ``condition``."""
    for group, members in CONDITION_GROUPS:
        if condition in members:
            return group
    raise KeyError(f"condition {condition!r} is not assigned to a figure group")


def load_bootstrap(path: Path) -> dict[str, Any]:
    """Read a ``bootstrap.json`` and check the fields the figures rely on."""
    path = Path(path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: cannot read bootstrap artifact") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: bootstrap artifact must be a JSON object")
    for key in ("bootstrap", "conditions", "contrasts", "results", "results_sha256"):
        if key not in payload:
            raise ValueError(f"{path}: missing {key!r}")
    settings = payload["bootstrap"]
    for key in ("resamples", "seed", "alpha"):
        if key not in settings:
            raise ValueError(f"{path}: bootstrap settings lack {key!r}")
    # Both figures label their intervals 95%; refuse an artifact computed at another level.
    if not math.isclose(float(settings["alpha"]), FIGURE_ALPHA):
        raise ValueError(
            f"{path}: bootstrap alpha {settings['alpha']} != {FIGURE_ALPHA}; "
            "the figures label 95% intervals"
        )
    return payload


def results_path_for(bootstrap_path: Path, payload: Mapping[str, Any]) -> Path:
    """Locate the unit table behind ``bootstrap.json``.

    The artifact records a repository-relative path; the file is looked up beside
    ``bootstrap.json`` under the recorded name, so a copied run directory still resolves.
    """
    return Path(bootstrap_path).parent / Path(str(payload["results"])).name


def condition_estimates(
    bootstrap_path: Path,
    *,
    order: Sequence[str] | None = None,
) -> list[ConditionEstimate]:
    """Recompute per-condition pass@1 intervals for one run, in figure order.

    The unit table must hash to the recorded ``results_sha256``; the bootstrap reuses the
    recorded resample count, seed and alpha with the shared task index matrix of
    :func:`wishrec.harness.bootstrap.bootstrap_indices`, and each recomputed mean must equal
    the recorded ``pass_at_1``.
    """
    bootstrap_path = Path(bootstrap_path)
    payload = load_bootstrap(bootstrap_path)
    results_path = results_path_for(bootstrap_path, payload)
    if not results_path.is_file():
        raise ValueError(f"{bootstrap_path}: results file {results_path} not found")
    digest = sha256_file(results_path)
    if digest != payload["results_sha256"]:
        raise ValueError(
            f"{results_path}: sha256 {digest} does not match the {payload['results_sha256']} "
            f"recorded in {bootstrap_path}"
        )

    settings = payload["bootstrap"]
    task_means, _ = load_task_means(results_path)
    names = tuple(order) if order is not None else condition_order()
    missing = sorted(set(names) - set(task_means))
    if missing:
        raise ValueError(f"{results_path}: conditions {missing} have no results")
    tasks = sorted(task_means[names[0]])
    indices = bootstrap_indices(len(tasks), int(settings["resamples"]), int(settings["seed"]))

    estimates = []
    for name in names:
        values = np.array([task_means[name][task] for task in tasks], dtype=float)
        mean = float(values.mean())
        recorded = payload["conditions"].get(name, {}).get("pass_at_1")
        if recorded is None or not math.isclose(mean, float(recorded), abs_tol=1e-9):
            raise ValueError(
                f"{results_path}: recomputed pass@1 {mean:.6f} for {name} does not match "
                f"the recorded {recorded} in {bootstrap_path}"
            )
        low, high = paired_interval(values, indices, alpha=float(settings["alpha"]))
        estimates.append(ConditionEstimate(name, condition_group(name), mean, low, high))
    return estimates


def contrast_estimates(
    bootstrap_path: Path,
    *,
    order: Sequence[str] = CONTRAST_ORDER,
) -> list[ContrastEstimate]:
    """Read the recorded paired contrasts of one run in ``order``.

    A contrast recorded only in the opposite direction (both pilots record ``DISCARD-H3``)
    is negated with :func:`negate_contrast`; a name recorded in neither direction raises.
    """
    payload = load_bootstrap(bootstrap_path)
    by_name = {str(item["name"]): item for item in payload["contrasts"]}
    estimates: list[ContrastEstimate] = []
    missing: list[str] = []
    for name in order:
        a, _, b = name.partition("-")
        reverse = f"{b}-{a}"
        if name in by_name:
            estimates.append(_recorded_contrast(by_name[name]))
        elif reverse in by_name:
            estimates.append(negate_contrast(_recorded_contrast(by_name[reverse])))
        else:
            missing.append(name)
    if missing:
        raise ValueError(f"{bootstrap_path}: contrasts {missing} are not recorded")
    return estimates


def _recorded_contrast(item: Mapping[str, Any]) -> ContrastEstimate:
    """Build a :class:`ContrastEstimate` from one ``bootstrap.json`` contrast record."""
    return ContrastEstimate(
        name=str(item["name"]),
        a=str(item["a"]),
        b=str(item["b"]),
        difference=float(item["difference"]),
        ci_low=float(item["ci_low"]),
        ci_high=float(item["ci_high"]),
        excludes_zero=bool(item["excludes_zero"]),
    )


def negate_contrast(contrast: ContrastEstimate) -> ContrastEstimate:
    """Return ``b - a`` from a recorded ``a - b``: negate the difference and swap the limits."""
    return ContrastEstimate(
        name=f"{contrast.b}-{contrast.a}",
        a=contrast.b,
        b=contrast.a,
        difference=-contrast.difference,
        ci_low=-contrast.ci_high,
        ci_high=-contrast.ci_low,
        excludes_zero=contrast.excludes_zero,
    )


def pilot_primary_contrasts(bootstrap_path: Path) -> list[ContrastEstimate]:
    """Read the pilot's estimates of the P1-P4 contrasts in :data:`PRIMARY_ORDER`."""
    return contrast_estimates(bootstrap_path, order=PRIMARY_ORDER)


def heldout_primary_contrasts(confirmatory_path: Path) -> list[ContrastEstimate]:
    """Read the held-out P1-P4 estimates from ``confirmatory.json`` in :data:`PRIMARY_ORDER`.

    The artifact must use the preregistered cap rule and a 95% interval, and the unit table
    beside it must still hash to the recorded ``results_sha256``.
    """
    path = Path(confirmatory_path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: cannot read confirmatory artifact") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: confirmatory artifact must be a JSON object")
    for key in ("alpha", "cap_rule", "primary", "results", "results_sha256"):
        if key not in payload:
            raise ValueError(f"{path}: missing {key!r}")
    if not math.isclose(float(payload["alpha"]), FIGURE_ALPHA):
        raise ValueError(f"{path}: alpha {payload['alpha']} != {FIGURE_ALPHA}")
    if payload["cap_rule"] != PRIMARY_CAP_RULE:
        raise ValueError(f"{path}: cap rule {payload['cap_rule']!r} is not {PRIMARY_CAP_RULE!r}")
    results = path.parent / Path(str(payload["results"])).name
    if not results.is_file() or sha256_file(results) != payload["results_sha256"]:
        raise ValueError(f"{results}: sha256 does not match {path}")
    by_name = {str(item["name"]): item for item in payload["primary"]}
    missing = [name for name in PRIMARY_ORDER if name not in by_name]
    if missing:
        raise ValueError(f"{path}: primary contrasts {missing} are not recorded")
    estimates: list[ContrastEstimate] = []
    for name in PRIMARY_ORDER:
        item = by_name[name]
        low, high = float(item["ci_low"]), float(item["ci_high"])
        estimates.append(
            ContrastEstimate(
                name=name,
                a=str(item["a"]),
                b=str(item["b"]),
                difference=float(item["difference"]),
                ci_low=low,
                ci_high=high,
                excludes_zero=low > 0.0 or high < 0.0,
            )
        )
    return estimates


def primary_labels(contrasts: Sequence[ContrastEstimate]) -> list[str]:
    """Return Figure 3 row labels: the preregistered id (P1-P4) and the contrast."""
    return [f"P{index}  {contrast_label(item)}" for index, item in enumerate(contrasts, 1)]


def _save(figure: Figure, path: Path) -> None:
    """Write ``figure`` as a reproducible vector PDF (no creation date)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="pdf", metadata={"CreationDate": None, "Creator": None})


def plot_conditions(estimates: Sequence[ConditionEstimate], path: Path) -> Path:
    """Draw Figure 1: per-condition pass@1 (%) with 95% intervals and B1/H0 levels."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.transforms import blended_transform_factory

    by_name = {item.condition: item for item in estimates}
    for anchor in ("B1", "H0"):
        if anchor not in by_name:
            raise ValueError(f"Figure 1 needs the {anchor} condition")

    # Rows top to bottom with a half-row gap between groups.
    positions: list[float] = []
    y = 0.0
    previous_group: str | None = None
    for item in estimates:
        if previous_group is not None and item.group != previous_group:
            y += 0.5
        positions.append(-y)
        previous_group = item.group
        y += 1.0

    with plt.rc_context(RC_PARAMS):
        figure, axis = plt.subplots(figsize=CONDITIONS_SIZE_IN, layout="constrained")
        for level_name, style in (("B1", (0, (4, 2))), ("H0", (0, (1, 1.5)))):
            level = 100.0 * by_name[level_name].pass_at_1
            axis.axvline(level, color=OKABE_ITO["grey"], linewidth=0.7, linestyle=style, zorder=0)
            axis.text(
                level,
                1.0,
                f" {level_name} {level:.1f}",
                transform=blended_transform_factory(axis.transData, axis.transAxes),
                ha="left",
                va="bottom",
                fontsize=7,
                color=OKABE_ITO["grey"],
            )
        for row, item in zip(positions, estimates, strict=True):
            colour, marker = GROUP_STYLE[item.group]
            axis.errorbar(
                100.0 * item.pass_at_1,
                row,
                xerr=[
                    [100.0 * (item.pass_at_1 - item.ci_low)],
                    [100.0 * (item.ci_high - item.pass_at_1)],
                ],
                fmt=marker,
                color=colour,
                markersize=4,
                elinewidth=1.0,
                capsize=1.5,
                capthick=0.8,
            )
            # Point estimate in a right-hand column so it never collides with an interval.
            axis.text(
                1.01,
                row,
                f"{100.0 * item.pass_at_1:.1f}",
                transform=blended_transform_factory(axis.transAxes, axis.transData),
                ha="left",
                va="center",
                fontsize=7.5,
            )
        axis.set_yticks(
            positions,
            [f"{paper_name(e.condition)}  {DESCRIPTIONS.get(e.condition, '')}" for e in estimates],
        )
        axis.set_ylim(positions[-1] - 0.6, positions[0] + 0.6)
        axis.set_xlabel("pass@1 (%), 95% bootstrap interval")
        axis.set_xlim(*_padded_limits(estimates))
        axis.grid(axis="x", color="#E6E6E6", linewidth=0.5, zorder=-1)
        axis.set_axisbelow(True)
        _save(figure, path)
        plt.close(figure)
    return path


def _padded_limits(estimates: Sequence[ConditionEstimate]) -> tuple[float, float]:
    """Return x limits in percent that cover every interval, rounded out to 5 points."""
    low = min(100.0 * item.ci_low for item in estimates)
    high = max(100.0 * item.ci_high for item in estimates)
    return 5.0 * math.floor(low / 5.0 - 0.2), 5.0 * math.ceil(high / 5.0 + 0.2)


def format_pp(value: float) -> str:
    """Format a proportion as signed percentage points with one decimal and a true minus.

    Values that round to zero print as ``0.0`` (never ``-0.0``).
    """
    text = f"{100.0 * value:+.1f}"
    if text in ("+0.0", "-0.0"):
        return "0.0"
    return text.replace("-", "\N{MINUS SIGN}")


def format_interval(low: float, high: float) -> str:
    """Format a proportion interval as ``[low, high]`` in signed percentage points."""
    return f"[{format_pp(low)}, {format_pp(high)}]"


def contrast_rows(contrasts: Sequence[ContrastEstimate]) -> list[float]:
    """Return y positions (top row 0, downwards) with a half-row gap after the H0 block."""
    rows: list[float] = []
    y = 0.0
    for index, item in enumerate(contrasts):
        if index > 0 and item.b != "H0" and contrasts[index - 1].b == "H0":
            y += 0.5
        rows.append(-y)
        y += 1.0
    return rows


def plot_contrasts(
    v1: Sequence[ContrastEstimate],
    v2: Sequence[ContrastEstimate],
    path: Path,
    *,
    runs: tuple[str, str] = ("v1", "v2"),
    labels: Sequence[str] | None = None,
    height: float = 1.8,
) -> Path:
    """Draw a forest plot of two runs' paired contrasts (pp) with their values.

    Each contrast has one row: the first run's interval above the second run's on the left,
    and the recorded difference and interval of each run as text columns on the right, so
    the figure carries every plotted number.  Filled markers and bold values mark intervals
    that exclude zero.  Figure 2 uses the defaults (v1 above v2); Figure 3 passes
    ``runs=("pilot", "heldout")``, P1-P4 row ``labels`` and a smaller ``height``.
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    if [item.name for item in v1] != [item.name for item in v2]:
        raise ValueError("both runs' contrasts must list the same names in the same order")
    tick_labels = list(labels) if labels is not None else [contrast_label(i) for i in v2]
    if len(tick_labels) != len(v2):
        raise ValueError("one label per contrast is required")
    first, second = runs

    rows = contrast_rows(v2)
    offset = 0.17
    limits = (rows[-1] - 0.6, rows[0] + 0.6)

    with plt.rc_context(RC_PARAMS):
        figure, (axis, table) = plt.subplots(
            1,
            2,
            figsize=(TEXT_WIDTH_IN, height),
            layout="constrained",
            gridspec_kw={"width_ratios": (1.25, 1.0), "wspace": 0.0},
        )
        axis.axvline(0.0, color=OKABE_ITO["grey"], linewidth=0.7, zorder=0)
        for run, items, shift in ((first, v1, offset), (second, v2, -offset)):
            colour, marker = RUN_STYLE[run]
            for row, item in zip(rows, items, strict=True):
                axis.errorbar(
                    100.0 * item.difference,
                    row + shift,
                    xerr=[
                        [100.0 * (item.difference - item.ci_low)],
                        [100.0 * (item.ci_high - item.difference)],
                    ],
                    fmt=marker,
                    color=colour,
                    markerfacecolor=colour if item.excludes_zero else "white",
                    markeredgewidth=0.9,
                    markersize=3.5,
                    elinewidth=1.0,
                    capsize=1.5,
                    capthick=0.8,
                )
        axis.set_yticks(rows, tick_labels)
        axis.set_ylim(*limits)
        low = min(100.0 * item.ci_low for item in (*v1, *v2))
        high = max(100.0 * item.ci_high for item in (*v1, *v2))
        axis.set_xlim(5.0 * math.floor(low / 5.0 - 0.2), 5.0 * math.ceil(high / 5.0 + 0.2))
        axis.set_xlabel("paired difference in pass@1 (pp), 95% interval")
        axis.grid(axis="x", color="#E6E6E6", linewidth=0.5)
        axis.set_axisbelow(True)

        # Value columns: difference right-aligned, interval left-aligned after it.
        table.set_axis_off()
        table.set_xlim(0.0, 1.0)
        table.set_ylim(*limits)
        # (run, contrasts, x of the right edge of the difference, x of the column centre)
        columns = ((first, v1, 0.13, 0.25), (second, v2, 0.645, 0.76))
        for run, items, x, centre in columns:
            colour = RUN_STYLE[run][0]
            table.text(
                centre,
                1.0,
                RUN_LABELS[run],
                transform=table.get_xaxis_transform(),
                ha="center",
                va="bottom",
                color=colour,
            )
            for row, item in zip(rows, items, strict=True):
                weight = "bold" if item.excludes_zero else "normal"
                style = {"va": "center", "color": colour, "fontsize": 7.0, "fontweight": weight}
                table.text(x, row, format_pp(item.difference), ha="right", **style)
                table.text(
                    x + 0.02, row, format_interval(item.ci_low, item.ci_high), ha="left", **style
                )
        _save(figure, path)
        plt.close(figure)
    return path


def build_figures(
    *,
    v2_bootstrap: Path = DEFAULT_V2_BOOTSTRAP,
    v1_bootstrap: Path = DEFAULT_V1_BOOTSTRAP,
    confirmatory: Path = DEFAULT_CONFIRMATORY,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> list[Path]:
    """Load the runs' artifacts and write the three figure PDFs; return their paths."""
    output_dir = Path(output_dir)
    conditions = condition_estimates(v2_bootstrap)
    heldout = heldout_primary_contrasts(confirmatory)
    return [
        plot_conditions(conditions, output_dir / CONDITIONS_FIGURE),
        plot_contrasts(
            contrast_estimates(v1_bootstrap),
            contrast_estimates(v2_bootstrap),
            output_dir / CONTRASTS_FIGURE,
        ),
        plot_contrasts(
            pilot_primary_contrasts(v2_bootstrap),
            heldout,
            output_dir / HELDOUT_FIGURE,
            runs=("pilot", "heldout"),
            labels=primary_labels(heldout),
            height=1.3,
        ),
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    parser.add_argument("--v2-bootstrap", type=Path, default=DEFAULT_V2_BOOTSTRAP)
    parser.add_argument("--v1-bootstrap", type=Path, default=DEFAULT_V1_BOOTSTRAP)
    parser.add_argument("--confirmatory", type=Path, default=DEFAULT_CONFIRMATORY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)
    try:
        written = build_figures(
            v2_bootstrap=args.v2_bootstrap,
            v1_bootstrap=args.v1_bootstrap,
            confirmatory=args.confirmatory,
            output_dir=args.output_dir,
        )
    except ValueError as exc:
        parser.error(str(exc))
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
