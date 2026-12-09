"""Figures for the master report.

Every function returns a matplotlib Figure (or ``None`` when there is
nothing to draw) and never saves or closes it: the report builder decides
where each one goes.  Shared conventions:

* one colour job per figure — identity (leader / tied / worse / baseline),
  a single-hue sequential ramp for magnitude, or a blue–grey–red diverging
  ramp for signed quantities;
* the leader is a blue diamond, configurations statistically tied with it
  are blue circles, significantly worse ones are grey, the Mean baseline is
  an orange square — the same encoding in every ranking figure;
* every ranking figure lists configurations in the canonical order of
  :mod:`regression_v4.ranking`, labelled with the same ``S#``/``F#`` codes.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
import numpy as np
from scipy import stats as _stats
from scipy.cluster import hierarchy

from .statistics import (
    ALPHA,
    CandidateEvidence,
    TaskStatistics,
    bland_altman,
    format_p,
    lins_ccc,
    r2_score_safe,
    significance_stars,
)

# ----------------------------------------------------------------- palette
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
BLUE = "#257de0"
DARK_BLUE = "#1757ac"
LIGHT_BLUE = "#84b9f3"
ORANGE = "#f47230"
AQUA = "#00b894"
MUTED = "#a3abb3"

SEQUENTIAL = LinearSegmentedColormap.from_list(
    "report_sequential",
    ["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)
DIVERGING = LinearSegmentedColormap.from_list(
    "report_diverging",
    ["#0f4a96", "#338ced", "#9dc8f7", "#efefef", "#f5a3a3", "#ec4647", "#a32021"],
)

VERDICT_COLORS = {
    "Keep": BLUE,
    "Keep (weak evidence)": LIGHT_BLUE,
    "Redundant": AQUA,
    "Candidate for removal": MUTED,
}

PAGE_WIDTH = 8.0


def _font_families() -> list[str]:
    """A CJK-capable family first, DejaVu Sans as per-glyph fallback.

    Microsoft JhengHei has no glyphs for e.g. "−" or "≥"; listing concrete
    families in ``font.family`` lets matplotlib fall back glyph by glyph.
    """

    from matplotlib import font_manager

    available = {entry.name for entry in font_manager.fontManager.ttflist}
    families = [name for name in ("Microsoft JhengHei", "Noto Sans CJK TC", "Noto Sans TC", "Arial Unicode MS")
                if name in available][:1]
    families.append("DejaVu Sans")
    return families


def apply_style() -> None:
    fonts = list(matplotlib.rcParams.get("font.sans-serif", []))
    for name in ("Microsoft JhengHei", "Noto Sans CJK TC", "Arial Unicode MS", "DejaVu Sans"):
        if name not in fonts:
            fonts.append(name)
    matplotlib.rcParams.update(
        {
            "font.family": _font_families(),
            "font.sans-serif": fonts,
            "axes.unicode_minus": False,
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "legend.frameon": False,
            "axes.edgecolor": "#b8b8b8",
            "axes.linewidth": 0.8,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "figure.max_open_warning": 0,
            "savefig.dpi": 180,
        }
    )


apply_style()


# ----------------------------------------------------------------- helpers
def short(text: str, limit: int = 70) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def candidate_metrics(candidate: CandidateEvidence) -> Any:
    return getattr(candidate.payload, "metrics", None)


def _role(stats: TaskStatistics, candidate: CandidateEvidence) -> tuple[str, str, float]:
    """Colour, marker and size for a candidate in any ranking figure."""

    if candidate.key == stats.leader.key:
        return BLUE, "D", 6.5
    if candidate.model_id == "mean":
        return ORANGE, "s", 6.0
    if candidate.key in set(stats.tied_keys):
        return BLUE, "o", 6.0
    return MUTED, "o", 6.0


def _role_legend(stats: TaskStatistics, *, marked_label: str = "") -> list[Line2D]:
    handles = [
        Line2D([], [], color=BLUE, marker="D", ls="", ms=6, mec="white", label="Leader"),
        Line2D([], [], color=BLUE, marker="o", ls="", ms=6, mec="white",
               label=f"Not significantly worse (Holm p ≥ {ALPHA:g})"),
        Line2D([], [], color=MUTED, marker="o", ls="", ms=6, mec="white", label="Significantly worse"),
    ]
    if any(candidate.model_id == "mean" for candidate in stats.ranked):
        handles.append(Line2D([], [], color=ORANGE, marker="s", ls="", ms=6, mec="white", label="Mean baseline"))
    if marked_label:
        handles.append(Line2D([], [], color=INK, marker="o", ls="", ms=10, mfc="none", mew=0.9, label=marked_label))
    return handles


def _shown_rows(stats: TaskStatistics, top: int) -> list[CandidateEvidence]:
    rows = list(stats.ranked[:top])
    if stats.baseline_key and all(row.key != stats.baseline_key for row in rows):
        rows.append(next(row for row in stats.ranked if row.key == stats.baseline_key))
    return rows


def _positions(rows: Sequence[CandidateEvidence], stats: TaskStatistics, top: int) -> np.ndarray:
    positions = np.arange(len(rows), dtype=float)
    if len(rows) > top:
        positions[-1] += 0.7
    return positions


def _ci(stats: TaskStatistics, candidate: CandidateEvidence) -> tuple[float, float]:
    interval = stats.intervals[candidate.key]
    low = interval.ci_low if np.isfinite(interval.ci_low) else candidate.mean
    high = interval.ci_high if np.isfinite(interval.ci_high) else candidate.mean
    return max(0.0, low), high


def _finish_rank_axis(axis: plt.Axes, positions: np.ndarray, labels: Sequence[str]) -> None:
    axis.set_yticks(positions, labels)
    axis.set_ylim(positions.max() + 0.7, positions.min() - 0.7)
    axis.grid(axis="x")
    axis.set_axisbelow(True)
    axis.tick_params(axis="y", length=0)


# ------------------------------------------------------------ ranking views
def forest_plot(
    stats: TaskStatistics,
    *,
    title: str,
    xlabel: str,
    top: int = 20,
    marked_keys: Sequence[str] = (),
    marked_label: str = "",
) -> plt.Figure:
    """Mean fold NMAE with the corrected 95 % CI, canonical order."""

    rows = _shown_rows(stats, top)
    positions = _positions(rows, stats, top)
    figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 0.3 * len(rows) + 1.9))
    marked = set(marked_keys)
    for position, candidate in zip(positions, rows):
        color, marker, size = _role(stats, candidate)
        low, high = _ci(stats, candidate)
        axis.plot([low, high], [position, position], color=color, lw=1.8, solid_capstyle="round", zorder=2)
        axis.plot(candidate.mean, position, marker=marker, color=color, ms=size, mec="white", mew=1.0, zorder=3)
        if candidate.key in marked:
            axis.plot(candidate.mean, position, marker="o", ms=11, mfc="none", mec=INK, mew=0.9, zorder=4)
    axis.axvline(stats.leader.mean, color=BLUE, lw=0.8, ls=":", zorder=1)
    if stats.baseline_key:
        baseline = next(row for row in stats.ranked if row.key == stats.baseline_key)
        axis.axvline(baseline.mean, color=ORANGE, lw=0.8, ls="--", zorder=1)
    _finish_rank_axis(axis, positions, [short(row.label, 64) for row in rows])
    axis.set_xlabel(xlabel)
    axis.set_xlim(left=0)
    transform = blended_transform_factory(axis.transAxes, axis.transData)
    axis.text(1.02, positions.min() - 0.9, "Δ vs leader  Holm p", transform=transform, fontsize=7,
              color=INK_2, ha="left", va="bottom", weight="bold")
    for position, candidate in zip(positions, rows):
        comparison = stats.comparisons.get(candidate.key)
        if comparison is None:
            text = "leader"
        else:
            relative = comparison.test.mean / stats.leader.mean * 100 if stats.leader.mean else float("nan")
            text = f"{relative:+.1f}%  {format_p(comparison.p_holm)} {significance_stars(comparison.p_holm)}"
        axis.text(1.02, position, text, transform=transform, fontsize=7, color=INK, ha="left", va="center")
    handles = _role_legend(stats, marked_label=marked_label if marked else "")
    axis.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2 if len(handles) <= 4 else 3,
                fontsize=7, handletextpad=0.3, columnspacing=1.2)
    axis.set_title(title, pad=30 if len(rows) else 6)
    figure.tight_layout()
    return figure


def metric_panels(stats: TaskStatistics, *, title: str, top: int = 20) -> plt.Figure:
    """NMAE, R², RMSE and MAPE side by side, rows in the canonical order."""

    rows = _shown_rows(stats, top)
    positions = _positions(rows, stats, top)
    metrics = [candidate_metrics(row) for row in rows]
    panels = [
        ("Mean fold NMAE (95% CI)", [row.mean for row in rows], "lower is better"),
        ("R² (pooled out-of-fold)", [getattr(m, "diagnostic_r2", np.nan) for m in metrics], "higher is better"),
        ("RMSE (pooled)", [getattr(m, "rmse", np.nan) for m in metrics], "lower is better"),
        ("MAPE % (descriptive)", [getattr(m, "mape_percent", np.nan) for m in metrics], "lower is better"),
    ]
    figure, axes = plt.subplots(1, 4, figsize=(PAGE_WIDTH + 1.5, 0.28 * len(rows) + 1.8), sharey=True)
    for index, (axis, (name, values, direction)) in enumerate(zip(axes, panels)):
        for position, candidate, value in zip(positions, rows, values):
            color, marker, size = _role(stats, candidate)
            if index == 0:
                low, high = _ci(stats, candidate)
                axis.plot([low, high], [position, position], color=color, lw=1.6, solid_capstyle="round")
            if np.isfinite(value):
                axis.plot(value, position, marker=marker, color=color, ms=size - 0.5, mec="white", mew=0.8, zorder=3)
        if index == 1:
            axis.axvline(0, color=INK_2, lw=0.7)
        axis.set_title(name, fontsize=8.5)
        axis.set_xlabel(direction, fontsize=7, color=INK_2)
        axis.grid(axis="x")
        axis.set_axisbelow(True)
        axis.tick_params(axis="y", length=0)
    labels = [f"{row.label.split(' ', 1)[0]} {short(row.model_name, 22)}" for row in rows]
    axes[0].set_yticks(positions, labels)
    axes[0].set_ylim(positions.max() + 0.7, positions.min() - 0.7)
    figure.suptitle(title, x=0.01, ha="left", fontsize=9.5, weight="bold")
    figure.tight_layout()
    return figure


def critical_difference_diagram(
    stats: TaskStatistics, labels: Mapping[str, str], *, title: str
) -> plt.Figure | None:
    """Demšar (2006) diagram: mean Friedman ranks and the Nemenyi CD."""

    friedman = stats.friedman
    if friedman is None or not stats.friedman_keys:
        return None
    keys = list(stats.friedman_keys)
    ranks = np.asarray(friedman.mean_ranks, dtype=float)
    k = len(keys)
    cd = friedman.critical_difference
    order = list(np.argsort(ranks))
    half = math.ceil(k / 2)
    left, right = order[:half], order[half:][::-1]
    rows = max(len(left), len(right))
    figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 1.6 + 0.24 * rows))
    axis.axis("off")
    axis.hlines(0, 1, k, color=INK, lw=1.0)
    for rank in range(1, k + 1):
        axis.vlines(rank, 0, 0.07, color=INK, lw=0.8)
        axis.text(rank, 0.11, str(rank), ha="center", va="bottom", fontsize=7.5)
    spacing = 0.26
    start = 0.55
    for side, items in (("left", left), ("right", right)):
        for row, index in enumerate(items):
            y = -(start + spacing * row)
            edge = 0.55 if side == "left" else k + 0.45
            axis.plot([ranks[index], ranks[index], edge], [0, y, y], color=INK_2, lw=0.8)
            text = f"{short(labels.get(keys[index], keys[index]), 46)}  ({ranks[index]:.2f})"
            if side == "right":
                text = f"({ranks[index]:.2f})  {short(labels.get(keys[index], keys[index]), 46)}"
            axis.text(edge + (-0.05 if side == "left" else 0.05), y, text,
                      ha="right" if side == "left" else "left", va="center", fontsize=7.5)
    # cliques: maximal runs of candidates whose mean ranks differ by less than CD
    sorted_ranks = ranks[order]
    cliques: list[tuple[int, int]] = []
    if np.isfinite(cd):
        for i in range(k):
            j = i
            while j + 1 < k and sorted_ranks[j + 1] - sorted_ranks[i] < cd:
                j += 1
            if j > i and not any(a <= i and j <= b for a, b in cliques):
                cliques.append((i, j))
    for line, (i, j) in enumerate(cliques):
        y = -0.12 - 0.07 * line
        axis.plot([sorted_ranks[i] - 0.03, sorted_ranks[j] + 0.03], [y, y], color=INK, lw=3.0,
                  solid_capstyle="round")
    if np.isfinite(cd):
        axis.plot([1, 1 + cd], [0.42, 0.42], color=INK, lw=1.2)
        axis.vlines([1, 1 + cd], 0.38, 0.46, color=INK, lw=1.2)
        axis.text(1 + cd / 2, 0.48, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=7.5)
    lowest = -(start + spacing * max(rows - 1, 0)) - 0.2
    axis.set_ylim(min(lowest, -0.2 - 0.07 * len(cliques)), 0.7)
    axis.set_xlim(0.5, k + 0.5)
    axis.set_title(title)
    figure.tight_layout()
    return figure


def pairwise_heatmap(
    labels: Sequence[str],
    relative_delta: np.ndarray,
    p_holm: np.ndarray,
    *,
    title: str,
) -> plt.Figure:
    """Lower triangle: row minus column in % NMAE, stars from Holm p.

    Rows are in ranking order, so the row is (almost always) the worse one and
    the values are non-negative: a one-hue sequential scale shows the size.
    """

    k = len(labels)
    size = min(PAGE_WIDTH, 2.2 + 0.52 * k)
    figure, axis = plt.subplots(figsize=(size + 0.9, size))
    shown = np.array(relative_delta, dtype=float)
    shown[np.triu_indices(k)] = np.nan
    finite = shown[np.isfinite(shown)]
    if finite.size and finite.min() < 0:
        vmax = max(float(np.max(np.abs(finite))), 1e-9)
        image = axis.imshow(shown, cmap=DIVERGING, norm=TwoSlopeNorm(0.0, -vmax, vmax))
    else:
        vmax = max(float(finite.max()) if finite.size else 1.0, 1e-9)
        image = axis.imshow(shown, cmap=SEQUENTIAL, vmin=0.0, vmax=vmax)
    for i in range(k):
        for j in range(i):
            value = shown[i, j]
            if not np.isfinite(value):
                continue
            stars = significance_stars(p_holm[i, j])
            color = "white" if abs(value) > 0.55 * vmax else INK
            text = f"{value:+.1f}%" if abs(value) < 10 else f"{value:+.0f}%"
            axis.text(j, i, f"{text}\n{stars}", ha="center", va="center", fontsize=6.5, color=color)
    axis.set_xticks(range(k), labels, rotation=90)
    axis.set_yticks(range(k), labels)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0)
    bar = figure.colorbar(image, ax=axis, fraction=0.04, pad=0.02)
    bar.set_label("How much higher the row's NMAE is than the column's (%)", fontsize=7)
    bar.ax.tick_params(labelsize=7)
    axis.set_title(title)
    figure.tight_layout()
    return figure


def rank_transition(
    rows: Sequence[tuple[str, str, int, int, bool]],
    *,
    title: str,
) -> plt.Figure | None:
    """Slope chart: position by screening rank (left) to final rank (right).

    ``rows`` holds (screening code, final label, screening rank, final rank,
    is_leader)."""

    if len(rows) < 2:
        return None
    by_screen = sorted(rows, key=lambda row: (row[2], row[3]))
    left_position = {id(row): index for index, row in enumerate(by_screen)}
    figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 0.3 * len(rows) + 1.3))
    for row in rows:
        code, label, _screen, final, leader = row
        y0, y1 = left_position[id(row)], final - 1
        color = BLUE if leader else MUTED
        axis.plot([0, 1], [y0, y1], color=color, lw=2.0 if leader else 1.2, marker="o", ms=5,
                  mec="white", zorder=3 if leader else 2)
        axis.text(-0.03, y0, code, ha="right", va="center", fontsize=7.5)
        axis.text(1.03, y1, short(label, 62), ha="left", va="center", fontsize=7.5,
                  weight="bold" if leader else "normal")
    axis.set_xlim(-0.25, 1.9)
    axis.set_ylim(len(rows) - 0.4, -0.9)
    axis.axis("off")
    axis.text(0, -0.8, "Screening rank", ha="center", fontsize=8, color=INK_2)
    axis.text(1, -0.8, "Final rank", ha="center", fontsize=8, color=INK_2)
    axis.set_title(title)
    figure.tight_layout()
    return figure


def fold_strip(stats: TaskStatistics, *, title: str, xlabel: str, top: int = 12) -> plt.Figure:
    """Every fold evaluation per configuration, canonical order."""

    rows = list(stats.ranked[:top])
    positions = np.arange(len(rows), dtype=float)
    figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 0.36 * len(rows) + 1.4))
    rng = np.random.default_rng(7)
    axis.boxplot(
        [row.values for row in rows],
        positions=positions,
        orientation="horizontal",
        widths=0.55,
        showfliers=False,
        patch_artist=True,
        boxprops={"facecolor": "#f4f6f8", "edgecolor": "#9aa1a8", "linewidth": 0.8},
        whiskerprops={"color": "#9aa1a8", "linewidth": 0.8},
        capprops={"color": "#9aa1a8", "linewidth": 0.8},
        medianprops={"color": INK_2, "linewidth": 1.0},
    )
    for position, candidate in zip(positions, rows):
        color, marker, size = _role(stats, candidate)
        values = candidate.values
        jitter = rng.uniform(-0.16, 0.16, size=values.size)
        axis.scatter(values, position + jitter, s=14, color=color, alpha=0.75, linewidths=0, zorder=3)
        axis.plot(candidate.mean, position, marker="D", color=INK, ms=4.5, zorder=4)
    _finish_rank_axis(axis, positions, [short(row.label, 64) for row in rows])
    axis.set_xlabel(xlabel)
    axis.set_title(title)
    figure.tight_layout()
    return figure


def paired_delta_plot(
    items: Sequence[tuple[str, np.ndarray, str]],
    *,
    title: str,
    xlabel: str,
) -> plt.Figure | None:
    """Paired differences per item (e.g. augmentation minus original)."""

    if not items:
        return None
    figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 0.42 * len(items) + 1.4))
    rng = np.random.default_rng(11)
    positions = np.arange(len(items), dtype=float)
    for position, (label, deltas, note) in zip(positions, items):
        deltas = np.asarray(deltas, dtype=float)
        mean = float(np.mean(deltas)) if deltas.size else float("nan")
        color = BLUE if mean < 0 else ORANGE
        jitter = rng.uniform(-0.15, 0.15, size=deltas.size)
        axis.scatter(deltas, position + jitter, s=14, color=color, alpha=0.6, linewidths=0)
        axis.plot(mean, position, marker="D", color=INK, ms=5, zorder=3)
        transform = blended_transform_factory(axis.transAxes, axis.transData)
        axis.text(1.02, position, note, transform=transform, fontsize=7, va="center")
    axis.axvline(0, color=INK_2, lw=0.8, ls="--")
    _finish_rank_axis(axis, positions, [short(item[0], 60) for item in items])
    axis.set_xlabel(xlabel)
    axis.set_title(title)
    figure.tight_layout()
    return figure


def frequency_bars(labels: Sequence[str], counts: Sequence[int], *, title: str, xlabel: str) -> plt.Figure | None:
    if not labels:
        return None
    positions = np.arange(len(labels), dtype=float)
    figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 0.3 * len(labels) + 1.3))
    axis.barh(positions, counts, color=BLUE, height=0.62)
    for position, count in zip(positions, counts):
        axis.text(count, position, f" {count}", va="center", fontsize=7)
    _finish_rank_axis(axis, positions, [short(label, 80) for label in labels])
    axis.set_xlabel(xlabel)
    axis.set_title(title)
    figure.tight_layout()
    return figure


# -------------------------------------------------------- leader diagnostics
def prediction_diagnostics(
    truth: np.ndarray,
    prediction: np.ndarray,
    target_names: Sequence[str],
    *,
    title: str,
    per_figure: int = 3,
) -> list[plt.Figure]:
    """Agreement, residual, normality and Bland–Altman panels per output."""

    truth = np.asarray(truth, dtype=float).reshape(len(truth), -1)
    prediction = np.asarray(prediction, dtype=float).reshape(len(prediction), -1)
    figures: list[plt.Figure] = []
    for start in range(0, len(target_names), per_figure):
        names = list(target_names[start:start + per_figure])
        figure, axes = plt.subplots(len(names), 4, figsize=(PAGE_WIDTH + 2.0, 2.65 * len(names) + 0.6), squeeze=False)
        for row, name in enumerate(names):
            index = start + row
            actual, predicted = truth[:, index], prediction[:, index]
            finite = np.isfinite(actual) & np.isfinite(predicted)
            actual, predicted = actual[finite], predicted[finite]
            residual = actual - predicted
            ax_fit, ax_res, ax_qq, ax_ba = axes[row]
            low = float(min(actual.min(), predicted.min())) if actual.size else 0.0
            high = float(max(actual.max(), predicted.max())) if actual.size else 1.0
            ax_fit.scatter(actual, predicted, s=10, color=BLUE, alpha=0.6, linewidths=0)
            ax_fit.plot([low, high], [low, high], color=INK_2, lw=0.8, ls="--")
            mae = float(np.mean(np.abs(residual))) if residual.size else float("nan")
            ax_fit.text(
                0.03, 0.97,
                f"R² = {r2_score_safe(actual, predicted):.3f}\nCCC = {lins_ccc(actual, predicted):.3f}\n"
                f"MAE = {mae:.4g}\nn = {actual.size}",
                transform=ax_fit.transAxes, va="top", fontsize=7,
            )
            ax_fit.set(xlabel=f"Actual {short(name, 26)}", ylabel="Predicted")
            ax_res.scatter(predicted, residual, s=10, color=BLUE, alpha=0.6, linewidths=0)
            ax_res.axhline(0, color=INK_2, lw=0.8, ls="--")
            if predicted.size >= 10:
                edges = np.unique(np.quantile(predicted, np.linspace(0, 1, 9)))
                centres, medians = [], []
                for a, b in zip(edges[:-1], edges[1:]):
                    inside = (predicted >= a) & (predicted <= b)
                    if inside.sum() >= 3:
                        centres.append(float(np.median(predicted[inside])))
                        medians.append(float(np.median(residual[inside])))
                ax_res.plot(centres, medians, color=DARK_BLUE, lw=1.6)
            ax_res.set(xlabel="Predicted", ylabel="Residual (actual − predicted)")
            if residual.size >= 3 and np.std(residual) > 0:
                standardized = (residual - residual.mean()) / residual.std(ddof=1)
                (theoretical, ordered), (slope, intercept, _r) = _stats.probplot(standardized, dist="norm")
                ax_qq.scatter(theoretical, ordered, s=10, color=BLUE, alpha=0.6, linewidths=0)
                ax_qq.plot(theoretical, slope * theoretical + intercept, color=INK_2, lw=0.8, ls="--")
                if 3 <= residual.size <= 5000:
                    shapiro_p = float(_stats.shapiro(residual).pvalue)
                    ax_qq.text(0.03, 0.97, f"Shapiro–Wilk p = {format_p(shapiro_p)}", transform=ax_qq.transAxes,
                               va="top", fontsize=7)
            ax_qq.set(xlabel="Normal quantile", ylabel="Standardized residual")
            agreement = bland_altman(actual, predicted)
            mean_pair = (actual + predicted) / 2.0
            ax_ba.scatter(mean_pair, predicted - actual, s=10, color=BLUE, alpha=0.6, linewidths=0)
            ax_ba.axhline(agreement["bias"], color=INK, lw=1.0)
            for key in ("loa_low", "loa_high"):
                if np.isfinite(agreement[key]):
                    ax_ba.axhline(agreement[key], color=INK_2, lw=0.8, ls="--")
            ax_ba.text(
                0.03, 0.97,
                f"bias = {agreement['bias']:.3g}\n95% LoA {agreement['loa_low']:.3g} to {agreement['loa_high']:.3g}",
                transform=ax_ba.transAxes, va="top", fontsize=7,
            )
            ax_ba.set(xlabel="Mean of actual and predicted", ylabel="Predicted − actual")
            for axis in axes[row]:
                axis.grid(True)
                axis.set_axisbelow(True)
            if row == 0:
                ax_fit.set_title("Agreement", fontsize=8.5)
                ax_res.set_title("Residuals vs predicted", fontsize=8.5)
                ax_qq.set_title("Normal Q–Q", fontsize=8.5)
                ax_ba.set_title("Bland–Altman", fontsize=8.5)
        suffix = f" ({start // per_figure + 1}/{math.ceil(len(target_names) / per_figure)})" if len(target_names) > per_figure else ""
        figure.suptitle(title + suffix, x=0.01, ha="left", fontsize=9.5, weight="bold")
        figure.tight_layout()
        figures.append(figure)
    return figures


# ------------------------------------------------------------ data overview
def distribution_grid(columns: Sequence[tuple[str, np.ndarray]], *, title: str, max_panels: int = 16) -> plt.Figure | None:
    columns = [(name, np.asarray(values, dtype=float)) for name, values in columns][:max_panels]
    if not columns:
        return None
    ncols = min(4, len(columns))
    nrows = math.ceil(len(columns) / ncols)
    figure, axes = plt.subplots(nrows, ncols, figsize=(PAGE_WIDTH, 1.9 * nrows + 0.6), squeeze=False)
    for axis, (name, values) in zip(axes.ravel(), columns):
        values = values[np.isfinite(values)]
        if values.size:
            bins = min(30, max(5, int(np.sqrt(values.size))))
            axis.hist(values, bins=bins, color=BLUE, edgecolor="white", linewidth=0.5)
            skew = float(_stats.skew(values)) if values.size > 2 else float("nan")
            axis.text(0.98, 0.95, f"n={values.size}\nskew={skew:.2f}", transform=axis.transAxes,
                      ha="right", va="top", fontsize=6.5, color=INK_2)
        axis.set_title(short(name, 30), fontsize=8)
        axis.tick_params(labelsize=6.5)
    for axis in axes.ravel()[len(columns):]:
        axis.axis("off")
    figure.suptitle(title, x=0.01, ha="left", fontsize=9.5, weight="bold")
    figure.tight_layout()
    return figure


def correlation_heatmap(matrix: np.ndarray, labels: Sequence[str], *, title: str) -> plt.Figure:
    k = len(labels)
    size = min(PAGE_WIDTH, 2.4 + 0.36 * k)
    figure, axis = plt.subplots(figsize=(size + 0.9, size))
    image = axis.imshow(matrix, cmap=DIVERGING, vmin=-1, vmax=1)
    if k <= 16:
        for i in range(k):
            for j in range(k):
                value = matrix[i, j]
                if np.isfinite(value):
                    axis.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6,
                              color="white" if abs(value) > 0.6 else INK)
    short_labels = [short(label, 24) for label in labels]
    axis.set_xticks(range(k), short_labels, rotation=90, fontsize=6.5 if k > 16 else 7.5)
    axis.set_yticks(range(k), short_labels, fontsize=6.5 if k > 16 else 7.5)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0)
    bar = figure.colorbar(image, ax=axis, fraction=0.04, pad=0.02)
    bar.set_label("Spearman ρ", fontsize=7)
    axis.set_title(title)
    figure.tight_layout()
    return figure


# ------------------------------------------------------------ factor effects
def effect_size_bars(rows: Sequence[tuple[str, float, float]], *, title: str) -> plt.Figure | None:
    """(factor, partial η², p) — which configuration choice matters most."""

    rows = [row for row in rows if np.isfinite(row[1])]
    if not rows:
        return None
    rows = sorted(rows, key=lambda row: -row[1])
    positions = np.arange(len(rows), dtype=float)
    figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 0.42 * len(rows) + 1.3))
    axis.barh(positions, [row[1] for row in rows], color=BLUE, height=0.6)
    for position, (_factor, eta, p_value) in zip(positions, rows):
        axis.text(eta, position, f"  {eta:.2f}  (p {format_p(p_value)} {significance_stars(p_value)})",
                  va="center", fontsize=7.5)
    _finish_rank_axis(axis, positions, [row[0] for row in rows])
    axis.set_xlim(0, min(1.0, max(row[1] for row in rows) * 1.45 + 0.05))
    axis.set_xlabel("Partial η² (share of variation in log NMAE attributable to the factor)")
    axis.set_title(title)
    figure.tight_layout()
    return figure


def matched_effects_forest(rows: Sequence[Mapping[str, Any]], *, title: str) -> plt.Figure | None:
    """Median relative change of NMAE versus each factor's reference level."""

    if not rows:
        return None
    positions = np.arange(len(rows), dtype=float)
    figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 0.32 * len(rows) + 1.7))
    for position, row in zip(positions, rows):
        median = 100 * float(row["median_relative_change"])
        low, high = 100 * float(row["ci_low"]), 100 * float(row["ci_high"])
        significant = np.isfinite(row["p_holm"]) and row["p_holm"] < ALPHA
        color = (BLUE if median < 0 else ORANGE) if significant else MUTED
        axis.plot([low, high], [position, position], color=color, lw=1.8, solid_capstyle="round")
        axis.plot(median, position, "o", color=color, ms=6, mec="white", mew=0.8)
        transform = blended_transform_factory(axis.transAxes, axis.transData)
        axis.text(1.02, position, f"{int(row['pairs'])} pairs  {format_p(row['p_holm'])} {significance_stars(row['p_holm'])}",
                  transform=transform, fontsize=7, va="center")
    axis.axvline(0, color=INK_2, lw=0.8, ls="--")
    labels = [f"{row['factor']}: {row['level']} vs {row['reference']}" for row in rows]
    _finish_rank_axis(axis, positions, [short(label, 60) for label in labels])
    axis.set_xlabel("Median change in NMAE versus the reference level (%) — negative is better")
    axis.legend(
        handles=[
            Line2D([], [], color=BLUE, marker="o", ls="", label="Lower error (Holm p < 0.05)"),
            Line2D([], [], color=ORANGE, marker="o", ls="", label="Higher error (Holm p < 0.05)"),
            Line2D([], [], color=MUTED, marker="o", ls="", label="Not significant"),
        ],
        loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=7,
    )
    axis.set_title(title, pad=22)
    figure.tight_layout()
    return figure


# ---------------------------------------------------------------------- XAI
def _verdict_color(verdict: str) -> str:
    for prefix, color in VERDICT_COLORS.items():
        if verdict == prefix:
            return color
    return VERDICT_COLORS["Candidate for removal"] if verdict.startswith("Candidate") else MUTED


def importance_panels(explanation: Any, *, title: str, top: int = 30) -> plt.Figure:
    verdicts = sorted(explanation.verdicts, key=lambda item: item.shap_rank)[:top]
    has_loco = explanation.loco_folds is not None
    panels = 2 if has_loco else 1
    positions = np.arange(len(verdicts), dtype=float)
    figure, axes = plt.subplots(1, panels, figsize=(PAGE_WIDTH + (1.2 if has_loco else 0), 0.3 * len(verdicts) + 1.9),
                                sharey=True, squeeze=False)
    specs = [("pfi", "Permutation: ΔNMAE when shuffled")]
    if has_loco:
        specs.append(("loco", "Drop-column: ΔNMAE when removed and re-trained"))
    for axis, (kind, name) in zip(axes[0], specs):
        for position, verdict in zip(positions, verdicts):
            mean = getattr(verdict, f"{kind}_mean")
            low = getattr(verdict, f"{kind}_ci_low")
            high = getattr(verdict, f"{kind}_ci_high")
            color = _verdict_color(verdict.verdict)
            if np.isfinite(low) and np.isfinite(high):
                axis.plot([low, high], [position, position], color=color, lw=1.8, solid_capstyle="round")
            if np.isfinite(mean):
                axis.plot(mean, position, "o", color=color, ms=6, mec="white", mew=0.8, zorder=3)
        axis.axvline(0, color=INK_2, lw=0.8, ls="--")
        axis.set_title(name, fontsize=8.5)
        axis.grid(axis="x")
        axis.set_axisbelow(True)
        axis.tick_params(axis="y", length=0)
        axis.set_xlabel("Increase in held-out NMAE (95% CI)")
    axes[0][0].set_yticks(positions, [short(v.label, 34) for v in verdicts])
    axes[0][0].set_ylim(positions.max() + 0.7, positions.min() - 0.7)
    present = []
    for verdict in verdicts:
        key = verdict.verdict
        if key not in present:
            present.append(key)
    handles = [Line2D([], [], color=_verdict_color(key), marker="o", ls="", ms=6, label=key) for key in present]
    figure.legend(handles=handles, loc="upper right", ncol=len(handles), fontsize=7, bbox_to_anchor=(0.99, 0.995))
    figure.suptitle(title, x=0.01, ha="left", fontsize=9.5, weight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    return figure


def _swarm_offsets(values: np.ndarray, width: float = 0.38, bins: int = 40) -> np.ndarray:
    if values.size == 0:
        return values
    edges = np.linspace(values.min(), values.max() + 1e-12, bins + 1)
    index = np.clip(np.digitize(values, edges) - 1, 0, bins - 1)
    offsets = np.zeros_like(values, dtype=float)
    counts = np.bincount(index, minlength=bins)
    peak = max(1, counts.max())
    for b in range(bins):
        members = np.where(index == b)[0]
        if members.size == 0:
            continue
        order = np.arange(members.size) - (members.size - 1) / 2.0
        offsets[members] = order / peak * 2 * width / 2
    return offsets


def shap_summary(explanation: Any, target_index: int, *, title: str, top: int = 20) -> plt.Figure | None:
    values = explanation.shap_values
    if values is None or values.size == 0:
        return None
    phi = values[:, :, target_index]
    importance = np.mean(np.abs(phi), axis=0)
    order = list(np.argsort(-importance))[:top]
    rows = explanation.shap_rows
    features = explanation.X[rows]
    positions = np.arange(len(order), dtype=float)
    figure, (ax_bar, ax_swarm) = plt.subplots(
        1, 2, figsize=(PAGE_WIDTH + 0.6, 0.34 * len(order) + 1.7), sharey=True,
        gridspec_kw={"width_ratios": [1, 2.6]},
    )
    ax_bar.barh(positions, importance[order], color=BLUE, height=0.6)
    ax_bar.set_xlabel("Mean |SHAP| (target units)")
    ax_bar.grid(axis="x")
    ax_bar.set_axisbelow(True)
    color_map = LinearSegmentedColormap.from_list("shap_value", ["#1757ac", "#9dc8f7", "#d9d9d9", "#f5a3a3", "#c62f30"])
    image = None
    for position, j in zip(positions, order):
        column = features[:, j]
        ranks = _stats.rankdata(column) / max(len(column), 1)
        offsets = _swarm_offsets(phi[:, j])
        image = ax_swarm.scatter(phi[:, j], position + offsets, c=ranks, cmap=color_map, vmin=0, vmax=1,
                                 s=7, linewidths=0, alpha=0.85)
    ax_swarm.axvline(0, color=INK_2, lw=0.8)
    ax_swarm.set_xlabel("SHAP value (effect on prediction, target units)")
    ax_swarm.grid(axis="x")
    ax_swarm.set_axisbelow(True)
    ax_bar.set_yticks(positions, [short(explanation.feature_labels[j], 30) for j in order])
    ax_bar.set_ylim(positions.max() + 0.7, positions.min() - 0.7)
    ax_bar.tick_params(axis="y", length=0)
    if image is not None:
        bar = figure.colorbar(image, ax=ax_swarm, fraction=0.04, pad=0.02, ticks=[0, 1])
        bar.ax.set_yticklabels(["low", "high"], fontsize=7)
        bar.set_label("Input value (rank)", fontsize=7)
    figure.suptitle(title, x=0.01, ha="left", fontsize=9.5, weight="bold")
    figure.tight_layout()
    return figure


def shap_dependence(explanation: Any, target_index: int, *, title: str, top: int = 6) -> plt.Figure | None:
    values = explanation.shap_values
    if values is None or values.size == 0:
        return None
    phi = values[:, :, target_index]
    importance = np.mean(np.abs(phi), axis=0)
    order = list(np.argsort(-importance))[:top]
    features = explanation.X[explanation.shap_rows]
    ncols = 3
    nrows = math.ceil(len(order) / ncols)
    figure, axes = plt.subplots(nrows, ncols, figsize=(PAGE_WIDTH, 2.3 * nrows + 0.6), squeeze=False, sharey=True)
    for axis, j in zip(axes.ravel(), order):
        x = features[:, j]
        y = phi[:, j]
        axis.scatter(x, y, s=9, color=BLUE, alpha=0.55, linewidths=0)
        if np.unique(x).size >= 8:
            edges = np.unique(np.quantile(x, np.linspace(0, 1, 11)))
            centres, means = [], []
            for a, b in zip(edges[:-1], edges[1:]):
                inside = (x >= a) & (x <= b)
                if inside.sum() >= 3:
                    centres.append(float(np.mean(x[inside])))
                    means.append(float(np.mean(y[inside])))
            axis.plot(centres, means, color=INK, lw=1.4)
        axis.axhline(0, color=INK_2, lw=0.7)
        axis.set_xlabel(short(explanation.feature_labels[j], 30), fontsize=7.5)
        axis.grid(True)
        axis.set_axisbelow(True)
    for axis in axes[:, 0]:
        axis.set_ylabel("SHAP value")
    for axis in axes.ravel()[len(order):]:
        axis.axis("off")
    figure.suptitle(title, x=0.01, ha="left", fontsize=9.5, weight="bold")
    figure.tight_layout()
    return figure


def ale_grid(explanation: Any, target_index: int, *, title: str) -> plt.Figure | None:
    if not explanation.ale:
        return None
    features = list(explanation.ale)
    ncols = min(4, len(features))
    nrows = math.ceil(len(features) / ncols)
    figure, axes = plt.subplots(nrows, ncols, figsize=(PAGE_WIDTH, 2.1 * nrows + 0.9), squeeze=False, sharey=True)
    for axis, j in zip(axes.ravel(), features):
        grid, effect, _counts = explanation.ale[j]
        effect = np.asarray(effect).reshape(len(grid), -1)[:, target_index]
        axis.plot(grid, effect, color=BLUE, lw=2.0, label="ALE")
        if j in explanation.pdp:
            p_grid, pdp, _ice = explanation.pdp[j]
            pdp = np.asarray(pdp).reshape(len(p_grid), -1)[:, target_index]
            axis.plot(p_grid, pdp - np.mean(pdp), color=ORANGE, lw=1.2, ls="--", label="PDP (centred)")
        column = explanation.X[:, j]
        sample = column if column.size <= 400 else np.random.default_rng(3).choice(column, 400, replace=False)
        axis.plot(sample, np.zeros_like(sample), "|", color=INK_2, ms=5, alpha=0.35,
                  transform=blended_transform_factory(axis.transData, axis.transAxes))
        axis.axhline(0, color=INK_2, lw=0.6)
        axis.set_xlabel(short(explanation.feature_labels[j], 28), fontsize=7.5)
        axis.grid(True)
        axis.set_axisbelow(True)
    for axis in axes[:, 0]:
        axis.set_ylabel("Effect on prediction")
    for axis in axes.ravel()[len(features):]:
        axis.axis("off")
    handles = [Line2D([], [], color=BLUE, lw=2, label="ALE"),
               Line2D([], [], color=ORANGE, lw=1.2, ls="--", label="PDP (centred)")]
    figure.legend(handles=handles, loc="upper right", ncol=2, fontsize=7, bbox_to_anchor=(0.99, 0.995))
    figure.suptitle(title, x=0.01, ha="left", fontsize=9.5, weight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    return figure


def ice_plot(explanation: Any, target_index: int, *, title: str, top: int = 4) -> plt.Figure | None:
    features = [j for j in explanation.pdp][:top]
    if not features:
        return None
    ncols = min(2, len(features))
    nrows = math.ceil(len(features) / ncols)
    figure, axes = plt.subplots(nrows, ncols, figsize=(PAGE_WIDTH, 2.6 * nrows + 0.6), squeeze=False)
    for axis, j in zip(axes.ravel(), features):
        grid, pdp, ice = explanation.pdp[j]
        pdp = np.asarray(pdp).reshape(len(grid), -1)[:, target_index]
        ice = np.asarray(ice)
        if ice.ndim == 3:
            ice = ice[:, :, target_index]
        for curve in ice:
            axis.plot(grid, curve, color=MUTED, lw=0.6, alpha=0.45)
        axis.plot(grid, pdp, color=BLUE, lw=2.2)
        axis.set_xlabel(short(explanation.feature_labels[j], 30), fontsize=7.5)
        axis.set_ylabel("Prediction")
        axis.grid(True)
        axis.set_axisbelow(True)
    for axis in axes.ravel()[len(features):]:
        axis.axis("off")
    handles = [Line2D([], [], color=MUTED, lw=0.8, label="ICE (one row)"),
               Line2D([], [], color=BLUE, lw=2.2, label="PDP (average)")]
    figure.legend(handles=handles, loc="upper right", ncol=2, fontsize=7, bbox_to_anchor=(0.99, 0.995))
    figure.suptitle(title, x=0.01, ha="left", fontsize=9.5, weight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    return figure


def correlation_dendrogram(explanation: Any, threshold: float, *, title: str) -> plt.Figure | None:
    if explanation.linkage is None or len(explanation.feature_labels) < 3:
        return None
    labels = [short(label, 26) for label in explanation.feature_labels]
    k = len(labels)
    height = min(10.5, 0.26 * k + 1.8)
    figure, (ax_tree, ax_heat) = plt.subplots(
        1, 2, figsize=(PAGE_WIDTH + 0.8, height), gridspec_kw={"width_ratios": [1, 1.6]}
    )
    with plt.rc_context({"lines.linewidth": 1.0}):
        tree = hierarchy.dendrogram(
            explanation.linkage, orientation="left", labels=labels, ax=ax_tree,
            color_threshold=1.0 - threshold, above_threshold_color=MUTED, leaf_font_size=7,
        )
    ax_tree.axvline(1.0 - threshold, color=ORANGE, lw=0.8, ls="--")
    ax_tree.set_xlabel("1 − |Spearman ρ|")
    ax_tree.spines[["left", "top", "right"]].set_visible(False)
    leaves = tree["leaves"][::-1]
    matrix = np.asarray(explanation.correlation)[np.ix_(leaves, leaves)]
    image = ax_heat.imshow(matrix, cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
    ax_heat.set_xticks(range(k), [labels[i] for i in leaves], rotation=90, fontsize=6.5)
    ax_heat.set_yticks(range(k), [labels[i] for i in leaves], fontsize=6.5)
    ax_heat.spines[:].set_visible(False)
    ax_heat.tick_params(length=0)
    bar = figure.colorbar(image, ax=ax_heat, fraction=0.04, pad=0.02)
    bar.set_label("Spearman ρ", fontsize=7)
    figure.suptitle(title, x=0.01, ha="left", fontsize=9.5, weight="bold")
    figure.tight_layout()
    return figure


# ------------------------------------------------------------- Auto Digging
def digging_progress(
    stages: Sequence[tuple[str, Sequence[float]]],
    *,
    title: str,
) -> plt.Figure | None:
    stages = [(name, [v for v in values if np.isfinite(v)]) for name, values in stages]
    stages = [(name, values) for name, values in stages if values]
    if not stages:
        return None
    figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 3.4))
    rng = np.random.default_rng(5)
    best_so_far: list[float] = []
    for index, (_name, values) in enumerate(stages):
        values = np.asarray(values, dtype=float)
        axis.scatter(index + rng.uniform(-0.18, 0.18, values.size), values, s=14, color=MUTED, alpha=0.75,
                     linewidths=0, zorder=2)
        best_so_far.append(float(values.min()))
    axis.plot(range(len(stages)), best_so_far, color=BLUE, lw=2.0, marker="D", ms=5.5, mec="white", zorder=3)
    for index, value in enumerate(best_so_far):
        axis.text(index, value, f"  {value:.4g}", va="top", fontsize=7, color=INK)
    axis.set_xticks(range(len(stages)), [short(name, 18) for name, _ in stages], rotation=15, ha="right")
    axis.set_ylabel("Mean fold NMAE")
    axis.grid(axis="y")
    axis.set_axisbelow(True)
    axis.legend(
        handles=[Line2D([], [], color=MUTED, marker="o", ls="", label="Configuration evaluated in the stage"),
                 Line2D([], [], color=BLUE, marker="D", lw=2, label="Best in the stage")],
        loc="upper right", fontsize=7,
    )
    axis.set_title(title)
    figure.tight_layout()
    return figure
