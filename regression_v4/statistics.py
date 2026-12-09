"""Statistical comparison of cross-validated regression configurations.

Cross-validation folds share most of their training rows, so the fold scores of
one configuration are correlated and the naive standard error of their mean is
too small.  Every interval and test here therefore uses the variance correction
of Nadeau & Bengio (2003), in the repeated k-fold form of Bouckaert & Frank
(2004):

    Var_corrected = (1 / J + n_test / n_train) * s^2

where ``J`` is the number of fold evaluations (folds x repetitions) and ``s^2``
their sample variance.  Comparisons of two configurations are *paired*: they
use the per-fold difference of the two scores on identical test rows.

Several comparisons against one leader are adjusted with Holm's step-down
procedure (Holm, 1979).  A rank-based omnibus check across many configurations
uses the Friedman test with the Nemenyi critical difference (Demšar, 2006).
Factor effects (model, augmentation, loss, scaler, input set) are summarised
with a main-effects ANOVA on log NMAE, reporting partial eta squared, and with
matched paired differences against a reference level tested by the Wilcoxon
signed-rank test.

Everything is plain NumPy/SciPy so the packaged program needs no extra
dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats as _stats


ALPHA = 0.05
"""Significance level used throughout the report."""

FoldKey = tuple[int, int]
"""(repetition, fold) — the unit that pairs two configurations."""


# --------------------------------------------------------------------------
# Elementary tests
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TTestResult:
    mean: float
    se: float
    t: float
    df: int
    p_value: float
    ci_low: float
    ci_high: float
    n: int
    method: str

    @property
    def significant(self) -> bool:
        return bool(np.isfinite(self.p_value) and self.p_value < ALPHA)


def corrected_resampled_ttest(
    values: Sequence[float],
    test_train_ratio: float,
    *,
    alpha: float = ALPHA,
    null: float = 0.0,
) -> TTestResult:
    """One-sample corrected resampled t-test (Nadeau & Bengio, 2003).

    ``values`` are per-fold scores (or per-fold paired differences); the test
    is two-sided against ``null``.  With one value, or zero variance, the
    interval collapses and the p-value reflects only whether the mean differs
    from the null.
    """

    data = np.asarray([value for value in values if np.isfinite(value)], dtype=float)
    n = int(data.size)
    method = "corrected resampled t-test (Nadeau & Bengio 2003)"
    if n == 0:
        nan = float("nan")
        return TTestResult(nan, nan, nan, 0, nan, nan, nan, 0, method)
    mean = float(np.mean(data))
    if n == 1:
        return TTestResult(mean, float("nan"), float("nan"), 0, float("nan"), mean, mean, 1, method)
    variance = float(np.var(data, ddof=1))
    ratio = max(0.0, float(test_train_ratio))
    se = math.sqrt((1.0 / n + ratio) * variance)
    df = n - 1
    if se == 0.0:
        p_value = 0.0 if mean != null else 1.0
        return TTestResult(mean, 0.0, float("inf") if mean != null else 0.0, df, p_value, mean, mean, n, method)
    t_value = (mean - null) / se
    p_value = float(2.0 * _stats.t.sf(abs(t_value), df))
    half = float(_stats.t.ppf(1.0 - alpha / 2.0, df)) * se
    return TTestResult(mean, se, t_value, df, p_value, mean - half, mean + half, n, method)


def welch_corrected_ttest(
    first: Sequence[float],
    second: Sequence[float],
    first_ratio: float,
    second_ratio: float,
    *,
    alpha: float = ALPHA,
) -> TTestResult:
    """Unpaired comparison of two CV estimates when their folds differ.

    Used only when two configurations were scored on different rows (for
    example two input sets with different missing values), so no fold can be
    paired.  Each mean carries its own corrected variance; degrees of freedom
    follow Welch–Satterthwaite.  Mean is ``second - first``.
    """

    a = np.asarray([value for value in first if np.isfinite(value)], dtype=float)
    b = np.asarray([value for value in second if np.isfinite(value)], dtype=float)
    method = "Welch t-test on corrected CV variances (unpaired folds)"
    if a.size < 2 or b.size < 2:
        nan = float("nan")
        mean = float(np.mean(b) - np.mean(a)) if a.size and b.size else nan
        return TTestResult(mean, nan, nan, 0, nan, nan, nan, int(min(a.size, b.size)), method)
    va = (1.0 / a.size + max(0.0, first_ratio)) * float(np.var(a, ddof=1))
    vb = (1.0 / b.size + max(0.0, second_ratio)) * float(np.var(b, ddof=1))
    mean = float(np.mean(b) - np.mean(a))
    se = math.sqrt(va + vb)
    if se == 0.0:
        return TTestResult(mean, 0.0, float("inf"), 1, 0.0 if mean else 1.0, mean, mean, int(min(a.size, b.size)), method)
    df_num = (va + vb) ** 2
    df_den = (va**2) / max(a.size - 1, 1) + (vb**2) / max(b.size - 1, 1)
    df = max(1, int(round(df_num / df_den))) if df_den > 0 else int(a.size + b.size - 2)
    t_value = mean / se
    p_value = float(2.0 * _stats.t.sf(abs(t_value), df))
    half = float(_stats.t.ppf(1.0 - alpha / 2.0, df)) * se
    return TTestResult(mean, se, t_value, df, p_value, mean - half, mean + half, int(min(a.size, b.size)), method)


def wilcoxon_signed_rank(differences: Sequence[float]) -> float:
    """Two-sided Wilcoxon signed-rank p-value; NaN when it cannot be computed."""

    data = np.asarray([value for value in differences if np.isfinite(value)], dtype=float)
    if data.size < 2 or np.allclose(data, 0.0):
        return float("nan") if data.size < 2 else 1.0
    try:
        return float(_stats.wilcoxon(data, zero_method="zsplit", alternative="two-sided").pvalue)
    except ValueError:
        return float("nan")


def minimum_wilcoxon_p(n: int) -> float:
    """Smallest two-sided p-value the exact signed-rank test can reach with n pairs."""

    return float(2.0 / (2.0**n)) if n > 0 else 1.0


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values; NaN inputs stay NaN."""

    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(values.shape, np.nan)
    finite = np.where(np.isfinite(values))[0]
    if finite.size == 0:
        return adjusted
    order = finite[np.argsort(values[finite])]
    m = order.size
    running = 0.0
    for position, index in enumerate(order):
        candidate = min(1.0, (m - position) * values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    statistic: Callable[[np.ndarray], float] = np.mean,
    *,
    n_boot: int = 2000,
    alpha: float = ALPHA,
    seed: int = 12345,
    groups: Sequence[object] | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap interval; resamples whole groups when given."""

    data = np.asarray(values)
    if data.shape[0] < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    estimates = np.empty(n_boot)
    if groups is None:
        for index in range(n_boot):
            sample = data[rng.integers(0, data.shape[0], data.shape[0])]
            estimates[index] = statistic(sample)
    else:
        labels = np.asarray(groups, dtype=object)
        unique = list(dict.fromkeys(labels.tolist()))
        members = {label: np.where(labels == label)[0] for label in unique}
        for index in range(n_boot):
            chosen = rng.integers(0, len(unique), len(unique))
            rows = np.concatenate([members[unique[pick]] for pick in chosen])
            estimates[index] = statistic(data[rows])
    estimates = estimates[np.isfinite(estimates)]
    if estimates.size == 0:
        return (float("nan"), float("nan"))
    return (
        float(np.quantile(estimates, alpha / 2.0)),
        float(np.quantile(estimates, 1.0 - alpha / 2.0)),
    )


@dataclass(frozen=True)
class FriedmanResult:
    statistic: float
    p_value: float
    iman_davenport_f: float
    iman_davenport_p: float
    kendall_w: float
    mean_ranks: tuple[float, ...]
    n_blocks: int
    n_treatments: int
    critical_difference: float


def nemenyi_critical_difference(k: int, n_blocks: int, alpha: float = ALPHA) -> float:
    """Nemenyi critical difference of mean ranks (Demšar, 2006)."""

    if k < 2 or n_blocks < 1:
        return float("nan")
    q_alpha = float(_stats.studentized_range.ppf(1.0 - alpha, k, np.inf)) / math.sqrt(2.0)
    return q_alpha * math.sqrt(k * (k + 1) / (6.0 * n_blocks))


def friedman_test(matrix: np.ndarray, alpha: float = ALPHA) -> FriedmanResult | None:
    """Friedman test on a blocks x treatments matrix where lower is better."""

    data = np.asarray(matrix, dtype=float)
    if data.ndim != 2 or data.shape[0] < 2 or data.shape[1] < 3:
        return None
    if not np.isfinite(data).all():
        return None
    n, k = data.shape
    ranks = np.apply_along_axis(_stats.rankdata, 1, data)
    mean_ranks = ranks.mean(axis=0)
    chi2 = 12.0 * n / (k * (k + 1)) * (np.sum(mean_ranks**2) - k * (k + 1) ** 2 / 4.0)
    p_value = float(_stats.chi2.sf(chi2, k - 1))
    denominator = n * (k - 1) - chi2
    if denominator > 0:
        f_value = (n - 1) * chi2 / denominator
        f_p = float(_stats.f.sf(f_value, k - 1, (k - 1) * (n - 1)))
    else:
        f_value, f_p = float("inf"), 0.0
    kendall_w = float(chi2 / (n * (k - 1))) if n * (k - 1) else float("nan")
    return FriedmanResult(
        float(chi2),
        p_value,
        float(f_value),
        f_p,
        kendall_w,
        tuple(float(value) for value in mean_ranks),
        n,
        k,
        nemenyi_critical_difference(k, n, alpha),
    )


# --------------------------------------------------------------------------
# Main-effects ANOVA (Type II sums of squares, numpy least squares)
# --------------------------------------------------------------------------


def _design(frame: pd.DataFrame, factors: Sequence[str]) -> np.ndarray:
    parts = [np.ones((len(frame), 1))]
    for factor in factors:
        dummies = pd.get_dummies(frame[factor].astype(str), drop_first=True, dtype=float)
        if dummies.shape[1]:
            parts.append(dummies.to_numpy())
    return np.hstack(parts)


def _rss(design: np.ndarray, response: np.ndarray) -> tuple[float, int]:
    coefficients, _residuals, rank, _singular = np.linalg.lstsq(design, response, rcond=None)
    fitted = design @ coefficients
    return float(np.sum((response - fitted) ** 2)), int(rank)


def main_effects_anova(
    frame: pd.DataFrame,
    response: str,
    factors: Sequence[str],
    *,
    blocks: Sequence[str] = (),
) -> pd.DataFrame:
    """Type II main-effects ANOVA with optional nuisance block factors.

    Returns one row per factor with its sum of squares, degrees of freedom, F,
    p-value, partial eta squared (SS_factor / (SS_factor + SS_error)) and the
    share of the explainable variation.  Factors with a single level are
    reported with zero degrees of freedom and no test.
    """

    data = frame.dropna(subset=[response]).copy()
    active = [factor for factor in factors if data[factor].nunique() > 1]
    nuisance = [block for block in blocks if block in data and data[block].nunique() > 1]
    y = data[response].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = []
    if len(y) < 3 or not active:
        for factor in factors:
            rows.append({"factor": factor, "levels": int(data[factor].nunique()) if factor in data else 0,
                         "df": 0, "sum_sq": 0.0, "F": float("nan"), "p_value": float("nan"),
                         "partial_eta_sq": float("nan"), "share_of_explained": float("nan")})
        return pd.DataFrame(rows)
    full_terms = [*active, *nuisance]
    full_rss, full_rank = _rss(_design(data, full_terms), y)
    df_error = max(1, len(y) - full_rank)
    ms_error = full_rss / df_error
    sums: dict[str, tuple[float, int]] = {}
    for factor in active:
        reduced_terms = [term for term in full_terms if term != factor]
        reduced_rss, reduced_rank = _rss(_design(data, reduced_terms), y)
        sums[factor] = (max(0.0, reduced_rss - full_rss), max(0, full_rank - reduced_rank))
    explained = sum(value for value, _df in sums.values()) or float("nan")
    for factor in factors:
        if factor not in sums:
            rows.append({"factor": factor, "levels": int(data[factor].nunique()) if factor in data else 0,
                         "df": 0, "sum_sq": 0.0, "F": float("nan"), "p_value": float("nan"),
                         "partial_eta_sq": float("nan"), "share_of_explained": float("nan")})
            continue
        ss, df = sums[factor]
        f_value = (ss / df) / ms_error if df and ms_error > 0 else float("nan")
        p_value = float(_stats.f.sf(f_value, df, df_error)) if np.isfinite(f_value) else float("nan")
        rows.append(
            {
                "factor": factor,
                "levels": int(data[factor].nunique()),
                "df": df,
                "sum_sq": ss,
                "F": f_value,
                "p_value": p_value,
                "partial_eta_sq": ss / (ss + full_rss) if (ss + full_rss) > 0 else float("nan"),
                "share_of_explained": ss / explained if np.isfinite(explained) and explained > 0 else float("nan"),
            }
        )
    result = pd.DataFrame(rows)
    result.attrs["df_error"] = df_error
    result.attrs["n"] = len(y)
    return result


# --------------------------------------------------------------------------
# Candidate evidence and per-Target-Task comparison
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateEvidence:
    """Fold-level evidence for one configuration, ready for paired tests."""

    key: str
    label: str
    model_id: str
    model_name: str
    experiment_key: str
    experiment: str
    augmentation: str
    loss: str
    scaler: str
    fold_values: Mapping[FoldKey, float]
    fold_test_ids: Mapping[FoldKey, tuple[str, ...]]
    test_train_ratio: float
    observation_errors: Mapping[str, float] = field(default_factory=dict)
    stage: str = "screening"
    payload: Any = None

    @property
    def values(self) -> np.ndarray:
        return np.asarray([self.fold_values[key] for key in sorted(self.fold_values)], dtype=float)

    @property
    def mean(self) -> float:
        values = self.values
        return float(np.mean(values)) if values.size else float("nan")

    @property
    def distinct_partitions(self) -> int:
        return len({ids for ids in self.fold_test_ids.values()})

    def interval(self) -> TTestResult:
        return corrected_resampled_ttest(self.values, self.test_train_ratio)


def _paired_keys(first: CandidateEvidence, second: CandidateEvidence) -> list[FoldKey]:
    shared = sorted(set(first.fold_values).intersection(second.fold_values))
    return [
        key for key in shared
        if first.fold_test_ids.get(key) == second.fold_test_ids.get(key)
    ]


@dataclass(frozen=True)
class PairwiseComparison:
    reference_key: str
    other_key: str
    test: TTestResult
    wilcoxon_p: float
    win_rate: float
    paired: bool
    p_holm: float = float("nan")

    @property
    def significantly_worse(self) -> bool:
        """The other configuration is significantly worse than the reference."""

        return bool(np.isfinite(self.p_holm) and self.p_holm < ALPHA and self.test.mean > 0)

    @property
    def significantly_better(self) -> bool:
        return bool(np.isfinite(self.p_holm) and self.p_holm < ALPHA and self.test.mean < 0)


def compare_candidates(
    reference: CandidateEvidence, other: CandidateEvidence
) -> PairwiseComparison:
    """Difference ``other - reference`` in NMAE (positive = other is worse)."""

    keys = _paired_keys(reference, other)
    distinct = len({reference.fold_test_ids.get(key) for key in keys})
    if len(keys) >= 2 and distinct >= 2:
        differences = np.asarray(
            [other.fold_values[key] - reference.fold_values[key] for key in keys], dtype=float
        )
        test = corrected_resampled_ttest(differences, reference.test_train_ratio)
        return PairwiseComparison(
            reference.key,
            other.key,
            test,
            wilcoxon_signed_rank(differences),
            float(np.mean(differences < 0)) if differences.size else float("nan"),
            True,
        )
    shared_ids = sorted(set(reference.observation_errors).intersection(other.observation_errors))
    if len(keys) >= 1 and distinct == 1 and len(shared_ids) >= 5:
        # A single test partition (holdout or external): the only replication is
        # the test rows themselves, so compare per-observation errors.
        differences = np.asarray(
            [other.observation_errors[obs] - reference.observation_errors[obs] for obs in shared_ids],
            dtype=float,
        )
        mean = float(np.mean(differences))
        low, high = bootstrap_ci(differences)
        p_value = wilcoxon_signed_rank(differences)
        sd = float(np.std(differences, ddof=1)) if differences.size > 1 else float("nan")
        test = TTestResult(
            mean,
            sd / math.sqrt(differences.size) if differences.size > 1 else float("nan"),
            float("nan"),
            int(differences.size - 1),
            p_value,
            low,
            high,
            int(differences.size),
            "observation-level Wilcoxon signed-rank with bootstrap CI (single test split)",
        )
        return PairwiseComparison(reference.key, other.key, test, p_value,
                                  float(np.mean(differences < 0)), True)
    test = welch_corrected_ttest(
        reference.values, other.values, reference.test_train_ratio, other.test_train_ratio
    )
    return PairwiseComparison(reference.key, other.key, test, float("nan"), float("nan"), False)


@dataclass(frozen=True)
class TaskStatistics:
    task_key: str
    ranked: tuple[CandidateEvidence, ...]
    intervals: Mapping[str, TTestResult]
    comparisons: Mapping[str, PairwiseComparison]
    tied_keys: tuple[str, ...]
    baseline_key: str | None
    baseline_comparison: PairwiseComparison | None
    friedman: FriedmanResult | None
    friedman_keys: tuple[str, ...]
    stage: str

    @property
    def leader(self) -> CandidateEvidence:
        return self.ranked[0]

    def rank_of(self, key: str) -> int:
        for index, candidate in enumerate(self.ranked, start=1):
            if candidate.key == key:
                return index
        raise KeyError(key)


def analyze_task(
    task_key: str,
    candidates: Sequence[CandidateEvidence],
    *,
    baseline_model_id: str = "mean",
    max_friedman: int = 10,
    stage: str = "screening",
    presorted: bool = True,
) -> TaskStatistics:
    """Test every candidate against the leader.

    ``candidates`` are expected in ranking order (mean fold NMAE, then the
    caller's tie-breakers); pass ``presorted=False`` to sort them here.
    """

    if not candidates:
        raise ValueError("At least one candidate is required")
    ranked = (
        tuple(candidates)
        if presorted
        else tuple(sorted(candidates, key=lambda item: (item.mean, item.model_name, item.key)))
    )
    leader = ranked[0]
    intervals = {candidate.key: candidate.interval() for candidate in ranked}
    raw = [compare_candidates(leader, other) for other in ranked[1:]]
    baselines = [candidate for candidate in ranked if candidate.model_id == baseline_model_id]
    planned_key = baselines[0].key if baselines and baselines[0].key != leader.key else None
    # The leader-versus-baseline question is pre-planned and tested on its own,
    # so it is left out of the Holm family and keeps its unadjusted p-value.
    family = [comparison for comparison in raw if comparison.other_key != planned_key]
    family_adjusted = dict(
        zip((comparison.other_key for comparison in family),
            holm_adjust([comparison.test.p_value for comparison in family]))
    )
    adjusted = [
        family_adjusted.get(comparison.other_key, comparison.test.p_value) for comparison in raw
    ]
    comparisons: dict[str, PairwiseComparison] = {}
    for comparison, p_holm in zip(raw, adjusted):
        comparisons[comparison.other_key] = PairwiseComparison(
            comparison.reference_key,
            comparison.other_key,
            comparison.test,
            comparison.wilcoxon_p,
            comparison.win_rate,
            comparison.paired,
            float(p_holm),
        )
    tied = [leader.key] + [
        other.key for other in ranked[1:]
        if not comparisons[other.key].significantly_worse
    ]
    baselines = [candidate for candidate in ranked if candidate.model_id == baseline_model_id]
    baseline = None
    baseline_comparison = None
    if baselines and baselines[0].key != leader.key:
        baseline = baselines[0]
        # Leader minus baseline, unadjusted: this is the one pre-planned question.
        baseline_comparison = compare_candidates(baseline, leader)
    friedman = None
    friedman_keys: tuple[str, ...] = ()
    pool = [candidate for candidate in ranked if _paired_keys(leader, candidate)]
    pool = pool[:max_friedman]
    if len(pool) >= 3:
        keys = sorted(set.intersection(*(set(_paired_keys(leader, candidate)) for candidate in pool)))
        if len(keys) >= 2:
            matrix = np.asarray(
                [[candidate.fold_values[key] for candidate in pool] for key in keys], dtype=float
            )
            friedman = friedman_test(matrix)
            friedman_keys = tuple(candidate.key for candidate in pool)
    return TaskStatistics(
        task_key,
        ranked,
        intervals,
        comparisons,
        tuple(tied),
        baseline.key if baseline is not None else None,
        baseline_comparison,
        friedman,
        friedman_keys,
        stage,
    )


# --------------------------------------------------------------------------
# Factor effects
# --------------------------------------------------------------------------


FACTOR_REFERENCES: dict[str, str] = {
    "augmentation": "original",
    "loss": "mse",
    "scaler": "standard",
}


def matched_factor_effects(
    fold_frame: pd.DataFrame,
    factor: str,
    *,
    reference: str,
    match_on: Sequence[str],
    value: str = "nmae",
) -> pd.DataFrame:
    """Paired effect of each level of ``factor`` against ``reference``.

    Rows of ``fold_frame`` are fold evaluations.  Two rows are matched when
    they agree on every column of ``match_on`` (which must include the fold
    identity) and differ only in ``factor``.  The effect is the relative change
    ``level / reference - 1`` of NMAE, so -0.05 means 5 % lower error.
    """

    rows: list[dict[str, Any]] = []
    if factor not in fold_frame or fold_frame[factor].nunique() < 2:
        return pd.DataFrame(rows)
    keys = [column for column in match_on if column in fold_frame and column != factor]
    base = fold_frame[fold_frame[factor] == reference]
    if base.empty:
        return pd.DataFrame(rows)
    base = base.groupby(keys, dropna=False)[value].mean().rename("reference_value").reset_index()
    levels = [level for level in fold_frame[factor].dropna().unique() if level != reference]
    p_values = []
    for level in levels:
        other = fold_frame[fold_frame[factor] == level]
        other = other.groupby(keys, dropna=False)[value].mean().rename("level_value").reset_index()
        merged = other.merge(base, on=keys, how="inner")
        merged = merged[(merged["reference_value"] > 0) & np.isfinite(merged["level_value"])]
        if merged.empty:
            continue
        relative = merged["level_value"].to_numpy() / merged["reference_value"].to_numpy() - 1.0
        p_value = wilcoxon_signed_rank(relative)
        low, high = bootstrap_ci(relative, np.median)
        rows.append(
            {
                "factor": factor,
                "level": level,
                "reference": reference,
                "pairs": int(relative.size),
                "median_relative_change": float(np.median(relative)),
                "mean_relative_change": float(np.mean(relative)),
                "ci_low": low,
                "ci_high": high,
                "improved_share": float(np.mean(relative < 0)),
                "wilcoxon_p": p_value,
            }
        )
        p_values.append(p_value)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["p_holm"] = holm_adjust(frame["wilcoxon_p"].to_numpy())
    return frame


def significance_stars(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "n/a"
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "n.s."


def format_p(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "n/a"
    if p_value < 0.001:
        return "<0.001"
    return f"{p_value:.3f}"


# --------------------------------------------------------------------------
# Agreement statistics for the leader diagnostics
# --------------------------------------------------------------------------


def lins_ccc(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Lin's (1989) concordance correlation coefficient."""

    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    if a.size < 2:
        return float("nan")
    covariance = float(np.mean((a - a.mean()) * (p - p.mean())))
    denominator = float(a.var() + p.var() + (a.mean() - p.mean()) ** 2)
    return 2.0 * covariance / denominator if denominator > 0 else float("nan")


def bland_altman(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Bias and 95 % limits of agreement (Bland & Altman, 1986)."""

    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    difference = p - a
    bias = float(np.mean(difference))
    sd = float(np.std(difference, ddof=1)) if difference.size > 1 else float("nan")
    return {
        "bias": bias,
        "sd": sd,
        "loa_low": bias - 1.96 * sd,
        "loa_high": bias + 1.96 * sd,
    }


def r2_score_safe(actual: np.ndarray, predicted: np.ndarray) -> float:
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    total = float(np.sum((a - a.mean()) ** 2))
    if a.size < 2 or total <= 0:
        return float("nan")
    return 1.0 - float(np.sum((a - p) ** 2)) / total


def iter_pairs(values: Iterable[Any]) -> Iterable[tuple[Any, Any]]:
    items = list(values)
    for index, first in enumerate(items):
        for second in items[index + 1:]:
            yield first, second
