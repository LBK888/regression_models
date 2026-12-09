"""Master Markdown/PDF report for V4 benchmark evidence.

The report is one :class:`~regression_v4.report_document.Document` rendered to
both Markdown and PDF, so both read in the same order:

1. summary and how to read the report;
2. data and evaluation design (experiments, descriptive statistics,
   distributions, correlations);
3. per Target Task: the final ranking with corrected confidence intervals and
   Holm-adjusted tests against the leader, the same order in every chart,
   Friedman/Nemenyi rank analysis, pairwise comparisons, the screening stage
   when Confirmation was run, fold stability and leader diagnostics;
4. factor analysis (which configuration choice matters, and by how much);
5. explainability (XAI) and the Auto Digging trail when they were run;
6. external validation, conclusions, materials and methods, references.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import sys
import traceback
from typing import Any, Callable, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
# Same font list as the batch report, so Chinese sheet and column names in the
# figures render instead of falling back to empty boxes.
matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei",
    "Noto Sans CJK TC",
    "Arial Unicode MS",
    "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from . import report_figures as figures
from .confirmation import ConfirmationResult
from .domain import EvaluationConfig, EvaluationStrategy
from .evaluation import EvaluationResult
from .models import model_registry
from .ranking import TaskRanking, build_task_rankings, experiment_codes
from .report_document import Document
from .report_methods import Citations, MethodsContext, write_methods, write_references
from .statistics import (
    ALPHA,
    FACTOR_REFERENCES,
    CandidateEvidence,
    PairwiseComparison,
    TaskStatistics,
    compare_candidates,
    format_p,
    holm_adjust,
    main_effects_anova,
    matched_factor_effects,
    significance_stars,
)


class _ResilientPdfPages:
    """Contain PDF backend failures so already-written evidence artifacts survive."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.backend: PdfPages | None = None
        self.error: str | None = None

    def __enter__(self) -> "_ResilientPdfPages":
        try:
            self.backend = PdfPages(self.path)
        except Exception:
            self.error = traceback.format_exc()
        return self

    def savefig(self, *args: object, **kwargs: object) -> None:
        if self.backend is None or self.error is not None:
            return
        try:
            self.backend.savefig(*args, **kwargs)
        except Exception:
            self.error = traceback.format_exc()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> bool:
        if exc is not None and self.error is None:
            self.error = "".join(traceback.format_exception(exc_type, exc, tb))
        if self.backend is not None:
            try:
                self.backend.close()
            except Exception:
                if self.error is None:
                    self.error = traceback.format_exc()
        return exc is not None


@dataclass(frozen=True)
class ReportArtifacts:
    markdown_path: Path
    pdf_path: Path | None
    results_csv_path: Path
    fold_metrics_csv_path: Path
    prediction_csv_path: Path
    plot_paths: tuple[Path, ...]
    confirmation_csv_path: Path | None = None
    tuning_trials_csv_path: Path | None = None
    confirmation_fold_metrics_csv_path: Path | None = None
    confirmation_prediction_csv_path: Path | None = None
    external_results_csv_path: Path | None = None
    external_prediction_csv_path: Path | None = None
    run_manifest_path: Path | None = None
    dataset_audit_csv_path: Path | None = None
    experiment_catalog_csv_path: Path | None = None
    failures_csv_path: Path | None = None
    rendering_error_path: Path | None = None
    final_ranking_csv_path: Path | None = None
    statistics_csv_path: Path | None = None
    factor_effects_csv_path: Path | None = None
    anova_csv_path: Path | None = None
    descriptive_csv_path: Path | None = None
    xai_csv_path: Path | None = None
    auto_digging_csv_path: Path | None = None


@dataclass(frozen=True)
class NoEvidenceReportArtifacts:
    markdown_path: Path
    pdf_path: Path
    model_paths: tuple[Path, ...]


def build_no_evidence_report(
    output_folder: str | Path,
    config: EvaluationConfig,
    model_paths: Sequence[Path],
) -> NoEvidenceReportArtifacts:
    """Document a 0% holdout/final-only run without inventing evaluation scores."""

    output = Path(output_folder).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    markdown = output / "report.md"
    lines = [
        "# V4 Final-Fit Report — No Generalization Evidence",
        "",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        f"Evaluation strategy: `{config.strategy.value}`; test ratio: {config.test_size:.1%}.",
        "",
        "All available rows were used for fitting. No holdout or cross-validation predictions were produced, so this report intentionally contains no test R², MAE, RMSE, MAPE, model ranking, or winner claim.",
        "",
        "Training-set fit scores are omitted because they are not generalization evidence.",
        "",
        "## Saved model bundles",
        "",
        *[f"- `{path.name}`" for path in model_paths],
        "",
    ]
    markdown.write_text("\n".join(lines), encoding="utf-8")
    pdf_path = output / "report.pdf"
    with PdfPages(pdf_path) as pdf:
        figure = plt.figure(figsize=(8.27, 11.69))
        figure.text(0.08, 0.92, "V4 Final Fit", fontsize=22, weight="bold")
        figure.text(0.08, 0.86, "No generalization evidence", fontsize=16, color="#a23b28")
        figure.text(0.08, 0.79, f"Strategy: {config.strategy.value}; test ratio: {config.test_size:.1%}", fontsize=11)
        figure.text(
            0.08,
            0.70,
            "All available rows were used for fitting. No holdout or cross-validation\n"
            "predictions were generated. Training scores are intentionally omitted.",
            fontsize=11,
            linespacing=1.6,
        )
        figure.text(0.08, 0.58, f"Saved model bundles: {len(model_paths)}", fontsize=11)
        pdf.savefig(figure, bbox_inches="tight")
        plt.close(figure)
    return NoEvidenceReportArtifacts(markdown, pdf_path, tuple(model_paths))


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

PACKAGES = (
    "numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "torch", "xgboost", "lightgbm",
    "catboost", "tabpfn", "tabm", "pytabkit", "PyQt6",
)

FACTOR_NAMES = {
    "model": "Model architecture",
    "input_set": "Input set (experiment)",
    "augmentation": "Augmentation",
    "loss": "Loss",
    "scaler": "Scaler",
}


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_")[:60] or "figure"


def _g(value: float, digits: int = 4) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return f"{value:.{digits}g}" if np.isfinite(value) else "n/a"


def _signed(value: float, digits: int = 3) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return f"{value:+.{digits}g}" if np.isfinite(value) else "n/a"


def _pct(value: float, digits: int | None = None) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(value):
        return "n/a"
    if digits is None:
        digits = 1 if abs(value) >= 0.01 or value == 0 else 2 if abs(value) >= 0.001 else 3
    return f"{value * 100:+.{digits}f}%"


def _r2(value: float) -> str:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return "n/a"
    return f"{value:.3f}" if np.isfinite(value) else "n/a"


def _parameter_text(value: Any) -> str:
    """Compact ``{"alpha": 10.0}`` JSON into ``alpha=10``."""

    if value in (None, "", "{}"):
        return ""
    try:
        parameters = json.loads(value) if isinstance(value, str) else dict(value)
    except (TypeError, ValueError):
        return str(value)
    def text(item: Any) -> str:
        if isinstance(item, float):
            shown = _g(item)
            return shown if any(mark in shown for mark in ".en") else f"{shown}.0"
        return str(item)

    return ", ".join(f"{key}={text(item)}" for key, item in sorted(parameters.items()))


def code_of(candidate: CandidateEvidence) -> str:
    return candidate.label.split(" ", 1)[0]


def config_of(candidate: CandidateEvidence) -> str:
    parts = candidate.label.split(" ", 1)
    return parts[1] if len(parts) > 1 else candidate.label


def evidence_status(stats: TaskStatistics) -> tuple[str, str]:
    """Leader versus the Mean baseline: the one pre-planned question."""

    leader = stats.leader
    if leader.model_id == "mean":
        return "Inconclusive", "The Mean baseline is the leader: no model predicted better than the average."
    if stats.baseline_comparison is None or stats.baseline_key is None:
        return (
            "Inconclusive",
            "No Mean baseline was evaluated on the same splits, so skill over no-skill prediction was not tested.",
        )
    baseline = next(candidate for candidate in stats.ranked if candidate.key == stats.baseline_key)
    test = stats.baseline_comparison.test
    relative = -test.mean / baseline.mean if baseline.mean else float("nan")
    detail = (
        f"NMAE {_g(leader.mean)} versus {_g(baseline.mean)} for the Mean baseline "
        f"({relative:.1%} lower; difference {_signed(test.mean)}, 95% CI {_signed(test.ci_low)} to "
        f"{_signed(test.ci_high)}, p = {format_p(test.p_value)})."
    )
    if np.isfinite(test.ci_high) and test.ci_high < 0 and np.isfinite(test.p_value) and test.p_value < ALPHA:
        status = "Supported"
    elif test.mean < 0:
        status = "Promising but uncertain"
    elif np.isfinite(test.ci_low) and test.ci_low > 0:
        status = "Worse than baseline"
    else:
        status = "Inconclusive"
    return status, detail


def _folds_of(payload: Any) -> Sequence[Any]:
    if isinstance(payload, ConfirmationResult):
        return payload.outer_folds
    return getattr(payload, "folds", ())


def _experiment_of(payload: Any) -> Any:
    if isinstance(payload, ConfirmationResult):
        return payload.finalist.experiment
    return payload.experiment


def averaged_predictions(payload: Any) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold predictions averaged over repetitions, one row per observation."""

    truth: dict[str, np.ndarray] = {}
    sums: dict[str, np.ndarray] = {}
    counts: dict[str, int] = {}
    for fold in _folds_of(payload):
        for index, observation in enumerate(fold.observation_ids):
            prediction = np.asarray(fold.y_pred[index], dtype=float)
            truth.setdefault(observation, np.asarray(fold.y_true[index], dtype=float))
            sums[observation] = sums.get(observation, 0.0) + prediction
            counts[observation] = counts.get(observation, 0) + 1
    if not truth:
        return np.zeros((0, 1)), np.zeros((0, 1))
    keys = list(truth)
    actual = np.vstack([truth[key].reshape(1, -1) for key in keys])
    predicted = np.vstack([(sums[key] / counts[key]).reshape(1, -1) for key in keys])
    return actual, predicted


# --------------------------------------------------------------------------
# the builder
# --------------------------------------------------------------------------


class MasterReportBuilder:
    def __init__(
        self,
        results: Sequence[EvaluationResult],
        config: EvaluationConfig,
        confirmation_results: Sequence[ConfirmationResult] = (),
        external_results: Sequence[EvaluationResult] = (),
        dataset_audit_rows: Sequence[Mapping[str, object]] = (),
        experiment_audit_rows: Sequence[Mapping[str, object]] = (),
        failure_rows: Sequence[Mapping[str, object]] = (),
        *,
        explanations: Sequence[Any] = (),
        digging: Any = None,
        datasets: Mapping[str, tuple[np.ndarray, np.ndarray, Any]] | None = None,
        title: str = "Small-Data Regression Benchmark Report",
    ) -> None:
        if not results:
            raise ValueError("At least one evaluation result is required")
        self.results = tuple(results)
        self.config = config
        self.confirmation_results = tuple(confirmation_results)
        self.external_results = tuple(external_results)
        self.dataset_audit_rows = tuple(dict(row) for row in dataset_audit_rows)
        self.experiment_audit_rows = tuple(dict(row) for row in experiment_audit_rows)
        self.failure_rows = tuple(dict(row) for row in failure_rows)
        self.explanations = tuple(explanations)
        self.digging = digging
        self.datasets = dict(datasets or {})
        self.title = title
        self.figure_errors: list[str] = []
        self._plots: list[Path] = []
        self._figures_dir: Path | None = None
        self._section_number = 0

    # ------------------------------------------------------------ CSV rows
    @staticmethod
    def _json_ready(value: object) -> object:
        if isinstance(value, dict):
            return {str(key): MasterReportBuilder._json_ready(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [MasterReportBuilder._json_ready(item) for item in value]
        if hasattr(value, "value"):
            return MasterReportBuilder._json_ready(getattr(value, "value"))
        if isinstance(value, Path):
            return str(value)
        return value

    def _result_rows(
        self,
        results: Sequence[EvaluationResult] | None = None,
    ) -> list[dict[str, object]]:
        selected = self.results if results is None else results
        return [
            {
                "target_task": result.target_task_key,
                "experiment_key": result.experiment.stable_key,
                "experiment": result.experiment.display_name,
                "model_id": result.model_id,
                "model": result.model_name,
                "feature_structure": result.experiment.feature_structure.value,
                "structure_confirmed": result.experiment.structure_confirmed,
                "feature_groups": json.dumps(result.experiment.feature_groups, ensure_ascii=False),
                "evidence": result.evidence_label,
                "configuration": result.configuration,
                "loss": result.loss_id,
                "scaler": result.scaler_id,
                "augmentation": result.augmentation_id,
                "model_parameters": json.dumps(dict(result.model_parameters), ensure_ascii=False, sort_keys=True, default=str),
                "fold_evaluations": len(result.folds),
                "mean_fold_nmae": result.cv_nmae,
                "mae": result.metrics.mae,
                "rmse": result.metrics.rmse,
                "nmae": result.metrics.nmae,
                "mape_percent": result.metrics.mape_percent,
                "reported_r2": result.metrics.reported_r2,
                "diagnostic_r2": result.metrics.diagnostic_r2,
            }
            for result in selected
        ]

    def _prediction_rows(
        self,
        results: Sequence[EvaluationResult] | None = None,
    ) -> list[dict[str, object]]:
        selected = self.results if results is None else results
        rows: list[dict[str, object]] = []
        for result in selected:
            for fold in result.folds:
                for row_index, observation_id in enumerate(fold.observation_ids):
                    for target_index, target in enumerate(result.experiment.output_columns):
                        rows.append(
                            {
                                "target_task": result.target_task_key,
                                "experiment_key": result.experiment.stable_key,
                                "model_id": result.model_id,
                                "configuration": result.configuration,
                                "fold": fold.fold,
                                "repetition": fold.repetition,
                                "observation_id": observation_id,
                                "target": target,
                                "actual": float(fold.y_true[row_index, target_index]),
                                "predicted": float(fold.y_pred[row_index, target_index]),
                                "residual": float(fold.y_true[row_index, target_index] - fold.y_pred[row_index, target_index]),
                            }
                        )
        return rows

    def _fold_metric_rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for result in self.results:
            for fold in result.folds:
                rows.append(
                    {
                        "target_task": result.target_task_key,
                        "experiment_key": result.experiment.stable_key,
                        "model_id": result.model_id,
                        "configuration": result.configuration,
                        "fold": fold.fold,
                        "repetition": fold.repetition,
                        "loss": result.loss_id,
                        "scaler": result.scaler_id,
                        "augmentation": result.augmentation_id,
                        "mae": fold.metrics.mae,
                        "rmse": fold.metrics.rmse,
                        "nmae": fold.metrics.nmae,
                        "mape_percent": fold.metrics.mape_percent,
                        "reported_r2": fold.metrics.reported_r2,
                        "diagnostic_r2": fold.metrics.diagnostic_r2,
                    }
                )
        return rows

    def _confirmation_rows(self) -> list[dict[str, object]]:
        return [
            {
                "target_task": result.target_task_key,
                "candidate_key": result.finalist.candidate_key,
                "experiment_key": result.finalist.experiment.stable_key,
                "model_id": result.finalist.model_id,
                "model": result.finalist.screening_result.model_name,
                "feature_structure": result.finalist.experiment.feature_structure.value,
                "structure_confirmed": result.finalist.experiment.structure_confirmed,
                "feature_groups": json.dumps(result.finalist.experiment.feature_groups, ensure_ascii=False),
                "screening_rank": result.finalist.screening_rank,
                "model_family": result.finalist.model_family,
                "augmentation": result.augmentation_id,
                "outer_evaluations": len(result.outer_folds),
                "observations": result.n_observations,
                "groups": result.n_groups,
                "nmae": result.nmae,
                "nmae_ci_low": result.nmae_ci_low,
                "nmae_ci_high": result.nmae_ci_high,
                "mae": result.metrics.mae,
                "rmse": result.metrics.rmse,
                "mape_percent": result.metrics.mape_percent,
                "reported_r2": result.metrics.reported_r2,
                "diagnostic_r2": result.metrics.diagnostic_r2,
                "per_target_metrics": json.dumps(
                    [dict(row) for row in result.metrics.per_target],
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
            for result in self.confirmation_results
        ]

    def _tuning_rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for result in self.confirmation_results:
            for trial in result.tuning_trials:
                rows.append(
                    {
                        "target_task": result.target_task_key,
                        "candidate_key": result.finalist.candidate_key,
                        "model_id": result.finalist.model_id,
                        "augmentation": result.augmentation_id,
                        "outer_repeat": trial.outer_repeat,
                        "outer_fold": trial.outer_fold,
                        "trial": trial.trial,
                        "parameters": json.dumps(dict(trial.parameters), ensure_ascii=False, sort_keys=True),
                        "mean_inner_nmae": trial.mean_inner_nmae,
                        "effective_inner_folds": trial.effective_inner_folds,
                        "failed": trial.failed,
                    }
                )
        return rows

    def _confirmation_fold_rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for result in self.confirmation_results:
            for fold in result.outer_folds:
                rows.append(
                    {
                        "target_task": result.target_task_key,
                        "candidate_key": result.finalist.candidate_key,
                        "model_id": result.finalist.model_id,
                        "augmentation": result.augmentation_id,
                        "outer_repeat": fold.outer_repeat,
                        "outer_fold": fold.outer_fold,
                        "test_observations": len(fold.observation_ids),
                        "selected_parameters": json.dumps(
                            dict(fold.selected_parameters), ensure_ascii=False, sort_keys=True
                        ),
                        "selected_inner_nmae": fold.selected_inner_nmae,
                        "nmae": fold.nmae,
                        "mae": fold.metrics.mae,
                        "rmse": fold.metrics.rmse,
                        "mape_percent": fold.metrics.mape_percent,
                        "reported_r2": fold.metrics.reported_r2,
                        "diagnostic_r2": fold.metrics.diagnostic_r2,
                    }
                )
        return rows

    def _confirmation_prediction_rows(self) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for result in self.confirmation_results:
            for fold in result.outer_folds:
                for row_index, observation_id in enumerate(fold.observation_ids):
                    for target_index, target in enumerate(result.finalist.experiment.output_columns):
                        actual = float(fold.y_true[row_index, target_index])
                        predicted = float(fold.y_pred[row_index, target_index])
                        rows.append(
                            {
                                "target_task": result.target_task_key,
                                "candidate_key": result.finalist.candidate_key,
                                "model_id": result.finalist.model_id,
                                "augmentation": result.augmentation_id,
                                "outer_repeat": fold.outer_repeat,
                                "outer_fold": fold.outer_fold,
                                "observation_id": observation_id,
                                "target": target,
                                "actual": actual,
                                "predicted": predicted,
                                "residual": actual - predicted,
                            }
                        )
        return rows

    # ----------------------------------------------------------- analyses
    def _task_codes(self, rankings: Mapping[str, TaskRanking]) -> dict[str, str]:
        return {task_key: f"T{index}" for index, task_key in enumerate(rankings, start=1)}

    def _context_results(self) -> list[EvaluationResult]:
        """Results that are not ranked but define input-set codes (the Auto Digging trail)."""

        return list(self.digging.all_stage_results) if self.digging is not None else []

    def _records(self) -> dict[str, Any]:
        records: dict[str, Any] = {}
        for result in [*self._context_results(), *self.results]:
            records.setdefault(result.experiment.stable_key, result.experiment)
        for result in self.confirmation_results:
            records.setdefault(result.finalist.experiment.stable_key, result.finalist.experiment)
        return records

    def _fold_frame(self) -> pd.DataFrame:
        codes = experiment_codes([*self._context_results(), *self.results])
        rows = []
        for result in self.results:
            for fold in result.folds:
                rows.append(
                    {
                        "task": result.target_task_key,
                        "input_set": f"{result.target_task_key}:{codes.get(result.experiment.stable_key, '?')}",
                        "model": result.model_name,
                        "augmentation": result.augmentation_id,
                        "loss": result.loss_id,
                        "scaler": result.scaler_id,
                        "parameters": json.dumps(dict(result.model_parameters), sort_keys=True, default=str),
                        "repetition": int(fold.repetition),
                        "fold": int(fold.fold),
                        "nmae": float(fold.metrics.nmae),
                    }
                )
        frame = pd.DataFrame(rows)
        if frame.empty:
            return frame
        frame = frame[np.isfinite(frame["nmae"])].copy()
        frame["block"] = frame["task"] + "|" + frame["repetition"].astype(str) + "|" + frame["fold"].astype(str)
        frame["log_nmae"] = np.log(np.clip(frame["nmae"].to_numpy(dtype=float), 1e-12, None))
        return frame

    def _factor_analysis(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        frame = self._fold_frame()
        if frame.empty or len(frame) < 10:
            return pd.DataFrame(), pd.DataFrame()
        factors = [factor for factor in FACTOR_NAMES if frame[factor].nunique() > 1]
        anova = pd.DataFrame()
        if factors:
            try:
                anova = main_effects_anova(frame, "log_nmae", factors, blocks=("block",))
                anova["factor_name"] = anova["factor"].map(FACTOR_NAMES)
            except Exception as exc:
                self.figure_errors.append(f"ANOVA failed: {exc}")
                anova = pd.DataFrame()
        effects = []
        match_on = ["task", "input_set", "model", "augmentation", "loss", "scaler", "parameters", "repetition", "fold"]
        for factor, reference in FACTOR_REFERENCES.items():
            if factor not in frame or frame[factor].nunique() < 2 or reference not in set(frame[factor]):
                continue
            try:
                table = matched_factor_effects(frame, factor, reference=reference, match_on=match_on)
            except Exception as exc:
                self.figure_errors.append(f"Matched effects for {factor} failed: {exc}")
                continue
            if not table.empty:
                table["factor"] = FACTOR_NAMES.get(factor, factor)
                effects.append(table)
        effects_frame = pd.concat(effects, ignore_index=True) if effects else pd.DataFrame()
        return anova, effects_frame

    @staticmethod
    def _pairwise(stats: TaskStatistics, top: int = 8) -> tuple[list[CandidateEvidence], np.ndarray, np.ndarray, list[dict[str, Any]]]:
        rows = list(stats.ranked[:top])
        k = len(rows)
        delta = np.full((k, k), np.nan)
        adjusted = np.full((k, k), np.nan)
        comparisons: list[tuple[int, int, PairwiseComparison]] = []
        for i in range(k):
            for j in range(i + 1, k):
                comparisons.append((i, j, compare_candidates(rows[i], rows[j])))
        p_holm = holm_adjust([comparison.test.p_value for _i, _j, comparison in comparisons])
        records = []
        for (i, j, comparison), p_value in zip(comparisons, p_holm):
            base = rows[i].mean
            delta[j, i] = comparison.test.mean / base * 100 if base else np.nan
            adjusted[j, i] = p_value
            records.append(
                {
                    "reference": code_of(rows[i]),
                    "other": code_of(rows[j]),
                    "comparison": f"all pairs among the top {k}",
                    "mean_difference": comparison.test.mean,
                    "relative_difference": comparison.test.mean / base if base else np.nan,
                    "ci_low": comparison.test.ci_low,
                    "ci_high": comparison.test.ci_high,
                    "t": comparison.test.t,
                    "df": comparison.test.df,
                    "p_value": comparison.test.p_value,
                    "p_holm": float(p_value),
                    "wilcoxon_p": comparison.wilcoxon_p,
                    "win_rate_other": comparison.win_rate,
                    "paired": comparison.paired,
                    "method": comparison.test.method,
                }
            )
        return rows, delta, adjusted, records

    # ------------------------------------------------------------- figures
    def _figure(self, doc: Document, factory: Callable[[], Any], name: str, caption: str) -> str | None:
        try:
            figure = factory()
        except Exception as exc:
            self.figure_errors.append(f"{name}: {type(exc).__name__}: {exc}")
            return None
        if figure is None:
            return None
        assert self._figures_dir is not None
        path = self._figures_dir / f"{len(self._plots) + 1:02d}_{_slug(name)}.png"
        try:
            figure.savefig(path, dpi=170, bbox_inches="tight")
        except Exception as exc:
            self.figure_errors.append(f"{name} (PNG): {type(exc).__name__}: {exc}")
        self._plots.append(path)
        return doc.figure(figure, path, caption)

    def _figures_list(self, doc: Document, factory: Callable[[], Sequence[Any]], name: str, caption: str) -> list[str]:
        try:
            created = list(factory())
        except Exception as exc:
            self.figure_errors.append(f"{name}: {type(exc).__name__}: {exc}")
            return []
        labels = []
        for index, figure in enumerate(created, start=1):
            suffix = f" ({index}/{len(created)})" if len(created) > 1 else ""
            label = self._figure(doc, lambda figure=figure: figure, f"{name}_{index}", caption + suffix)
            if label:
                labels.append(label)
        return labels

    # ------------------------------------------------------------ sections
    def _section(self, doc: Document, title: str) -> None:
        self._section_number += 1
        doc.h2(f"{self._section_number}. {title}")

    def _summary(self, doc: Document, rankings: Mapping[str, TaskRanking], task_codes: Mapping[str, str]) -> None:
        doc.h1(self.title)
        configurations = len(self.results)
        experiments = len({result.experiment.stable_key for result in self.results})
        text = (
            f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}. Evaluation strategy: {self.config.strategy.value}. "
            f"{len(rankings)} Target Task(s), {experiments} experiment(s), {configurations} evaluated configuration(s)"
        )
        if self.confirmation_results:
            text += f", {len(self.confirmation_results)} confirmed by repeated nested cross-validation"
        text += "."
        if self.digging is not None:
            text += f" Configurations were chosen by Auto Digging ({self.digging.plan.budget} budget)."
        doc.p(text)
        doc.h2("Summary")
        bullets = []
        for task_key, ranking in rankings.items():
            stats = ranking.final
            leader = stats.leader
            interval = stats.intervals[leader.key]
            metrics = figures.candidate_metrics(leader)
            r2 = getattr(metrics, "diagnostic_r2", float("nan"))
            status, detail = evidence_status(stats)
            tied_keys = set(stats.tied_keys)
            tied = sum(
                1 for candidate in stats.ranked
                if candidate.key in tied_keys and candidate.key != leader.key and candidate.model_id != "mean"
            )
            provisional = (
                " (final comparison on fresh partitions not used by the search)"
                if self.digging is not None and ranking.final_stage == "screening"
                else " (provisional: screening evidence only)" if ranking.final_stage == "screening" else ""
            )
            bullets.append(
                f"{task_codes[task_key]} — {', '.join(ranking.outputs)}: best configuration {leader.label}; mean NMAE "
                f"{_g(leader.mean)} (95% CI {_g(max(0.0, interval.ci_low))}–{_g(interval.ci_high)}), R² {_g(r2, 3)}. "
                f"Versus the Mean baseline: {status}{provisional}. "
                + (
                    f"{tied} other model configuration(s) are not significantly worse than the leader (Mean baseline "
                    "excluded)."
                    if tied > 0 else "Every other model configuration is significantly worse than the leader."
                )
            )
        for explanation in self.explanations:
            removable = [v.label for v in explanation.verdicts if v.verdict.startswith("Candidate")]
            keep = [v.label for v in explanation.verdicts if v.verdict.startswith("Keep")]
            bullets.append(
                f"XAI {task_codes.get(explanation.task_key, '')}: inputs with evidence of use: {', '.join(keep) or 'none'}; "
                f"candidates for removal: {', '.join(removable) or 'none'}."
            )
        if self.digging is not None:
            for task_key in self.digging.choices:
                recommendation = self.digging.recommended(task_key)
                if recommendation is not None:
                    bullets.append(
                        f"Auto Digging recommendation for {task_codes.get(task_key, task_key)}: "
                        f"{recommendation.description} (ranked by {recommendation.stage}; this is the saved rank-1 model)."
                    )
        doc.bullets(bullets)
        doc.note(
            "How to read this report. Every configuration has a code used in all tables and figures: S# is its rank in "
            "the screening stage, F# its rank after repeated nested Confirmation; E# abbreviates the input set "
            "(listed in Table 1) and T# the Target Task. Rankings use the mean of the per-fold macro NMAE (lower is better); "
            "95% confidence intervals use the corrected resampled t statistic, and 'not significantly worse' means a "
            "Holm-adjusted p ≥ 0.05 against the leader. Leader: blue diamond; statistically tied: blue circle; "
            "significantly worse: grey; Mean baseline: orange square."
        )

    def _data_section(self, doc: Document, rankings: Mapping[str, TaskRanking], task_codes: Mapping[str, str]) -> list[dict[str, Any]]:
        self._section(doc, "Data and evaluation design")
        records = self._records()
        rows = []
        for task_key, ranking in rankings.items():
            ordered_codes = sorted(
                ranking.experiment_codes.items(),
                key=lambda item: int(item[1][1:]) if item[1][1:].isdigit() else 0,
            )
            for experiment_key, code in ordered_codes:
                record = records.get(experiment_key)
                if record is None:
                    continue
                rows.append(
                    [
                        task_codes[task_key],
                        code,
                        ", ".join(record.input_column_labels),
                        ", ".join(record.output_column_labels),
                        record.valid_rows or (len(self.datasets[experiment_key][0]) if experiment_key in self.datasets else ""),
                        record.feature_structure.value if hasattr(record.feature_structure, "value") else str(record.feature_structure),
                    ]
                )
        doc.table(
            ["Task", "Set", "Inputs", "Outputs", "Rows", "Structure"],
            rows,
            caption="Experiments: input sets (E#) and outputs per Target Task (T#).",
            widths=[0.5, 0.45, 4.0, 1.8, 0.5, 0.9],
        )
        descriptive = self._descriptive_rows()
        if descriptive:
            doc.table(
                ["Variable", "Role", "n", "Mean", "SD", "Min", "Median", "Max", "Skew", "CV %"],
                [
                    [row["variable"], row["role"], row["n"], _g(row["mean"]), _g(row["sd"]), _g(row["min"]),
                     _g(row["median"]), _g(row["max"]), _g(row["skewness"], 3), _g(row["cv_percent"], 3)]
                    for row in descriptive[:60]
                ],
                caption="Descriptive statistics of the variables (complete rows of the experiment where each first appears).",
                widths=[2.4, 0.6, 0.5, 0.8, 0.8, 0.8, 0.8, 0.8, 0.6, 0.6],
            )
            outputs = []
            seen: set[str] = set()
            for key, record in records.items():
                if key not in self.datasets:
                    continue
                y = np.asarray(self.datasets[key][1], dtype=float).reshape(len(self.datasets[key][1]), -1)
                for index, label in enumerate(record.output_column_labels):
                    if label not in seen and index < y.shape[1]:
                        seen.add(label)
                        outputs.append((label, y[:, index]))
            self._figure(
                doc,
                lambda: figures.distribution_grid(outputs, title="Distribution of the outputs"),
                "output_distributions",
                "Histograms of each output (complete rows). Strong skew favours robust scaling or a Huber/MAE loss; "
                "NMAE divides by the mean |y|, so outputs near zero inflate it.",
            )
            done: set[tuple[str, ...]] = set()
            for task_key, ranking in rankings.items():
                candidates = [key for key in ranking.experiment_codes if key in self.datasets and key in records]
                if not candidates:
                    continue
                key = max(candidates, key=lambda item: len(records[item].input_columns))
                record = records[key]
                X, y = self.datasets[key][0], self.datasets[key][1]
                labels = list(record.input_column_labels)[: max(2, 30 - len(record.output_column_labels))]
                matrix = np.hstack([
                    np.asarray(X, dtype=float)[:, : len(labels)],
                    np.asarray(y, dtype=float).reshape(len(y), -1),
                ])
                labels = labels + list(record.output_column_labels)
                signature = tuple(labels)
                if signature in done or matrix.shape[1] < 2:
                    continue
                done.add(signature)

                def make(matrix: np.ndarray = matrix, labels: list[str] = labels, code: str = task_codes[task_key]) -> Any:
                    rho = scipy_stats.spearmanr(matrix, nan_policy="omit").statistic
                    rho = np.atleast_2d(np.asarray(rho, dtype=float))
                    if rho.shape != (len(labels), len(labels)):
                        rho = np.array([[1.0, float(rho[0, 0])], [float(rho[0, 0]), 1.0]]) if rho.size == 1 else rho
                    return figures.correlation_heatmap(rho, labels, title=f"Spearman correlations — {code}")

                self._figure(
                    doc,
                    make,
                    f"correlation_{task_codes[task_key]}",
                    f"Spearman rank correlations among the inputs and outputs of the largest input set of "
                    f"{task_codes[task_key]}. Strongly correlated inputs share information: removing one rarely hurts, and "
                    "single-input importances understate them (see the XAI section).",
                )
        folds = self.config.screening_folds
        repeats = self.config.repetitions
        if self.config.strategy == EvaluationStrategy.HOLDOUT:
            design = f"a single holdout split with {self.config.test_size:.0%} of the rows as test set"
        else:
            design = (
                f"{folds}-fold cross-validation"
                + (f" repeated {repeats} times with a new random partition per repetition" if repeats > 1 else "")
                + f" ({folds * repeats} paired fold evaluations per configuration)"
            )
        text = f"Screening used {design}; every configuration of a Target Task saw identical splits."
        if self.confirmation_results:
            text += (
                f" Promoted configurations were re-evaluated with {self.config.confirmation_repeats} × "
                f"{self.config.confirmation_folds}-fold nested cross-validation (inner {self.config.confirmation_inner_folds} "
                f"folds, up to {self.config.confirmation_tuning_budget} tuning candidates)."
            )
        doc.p(text + " Details are in Materials and methods.")
        return descriptive

    def _descriptive_rows(self) -> list[dict[str, Any]]:
        records = self._records()
        seen: dict[str, dict[str, Any]] = {}
        for key, record in records.items():
            data = self.datasets.get(key)
            if data is None:
                continue
            X = np.asarray(data[0], dtype=float)
            y = np.asarray(data[1], dtype=float).reshape(len(data[1]), -1)
            for role, labels, matrix in (("input", record.input_column_labels, X), ("output", record.output_column_labels, y)):
                for index, label in enumerate(labels):
                    if label in seen or index >= matrix.shape[1]:
                        continue
                    values = matrix[:, index]
                    values = values[np.isfinite(values)]
                    if values.size == 0:
                        continue
                    mean = float(np.mean(values))
                    sd = float(np.std(values, ddof=1)) if values.size > 1 else float("nan")
                    seen[label] = {
                        "variable": label,
                        "role": role,
                        "n": int(values.size),
                        "mean": mean,
                        "sd": sd,
                        "min": float(np.min(values)),
                        "q1": float(np.quantile(values, 0.25)),
                        "median": float(np.median(values)),
                        "q3": float(np.quantile(values, 0.75)),
                        "max": float(np.max(values)),
                        "skewness": float(scipy_stats.skew(values)) if values.size > 2 else float("nan"),
                        "cv_percent": abs(sd / mean) * 100 if mean else float("nan"),
                    }
        return sorted(seen.values(), key=lambda row: (row["role"] != "output", row["variable"]))

    def _ranking_table(self, doc: Document, stats: TaskStatistics, caption: str, top: int = 15) -> None:
        rows = list(stats.ranked[:top])
        if stats.baseline_key and all(row.key != stats.baseline_key for row in rows):
            rows.append(next(row for row in stats.ranked if row.key == stats.baseline_key))
        table = []
        for candidate in rows:
            interval = stats.intervals[candidate.key]
            comparison = stats.comparisons.get(candidate.key)
            metrics = figures.candidate_metrics(candidate)
            if comparison is None:
                delta, p_text, stars = "leader", "", ""
            else:
                test = comparison.test
                delta = f"{_signed(test.mean)} [{_signed(test.ci_low)}, {_signed(test.ci_high)}]"
                p_text, stars = format_p(comparison.p_holm), significance_stars(comparison.p_holm)
            table.append(
                [
                    stats.rank_of(candidate.key),
                    code_of(candidate),
                    config_of(candidate),
                    f"{_g(candidate.mean)} [{_g(max(0.0, interval.ci_low))}, {_g(interval.ci_high)}]",
                    delta,
                    p_text,
                    stars,
                    _r2(getattr(metrics, "diagnostic_r2", np.nan)),
                    _g(getattr(metrics, "mae", np.nan)),
                    _g(getattr(metrics, "rmse", np.nan)),
                    _g(getattr(metrics, "mape_percent", np.nan), 3),
                ]
            )
        doc.table(
            ["#", "Code", "Configuration", "Mean NMAE [95% CI]", "Δ vs leader [95% CI]", "Holm p", "", "R²", "MAE", "RMSE", "MAPE %"],
            table,
            caption=caption,
            widths=[0.3, 0.45, 2.7, 1.5, 1.65, 0.6, 0.4, 0.55, 0.65, 0.65, 0.55],
        )

    def _details_table(self, doc: Document, stats: TaskStatistics, top: int = 10) -> None:
        rows = []
        for candidate in stats.ranked[:top]:
            payload = candidate.payload
            if isinstance(payload, ConfirmationResult):
                selections: dict[str, int] = {}
                for fold in payload.outer_folds:
                    key = ", ".join(f"{k}={v}" for k, v in sorted(dict(fold.selected_parameters).items())) or "defaults"
                    selections[key] = selections.get(key, 0) + 1
                common = max(selections.items(), key=lambda item: item[1]) if selections else ("defaults", 0)
                detail = (
                    f"{payload.finalist.screening_result.configuration}; most often selected in the inner loop: "
                    f"{common[0]} ({common[1]}/{len(payload.outer_folds)} outer folds)"
                )
                experiment = payload.finalist.experiment.display_name
            else:
                detail = payload.configuration
                experiment = payload.experiment.display_name
            rows.append([code_of(candidate), detail, experiment])
        doc.table(
            ["Code", "Settings", "Inputs → outputs"],
            rows,
            caption="Full settings of the top configurations.",
            widths=[0.5, 4.2, 3.0],
        )

    def _task_section(
        self,
        doc: Document,
        number: int,
        task_key: str,
        ranking: TaskRanking,
        task_codes: Mapping[str, str],
        statistics_rows: list[dict[str, Any]],
    ) -> None:
        code = task_codes[task_key]
        stats = ranking.final
        stage_name = "repeated nested Confirmation" if ranking.final_stage == "confirmation" else "screening"
        doc.h2(f"{self._section_number}.{number} Target Task {code}: {', '.join(ranking.outputs)}")
        evaluations = len(stats.leader.fold_values)
        doc.p(
            f"Final ranking from the {stage_name} stage: {len(stats.ranked)} configuration(s), {evaluations} fold evaluation(s) "
            f"each. Input sets: " + "; ".join(f"{e} = {name}" for e, name in ranking.experiment_names.items()) + "."
        )
        status, detail = evidence_status(stats)
        if evaluations < 10 and self.config.strategy != EvaluationStrategy.HOLDOUT:
            doc.note(
                f"Statistical power is low: each configuration has only {evaluations} fold evaluations, and the corrected "
                f"test then has {max(evaluations - 1, 1)} degrees of freedom. Many configurations will be 'not significantly "
                "worse' simply because the data cannot separate them. Raising 'Repeat each model' to 5 or more (at least "
                "15 fold evaluations) narrows the intervals."
            )
        tied = [key for key in stats.tied_keys if key != stats.leader.key]
        tied_codes = [code_of(candidate) for candidate in stats.ranked if candidate.key in set(tied)]
        doc.p(
            f"Leader: {stats.leader.label}. Evidence Status versus the Mean baseline: {status}"
            + (
                " (Auto Digging final comparison on fresh partitions)"
                if self.digging is not None and ranking.final_stage == "screening"
                else " (provisional — screening evidence is selection-biased)" if ranking.final_stage == "screening" else ""
            )
            + f". {detail} "
            + (
                f"Not significantly worse than the leader (Holm p ≥ {ALPHA:g}): {', '.join(tied_codes)}."
                if tied_codes else "All other configurations are significantly worse than the leader."
            )
        )
        self._ranking_table(
            doc,
            stats,
            f"Final ranking of {code} ({stage_name}). Δ is the paired difference in mean fold NMAE (configuration − leader) "
            "with its corrected 95% CI; Holm p adjusts for the comparisons with the leader (the Mean baseline row is the "
            "pre-planned, unadjusted test). * p<0.05, ** p<0.01, *** p<0.001, n.s. not significant. R², MAE, RMSE and MAPE "
            "are pooled over all out-of-fold predictions.",
        )
        self._details_table(doc, stats)
        prefix = f"{code}_{ranking.final_stage}"
        self._figure(
            doc,
            lambda: figures.forest_plot(
                stats,
                title=f"{code} final ranking — mean fold NMAE with corrected 95% CI",
                xlabel="Mean fold macro NMAE (lower is better)",
            ),
            f"{prefix}_forest",
            f"Final ranking of {code}. Points: mean fold NMAE; bars: corrected resampled 95% CI (Nadeau & Bengio, 2003). "
            "Right column: difference to the leader and Holm-adjusted p. Dotted line: leader; dashed orange line: Mean baseline.",
        )
        self._figure(
            doc,
            lambda: figures.metric_panels(stats, title=f"{code} — every metric in the same (final) order"),
            f"{prefix}_metrics",
            "The same configurations, in the same order as the final ranking, on four metrics. Only NMAE determines the "
            "order; a configuration can rank differently on R², RMSE or MAPE, which is expected and not an inconsistency.",
        )
        friedman = stats.friedman
        if friedman is not None:
            doc.p(
                f"Friedman test over the top {friedman.n_treatments} configurations with {friedman.n_blocks} fold evaluations as "
                f"blocks: χ²({friedman.n_treatments - 1}) = {friedman.statistic:.2f}, p = {format_p(friedman.p_value)}; "
                f"Iman–Davenport F({friedman.n_treatments - 1}, {(friedman.n_treatments - 1) * (friedman.n_blocks - 1)}) = "
                f"{friedman.iman_davenport_f:.2f}, p = {format_p(friedman.iman_davenport_p)}; Kendall's W = "
                f"{friedman.kendall_w:.2f}; Nemenyi critical difference = {friedman.critical_difference:.2f} ranks."
            )
            labels = {candidate.key: candidate.label for candidate in stats.ranked}
            self._figure(
                doc,
                lambda: figures.critical_difference_diagram(stats, labels, title=f"{code} — critical-difference diagram"),
                f"{prefix}_cd",
                "Mean rank of each configuration across fold evaluations (1 = best). Configurations joined by a thick bar "
                "differ by less than the Nemenyi critical difference (CD) and are not distinguishable at α = 0.05 "
                "(Demšar, 2006). Descriptive: fold evaluations from one dataset are not independent blocks.",
            )
        if len(stats.ranked) >= 3:
            rows, delta, adjusted, records = self._pairwise(stats)
            for record in records:
                record.update({"target_task": task_key, "task": code, "stage": ranking.final_stage})
            statistics_rows.extend(records)
            self._figure(
                doc,
                lambda: figures.pairwise_heatmap(
                    [code_of(row) for row in rows], delta, adjusted, title=f"{code} — pairwise comparisons of the top {len(rows)}"
                ),
                f"{prefix}_pairwise",
                "Each cell: mean fold NMAE of the row configuration minus the column configuration, as % of the column; "
                "red means the row is worse. Stars: corrected resampled t-test, Holm-adjusted over all pairs shown.",
            )
        for candidate in stats.ranked[1:]:
            comparison = stats.comparisons[candidate.key]
            statistics_rows.append(
                {
                    "target_task": task_key,
                    "task": code,
                    "stage": ranking.final_stage,
                    "reference": code_of(stats.leader),
                    "other": code_of(candidate),
                    "comparison": "versus leader",
                    "mean_difference": comparison.test.mean,
                    "relative_difference": comparison.test.mean / stats.leader.mean if stats.leader.mean else np.nan,
                    "ci_low": comparison.test.ci_low,
                    "ci_high": comparison.test.ci_high,
                    "t": comparison.test.t,
                    "df": comparison.test.df,
                    "p_value": comparison.test.p_value,
                    "p_holm": comparison.p_holm,
                    "wilcoxon_p": comparison.wilcoxon_p,
                    "win_rate_other": comparison.win_rate,
                    "paired": comparison.paired,
                    "method": comparison.test.method,
                }
            )
        if stats.baseline_comparison is not None:
            comparison = stats.baseline_comparison
            statistics_rows.append(
                {
                    "target_task": task_key, "task": code, "stage": ranking.final_stage,
                    "reference": code_of(next(c for c in stats.ranked if c.key == stats.baseline_key)),
                    "other": code_of(stats.leader), "comparison": "leader versus Mean baseline (pre-planned, unadjusted)",
                    "mean_difference": comparison.test.mean, "relative_difference": np.nan,
                    "ci_low": comparison.test.ci_low, "ci_high": comparison.test.ci_high, "t": comparison.test.t,
                    "df": comparison.test.df, "p_value": comparison.test.p_value, "p_holm": np.nan,
                    "wilcoxon_p": comparison.wilcoxon_p, "win_rate_other": comparison.win_rate,
                    "paired": comparison.paired, "method": comparison.test.method,
                }
            )
        if ranking.confirmation is not None:
            self._confirmation_extras(doc, code, ranking)
        self._figure(
            doc,
            lambda: figures.fold_strip(
                stats, title=f"{code} — fold-to-fold variation of the top configurations",
                xlabel="Macro NMAE of each fold evaluation",
            ),
            f"{prefix}_folds",
            "Every fold evaluation of the top configurations (points), with box plots and the mean (black diamond), in the "
            "final-ranking order. Wide spread means the estimate depends on which rows land in the test fold.",
        )
        leader = stats.leader
        actual, predicted = averaged_predictions(leader.payload)
        targets = list(_experiment_of(leader.payload).output_column_labels)
        if actual.size:
            self._figures_list(
                doc,
                lambda: figures.prediction_diagnostics(
                    actual, predicted, targets, title=f"{code} leader {code_of(leader)} — out-of-fold diagnostics",
                ),
                f"{prefix}_diagnostics",
                f"Out-of-fold predictions of the leader {leader.label}, averaged over repetitions per observation. "
                "Agreement: dashed identity line, R² and Lin's CCC; residuals: the blue line is the binned median, a trend "
                "means systematic bias; Q–Q: departures from the line indicate non-normal residuals; Bland–Altman: bias and "
                "95% limits of agreement.",
            )

    def _confirmation_extras(self, doc: Document, code: str, ranking: TaskRanking) -> None:
        screening = ranking.screening
        confirmation = ranking.confirmation
        assert confirmation is not None
        doc.h3(f"Screening stage and promotion ({code})")
        promoted = {
            f"screen::{id(candidate.payload.finalist.screening_result)}"
            for candidate in confirmation.ranked
            if isinstance(candidate.payload, ConfirmationResult)
        }
        doc.p(
            f"{len(screening.ranked)} configuration(s) were screened; {len(promoted)} were promoted to Confirmation. "
            "The screening estimates below were used only for promotion: the leader of a screening is selected on the same "
            "folds that score it, which biases its estimate downwards."
        )
        self._figure(
            doc,
            lambda: figures.forest_plot(
                screening,
                title=f"{code} screening — mean fold NMAE with corrected 95% CI",
                xlabel="Mean fold macro NMAE (screening; lower is better)",
                marked_keys=tuple(promoted),
                marked_label="Promoted to Confirmation",
            ),
            f"{code}_screening_forest",
            "Screening ranking (S codes) with the configurations promoted to Confirmation ringed.",
        )
        transitions = []
        for index, candidate in enumerate(confirmation.ranked, start=1):
            payload = candidate.payload
            if not isinstance(payload, ConfirmationResult):
                continue
            screening_code = ranking.screening_code(payload.finalist.screening_result)
            transitions.append(
                (
                    f"{screening_code} · {payload.augmentation_id}",
                    candidate.label,
                    int(payload.finalist.screening_rank),
                    index,
                    index == 1,
                )
            )
        self._figure(
            doc,
            lambda: figures.rank_transition(transitions, title=f"{code} — screening rank to final rank"),
            f"{code}_rank_transition",
            "How the promoted configurations moved between the screening ranking (left, S codes) and the final Confirmation "
            "ranking (right, F codes). Large moves show how much screening ranks are affected by selection bias and noise.",
        )
        originals = {
            candidate.payload.finalist.candidate_key: candidate
            for candidate in confirmation.ranked
            if isinstance(candidate.payload, ConfirmationResult) and candidate.payload.augmentation_id == "original"
        }
        items = []
        raw = []
        for candidate in confirmation.ranked:
            payload = candidate.payload
            if not isinstance(payload, ConfirmationResult) or payload.augmentation_id == "original":
                continue
            reference = originals.get(payload.finalist.candidate_key)
            if reference is None:
                continue
            comparison = compare_candidates(reference, candidate)
            keys = sorted(set(reference.fold_values) & set(candidate.fold_values))
            deltas = np.asarray([candidate.fold_values[key] - reference.fold_values[key] for key in keys], dtype=float)
            raw.append((candidate, reference, comparison, deltas))
        adjusted = holm_adjust([item[2].test.p_value for item in raw]) if raw else []
        for (candidate, reference, comparison, deltas), p_holm in zip(raw, adjusted):
            relative = comparison.test.mean / reference.mean if reference.mean else float("nan")
            items.append(
                (
                    f"{code_of(candidate)} vs {code_of(reference)} — {candidate.payload.augmentation_id}",
                    deltas,
                    f"{_pct(relative)}  p {format_p(p_holm)} {significance_stars(p_holm)}",
                )
            )
        if items:
            self._figure(
                doc,
                lambda: figures.paired_delta_plot(
                    items, title=f"{code} — augmentation ablation in Confirmation",
                    xlabel="Paired outer-fold NMAE difference (augmented − original); negative favours augmentation",
                ),
                f"{code}_augmentation_ablation",
                "Each augmentation compared with the same model trained on the original data, on identical outer folds. "
                "Right: mean relative change and Holm-adjusted corrected resampled t-test.",
            )
        counts: dict[str, int] = {}
        for candidate in confirmation.ranked[:5]:
            payload = candidate.payload
            if not isinstance(payload, ConfirmationResult):
                continue
            for fold in payload.outer_folds:
                text = ", ".join(f"{k}={v}" for k, v in sorted(dict(fold.selected_parameters).items())) or "defaults"
                label = f"{code_of(candidate)} {text}"
                counts[label] = counts.get(label, 0) + 1
        if counts:
            ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:20]
            self._figure(
                doc,
                lambda: figures.frequency_bars(
                    [item[0] for item in ordered], [item[1] for item in ordered],
                    title=f"{code} — hyperparameters chosen by the inner loop (top 5 configurations)",
                    xlabel="Number of outer folds selecting the parameter set",
                ),
                f"{code}_hyperparameters",
                "How often each hyperparameter set was chosen by inner cross-validation. A set chosen in most outer folds "
                "is a stable choice; a flat distribution means the tuning signal is weak relative to noise.",
            )

    def _factor_section(self, doc: Document, anova: pd.DataFrame, effects: pd.DataFrame) -> None:
        if anova.empty and effects.empty:
            return
        self._section(doc, "Which configuration choices matter")
        doc.p(
            "Across every screening fold evaluation, a main-effects ANOVA of log NMAE (with the fold as a block) "
            "estimates how much of the variation each choice explains; matched comparisons then estimate the size and "
            "direction of each option against its reference level, using only configurations that are otherwise identical."
        )
        if not anova.empty:
            tested = anova[anova["df"] > 0]
            doc.table(
                ["Factor", "Levels", "df", "F", "p", "Partial η²", "Share of explained"],
                [
                    [row["factor_name"], int(row["levels"]), int(row["df"]), _g(row["F"], 3), format_p(row["p_value"]),
                     _g(row["partial_eta_sq"], 3), f"{row['share_of_explained']:.0%}" if np.isfinite(row["share_of_explained"]) else "n/a"]
                    for _index, row in anova.iterrows()
                ],
                caption=(
                    f"Type II main-effects ANOVA of log NMAE (n = {anova.attrs.get('n', '?')} fold evaluations, residual df = "
                    f"{anova.attrs.get('df_error', '?')}). p-values are approximate because fold evaluations are correlated; "
                    "partial η² is the effect size of interest."
                ),
                widths=[2.0, 0.6, 0.5, 0.8, 0.7, 0.9, 1.1],
            )
            if not tested.empty:
                self._figure(
                    doc,
                    lambda: figures.effect_size_bars(
                        [(row["factor_name"], row["partial_eta_sq"], row["p_value"]) for _i, row in tested.iterrows()],
                        title="Importance of each configuration choice",
                    ),
                    "factor_importance",
                    "Partial η² of each configuration factor in the main-effects ANOVA of log NMAE. Larger bars identify "
                    "the choices worth tuning first; this is the empirical basis for the Auto Digging stage order.",
                )
        if not effects.empty:
            rows = effects.to_dict("records")
            doc.table(
                ["Factor", "Level vs reference", "Pairs", "Median change", "95% CI", "Improved", "Holm p", ""],
                [
                    [row["factor"], f"{row['level']} vs {row['reference']}", int(row["pairs"]),
                     _pct(row["median_relative_change"]), f"{_pct(row['ci_low'])} to {_pct(row['ci_high'])}",
                     f"{row['improved_share']:.0%}", format_p(row["p_holm"]), significance_stars(row["p_holm"])]
                    for row in rows
                ],
                caption="Matched effects: relative change in NMAE when switching from the reference level, within otherwise "
                "identical configurations and folds. Negative = lower error. CI: percentile bootstrap of the median; "
                "p: Wilcoxon signed-rank, Holm-adjusted within each factor.",
                widths=[1.1, 2.4, 0.5, 0.9, 1.6, 0.7, 0.6, 0.4],
            )
            self._figure(
                doc,
                lambda: figures.matched_effects_forest(rows, title="Effect of each option versus its reference level"),
                "matched_effects",
                "Median relative change in NMAE with bootstrap 95% CI for each option against its reference "
                "(original data, MSE loss, standard scaling). Blue: significantly lower error; orange: significantly higher.",
            )

    def _xai_section(self, doc: Document, task_codes: Mapping[str, str]) -> list[dict[str, Any]]:
        rows_csv: list[dict[str, Any]] = []
        if not self.explanations:
            return rows_csv
        self._section(doc, "Explainable AI: which inputs matter")
        doc.p(
            "For the leading configuration of each Target Task, several complementary model-agnostic methods were computed "
            "on held-out folds: permutation importance (shuffle an input), drop-column importance (remove it and retrain), "
            "SHAP values (how much each input moves each prediction) and accumulated local effects (the shape of each "
            "effect). An input can be left out when removing or shuffling it does not increase the held-out error."
        )
        for explanation in self.explanations:
            code = task_codes.get(explanation.task_key, explanation.task_key)
            doc.h3(f"{code}: {explanation.spec.description}")
            verdicts = sorted(explanation.verdicts, key=lambda item: item.shap_rank)
            keep = [v.label for v in verdicts if v.verdict == "Keep"]
            weak = [v.label for v in verdicts if v.verdict == "Keep (weak evidence)"]
            redundant = [v.label for v in verdicts if v.verdict == "Redundant"]
            removable = [v.label for v in verdicts if v.verdict.startswith("Candidate")]
            labels = dict(zip(explanation.feature_names, explanation.feature_labels))
            reduced = [labels.get(name, name) for name in explanation.suggested_reduced_set]
            doc.p(
                f"{len(verdicts)} input(s) analysed on {len(explanation.baseline_fold_nmae)} cross-validation fold(s) "
                f"(baseline held-out NMAE {_g(float(np.mean(explanation.baseline_fold_nmae)))}). Keep: {', '.join(keep) or 'none'}. "
                f"Weak evidence: {', '.join(weak) or 'none'}. Redundant (correlated group, keep one): {', '.join(redundant) or 'none'}. "
                f"Candidates for removal: {', '.join(removable) or 'none'}. Suggested reduced input set: {', '.join(reduced) or 'all'}."
            )
            if explanation.loco_note:
                doc.note(explanation.loco_note)
            for note in explanation.notes:
                doc.note(note)
            doc.table(
                ["Input", "Verdict", "PFI ΔNMAE [95% CI]", "PFI p", "Mean |SHAP|", "LOCO ΔNMAE [95% CI]", "LOCO Holm p", "Correlated with"],
                [
                    [
                        v.label,
                        v.verdict,
                        f"{_signed(v.pfi_mean)} [{_signed(v.pfi_ci_low)}, {_signed(v.pfi_ci_high)}]",
                        format_p(v.pfi_p),
                        f"{_g(v.shap_mean_abs, 3)} (#{v.shap_rank})",
                        f"{_signed(v.loco_mean)} [{_signed(v.loco_ci_low)}, {_signed(v.loco_ci_high)}]" if np.isfinite(v.loco_mean) else "not run",
                        format_p(v.loco_p_holm),
                        ", ".join(member for member in v.cluster_members if member != v.label),
                    ]
                    for v in verdicts
                ],
                caption=f"Input verdicts for {code}. PFI and LOCO: increase in held-out NMAE (one-sided corrected resampled "
                "t-test; LOCO Holm-adjusted). SHAP rank 1 = largest mean absolute contribution.",
                widths=[1.5, 1.2, 1.5, 0.55, 0.9, 1.5, 0.6, 1.3],
            )
            for v in verdicts:
                rows_csv.append({"target_task": explanation.task_key, "task": code, "configuration": explanation.spec.description,
                                 **{key: value for key, value in asdict(v).items() if key != "cluster_members"},
                                 "cluster_members": " | ".join(v.cluster_members)})
            self._figure(
                doc,
                lambda explanation=explanation, code=code: figures.importance_panels(
                    explanation, title=f"{code} — permutation and drop-column importance"
                ),
                f"{code}_xai_importance",
                "Increase in held-out NMAE when an input is shuffled (left) or removed and the model retrained (right), with "
                "corrected 95% CIs, ordered by SHAP importance. Intervals crossing zero: no evidence the input is used. "
                "Colour: verdict.",
            )
            targets = list(explanation.target_names)[:3]
            for index, target in enumerate(targets):
                self._figure(
                    doc,
                    lambda explanation=explanation, index=index, target=target, code=code: figures.shap_summary(
                        explanation, index, title=f"{code} — SHAP summary for {target}"
                    ),
                    f"{code}_shap_{index + 1}",
                    f"SHAP values for {target}: left, mean absolute contribution; right, one point per held-out row, "
                    "coloured by the input's value (blue low, red high). Points right of zero raise the prediction.",
                )
            self._figure(
                doc,
                lambda explanation=explanation, code=code: figures.shap_dependence(
                    explanation, 0, title=f"{code} — SHAP dependence for {explanation.target_names[0]}"
                ),
                f"{code}_shap_dependence",
                "SHAP value against the input value for the most important inputs; the black line is the binned mean. "
                "Vertical scatter at a given input value reflects interactions with other inputs.",
            )
            for index, target in enumerate(targets):
                self._figure(
                    doc,
                    lambda explanation=explanation, index=index, target=target, code=code: figures.ale_grid(
                        explanation, index, title=f"{code} — accumulated local effects on {target}"
                    ),
                    f"{code}_ale_{index + 1}",
                    f"Accumulated local effects (blue) and centred partial dependence (dashed orange) on {target}, on a "
                    "common vertical scale so effect sizes are comparable. Ticks: observed input values. ALE stays valid "
                    "for correlated inputs; where the curves diverge, PDP is extrapolating.",
                )
            self._figure(
                doc,
                lambda explanation=explanation, code=code: figures.ice_plot(
                    explanation, 0, title=f"{code} — individual conditional expectation for {explanation.target_names[0]}"
                ),
                f"{code}_ice",
                "Individual conditional expectation curves (grey, one per sampled row) and their average, the partial "
                "dependence (blue). Crossing or fanning curves indicate interactions.",
            )
            self._figure(
                doc,
                lambda explanation=explanation, code=code: figures.correlation_dendrogram(
                    explanation, 0.80, title=f"{code} — correlated input groups"
                ),
                f"{code}_dendrogram",
                "Hierarchical clustering of the inputs by 1 − |Spearman ρ| (left; dashed line: |ρ| = 0.8 threshold) and the "
                "correlation matrix in the same order (right). Inputs in one cluster carry overlapping information.",
            )
            if self.digging is not None:
                for check in self.digging.pruning_checks:
                    if check.get("task_key") == explanation.task_key:
                        doc.p(f"Pruning check ({check.get('status')}): {check.get('detail')}")
        return rows_csv

    def _digging_section(
        self,
        doc: Document,
        task_codes: Mapping[str, str],
        rankings: Mapping[str, TaskRanking] | None = None,
    ) -> list[dict[str, Any]]:
        rows_csv: list[dict[str, Any]] = []
        digging = self.digging
        if digging is None:
            return rows_csv
        plan = digging.plan
        self._section(doc, "Auto Digging: the search trail")
        doc.p(
            f"Auto Digging profiled the data, planned the search and ran it in {len(digging.stages)} stage(s) "
            f"({digging.seconds / 60:.1f} min). Stages are ordered by expected influence: architecture, augmentation, "
            "early-stopping patience, scaler and loss, then hyperparameters (coarse random search, then refinement)."
        )
        doc.bullets([*digging.profile.describe(), *plan.rationale])
        doc.table(
            ["Setting", "Value"],
            [
                ["Budget", plan.budget],
                ["Cross-validation", f"{plan.folds} folds; repetitions {plan.screen_repeats} (architecture), "
                 f"{plan.refine_repeats} (refinement), {plan.final_repeats} (final, new partitions)"],
                ["Candidates kept", f"{plan.keep_after_architecture} after architecture, {plan.keep_after_refinement} after "
                 f"refinement, {plan.final_candidates} in the final comparison"],
                ["Models screened", ", ".join(plan.candidate_models)],
                ["Augmentations", ", ".join(plan.augmentations) or "none"],
                ["Patience grid", ", ".join(str(value) for value in plan.patience_grid)],
                ["Scalers / losses", f"{', '.join(plan.scalers)} / {', '.join(plan.losses)}"],
                ["Tuning", f"{plan.coarse_trials} coarse + {plan.fine_trials} fine trials per candidate"],
                ["Nested confirmation", "yes" if plan.run_nested_confirmation else "no"],
            ],
            caption="Auto Digging plan.",
            widths=[1.6, 6.0],
        )
        if plan.excluded_models:
            doc.table(
                ["Model left out", "Reason"],
                [[model_id, reason] for model_id, reason in plan.excluded_models],
                caption="Models left out by the plan.",
                widths=[1.6, 6.0],
            )
        tasks: dict[str, list[Any]] = {}
        for stage in digging.stages:
            tasks.setdefault(stage.task_key, []).append(stage)
        for task_key, stages in tasks.items():
            code = task_codes.get(task_key, task_key)
            ranking = (rankings or {}).get(task_key)
            set_codes = {name: e_code for e_code, name in ranking.experiment_names.items()} if ranking else {}
            doc.h3(f"{code}: stages")
            doc.table(
                ["#", "Stage", "Question", "Configs", "Model fits", "Time (s)", "Best NMAE"],
                [
                    [stage.index, stage.name, stage.question, len(stage.rows),
                     sum(len(result.folds) for result in stage.results) or stage.fits,
                     f"{stage.seconds:.1f}",
                     _g(stage.best_nmae) if stage.rows else (stage.skipped or "skipped")]
                    for stage in stages
                ],
                caption=(
                    f"Auto Digging stages for {code}. Model fits = configurations × folds × repetitions. Input sets: "
                    + "; ".join(f"{e} = {name}" for e, name in (ranking.experiment_names.items() if ranking else ()))
                    + "."
                ),
                widths=[0.3, 1.4, 3.4, 0.6, 0.6, 0.6, 0.9],
            )
            self._figure(
                doc,
                lambda stages=stages, code=code: figures.digging_progress(
                    [(stage.name, [row.get("mean_nmae", np.nan) for row in stage.rows]) for stage in stages],
                    title=f"{code} — Auto Digging progress",
                ),
                f"{code}_digging_progress",
                "Mean fold NMAE of every configuration evaluated in each stage (grey) and the best of the stage (blue). "
                "Stages use different numbers of repetitions and the final stage uses new partitions, so values are "
                "comparable within a stage; across stages they show the trend of the search.",
            )
            for stage in stages:
                if not stage.rows and not stage.decisions:
                    continue
                doc.p(f"Stage {stage.index} — {stage.name}. {stage.question}")
                doc.bullets(list(stage.decisions))
                ordered = sorted(stage.rows, key=lambda row: row.get("mean_nmae", np.inf))
                if ordered:
                    doc.table(
                        ["Model", "Set", "Augment.", "Scaler", "Loss", "Pat.", "Parameters", "Mean NMAE", "R²", "Note"],
                        [
                            [row.get("model"), set_codes.get(row.get("experiment"), ""), row.get("augmentation"),
                             row.get("scaler"), row.get("loss"),
                             row.get("patience") if row.get("patience") is not None else "",
                             _parameter_text(row.get("parameters")),
                             _g(row.get("mean_nmae")), _r2(row.get("r2")), row.get("note", "")]
                            for row in ordered[:8]
                        ],
                        caption=(
                            f"{code} stage {stage.index} ({stage.name}): best {min(8, len(ordered))} of {len(ordered)} "
                            "configurations. Set: input set (E#); Pat.: early-stopping patience (neural networks)."
                        ),
                        widths=[1.2, 0.4, 0.9, 0.7, 0.6, 0.4, 1.7, 0.7, 0.6, 1.5],
                    )
                for row in stage.rows:
                    rows_csv.append({"target_task": task_key, "task": code, "stage_index": stage.index,
                                     "stage": stage.name, "set": set_codes.get(row.get("experiment"), ""),
                                     **{key: value for key, value in row.items() if key != "result"}})
            recommendation = digging.recommended(task_key)
            if recommendation is not None:
                evidence = (
                    "after repeated nested Confirmation" if recommendation.stage == "nested confirmation"
                    else "on the final partitions"
                )
                doc.p(
                    f"Recommended configuration for {code}: {recommendation.description} on "
                    f"{recommendation.spec.experiment.display_name} — mean fold NMAE {_g(recommendation.nmae)} {evidence}, "
                    f"R² {_g(recommendation.metrics.diagnostic_r2, 3)}."
                )
        if digging.pruning_checks:
            doc.table(
                ["Task", "Result", "Removed inputs", "Detail"],
                [
                    [task_codes.get(check.get("task_key"), check.get("task_key")), check.get("status"),
                     ", ".join(check.get("removed", [])) or "—", check.get("detail", "")]
                    for check in digging.pruning_checks
                ],
                caption="Pruning check: the suggested reduced input set re-evaluated on the final partitions against the full set.",
                widths=[0.5, 1.6, 1.8, 3.8],
            )
        return rows_csv

    def _external_section(self, doc: Document, task_codes: Mapping[str, str]) -> None:
        if not self.external_results:
            return
        self._section(doc, "Independent external validation")
        doc.table(
            ["Task", "Configuration", "Rows", "MAE", "RMSE", "NMAE", "MAPE %", "R²"],
            [
                [task_codes.get(result.target_task_key, result.target_task_key), f"{result.model_name} — {result.configuration}",
                 sum(len(fold.observation_ids) for fold in result.folds), _g(result.metrics.mae), _g(result.metrics.rmse),
                 _g(result.metrics.nmae), _g(result.metrics.mape_percent, 3), _g(result.metrics.diagnostic_r2, 3)]
                for result in self.external_results
            ],
            caption="The development-selected configuration, frozen and evaluated once on the external dataset.",
            widths=[0.5, 3.2, 0.5, 0.7, 0.7, 0.7, 0.7, 0.6],
        )
        for index, result in enumerate(self.external_results, start=1):
            actual = np.concatenate([fold.y_true for fold in result.folds], axis=0)
            predicted = np.concatenate([fold.y_pred for fold in result.folds], axis=0)
            self._figures_list(
                doc,
                lambda result=result, actual=actual, predicted=predicted: figures.prediction_diagnostics(
                    actual, predicted, list(result.experiment.output_column_labels),
                    title=f"External validation — {result.model_name}",
                ),
                f"external_{index}",
                "External rows: frozen-model predictions against the observed values.",
            )

    def _conclusions(
        self,
        doc: Document,
        rankings: Mapping[str, TaskRanking],
        task_codes: Mapping[str, str],
        anova: pd.DataFrame,
        effects: pd.DataFrame,
    ) -> None:
        self._section(doc, "Conclusions")
        for task_key, ranking in rankings.items():
            stats = ranking.final
            leader = stats.leader
            interval = stats.intervals[leader.key]
            metrics = figures.candidate_metrics(leader)
            status, detail = evidence_status(stats)
            tied = [
                candidate for candidate in stats.ranked[1:]
                if candidate.key in set(stats.tied_keys) and candidate.model_id != "mean"
            ]
            families = sorted({candidate.model_name for candidate in [leader, *tied]})
            text = (
                f"{task_codes[task_key]} ({', '.join(ranking.outputs)}). The lowest error was obtained by {config_of(leader)} "
                f"(mean NMAE {_g(leader.mean)}, 95% CI {_g(max(0.0, interval.ci_low))}–{_g(interval.ci_high)}; "
                f"R² = {_g(getattr(metrics, 'diagnostic_r2', np.nan), 3)}; MAE = {_g(getattr(metrics, 'mae', np.nan))}). "
            )
            if tied:
                text += (
                    f"However, {len(tied)} other configuration(s) were not significantly worse after Holm adjustment "
                    f"(model families: {', '.join(families)}), so the data identify a set of equally good configurations "
                    "rather than a single winner; among them, simpler or faster models are a defensible choice. "
                )
                if len(leader.fold_values) < 10:
                    text += (
                        f"With only {len(leader.fold_values)} fold evaluations per configuration the comparison has little "
                        "power; more repetitions would narrow this set. "
                    )
            else:
                text += "All other configurations were significantly worse, so the leader is clearly identified. "
            text += f"Against the Mean baseline the evidence is '{status}': {detail}"
            if ranking.final_stage == "screening":
                text += (
                    " These figures come from screening, where the leader is selected and scored on the same folds; the "
                    "leader's error is therefore optimistic. Run Confirmation (repeated nested CV) for an unbiased estimate."
                )
            doc.p(text)
        if not anova.empty:
            tested = anova[(anova["df"] > 0) & np.isfinite(anova["partial_eta_sq"])].sort_values("partial_eta_sq", ascending=False)
            if not tested.empty:
                parts = [f"{row['factor_name']} (partial η² = {row['partial_eta_sq']:.2f})" for _i, row in tested.iterrows()]
                doc.p(
                    "Across all screened configurations, the choices that mattered most were, in order: "
                    + ", ".join(parts) + "."
                )
        if not effects.empty:
            significant = effects[np.isfinite(effects["p_holm"]) & (effects["p_holm"] < ALPHA)]
            if not significant.empty:
                parts = [
                    f"{row['level']} instead of {row['reference']} ({_pct(row['median_relative_change'])} median change in NMAE)"
                    for _i, row in significant.iterrows()
                ]
                doc.p("Options with a significant matched effect: " + "; ".join(parts) + ".")
            else:
                doc.p("No augmentation, loss or scaler option changed the error significantly against its reference level.")
        for explanation in self.explanations:
            code = task_codes.get(explanation.task_key, explanation.task_key)
            labels = dict(zip(explanation.feature_names, explanation.feature_labels))
            removable = [v.label for v in explanation.verdicts if v.verdict.startswith("Candidate")]
            used = [v for v in sorted(explanation.verdicts, key=lambda v: v.shap_rank) if not v.verdict.startswith("Candidate")]
            if used:
                lead = (
                    f"For {code}, the inputs with evidence of use, in order of mean |SHAP|, were "
                    f"{', '.join(v.label for v in used)}. "
                )
            else:
                lead = f"For {code}, no single input showed evidence of use on its own. "
            text = lead + (
                f"{', '.join(removable)} showed no evidence of contributing (shuffling or removing them did not raise the "
                "held-out error) and could be omitted from future measurement or training, subject to the pruning check. "
                if removable else "Every input showed some evidence of use. "
            )
            if self.digging is not None:
                for check in self.digging.pruning_checks:
                    if check.get("task_key") == explanation.task_key and check.get("removed"):
                        text += f"Pruning check: {check.get('status')} ({check.get('detail')})"
            elif removable:
                reduced = [labels.get(name, name) for name in explanation.suggested_reduced_set]
                text += f"A reduced set ({', '.join(reduced)}) should be re-benchmarked before inputs are dropped."
            doc.p(text)
        doc.p("Limitations:")
        limitations = [
            "All estimates come from one dataset; performance on data from other sites, instruments or periods may differ "
            "and should be verified by external validation.",
            "Fold evaluations share training rows. The corrected resampled t-test accounts for this approximately; Friedman, "
            "Nemenyi and ANOVA p-values are descriptive.",
            "Statistical ties are common with small datasets: 'not significantly worse' is not evidence of equivalence.",
        ]
        if not any(ranking.final_stage == "confirmation" for ranking in rankings.values()):
            limitations.append("Without nested Confirmation the leader's error is optimistically biased by selection.")
        doc.bullets(limitations)

    def _appendix(self, doc: Document) -> None:
        doc.h2("Appendix: files and skipped configurations")
        files = [
            "final_ranking.csv — final ranking per Target Task with corrected CIs, differences to the leader, Holm p and metrics.",
            "statistics_pairwise.csv — every statistical comparison (vs leader, all pairs of the top configurations, vs baseline).",
            "results.csv, fold_metrics.csv, predictions.csv — screening metrics, per-fold metrics and out-of-fold predictions.",
            "descriptive_statistics.csv — variable summaries; anova.csv and factor_effects.csv — configuration-factor analysis.",
            "run_manifest.json — configuration, software versions, model availability and file inventory.",
            "figures/ — every figure as a PNG, numbered in report order.",
        ]
        if self.confirmation_results:
            files.append(
                "confirmation_results.csv, confirmation_fold_metrics.csv, confirmation_predictions.csv, tuning_trials.csv — "
                "nested cross-validation evidence and inner-loop tuning."
            )
        if self.explanations:
            files.append("xai_feature_importance.csv — permutation, drop-column and SHAP importance with verdicts.")
        if self.digging is not None:
            files.append("auto_digging_trials.csv — every configuration evaluated by Auto Digging, by stage.")
        if self.external_results:
            files.append("external_results.csv, external_predictions.csv — independent external validation.")
        doc.bullets(files)
        failures = [row for row in self.failure_rows if str(row.get("reason", "none")) != "none"]
        if failures:
            doc.table(
                ["Stage", "Model", "Reason"],
                [[row.get("stage", ""), row.get("model_id", "") or row.get("augmentation", ""), row.get("reason", "")]
                 for row in failures[:40]],
                caption=f"Skipped or failed combinations ({len(failures)} in total; all are listed in failures.csv).",
                widths=[1.2, 1.4, 5.0],
            )
        if self.figure_errors:
            doc.note("Some figures could not be drawn: " + "; ".join(self.figure_errors[:10]))

    # ---------------------------------------------------------------- CSVs
    @staticmethod
    def _final_ranking_rows(rankings: Mapping[str, TaskRanking], task_codes: Mapping[str, str]) -> list[dict[str, Any]]:
        rows = []
        for task_key, ranking in rankings.items():
            for stage_name, stats in (("screening", ranking.screening), ("confirmation", ranking.confirmation)):
                if stats is None:
                    continue
                for rank, candidate in enumerate(stats.ranked, start=1):
                    interval = stats.intervals[candidate.key]
                    comparison = stats.comparisons.get(candidate.key)
                    metrics = figures.candidate_metrics(candidate)
                    rows.append(
                        {
                            "target_task": task_key,
                            "task": task_codes[task_key],
                            "stage": stage_name,
                            "is_final_stage": stage_name == ranking.final_stage,
                            "rank": rank,
                            "code": code_of(candidate),
                            "configuration": config_of(candidate),
                            "model_id": candidate.model_id,
                            "model": candidate.model_name,
                            "experiment": candidate.experiment,
                            "augmentation": candidate.augmentation,
                            "loss": candidate.loss,
                            "scaler": candidate.scaler,
                            "fold_evaluations": len(candidate.fold_values),
                            "mean_fold_nmae": candidate.mean,
                            "ci_low": interval.ci_low,
                            "ci_high": interval.ci_high,
                            "difference_vs_leader": comparison.test.mean if comparison else 0.0,
                            "difference_ci_low": comparison.test.ci_low if comparison else np.nan,
                            "difference_ci_high": comparison.test.ci_high if comparison else np.nan,
                            "p_vs_leader": comparison.test.p_value if comparison else np.nan,
                            "p_holm_vs_leader": comparison.p_holm if comparison else np.nan,
                            "tied_with_leader": candidate.key in set(stats.tied_keys),
                            "diagnostic_r2": getattr(metrics, "diagnostic_r2", np.nan),
                            "mae": getattr(metrics, "mae", np.nan),
                            "rmse": getattr(metrics, "rmse", np.nan),
                            "pooled_nmae": getattr(metrics, "nmae", np.nan),
                            "mape_percent": getattr(metrics, "mape_percent", np.nan),
                        }
                    )
        return rows

    # ---------------------------------------------------------------- build
    def _methods_context(self, rankings: Mapping[str, TaskRanking]) -> MethodsContext:
        records = self._records()
        registry = {capability.model_id: capability.display_name for capability in model_registry()}
        model_ids = list(dict.fromkeys(result.model_id for result in self.results))
        if self.digging is not None:
            for stage in self.digging.stages:
                for result in stage.results:
                    if result.model_id not in model_ids:
                        model_ids.append(result.model_id)
        order = list(registry)
        model_ids.sort(key=lambda model_id: order.index(model_id) if model_id in order else len(order))
        groups = None
        grouped = False
        for key in records:
            data = self.datasets.get(key)
            if data is not None and getattr(data[2], "is_grouped", False):
                grouped = True
                groups = len(set(np.asarray(data[2].group_ids).tolist()))
                break
        all_results = list(self.results)
        if self.digging is not None:
            all_results.extend(self.digging.all_stage_results if hasattr(self.digging, "all_stage_results") else [])
        settings = None
        if self.explanations:
            from .explain import ExplanationConfig

            settings = ExplanationConfig(folds=len(self.explanations[0].baseline_fold_nmae))
        return MethodsContext(
            config=self.config,
            n_experiments=len(records),
            n_tasks=len(rankings),
            rows_per_experiment=[
                int(record.valid_rows) if record.valid_rows else len(self.datasets[key][0])
                for key, record in records.items()
                if record.valid_rows or key in self.datasets
            ],
            grouped=grouped,
            n_groups=groups,
            models=[(model_id, registry.get(model_id, model_id)) for model_id in model_ids],
            augmentations=sorted({result.augmentation_id for result in all_results}),
            scalers=sorted({result.scaler_id for result in all_results}),
            losses=sorted({result.loss_id for result in all_results if result.loss_id != "native"}),
            has_confirmation=bool(self.confirmation_results),
            has_external=bool(self.external_results),
            holdout=self.config.strategy == EvaluationStrategy.HOLDOUT,
            explanation_settings=settings,
            digging=self.digging,
            factor_analysis=False,
            packages={name: version for name, version in _package_versions().items()},
            python_version=platform.python_version(),
            friedman_used=any(ranking.final.friedman is not None for ranking in rankings.values()),
        )

    def build(self, output_folder: str | Path) -> ReportArtifacts:
        output_dir = Path(output_folder).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        self._figures_dir = output_dir / "figures"
        self._figures_dir.mkdir(parents=True, exist_ok=True)
        self._plots = []
        self.figure_errors = []
        self._section_number = 0
        results_csv = output_dir / "results.csv"
        fold_metrics_csv = output_dir / "fold_metrics.csv"
        predictions_csv = output_dir / "predictions.csv"
        pd.DataFrame(self._result_rows()).to_csv(results_csv, index=False, encoding="utf-8-sig")
        pd.DataFrame(self._fold_metric_rows()).to_csv(fold_metrics_csv, index=False, encoding="utf-8-sig")
        pd.DataFrame(self._prediction_rows()).to_csv(predictions_csv, index=False, encoding="utf-8-sig")

        confirmation_csv: Path | None = None
        tuning_trials_csv: Path | None = None
        confirmation_fold_metrics_csv: Path | None = None
        confirmation_prediction_csv: Path | None = None
        external_results_csv: Path | None = None
        external_predictions_csv: Path | None = None
        if self.confirmation_results:
            confirmation_csv = output_dir / "confirmation_results.csv"
            tuning_trials_csv = output_dir / "tuning_trials.csv"
            confirmation_fold_metrics_csv = output_dir / "confirmation_fold_metrics.csv"
            confirmation_prediction_csv = output_dir / "confirmation_predictions.csv"
            pd.DataFrame(self._confirmation_rows()).to_csv(confirmation_csv, index=False, encoding="utf-8-sig")
            pd.DataFrame(self._tuning_rows()).to_csv(tuning_trials_csv, index=False, encoding="utf-8-sig")
            pd.DataFrame(self._confirmation_fold_rows()).to_csv(
                confirmation_fold_metrics_csv, index=False, encoding="utf-8-sig"
            )
            pd.DataFrame(self._confirmation_prediction_rows()).to_csv(
                confirmation_prediction_csv, index=False, encoding="utf-8-sig"
            )
        if self.external_results:
            external_results_csv = output_dir / "external_results.csv"
            external_predictions_csv = output_dir / "external_predictions.csv"
            pd.DataFrame(self._result_rows(self.external_results)).to_csv(
                external_results_csv, index=False, encoding="utf-8-sig"
            )
            pd.DataFrame(self._prediction_rows(self.external_results)).to_csv(
                external_predictions_csv, index=False, encoding="utf-8-sig"
            )

        dataset_audit_csv = output_dir / "dataset_audit.csv"
        experiment_catalog_csv = output_dir / "experiment_catalog.csv"
        failures_csv = output_dir / "failures.csv"
        pd.DataFrame(self.dataset_audit_rows or ({"status": "not supplied"},)).to_csv(
            dataset_audit_csv, index=False, encoding="utf-8-sig"
        )
        pd.DataFrame(self.experiment_audit_rows or ({"status": "not supplied"},)).to_csv(
            experiment_catalog_csv, index=False, encoding="utf-8-sig"
        )
        pd.DataFrame(
            self.failure_rows
            or ({"stage": "run", "experiment_key": "", "model_id": "", "reason": "none"},)
        ).to_csv(failures_csv, index=False, encoding="utf-8-sig")

        # ----------------------------------------------------- the document
        rankings = build_task_rankings(
            self.results,
            self.confirmation_results,
            context_results=self._context_results(),
        )
        task_codes = self._task_codes(rankings)
        anova, effects = self._factor_analysis()
        doc = Document()
        cites = Citations()
        statistics_rows: list[dict[str, Any]] = []
        self._summary(doc, rankings, task_codes)
        descriptive = self._data_section(doc, rankings, task_codes)
        self._section(doc, "Results by Target Task")
        for number, (task_key, ranking) in enumerate(rankings.items(), start=1):
            self._task_section(doc, number, task_key, ranking, task_codes, statistics_rows)
        self._factor_section(doc, anova, effects)
        xai_rows = self._xai_section(doc, task_codes)
        digging_rows = self._digging_section(doc, task_codes, rankings)
        self._external_section(doc, task_codes)
        self._conclusions(doc, rankings, task_codes, anova, effects)
        context = self._methods_context(rankings)
        context.factor_analysis = not anova.empty or not effects.empty
        write_methods(doc, context, cites)
        write_references(doc, cites)
        self._appendix(doc)

        # ----------------------------------------------------- new CSV files
        final_ranking_csv = output_dir / "final_ranking.csv"
        pd.DataFrame(self._final_ranking_rows(rankings, task_codes)).to_csv(final_ranking_csv, index=False, encoding="utf-8-sig")
        statistics_csv = output_dir / "statistics_pairwise.csv"
        pd.DataFrame(statistics_rows or [{"comparison": "none"}]).to_csv(statistics_csv, index=False, encoding="utf-8-sig")
        factor_effects_csv = anova_csv = descriptive_csv = xai_csv = digging_csv = None
        if not effects.empty:
            factor_effects_csv = output_dir / "factor_effects.csv"
            effects.to_csv(factor_effects_csv, index=False, encoding="utf-8-sig")
        if not anova.empty:
            anova_csv = output_dir / "anova.csv"
            anova.to_csv(anova_csv, index=False, encoding="utf-8-sig")
        if descriptive:
            descriptive_csv = output_dir / "descriptive_statistics.csv"
            pd.DataFrame(descriptive).to_csv(descriptive_csv, index=False, encoding="utf-8-sig")
        if xai_rows:
            xai_csv = output_dir / "xai_feature_importance.csv"
            pd.DataFrame(xai_rows).to_csv(xai_csv, index=False, encoding="utf-8-sig")
        if digging_rows:
            digging_csv = output_dir / "auto_digging_trials.csv"
            pd.DataFrame(digging_rows).to_csv(digging_csv, index=False, encoding="utf-8-sig")

        markdown = output_dir / "report.md"
        markdown.write_text(doc.markdown(output_dir), encoding="utf-8")

        pdf_path = output_dir / "report.pdf"
        pdf_writer = _ResilientPdfPages(pdf_path)
        with pdf_writer as pdf:
            doc.render_pdf(pdf)
        plt.close("all")
        rendering_error_path: Path | None = None
        rendered_pdf_path: Path | None = pdf_path
        if pdf_writer.error is not None:
            rendering_error_path = output_dir / "report_rendering_error.txt"
            rendering_error_path.write_text(
                "PDF rendering failed. CSV, Markdown, PNG, audit, and fitted-model artifacts were preserved.\n\n"
                + pdf_writer.error,
                encoding="utf-8",
            )
            if pdf_path.exists():
                pdf_path.unlink()
            rendered_pdf_path = None

        run_manifest = output_dir / "run_manifest.json"
        artifact_inventory = [
            {
                "path": str(path.relative_to(output_dir)),
                "bytes": path.stat().st_size,
            }
            for path in sorted(output_dir.rglob("*"))
            if path.is_file() and path != run_manifest
        ]
        manifest = {
            "schema_version": 2,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "configuration": self._json_ready(asdict(self.config)),
            "runtime": {
                "python": sys.version,
                "platform": platform.platform(),
                "packages": _package_versions(),
            },
            "model_registry": [
                {
                    "model_id": capability.model_id,
                    "display_name": capability.display_name,
                    "availability": capability.availability.value,
                    "enabled": capability.enabled,
                    "reason": capability.reason,
                }
                for capability in model_registry()
            ],
            "evidence_counts": {
                "screening_results": len(self.results),
                "confirmation_results": len(self.confirmation_results),
                "external_results": len(self.external_results),
                "explanations": len(self.explanations),
                "recorded_failures_or_skips": len(self.failure_rows),
            },
            "auto_digging": self._json_ready(self.digging.plan.to_dict()) if self.digging is not None else None,
            "auto_digging_recommendations": (
                {
                    task_codes.get(task_key, task_key): [
                        {
                            "rank": item.rank,
                            "stage": item.stage,
                            "configuration": item.description,
                            "experiment": item.spec.experiment.display_name,
                            "mean_fold_nmae": item.nmae,
                            "model_parameters": self._json_ready(dict(item.spec.model_parameters)),
                        }
                        for item in items
                    ]
                    for task_key, items in self.digging.recommendations.items()
                }
                if self.digging is not None
                else None
            ),
            "final_leaders": {
                task_codes[task_key]: {
                    "target_task": task_key,
                    "stage": ranking.final_stage,
                    "code": code_of(ranking.leader),
                    "configuration": config_of(ranking.leader),
                    "mean_fold_nmae": ranking.leader.mean,
                }
                for task_key, ranking in rankings.items()
            },
            "figure_errors": list(self.figure_errors),
            "pdf_status": "rendered" if rendered_pdf_path is not None else "failed_preserved_other_artifacts",
            "artifacts": artifact_inventory,
        }
        run_manifest.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        return ReportArtifacts(
            markdown,
            rendered_pdf_path,
            results_csv,
            fold_metrics_csv,
            predictions_csv,
            tuple(self._plots),
            confirmation_csv,
            tuning_trials_csv,
            confirmation_fold_metrics_csv,
            confirmation_prediction_csv,
            external_results_csv,
            external_predictions_csv,
            run_manifest,
            dataset_audit_csv,
            experiment_catalog_csv,
            failures_csv,
            rendering_error_path,
            final_ranking_csv,
            statistics_csv,
            factor_effects_csv,
            anova_csv,
            descriptive_csv,
            xai_csv,
            digging_csv,
        )
