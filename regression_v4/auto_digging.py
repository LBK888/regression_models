"""Auto Digging: an adaptive, staged search over models and settings.

For a user who does not know which model or setting suits their data, the
program plans and runs a sequence of experiments itself.  Settings are explored
in the order of how much they usually change the result on small tabular data
(Probst, Boulesteix & Bischl, 2019; van Rijn & Hutter, 2018):

1. **Architecture × input set** — every compatible model family with default
   settings.  Survivors: configurations not significantly worse than the
   leader (corrected paired t-test, Holm), capped by the budget.
2. **Augmentation** — each compatible synthetic-row method against the
   original data, on identical folds, for every survivor.
3. **Early-stopping patience** — neural survivors only.
4. **Scaler, then loss** — scale-sensitive and loss-configurable survivors.
5. **Hyperparameters, coarse → fine** — a random subset of the model's grid
   (coarse), then the geometric neighbours of the best value (fine).
6. **Final validation** — the best configuration of each survivor plus the
   Mean baseline, re-scored on *fresh* fold partitions with more repetitions,
   so the winner is not judged on the folds that chose it (Cawley & Talbot,
   2010).  The thorough budget also runs repeated nested Confirmation.
7. **Explanation and pruning check** — XAI of the winner, then the winner
   re-scored on the suggested reduced input set.

Between stages the field narrows like successive halving (Jamieson &
Talwalkar, 2016): each stage re-scores only the survivors, with more
repetitions.  A change to a simpler or default setting needs to lower the mean
NMAE by at least ``PARSIMONY_MARGIN`` to be adopted, which keeps the search
from chasing noise.

The plan is derived from the data: rows, inputs, groups, feature structure,
target skewness and outliers decide the folds, repetitions, candidate models
and which settings are worth trying.  Every decision is logged with its reason
and appears in the report.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import itertools
import json
import math
import time
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence

import numpy as np
from scipy.stats import skew

from .confirmation import model_search_space
from .domain import EvaluationConfig, EvaluationStrategy, ExperimentRecord, ProgressState
from .evaluation import (
    EvaluationResult,
    augmentation_incompatibility_reason,
    augmentation_methods_from_id,
    evaluate_screening,
    rank_within_target_tasks,
    ranking_key,
)
from .models import (
    LOSS_CONFIGURABLE_MODEL_IDS,
    NEURAL_MODEL_IDS,
    model_incompatibility_reason,
    model_registry,
)
from .splitting import DatasetIdentity
from .statistics import ALPHA, analyze_task, compare_candidates
from .ranking import screening_evidence

if TYPE_CHECKING:
    from .explain import ConfigurationSpec


PARSIMONY_MARGIN = 0.01
"""Relative NMAE gain a non-default setting needs before it is adopted."""

FINAL_SEED_OFFSET = 7919
"""Fresh partitions for the final validation stage."""

SCALE_INVARIANT_MODELS = {"random_forest", "extra_trees", "catboost", "xgboost", "lightgbm", "tabpfn", "mean"}
HEAVY_NEURAL_MODELS = {"ft_transformer", "modern_nca", "tabm", "realmlp", "mlp_embeddings", "multi_branch_mlp"}
QUICK_MODELS = {
    "mean", "ridge", "pls", "svr_rbf", "random_forest", "extra_trees",
    "lightgbm", "catboost", "tabpfn", "deep_mlp", "residual_mlp",
}
ALL_AUGMENTATIONS = ("c_mixup", "calibrated_noise", "feature_masking", "foma", "spectral_perturbation")


# --------------------------------------------------------------------------
# Data profile and plan
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class PreparedExperiment:
    record: ExperimentRecord
    X: np.ndarray
    y: np.ndarray
    identity: DatasetIdentity


@dataclass(frozen=True)
class DataProfile:
    n_rows: int
    n_features: int
    n_targets: int
    n_experiments: int
    n_tasks: int
    grouped: bool
    n_groups: int
    structures: tuple[str, ...]
    ordered_confirmed: bool
    grouped_confirmed: bool
    target_skewness: float
    outlier_share: float
    max_feature_correlation: float

    @classmethod
    def from_prepared(cls, prepared: Sequence[PreparedExperiment]) -> "DataProfile":
        rows = min(len(item.X) for item in prepared)
        features = max(item.X.shape[1] for item in prepared)
        targets = max(item.y.shape[1] if item.y.ndim == 2 else 1 for item in prepared)
        grouped = any(item.identity.is_grouped for item in prepared)
        groups = min(
            (len(np.unique(item.identity.group_ids)) for item in prepared if item.identity.is_grouped),
            default=rows,
        )
        skewness = 0.0
        outliers = 0.0
        correlation = 0.0
        for item in prepared:
            y = item.y if item.y.ndim == 2 else item.y[:, None]
            for column in y.T:
                if np.std(column) > 0:
                    skewness = max(skewness, abs(float(skew(column))))
            median = np.median(item.X, axis=0)
            iqr = np.subtract(*np.percentile(item.X, [75, 25], axis=0))
            robust = np.abs(item.X - median) / np.where(iqr > 0, iqr, np.inf)
            outliers = max(outliers, float(np.mean(np.any(robust > 3.0, axis=1))))
            if item.X.shape[1] > 1:
                with np.errstate(invalid="ignore", divide="ignore"):
                    matrix = np.corrcoef(item.X, rowvar=False)
                matrix = np.nan_to_num(matrix)
                np.fill_diagonal(matrix, 0.0)
                correlation = max(correlation, float(np.max(np.abs(matrix))))
        return cls(
            n_rows=rows,
            n_features=features,
            n_targets=targets,
            n_experiments=len(prepared),
            n_tasks=len({item.record.target_task.key for item in prepared}),
            grouped=grouped,
            n_groups=int(groups),
            structures=tuple(sorted({item.record.feature_structure.value for item in prepared})),
            ordered_confirmed=any(
                item.record.structure_confirmed and item.record.feature_structure.value == "ordered_1d"
                for item in prepared
            ),
            grouped_confirmed=any(
                item.record.structure_confirmed
                and item.record.feature_structure.value in {"grouped", "grouped_ordered_1d"}
                for item in prepared
            ),
            target_skewness=skewness,
            outlier_share=outliers,
            max_feature_correlation=correlation,
        )

    def describe(self) -> list[str]:
        lines = [
            f"{self.n_rows} usable rows, {self.n_features} input column(s), {self.n_targets} target(s), "
            f"{self.n_experiments} input/output combination(s) in {self.n_tasks} Target Task(s).",
        ]
        if self.grouped:
            lines.append(f"Group ID set: {self.n_groups} independent group(s); folds never split a group.")
        else:
            lines.append("No Group ID: rows are treated as independent.")
        lines.append(
            f"Target skewness |g1| = {self.target_skewness:.2f}; rows with an input beyond 3 IQR: "
            f"{self.outlier_share:.1%}; strongest input correlation |r| = {self.max_feature_correlation:.2f}."
        )
        return lines


@dataclass(frozen=True)
class DiggingPlan:
    budget: str
    folds: int
    screen_repeats: int
    refine_repeats: int
    final_repeats: int
    candidate_models: tuple[str, ...]
    excluded_models: tuple[tuple[str, str], ...]
    keep_after_architecture: int
    keep_after_refinement: int
    final_candidates: int
    augmentations: tuple[str, ...]
    patience_grid: tuple[int, ...]
    default_patience: int
    epochs: int
    scalers: tuple[str, ...]
    losses: tuple[str, ...]
    coarse_trials: int
    fine_trials: int
    run_nested_confirmation: bool
    run_xai: bool
    run_pruning_check: bool
    random_seed: int
    rationale: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget": self.budget,
            "folds": self.folds,
            "screen_repeats": self.screen_repeats,
            "refine_repeats": self.refine_repeats,
            "final_repeats": self.final_repeats,
            "candidate_models": list(self.candidate_models),
            "excluded_models": [list(item) for item in self.excluded_models],
            "keep_after_architecture": self.keep_after_architecture,
            "keep_after_refinement": self.keep_after_refinement,
            "final_candidates": self.final_candidates,
            "augmentations": list(self.augmentations),
            "patience_grid": list(self.patience_grid),
            "epochs": self.epochs,
            "scalers": list(self.scalers),
            "losses": list(self.losses),
            "coarse_trials": self.coarse_trials,
            "fine_trials": self.fine_trials,
            "run_nested_confirmation": self.run_nested_confirmation,
            "run_xai": self.run_xai,
            "run_pruning_check": self.run_pruning_check,
            "random_seed": self.random_seed,
            "rationale": list(self.rationale),
        }


BUDGETS: dict[str, dict[str, Any]] = {
    "quick": dict(screen_repeats=1, refine_repeats=1, final_repeats=2, keep_arch=2, keep_refine=2,
                  final=2, coarse=4, fine=3, epochs=250, patience=(15, 40), default_patience=20,
                  scalers=("standard", "robust"), losses=("mse", "huber"), nested=False),
    "standard": dict(screen_repeats=1, refine_repeats=2, final_repeats=3, keep_arch=4, keep_refine=3,
                     final=3, coarse=8, fine=5, epochs=500, patience=(10, 30, 80), default_patience=30,
                     scalers=("standard", "robust", "minmax"), losses=("mse", "huber", "mae", "log_cosh"),
                     nested=False),
    "thorough": dict(screen_repeats=2, refine_repeats=3, final_repeats=5, keep_arch=6, keep_refine=4,
                     final=4, coarse=16, fine=8, epochs=1000, patience=(10, 30, 80, 150), default_patience=30,
                     scalers=("standard", "robust", "minmax"), losses=("mse", "huber", "mae", "log_cosh"),
                     nested=True),
}


def plan_auto_digging(
    profile: DataProfile,
    available_models: Sequence[str],
    *,
    budget: str = "standard",
    run_xai: bool = True,
    random_seed: int = 42,
) -> DiggingPlan:
    if budget not in BUDGETS:
        raise ValueError(f"Unknown Auto Digging budget: {budget}")
    preset = BUDGETS[budget]
    rationale: list[str] = [f"Budget '{budget}'."]
    excluded: list[tuple[str, str]] = []

    # --- folds and repetitions -------------------------------------------
    units = profile.n_groups if profile.grouped else profile.n_rows
    folds = 5
    if units < 5:
        folds = max(2, units)
        rationale.append(f"Only {units} independent unit(s): {folds}-fold (leave-one-out) cross-validation.")
    elif units >= 2000:
        folds = 5
        rationale.append("Large table: 5 folds are precise enough; repetitions kept low to save time.")
    else:
        rationale.append(f"{folds}-fold cross-validation on {units} independent unit(s).")
    screen_repeats = preset["screen_repeats"]
    refine_repeats = preset["refine_repeats"]
    final_repeats = preset["final_repeats"]
    if units < 60:
        screen_repeats += 1
        refine_repeats += 1
        final_repeats += 2
        rationale.append(
            "Fewer than 60 independent units: one fold assignment is noisy, so every stage "
            "uses extra repetitions with new fold partitions."
        )
    if units >= 2000:
        refine_repeats = max(1, refine_repeats - 1)
        final_repeats = max(2, final_repeats - 1)
    if profile.grouped:
        rationale.append("Group ID present: whole groups move between folds, scoring prediction for new groups.")

    # --- candidate models ------------------------------------------------
    registry = {capability.model_id: capability for capability in model_registry()}
    candidates: list[str] = []
    for model_id in available_models:
        capability = registry.get(model_id)
        if capability is None or not capability.enabled:
            excluded.append((model_id, "not installed"))
            continue
        if model_id in {"cnn1d", "resnet1d"} and not profile.ordered_confirmed:
            excluded.append((model_id, "needs a confirmed ordered 1D (spectral) input structure"))
            continue
        if model_id == "grouped_fusion" and not profile.grouped_confirmed:
            excluded.append((model_id, "needs confirmed Feature Groups"))
            continue
        if budget == "quick" and model_id not in QUICK_MODELS and model_id not in {"cnn1d", "resnet1d", "grouped_fusion"}:
            excluded.append((model_id, "slow to train; left out of the quick budget"))
            continue
        if model_id in HEAVY_NEURAL_MODELS and profile.n_rows < 40 and budget != "thorough":
            excluded.append((model_id, f"only {profile.n_rows} rows: too few to train this network reliably"))
            continue
        if model_id == "tabpfn" and profile.n_rows > 10_000:
            excluded.append((model_id, "TabPFN v2 is designed for up to 10,000 training rows"))
            continue
        if model_id == "svr_rbf" and profile.n_rows > 20_000:
            excluded.append((model_id, "kernel SVR scales quadratically with the rows"))
            continue
        candidates.append(model_id)
    if "mean" not in candidates and "mean" in registry:
        candidates.insert(0, "mean")
    if profile.n_features > profile.n_rows:
        rationale.append(
            "More inputs than rows: regularised linear models (Ridge, PLS) are expected to be strong."
        )
    if profile.ordered_confirmed:
        rationale.append("Confirmed ordered 1D inputs: convolutional models are included.")
    rationale.append(
        f"{len(candidates)} model families screened first, because the architecture usually changes the "
        "error more than any other setting."
    )

    # --- augmentation ----------------------------------------------------
    augmentations = [method for method in ALL_AUGMENTATIONS if method != "spectral_perturbation"]
    if profile.ordered_confirmed or "ordered_1d" in profile.structures:
        augmentations.append("spectral_perturbation")
    if budget == "quick":
        augmentations = ["c_mixup", "calibrated_noise"]
    rationale.append("Augmentation is tested second, only on the surviving models: " + ", ".join(augmentations) + ".")

    # --- scaler and loss ---------------------------------------------------
    scalers = list(preset["scalers"])
    losses = list(preset["losses"])
    if profile.outlier_share > 0.02 and "robust" not in scalers:
        scalers.append("robust")
    if profile.outlier_share > 0.02 or profile.target_skewness > 1.0:
        rationale.append(
            "Skewed targets or outlying inputs: the robust scaler and Huber/MAE losses are included."
        )
        if "huber" not in losses:
            losses.append("huber")
        if "mae" not in losses:
            losses.append("mae")

    rationale.append(
        "Patience (early stopping), then scaler and loss, then model hyperparameters (coarse grid, then "
        "neighbours of the best value) are tuned only for the survivors."
    )
    rationale.append(
        f"The best configuration of each of the top {preset['final']} survivors is re-scored with "
        f"{final_repeats} repetition(s) on fresh fold partitions, so the winner is not judged on the "
        "folds that selected it."
    )
    return DiggingPlan(
        budget=budget,
        folds=int(folds),
        screen_repeats=int(screen_repeats),
        refine_repeats=int(refine_repeats),
        final_repeats=int(final_repeats),
        candidate_models=tuple(candidates),
        excluded_models=tuple(excluded),
        keep_after_architecture=int(preset["keep_arch"]),
        keep_after_refinement=int(preset["keep_refine"]),
        final_candidates=int(preset["final"]),
        augmentations=tuple(augmentations),
        patience_grid=tuple(preset["patience"]),
        default_patience=int(preset["default_patience"]),
        epochs=int(preset["epochs"]),
        scalers=tuple(scalers),
        losses=tuple(losses),
        coarse_trials=int(preset["coarse"]),
        fine_trials=int(preset["fine"]),
        run_nested_confirmation=bool(preset["nested"]),
        run_xai=bool(run_xai),
        run_pruning_check=bool(run_xai),
        random_seed=int(random_seed),
        rationale=tuple(rationale),
    )


# --------------------------------------------------------------------------
# Stage bookkeeping
# --------------------------------------------------------------------------


@dataclass
class Candidate:
    """The current best settings of one surviving (input set, model) pair."""

    prepared: PreparedExperiment
    model_id: str
    model_name: str
    scaler_id: str = "standard"
    loss_id: str = "native"
    augmentation_id: str = "original"
    patience: int | None = None
    parameters: dict[str, Any] = field(default_factory=dict)
    best: EvaluationResult | None = None

    @property
    def key(self) -> str:
        return f"{self.prepared.record.stable_key}::{self.model_id}"

    def describe(self) -> str:
        return describe_configuration(
            self.model_name, self.augmentation_id, self.scaler_id, self.loss_id, self.patience, self.parameters
        )


def describe_configuration(
    model_name: str,
    augmentation_id: str,
    scaler_id: str,
    loss_id: str,
    patience: int | None,
    parameters: Mapping[str, Any],
) -> str:
    parts = [model_name, augmentation_id, scaler_id]
    if loss_id not in {"native", ""}:
        parts.append(loss_id)
    if patience is not None:
        parts.append(f"patience={patience}")
    shown = {k: v for k, v in parameters.items() if k != "patience"}
    if shown:
        parts.append(", ".join(f"{k}={_short(v)}" for k, v in sorted(shown.items())))
    return " · ".join(parts)


def _short(value: Any) -> str:
    if isinstance(value, float):
        text = f"{value:.4g}"
        # 1.0 and 1 mean different things to scikit-learn (share vs count).
        return text if any(mark in text for mark in ".en") else f"{text}.0"
    return str(value)


@dataclass
class StageRecord:
    task_key: str
    index: int
    name: str
    question: str
    rows: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    results: list[EvaluationResult] = field(default_factory=list)
    seconds: float = 0.0
    fits: int = 0
    skipped: str = ""

    @property
    def best_nmae(self) -> float:
        values = [row["mean_nmae"] for row in self.rows if np.isfinite(row.get("mean_nmae", np.nan))]
        return float(min(values)) if values else float("nan")


@dataclass
class FinalChoice:
    task_key: str
    candidate: Candidate
    result: EvaluationResult
    rank: int


@dataclass
class Recommendation:
    """One deployable configuration, ranked exactly as the report's final ranking.

    Without nested Confirmation the order is the final-partition ranking; with
    it, the Confirmation ranking (which may also switch augmentation on or off).
    """

    task_key: str
    rank: int
    choice: FinalChoice
    spec: Any                         # explain.ConfigurationSpec
    metrics: Any                      # RegressionMetrics of the ranking evidence
    nmae: float
    stage: str                        # "final validation" | "nested confirmation"
    full_result: EvaluationResult | None = None   # same spec on the final partitions

    @property
    def description(self) -> str:
        return self.spec.label


@dataclass
class DiggingOutcome:
    plan: DiggingPlan
    profile: DataProfile
    stages: list[StageRecord]
    final_results: list[EvaluationResult]
    choices: dict[str, list[FinalChoice]]
    confirmation_results: list[Any] = field(default_factory=list)
    explanations: list[Any] = field(default_factory=list)
    pruning_checks: list[dict[str, Any]] = field(default_factory=list)
    failures: list[dict[str, Any]] = field(default_factory=list)
    seconds: float = 0.0
    recommendations: dict[str, list[Recommendation]] = field(default_factory=dict)

    @property
    def all_stage_results(self) -> list[EvaluationResult]:
        return [result for stage in self.stages for result in stage.results]

    def recommended(self, task_key: str) -> Recommendation | None:
        rows = self.recommendations.get(task_key) or []
        return rows[0] if rows else None


# --------------------------------------------------------------------------
# Engine
# --------------------------------------------------------------------------


class Cancelled(Exception):
    pass


class AutoDigger:
    def __init__(
        self,
        prepared: Sequence[PreparedExperiment],
        plan: DiggingPlan,
        base_config: EvaluationConfig,
        *,
        log: Callable[[str], None] = print,
        progress: Callable[[int, int, str], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        self.prepared = list(prepared)
        self.plan = plan
        self.base_config = replace(
            base_config,
            strategy=EvaluationStrategy.NESTED_CV,
            screening_folds=plan.folds,
            epochs=plan.epochs,
            patience=plan.default_patience,
            repetitions=1,
            selected_scalers=("standard",),
            selected_losses=("mse",),
            augmentation_policy="original_only",
            selected_augmentations=(),
            run_confirmation=False,
            random_seed=plan.random_seed,
        )
        self.log = log
        self.progress = progress
        self.should_stop = should_stop or (lambda: False)
        self.failures: list[dict[str, Any]] = []
        self.fits_done = 0
        self.fits_planned = self._estimate_fits()

    # ---------------------------------------------------------------- utils
    def _estimate_fits(self) -> int:
        plan = self.plan
        per_experiment = len(plan.candidate_models) * plan.folds * plan.screen_repeats
        stage1 = per_experiment * len(self.prepared)
        k = plan.keep_after_architecture
        stage2 = k * (1 + len(plan.augmentations)) * plan.folds * plan.refine_repeats
        stage3 = k * len(plan.patience_grid) * plan.folds * plan.refine_repeats
        stage4 = k * (len(plan.scalers) + len(plan.losses)) * plan.folds * plan.refine_repeats
        stage5 = plan.keep_after_refinement * (plan.coarse_trials + plan.fine_trials) * plan.folds * plan.refine_repeats
        stage6 = (plan.final_candidates + 1) * plan.folds * plan.final_repeats
        xai = (plan.folds * 12) if plan.run_xai else 0
        tasks = max(1, len({item.record.target_task.key for item in self.prepared}))
        return int(stage1 + tasks * (stage2 + stage3 + stage4 + stage5 + stage6 + xai))

    def _check(self) -> None:
        if self.should_stop():
            raise Cancelled()

    def _progress_callback(self, label: str) -> Callable[[ProgressState], None]:
        start = self.fits_done

        def callback(state: ProgressState) -> None:
            self._check()
            self.fits_done = start + state.current
            if self.fits_done > self.fits_planned:
                self.fits_planned = int(self.fits_done * 1.15) + 1
            if self.progress is not None:
                self.progress(self.fits_done, self.fits_planned, f"Auto Digging | {label} | {state.stage_label}")

        return callback

    def _evaluate(
        self,
        item: PreparedExperiment,
        model_id: str,
        config: EvaluationConfig,
        *,
        label: str,
        parameters: Mapping[str, Any] | None = None,
        repeats: int,
        seed: int | None = None,
        augmentation: str | None = None,
    ) -> list[EvaluationResult]:
        self._check()
        effective = replace(config, repetitions=repeats, random_seed=seed if seed is not None else config.random_seed)
        callback = self._progress_callback(label)
        before = self.fits_done
        try:
            results = evaluate_screening(
                item.record,
                item.X,
                item.y,
                item.identity,
                (model_id,),
                folds=effective.screening_folds,
                random_seed=effective.random_seed,
                progress_callback=callback,
                progress_offset=0,
                config=effective,
                model_parameters=parameters,
                augmentation_override=(
                    (augmentation, augmentation_methods_from_id(augmentation))
                    if augmentation not in {None, "original"}
                    else None
                ),
            )
        except Cancelled:
            raise
        except InterruptedError:
            raise Cancelled()
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            self.failures.append(
                {"stage": label, "experiment_key": item.record.stable_key, "model_id": model_id,
                 "target_task": item.record.target_task.key, "reason": reason}
            )
            self.log(f"    ! {model_id} failed in {label}: {reason}")
            return []
        finally:
            self.fits_done = max(self.fits_done, before)
        return list(results)

    @staticmethod
    def _row(result: EvaluationResult, note: str = "") -> dict[str, Any]:
        return {
            "experiment": result.experiment.display_name,
            "model": result.model_name,
            "augmentation": result.augmentation_id,
            "scaler": result.scaler_id,
            "loss": result.loss_id,
            "patience": result.patience,
            "parameters": json.dumps(dict(result.model_parameters), sort_keys=True, default=str),
            "mean_nmae": result.cv_nmae,
            "pooled_nmae": result.metrics.nmae,
            "mae": result.metrics.mae,
            "rmse": result.metrics.rmse,
            "r2": result.metrics.diagnostic_r2,
            "evaluations": len(result.folds),
            "note": note,
        }

    def _choose(
        self,
        current: EvaluationResult,
        challengers: Sequence[EvaluationResult],
    ) -> tuple[EvaluationResult, str]:
        """Adopt a challenger only if it beats the current choice by the margin."""

        best = current
        for challenger in challengers:
            if challenger.cv_nmae < best.cv_nmae * (1.0 - PARSIMONY_MARGIN):
                best = challenger
        if best is current:
            return current, "kept (no challenger lowered NMAE by ≥{:.0%})".format(PARSIMONY_MARGIN)
        comparison = compare_candidates(
            screening_evidence(current, code="", experiment_code=""),
            screening_evidence(best, code="", experiment_code=""),
        )
        gain = 1.0 - best.cv_nmae / current.cv_nmae if current.cv_nmae else float("nan")
        p_text = f"p={comparison.test.p_value:.3g}" if np.isfinite(comparison.test.p_value) else "p=n/a"
        return best, f"adopted ({gain:.1%} lower NMAE, paired {p_text})"

    # ----------------------------------------------------------------- run
    def run(self) -> DiggingOutcome:
        started = time.time()
        profile = DataProfile.from_prepared(self.prepared)
        stages: list[StageRecord] = []
        final_results: list[EvaluationResult] = []
        choices: dict[str, list[FinalChoice]] = {}
        self.log("Auto Digging plan:")
        for line in [*profile.describe(), *self.plan.rationale]:
            self.log(f"  • {line}")
        if self.plan.excluded_models:
            for model_id, reason in self.plan.excluded_models:
                self.log(f"  • left out {model_id}: {reason}")

        tasks: dict[str, list[PreparedExperiment]] = {}
        for item in self.prepared:
            tasks.setdefault(item.record.target_task.key, []).append(item)
        for task_key, items in tasks.items():
            self.log(f"Target Task {task_key} ({', '.join(items[0].record.output_column_labels)})")
            survivors, stage1 = self._stage_architecture(task_key, items)
            stages.append(stage1)
            if not survivors:
                self.log("  No model completed the architecture stage; this Target Task is skipped.")
                continue
            stages.append(self._stage_augmentation(task_key, survivors))
            survivors = self._prune(survivors, self.plan.keep_after_refinement, stages[-1])
            stages.append(self._stage_patience(task_key, survivors))
            stages.append(self._stage_scaler_loss(task_key, survivors))
            stages.append(self._stage_tuning(task_key, survivors))
            final_stage, task_final = self._stage_final(task_key, survivors)
            stages.append(final_stage)
            final_results.extend(task_final)
            ranked = rank_within_target_tasks(task_final).get(task_key, ())
            task_choices = []
            for rank, result in enumerate((r for r in ranked if r.model_id != "mean"), start=1):
                candidate = next((c for c in survivors if c.key == self._result_candidate_key(result)), None)
                if candidate is None:
                    continue
                task_choices.append(FinalChoice(task_key, candidate, result, rank))
            choices[task_key] = task_choices
            if task_choices:
                winner = task_choices[0]
                self.log(
                    f"  ★ Recommended: {winner.candidate.describe()} on {winner.result.experiment.display_name} — "
                    f"NMAE {winner.result.cv_nmae:.4g}, R² {winner.result.metrics.diagnostic_r2:.3f}"
                )
        outcome = DiggingOutcome(
            self.plan,
            profile,
            stages,
            final_results,
            choices,
            failures=self.failures,
            seconds=time.time() - started,
        )
        self.recommend(outcome)
        return outcome

    # ------------------------------------------------- after the search
    def recommend(self, outcome: DiggingOutcome) -> None:
        """Order the deployable configurations of every Target Task.

        Uses the same key as the report's final ranking: Confirmation rows by
        (NMAE, screening rank, augmentation) when nested Confirmation ran,
        otherwise the final-partition ranking.  The Mean baseline is never
        recommended.
        """

        from .confirmation import representative_parameters
        from .explain import ConfigurationSpec

        outcome.recommendations = {}
        for task_key, task_choices in outcome.choices.items():
            by_result = {id(choice.result): choice for choice in task_choices}
            rows = [
                row for row in outcome.confirmation_results
                if row.target_task_key == task_key and id(row.finalist.screening_result) in by_result
            ]
            recommendations: list[Recommendation] = []
            if rows:
                ordered = sorted(rows, key=lambda row: (row.nmae, row.finalist.screening_rank, row.augmentation_id))
                for row in ordered:
                    choice = by_result[id(row.finalist.screening_result)]
                    candidate = choice.candidate
                    parameters = {**self._parameters(candidate), **representative_parameters(row)}
                    patience = parameters.get("patience", candidate.patience)
                    spec = ConfigurationSpec(
                        candidate.prepared.record,
                        candidate.model_id,
                        candidate.model_name,
                        candidate.scaler_id,
                        candidate.loss_id,
                        row.augmentation_id,
                        self._candidate_config(candidate),
                        parameters,
                        describe_configuration(
                            candidate.model_name, row.augmentation_id, candidate.scaler_id,
                            candidate.loss_id, patience, parameters,
                        ),
                    )
                    same = row.augmentation_id == candidate.augmentation_id and not representative_parameters(row)
                    recommendations.append(
                        Recommendation(task_key, len(recommendations) + 1, choice, spec, row.metrics,
                                       float(row.nmae), "nested confirmation",
                                       choice.result if same else None)
                    )
            else:
                for choice in task_choices:
                    recommendations.append(
                        Recommendation(task_key, len(recommendations) + 1, choice, self.specification(choice),
                                       choice.result.metrics, float(choice.result.cv_nmae),
                                       "final validation", choice.result)
                    )
            outcome.recommendations[task_key] = recommendations
            if recommendations and rows:
                winner = recommendations[0]
                self.log(
                    f"  ★ After nested Confirmation, recommended for {task_key}: {winner.description} — "
                    f"NMAE {winner.nmae:.4g}"
                )

    def specification(self, choice: FinalChoice) -> "ConfigurationSpec":
        from .explain import ConfigurationSpec

        candidate = choice.candidate
        return ConfigurationSpec(
            candidate.prepared.record,
            candidate.model_id,
            candidate.model_name,
            candidate.scaler_id,
            candidate.loss_id,
            candidate.augmentation_id,
            self._candidate_config(candidate),
            self._parameters(candidate),
            candidate.describe(),
        )

    def confirm(self, outcome: DiggingOutcome) -> None:
        """Repeated nested Confirmation of the finalists (thorough budget)."""

        from .confirmation import ConfirmationConfig, PromotedFinalist, _candidate_key, confirm_finalist

        for task_key, task_choices in outcome.choices.items():
            pool = list(task_choices[: self.plan.final_candidates])
            baseline = next((r for r in outcome.final_results if r.target_task_key == task_key and r.model_id == "mean"), None)
            entries = [(choice.result, choice.candidate) for choice in pool]
            if baseline is not None:
                entries.append((baseline, None))
            self.log(f"  Nested Confirmation for {task_key}: {len(entries)} configuration(s)")
            for rank, (result, candidate) in enumerate(entries, start=1):
                finalist = PromotedFinalist(
                    result, rank, "neural" if result.model_id in NEURAL_MODEL_IDS else "classical", _candidate_key(result)
                )
                methods = () if candidate is None or candidate.augmentation_id == "original" else augmentation_methods_from_id(candidate.augmentation_id)
                confirmation_config = ConfirmationConfig(
                    outer_folds=self.plan.folds,
                    outer_repeats=max(2, self.plan.final_repeats // 2),
                    inner_folds=3,
                    tuning_budget=max(2, self.plan.coarse_trials // 2),
                    finalists_per_task=len(entries),
                    augmentation_methods=tuple(methods),
                    random_seed=self.plan.random_seed + 2 * FINAL_SEED_OFFSET,
                )
                training = self._candidate_config(candidate) if candidate is not None else self.base_config
                label = "nested confirmation"
                item = next(i for i in self.prepared if i.record.stable_key == result.experiment.stable_key)
                try:
                    confirmed = confirm_finalist(
                        finalist,
                        item.X,
                        item.y,
                        item.identity,
                        confirmation_config,
                        training,
                        progress_callback=self._progress_callback(label),
                    )
                except (Cancelled, InterruptedError):
                    raise Cancelled()
                except Exception as exc:
                    self.failures.append({"stage": label, "experiment_key": result.experiment.stable_key,
                                          "model_id": result.model_id, "target_task": task_key,
                                          "reason": f"{type(exc).__name__}: {exc}"})
                    self.log(f"    ! confirmation of {result.model_name} failed: {exc}")
                    continue
                outcome.confirmation_results.extend(confirmed)
                for row in confirmed:
                    self.log(
                        f"    {result.model_name} | {row.augmentation_id}: NMAE {row.nmae:.4g} "
                        f"(95% CI {row.nmae_ci_low:.4g}–{row.nmae_ci_high:.4g})"
                    )
        self.recommend(outcome)

    def explain_and_prune(self, outcome: DiggingOutcome) -> None:
        from .explain import ExplanationConfig, _reduced_experiment, explain_configuration

        if not outcome.recommendations:
            self.recommend(outcome)
        for task_key in outcome.choices:
            recommendation = outcome.recommended(task_key)
            if recommendation is None:
                continue
            winner = recommendation.choice
            spec = recommendation.spec
            item = winner.candidate.prepared
            self.log(f"  XAI for {task_key}: {spec.description}")
            try:
                explanation = explain_configuration(
                    spec,
                    item.X,
                    item.y,
                    item.identity,
                    task_key=task_key,
                    settings=ExplanationConfig(folds=self.plan.folds, random_seed=self.plan.random_seed),
                    progress_callback=self._progress_callback("XAI"),
                    log=self.log,
                )
            except (Cancelled, InterruptedError):
                raise Cancelled()
            except Exception as exc:
                self.failures.append({"stage": "xai", "experiment_key": item.record.stable_key,
                                      "model_id": winner.candidate.model_id, "target_task": task_key,
                                      "reason": f"{type(exc).__name__}: {exc}"})
                self.log(f"    ! XAI failed: {exc}")
                continue
            outcome.explanations.append(explanation)
            for verdict in explanation.verdicts:
                self.log(f"    {verdict.label}: {verdict.verdict}")
            if not self.plan.run_pruning_check:
                continue
            reduced = explanation.suggested_reduced_set
            p = len(item.record.input_columns)
            if not reduced or len(reduced) >= p:
                outcome.pruning_checks.append({
                    "task_key": task_key, "status": "not needed",
                    "detail": "Every input showed evidence of use; no reduced set was proposed.",
                    "kept": list(reduced), "removed": [],
                })
                continue
            keep_index = [item.record.input_columns.index(name) for name in reduced]
            reduced_record = _reduced_experiment(item.record, keep_index)
            reduced_item = PreparedExperiment(reduced_record, item.X[:, keep_index], item.y, item.identity)
            self.log(f"  Pruning check: {len(reduced)} of {p} inputs")
            final_seed = self.plan.random_seed + FINAL_SEED_OFFSET

            def evaluate(target: PreparedExperiment, label: str) -> list[EvaluationResult]:
                return self._evaluate(
                    target, spec.model_id, spec.config, label=label, parameters=spec.model_parameters,
                    repeats=self.plan.final_repeats, seed=final_seed, augmentation=spec.augmentation_id,
                )

            full_result = recommendation.full_result
            if full_result is None:
                # Confirmation changed the augmentation or the tuned values:
                # re-score the full input set with the recommended settings on
                # the same final partitions so the comparison stays paired.
                full_results = evaluate(item, "pruning check (all inputs)")
                if not full_results:
                    continue
                full_result = full_results[0]
            results = evaluate(reduced_item, "pruning check")
            if not results:
                continue
            reduced_result = results[0]
            comparison = compare_candidates(
                screening_evidence(full_result, code="", experiment_code=""),
                screening_evidence(reduced_result, code="", experiment_code=""),
            )
            removed = [label for name, label in zip(item.record.input_columns, item.record.input_column_labels) if name not in reduced]
            kept = [label for name, label in zip(item.record.input_columns, item.record.input_column_labels) if name in reduced]
            test = comparison.test
            significant = bool(np.isfinite(test.p_value) and test.p_value < ALPHA)
            if significant and test.mean > 0:
                status = "reduced set is significantly worse"
            elif significant and test.mean < 0:
                status = "reduced set is significantly better"
            else:
                status = "no significant difference without the removed inputs"
            detail = (
                f"Without {', '.join(removed)}: NMAE {reduced_result.cv_nmae:.4g} vs {full_result.cv_nmae:.4g} "
                f"(Δ {test.mean:+.4g}, 95% CI {test.ci_low:+.4g} to {test.ci_high:+.4g}, p={test.p_value:.3g})."
            )
            outcome.pruning_checks.append({
                "task_key": task_key, "status": status, "detail": detail, "kept": kept, "removed": removed,
                "full_nmae": full_result.cv_nmae, "reduced_nmae": reduced_result.cv_nmae,
                "delta": test.mean, "ci_low": test.ci_low, "ci_high": test.ci_high, "p_value": test.p_value,
                "result": reduced_result,
            })
            self.log(f"    {status}: {detail}")

    @staticmethod
    def _result_candidate_key(result: EvaluationResult) -> str:
        return f"{result.experiment.stable_key}::{result.model_id}"

    def _prune(self, survivors: list[Candidate], keep: int, stage: StageRecord) -> list[Candidate]:
        ordered = sorted(survivors, key=lambda c: c.best.cv_nmae if c.best else float("inf"))
        kept = ordered[:keep]
        dropped = ordered[keep:]
        if dropped:
            stage.decisions.append(
                "Narrowed to the best {}: dropped {}.".format(
                    len(kept), ", ".join(f"{c.model_name} ({c.prepared.record.display_name})" for c in dropped)
                )
            )
        return kept

    # ------------------------------------------------------------ stage 1
    def _stage_architecture(
        self, task_key: str, items: Sequence[PreparedExperiment]
    ) -> tuple[list[Candidate], StageRecord]:
        stage = StageRecord(task_key, 1, "Architecture × input set",
                            "Which model families and input sets are worth pursuing?")
        started = time.time()
        names = {c.model_id: c.display_name for c in model_registry()}
        self.log(f"  Stage 1 — architecture: {len(self.plan.candidate_models)} model(s) × {len(items)} input set(s)")
        results: list[EvaluationResult] = []
        for item in items:
            for model_id in self.plan.candidate_models:
                reason = model_incompatibility_reason(
                    model_id, item.record.input_columns, item.record.feature_structure.value, item.record.structure_confirmed
                )
                if reason:
                    continue
                results.extend(
                    self._evaluate(item, model_id, self.base_config, label="stage 1 architecture",
                                   repeats=self.plan.screen_repeats)
                )
        stage.results = results
        stage.seconds = time.time() - started
        if not results:
            return [], stage
        evidence = [
            screening_evidence(result, code=f"#{index}", experiment_code="")
            for index, result in enumerate(sorted(results, key=ranking_key), start=1)
        ]
        statistics = analyze_task(task_key, evidence)
        ordered = [candidate.payload for candidate in statistics.ranked]
        tied = set(statistics.tied_keys)
        keep: list[EvaluationResult] = []
        per_model: dict[str, int] = {}
        for evidence_row in statistics.ranked:
            result = evidence_row.payload
            if result.model_id == "mean":
                continue
            if len(keep) >= self.plan.keep_after_architecture:
                break
            if evidence_row.key not in tied and len(keep) >= 2:
                break
            if per_model.get(result.model_id, 0) >= 2:
                continue
            per_model[result.model_id] = per_model.get(result.model_id, 0) + 1
            keep.append(result)
        for result in ordered:
            comparison = statistics.comparisons.get(
                next(e.key for e in statistics.ranked if e.payload is result), None
            ) if result is not ordered[0] else None
            note = "leader" if result is ordered[0] else (
                "not significantly worse than the leader" if comparison and not comparison.significantly_worse
                else "significantly worse than the leader"
            )
            if result in keep:
                note += "; kept"
            stage.rows.append(self._row(result, note))
        survivors = []
        for result in keep:
            item = next(i for i in items if i.record.stable_key == result.experiment.stable_key)
            survivors.append(
                Candidate(
                    item,
                    result.model_id,
                    names.get(result.model_id, result.model_id),
                    scaler_id=result.scaler_id,
                    loss_id=result.loss_id,
                    patience=result.patience,
                    best=result,
                )
            )
        stage.decisions.append(
            f"{len(tied)} configuration(s) were statistically indistinguishable from the leader "
            f"(corrected paired t-test, Holm, α={ALPHA}); kept {len(survivors)}: "
            + "; ".join(f"{c.model_name} ({c.prepared.record.display_name})" for c in survivors)
        )
        for line in stage.decisions:
            self.log(f"    {line}")
        return survivors, stage

    # ------------------------------------------------------------ stage 2
    def _stage_augmentation(self, task_key: str, survivors: list[Candidate]) -> StageRecord:
        stage = StageRecord(task_key, 2, "Augmentation", "Do synthetic training rows lower the error?")
        started = time.time()
        self.log("  Stage 2 — augmentation")
        for candidate in survivors:
            methods = tuple(
                method for method in self.plan.augmentations
                if augmentation_incompatibility_reason(method, candidate.prepared.record) is None
            )
            config = replace(
                self._candidate_config(candidate),
                augmentation_policy="compare_separately" if methods else "original_only",
                selected_augmentations=methods,
            )
            results = self._evaluate(candidate.prepared, candidate.model_id, config,
                                     label="stage 2 augmentation", parameters=self._parameters(candidate),
                                     repeats=self.plan.refine_repeats)
            stage.results.extend(results)
            if not results:
                continue
            original = next((r for r in results if r.augmentation_id == "original"), results[0])
            chosen, decision = self._choose(original, [r for r in results if r is not original])
            for result in results:
                stage.rows.append(self._row(result, "chosen" if result is chosen else ""))
            candidate.augmentation_id = chosen.augmentation_id
            candidate.best = chosen
            text = f"{candidate.model_name}: {chosen.augmentation_id} {decision}"
            stage.decisions.append(text)
            self.log(f"    {text}")
        stage.seconds = time.time() - started
        return stage

    # ------------------------------------------------------------ stage 3
    def _stage_patience(self, task_key: str, survivors: list[Candidate]) -> StageRecord:
        stage = StageRecord(task_key, 3, "Early-stopping patience",
                            "How long should a neural network wait for improvement?")
        started = time.time()
        neural = [c for c in survivors if c.model_id in NEURAL_MODEL_IDS and c.model_id not in {"realmlp"}]
        if not neural:
            stage.skipped = "No neural network survived; patience does not apply."
            self.log(f"  Stage 3 — patience: skipped ({stage.skipped})")
            return stage
        self.log("  Stage 3 — patience")
        for candidate in neural:
            current = candidate.best
            results: list[EvaluationResult] = []
            for patience in self.plan.patience_grid:
                if patience == (candidate.patience or self.plan.default_patience) and current is not None:
                    continue
                config = replace(self._candidate_config(candidate), patience=int(patience))
                parameters = self._parameters(candidate)
                parameters["patience"] = int(patience)
                results.extend(self._evaluate(candidate.prepared, candidate.model_id, config,
                                              label=f"stage 3 patience {patience}",
                                              parameters=parameters,
                                              repeats=self.plan.refine_repeats,
                                              augmentation=candidate.augmentation_id))
            stage.results.extend(results)
            if current is None:
                continue
            chosen, decision = self._choose(current, results)
            for result in [current, *results]:
                stage.rows.append(self._row(result, "chosen" if result is chosen else ""))
            candidate.patience = chosen.patience
            candidate.best = chosen
            text = f"{candidate.model_name}: patience={chosen.patience} {decision}"
            stage.decisions.append(text)
            self.log(f"    {text}")
        stage.seconds = time.time() - started
        return stage

    # ------------------------------------------------------------ stage 4
    def _stage_scaler_loss(self, task_key: str, survivors: list[Candidate]) -> StageRecord:
        stage = StageRecord(task_key, 4, "Scaler and loss", "How should values be rescaled, and which error should networks minimise?")
        started = time.time()
        self.log("  Stage 4 — scaler, then loss")
        for candidate in survivors:
            if candidate.model_id not in SCALE_INVARIANT_MODELS:
                results = []
                for scaler in self.plan.scalers:
                    if scaler == candidate.scaler_id:
                        continue
                    config = replace(self._candidate_config(candidate), selected_scalers=(scaler,))
                    results.extend(self._evaluate(candidate.prepared, candidate.model_id, config,
                                                  label=f"stage 4 scaler {scaler}",
                                                  parameters=self._parameters(candidate),
                                                  repeats=self.plan.refine_repeats,
                                                  augmentation=candidate.augmentation_id))
                stage.results.extend(results)
                if candidate.best is not None:
                    chosen, decision = self._choose(candidate.best, results)
                    for result in [candidate.best, *results]:
                        stage.rows.append(self._row(result, "chosen scaler" if result is chosen else "scaler"))
                    candidate.scaler_id = chosen.scaler_id
                    candidate.best = chosen
                    text = f"{candidate.model_name}: scaler={chosen.scaler_id} {decision}"
                    stage.decisions.append(text)
                    self.log(f"    {text}")
            else:
                stage.decisions.append(f"{candidate.model_name}: scale-invariant, scaler not tuned.")
            if candidate.model_id in LOSS_CONFIGURABLE_MODEL_IDS:
                results = []
                for loss in self.plan.losses:
                    if loss == candidate.loss_id:
                        continue
                    config = replace(self._candidate_config(candidate), selected_losses=(loss,))
                    results.extend(self._evaluate(candidate.prepared, candidate.model_id, config,
                                                  label=f"stage 4 loss {loss}",
                                                  parameters=self._parameters(candidate),
                                                  repeats=self.plan.refine_repeats,
                                                  augmentation=candidate.augmentation_id))
                stage.results.extend(results)
                if candidate.best is not None:
                    chosen, decision = self._choose(candidate.best, results)
                    for result in [candidate.best, *results]:
                        stage.rows.append(self._row(result, "chosen loss" if result is chosen else "loss"))
                    candidate.loss_id = chosen.loss_id
                    candidate.best = chosen
                    text = f"{candidate.model_name}: loss={chosen.loss_id} {decision}"
                    stage.decisions.append(text)
                    self.log(f"    {text}")
        stage.seconds = time.time() - started
        return stage

    # ------------------------------------------------------------ stage 5
    def _stage_tuning(self, task_key: str, survivors: list[Candidate]) -> StageRecord:
        stage = StageRecord(task_key, 5, "Hyperparameters (coarse → fine)",
                            "Which model settings work best, first broadly, then around the best value?")
        started = time.time()
        self.log("  Stage 5 — hyperparameters, coarse then fine")
        for candidate in survivors:
            record = candidate.prepared.record
            n_train = int(len(candidate.prepared.X) * (self.plan.folds - 1) / self.plan.folds)
            full_grid = model_search_space(candidate.model_id, len(record.input_columns), n_train, 10_000, self.plan.random_seed)
            if len(full_grid) <= 1 and not full_grid[0]:
                stage.decisions.append(f"{candidate.model_name}: no tunable hyperparameters.")
                continue
            coarse = model_search_space(candidate.model_id, len(record.input_columns), n_train,
                                        self.plan.coarse_trials, self.plan.random_seed + 17)
            current = candidate.best
            coarse_results = self._evaluate_parameter_sets(candidate, coarse, "stage 5 coarse")
            stage.results.extend(coarse_results)
            pool = [r for r in coarse_results]
            leader = min(pool, key=lambda r: r.cv_nmae) if pool else None
            fine_results: list[EvaluationResult] = []
            if leader is not None:
                neighbours = _neighbour_parameters(dict(leader.model_parameters), full_grid, self.plan.fine_trials,
                                                   np.random.default_rng(self.plan.random_seed + 29))
                tried = {json.dumps(dict(r.model_parameters), sort_keys=True, default=str) for r in pool}
                neighbours = [n for n in neighbours if json.dumps(n, sort_keys=True, default=str) not in tried]
                fine_results = self._evaluate_parameter_sets(candidate, neighbours, "stage 5 fine")
                stage.results.extend(fine_results)
            challengers = [*coarse_results, *fine_results]
            if current is None or not challengers:
                continue
            chosen, decision = self._choose(current, challengers)
            for result in [current, *coarse_results]:
                stage.rows.append(self._row(result, ("chosen; " if result is chosen else "") + ("default" if result is current else "coarse")))
            for result in fine_results:
                stage.rows.append(self._row(result, ("chosen; " if result is chosen else "") + "fine"))
            if chosen is not current:
                parameters = dict(chosen.model_parameters)
                parameters.pop("patience", None)
                candidate.parameters = parameters
            candidate.best = chosen
            shown = ", ".join(f"{k}={_short(v)}" for k, v in sorted(candidate.parameters.items())) or "preset defaults"
            text = f"{candidate.model_name}: {shown} {decision}"
            stage.decisions.append(text)
            self.log(f"    {text}")
        stage.seconds = time.time() - started
        return stage

    def _evaluate_parameter_sets(
        self, candidate: Candidate, parameter_sets: Sequence[Mapping[str, Any]], label: str
    ) -> list[EvaluationResult]:
        results: list[EvaluationResult] = []
        for parameters in parameter_sets:
            merged = dict(parameters)
            if candidate.patience is not None:
                merged.setdefault("patience", candidate.patience)
            results.extend(
                self._evaluate(candidate.prepared, candidate.model_id, self._candidate_config(candidate),
                               label=label, parameters=merged, repeats=self.plan.refine_repeats,
                               augmentation=candidate.augmentation_id)
            )
        return results

    # ------------------------------------------------------------ stage 6
    def _stage_final(
        self, task_key: str, survivors: list[Candidate]
    ) -> tuple[StageRecord, list[EvaluationResult]]:
        stage = StageRecord(task_key, 6, "Final validation (fresh partitions)",
                            "Which configuration wins on folds that played no part in choosing it?")
        started = time.time()
        finalists = sorted(survivors, key=lambda c: c.best.cv_nmae if c.best else float("inf"))
        finalists = finalists[: self.plan.final_candidates]
        self.log(
            f"  Stage 6 — final validation: {len(finalists)} finalist(s) + Mean baseline, "
            f"{self.plan.final_repeats} repetition(s) on fresh partitions"
        )
        seed = self.plan.random_seed + FINAL_SEED_OFFSET
        results: list[EvaluationResult] = []
        for candidate in finalists:
            results.extend(
                self._evaluate(candidate.prepared, candidate.model_id, self._candidate_config(candidate),
                               label="stage 6 final", parameters=self._parameters(candidate),
                               repeats=self.plan.final_repeats, seed=seed,
                               augmentation=candidate.augmentation_id)
            )
        baselines_done: set[str] = set()
        for candidate in finalists:
            key = candidate.prepared.record.stable_key
            if key in baselines_done:
                continue
            baselines_done.add(key)
            results.extend(
                self._evaluate(candidate.prepared, "mean", self.base_config, label="stage 6 baseline",
                               repeats=self.plan.final_repeats, seed=seed)
            )
        for result in results:
            result_evidence = result
            stage.rows.append(self._row(result_evidence))
        stage.results = list(results)
        if results:
            evidence = [
                screening_evidence(result, code=f"#{index}", experiment_code="")
                for index, result in enumerate(sorted(results, key=ranking_key), start=1)
            ]
            statistics = analyze_task(task_key, evidence, stage="final")
            leader = statistics.leader.payload
            text = (
                f"Winner: {leader.model_name} on {leader.experiment.display_name} "
                f"(NMAE {leader.cv_nmae:.4g})."
            )
            if statistics.baseline_comparison is not None:
                test = statistics.baseline_comparison.test
                text += (
                    f" Versus the Mean baseline: ΔNMAE {test.mean:+.4g} "
                    f"(95% CI {test.ci_low:+.4g} to {test.ci_high:+.4g}, p={test.p_value:.3g})."
                )
            tied = [e.payload.model_name for e in statistics.ranked[1:] if e.key in statistics.tied_keys]
            if tied:
                text += " Not significantly different from the winner: " + ", ".join(tied) + "."
            stage.decisions.append(text)
            self.log(f"    {text}")
        stage.seconds = time.time() - started
        return stage, results

    # ------------------------------------------------------------ helpers
    def _candidate_config(self, candidate: Candidate) -> EvaluationConfig:
        """The candidate's current scaler, loss and patience (augmentation is
        applied separately through ``augmentation_override``)."""

        return replace(
            self.base_config,
            selected_scalers=(candidate.scaler_id,),
            selected_losses=((candidate.loss_id,) if candidate.loss_id not in {"native", ""} else ("mse",)),
            augmentation_policy="original_only",
            selected_augmentations=(),
            patience=int(candidate.patience or self.plan.default_patience),
        )

    def _parameters(self, candidate: Candidate) -> dict[str, Any]:
        parameters = dict(candidate.parameters)
        if candidate.patience is not None:
            parameters["patience"] = int(candidate.patience)
        return parameters


def _neighbour_parameters(
    best: Mapping[str, Any],
    grid: Sequence[Mapping[str, Any]],
    limit: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Refine around ``best``: geometric midpoints to adjacent grid values."""

    if not best or limit < 1:
        return []
    values: dict[str, list[Any]] = {}
    for row in grid:
        for key, value in row.items():
            values.setdefault(key, [])
            if value not in values[key]:
                values[key].append(value)
    options: list[dict[str, Any]] = []
    for key, current in best.items():
        numeric = [value for value in values.get(key, []) if isinstance(value, (int, float)) and not isinstance(value, bool)]
        if not isinstance(current, (int, float)) or isinstance(current, bool) or len(numeric) < 2:
            continue
        ordered = sorted(set(numeric))
        if current not in ordered:
            continue
        position = ordered.index(current)
        for neighbour_position in (position - 1, position + 1):
            if not 0 <= neighbour_position < len(ordered):
                continue
            neighbour = ordered[neighbour_position]
            if current > 0 and neighbour > 0:
                midpoint = math.sqrt(current * neighbour)
            else:
                midpoint = (current + neighbour) / 2.0
            if isinstance(current, int) and isinstance(neighbour, int):
                midpoint = int(round(midpoint))
                if midpoint in {current, neighbour}:
                    continue
            else:
                midpoint = float(f"{midpoint:.4g}")
            candidate = dict(best)
            candidate[key] = midpoint
            options.append(candidate)
    # pairwise combinations of single-parameter moves add a little interaction
    singles = list(options)
    for first, second in itertools.combinations(singles, 2):
        changed_first = {k for k in first if first[k] != best.get(k)}
        changed_second = {k for k in second if second[k] != best.get(k)}
        if changed_first & changed_second:
            continue
        merged = dict(best)
        for key in changed_first:
            merged[key] = first[key]
        for key in changed_second:
            merged[key] = second[key]
        options.append(merged)
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()
    for option in options:
        signature = json.dumps(option, sort_keys=True, default=str)
        if signature not in seen:
            seen.add(signature)
            unique.append(option)
    if len(unique) > limit:
        head = unique[: min(len(singles), limit)]
        rest = unique[len(head):]
        if len(head) < limit and rest:
            picks = rng.choice(len(rest), size=limit - len(head), replace=False)
            head.extend(rest[int(index)] for index in sorted(picks))
        unique = head
    return unique
