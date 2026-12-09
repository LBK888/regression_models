"""One canonical ranking per Target Task, shared by every report element.

Earlier reports ordered each figure by its own number: the screening overview by
pooled out-of-fold NMAE, the Confirmation forest by mean outer-fold NMAE, the
"finalist" diagnostics by the screening leader, and the MAE/R²/MAPE charts kept
the screening order while plotting a different metric.  The same configuration
therefore appeared at different positions, often under an identical label
because augmentation, loss and scaler were left out.

This module fixes that in one place:

* the ranking statistic is always the mean per-fold macro NMAE;
* the *final* ranking of a Target Task comes from the strongest evidence that
  was run (repeated nested Confirmation when available, otherwise screening);
* every configuration gets a short, unique code that appears in every figure
  and table: ``S7`` is screening rank 7, ``F2`` final (Confirmation) rank 2;
* input sets are abbreviated ``E1``, ``E2`` … with a legend in the report.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .confirmation import ConfirmationResult
from .evaluation import EvaluationResult, rank_within_target_tasks
from .statistics import CandidateEvidence, TaskStatistics, analyze_task


def _mean_ratio(sizes: Sequence[tuple[int, int]]) -> float:
    ratios = [test / train for train, test in sizes if train > 0]
    return float(np.mean(ratios)) if ratios else 0.0


def _observation_errors(
    observation_ids: Sequence[Sequence[str]],
    truths: Sequence[np.ndarray],
    predictions: Sequence[np.ndarray],
) -> dict[str, float]:
    """Mean normalised absolute error per observation, across folds/repeats."""

    if not truths:
        return {}
    all_truth = np.concatenate(truths, axis=0)
    scale = np.maximum(np.mean(np.abs(all_truth), axis=0), np.finfo(float).eps)
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for ids, truth, prediction in zip(observation_ids, truths, predictions):
        errors = np.mean(np.abs(truth - prediction) / scale, axis=1)
        for observation, error in zip(ids, errors):
            sums[observation] = sums.get(observation, 0.0) + float(error)
            counts[observation] = counts.get(observation, 0) + 1
    return {key: sums[key] / counts[key] for key in sums}


def experiment_codes(results: Sequence[EvaluationResult]) -> dict[str, str]:
    """``E1``, ``E2`` … per Target Task, in the order experiments first appear."""

    codes: dict[str, str] = {}
    counters: dict[str, int] = {}
    for result in results:
        key = result.experiment.stable_key
        if key in codes:
            continue
        task = result.target_task_key
        counters[task] = counters.get(task, 0) + 1
        codes[key] = f"E{counters[task]}"
    return codes


def configuration_text(
    model_name: str,
    augmentation: str,
    loss: str,
    scaler: str,
    experiment_code: str,
    *,
    show_loss: bool = True,
) -> str:
    parts = [model_name, augmentation.replace("combined:", "comb:")]
    if show_loss and loss not in {"native", ""}:
        parts.append(loss)
    parts.append(scaler)
    parts.append(experiment_code)
    return " · ".join(parts)


def screening_evidence(
    result: EvaluationResult,
    *,
    code: str,
    experiment_code: str,
) -> CandidateEvidence:
    sizes = []
    fold_values: dict[tuple[int, int], float] = {}
    fold_ids: dict[tuple[int, int], tuple[str, ...]] = {}
    n_rows = len({obs for fold in result.folds for obs in fold.observation_ids})
    for fold in result.folds:
        key = (int(fold.repetition), int(fold.fold))
        fold_values[key] = float(fold.metrics.nmae)
        fold_ids[key] = tuple(sorted(fold.observation_ids))
        test = len(fold.observation_ids)
        sizes.append((max(n_rows - test, 1), test))
    ratio = _mean_ratio(sizes)
    label = f"{code} {configuration_text(result.model_name, result.augmentation_id, result.loss_id, result.scaler_id, experiment_code)}"
    return CandidateEvidence(
        key=f"screen::{id(result)}",
        label=label,
        model_id=result.model_id,
        model_name=result.model_name,
        experiment_key=result.experiment.stable_key,
        experiment=result.experiment.display_name,
        augmentation=result.augmentation_id,
        loss=result.loss_id,
        scaler=result.scaler_id,
        fold_values=fold_values,
        fold_test_ids=fold_ids,
        test_train_ratio=ratio,
        observation_errors=_observation_errors(
            [fold.observation_ids for fold in result.folds],
            [fold.y_true for fold in result.folds],
            [fold.y_pred for fold in result.folds],
        ),
        stage="screening",
        payload=result,
    )


def confirmation_evidence(
    result: ConfirmationResult,
    *,
    code: str,
    experiment_code: str,
) -> CandidateEvidence:
    screening = result.finalist.screening_result
    fold_values: dict[tuple[int, int], float] = {}
    fold_ids: dict[tuple[int, int], tuple[str, ...]] = {}
    sizes = []
    for fold in result.outer_folds:
        key = (int(fold.outer_repeat), int(fold.outer_fold))
        fold_values[key] = float(fold.nmae)
        fold_ids[key] = tuple(sorted(fold.observation_ids))
        test = len(fold.observation_ids)
        sizes.append((max(result.n_observations - test, 1), test))
    label = f"{code} {configuration_text(screening.model_name, result.augmentation_id, screening.loss_id, screening.scaler_id, experiment_code)}"
    return CandidateEvidence(
        key=f"confirm::{result.finalist.candidate_key}::{result.augmentation_id}",
        label=label,
        model_id=screening.model_id,
        model_name=screening.model_name,
        experiment_key=screening.experiment.stable_key,
        experiment=screening.experiment.display_name,
        augmentation=result.augmentation_id,
        loss=screening.loss_id,
        scaler=screening.scaler_id,
        fold_values=fold_values,
        fold_test_ids=fold_ids,
        test_train_ratio=_mean_ratio(sizes),
        observation_errors=_observation_errors(
            [fold.observation_ids for fold in result.outer_folds],
            [fold.y_true for fold in result.outer_folds],
            [fold.y_pred for fold in result.outer_folds],
        ),
        stage="confirmation",
        payload=result,
    )


@dataclass(frozen=True)
class TaskRanking:
    """Screening and (optional) final evidence of one Target Task."""

    task_key: str
    outputs: tuple[str, ...]
    screening: TaskStatistics
    confirmation: TaskStatistics | None
    screening_codes: Mapping[int, str]      # id(EvaluationResult) -> "S#"
    experiment_codes: Mapping[str, str]     # experiment stable key -> "E#"
    experiment_names: Mapping[str, str]     # "E#" -> display name

    @property
    def final(self) -> TaskStatistics:
        return self.confirmation or self.screening

    @property
    def final_stage(self) -> str:
        return "confirmation" if self.confirmation is not None else "screening"

    @property
    def leader(self) -> CandidateEvidence:
        return self.final.leader

    def screening_code(self, result: EvaluationResult) -> str:
        return self.screening_codes.get(id(result), "S?")

    def screening_rank_of_confirmation(self, candidate: CandidateEvidence) -> int | None:
        payload = candidate.payload
        if isinstance(payload, ConfirmationResult):
            return int(payload.finalist.screening_rank)
        return None


def build_task_rankings(
    results: Sequence[EvaluationResult],
    confirmation_results: Sequence[ConfirmationResult] = (),
    *,
    context_results: Sequence[EvaluationResult] = (),
) -> dict[str, TaskRanking]:
    """Rank every Target Task.

    ``context_results`` (for example every configuration Auto Digging tried)
    are not ranked, but their input sets receive E# codes first, so a code
    stays the same in the search trail and in the final ranking.
    """

    codes = experiment_codes([*context_results, *results])
    rankings: dict[str, TaskRanking] = {}
    for task_key, ranked in rank_within_target_tasks(results).items():
        screening_codes = {id(result): f"S{index}" for index, result in enumerate(ranked, start=1)}
        evidence = [
            screening_evidence(
                result,
                code=screening_codes[id(result)],
                experiment_code=codes.get(result.experiment.stable_key, "E?"),
            )
            for result in ranked
        ]
        screening_stats = analyze_task(task_key, evidence, stage="screening")
        confirmation_stats = None
        task_confirmations = [row for row in confirmation_results if row.target_task_key == task_key]
        if task_confirmations:
            ordered = sorted(
                task_confirmations,
                key=lambda row: (row.nmae, row.finalist.screening_rank, row.augmentation_id),
            )
            confirmation_candidates = [
                confirmation_evidence(
                    row,
                    code=f"F{index}",
                    experiment_code=codes.get(row.finalist.experiment.stable_key, "E?"),
                )
                for index, row in enumerate(ordered, start=1)
            ]
            confirmation_stats = analyze_task(task_key, confirmation_candidates, stage="confirmation")
        task_results = [
            result for result in [*context_results, *ranked] if result.target_task_key == task_key
        ]
        task_codes = {
            result.experiment.stable_key: codes.get(result.experiment.stable_key, "E?")
            for result in task_results
        }
        names = {
            code: next(
                result.experiment.display_name
                for result in task_results
                if result.experiment.stable_key == key
            )
            for key, code in task_codes.items()
        }
        rankings[task_key] = TaskRanking(
            task_key,
            tuple(ranked[0].experiment.output_columns),
            screening_stats,
            confirmation_stats,
            screening_codes,
            task_codes,
            dict(sorted(names.items(), key=lambda item: int(item[0][1:]) if item[0][1:].isdigit() else 0)),
        )
    return rankings
