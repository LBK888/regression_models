"""Explainable AI (XAI) for one chosen configuration.

Which inputs carry information, and which could be left out?  No single XAI
method answers that reliably, so several complementary, model-agnostic views
are computed on the *same* cross-validation folds that produce the score:

* **Permutation feature importance (PFI)** — the increase in held-out NMAE
  when one input is shuffled in the test fold (Breiman, 2001; Fisher, Rudin &
  Dominici, 2019).  Fold-to-fold variation gives a corrected 95 % CI.
* **Grouped PFI** for clusters of strongly correlated inputs, which share
  their information: shuffling one member alone underestimates the cluster.
* **Drop-column importance (LOCO)** — the model is *re-trained* without the
  input and the held-out NMAE compared on identical folds (Lei et al., 2018).
  This is the direct test of "can this input be removed?".
* **SHAP values** — Shapley additive explanations (Lundberg & Lee, 2017),
  estimated with antithetic permutation sampling (Štrumbelj & Kononenko,
  2014) against a background sample of the fold's *training* rows, for the
  fold's *test* rows.  This is the algorithm of ``shap.PermutationExplainer``,
  implemented in NumPy so no extra package is needed.  Additivity holds
  exactly: per row, the SHAP values sum to prediction minus the background
  mean prediction.
* **Accumulated local effects (ALE)** (Apley & Zhu, 2020) and **partial
  dependence with ICE curves** (Friedman, 2001; Goldstein et al., 2015) of the
  final model fit on all rows, showing the direction and shape of each effect.
  ALE stays faithful when inputs are correlated; PDP does not.

All importances are computed in the original input units: scaling, the model
and the inverse target scaling form one prediction function.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr

from .domain import EvaluationConfig, ExperimentRecord, ProgressState
from .evaluation import EvaluationResult, FittedModelBundle, fit_configuration
from .splitting import DatasetIdentity, cross_validation_splits
from .statistics import ALPHA, corrected_resampled_ttest, holm_adjust


ProgressCallback = Callable[[ProgressState], None]

STRUCTURE_DEPENDENT_MODELS = {"cnn1d", "resnet1d", "grouped_fusion"}
"""Models whose architecture depends on the column layout; LOCO is skipped."""


@dataclass(frozen=True)
class ExplanationConfig:
    folds: int = 5
    permutation_repeats: int = 5
    shap_background: int = 32
    shap_orderings: int = 10
    shap_max_rows: int = 300
    run_drop_column: bool = True
    drop_column_max_features: int = 30
    correlation_threshold: float = 0.80
    ale_bins: int = 20
    ice_rows: int = 40
    random_seed: int = 42
    prediction_chunk_rows: int = 200_000


@dataclass(frozen=True)
class ConfigurationSpec:
    """Everything needed to refit one configuration on any row subset."""

    experiment: ExperimentRecord
    model_id: str
    model_name: str
    scaler_id: str
    loss_id: str
    augmentation_id: str
    config: EvaluationConfig
    model_parameters: Mapping[str, Any] = field(default_factory=dict)
    label: str = ""

    @classmethod
    def from_result(
        cls,
        result: EvaluationResult,
        config: EvaluationConfig,
        *,
        augmentation_id: str | None = None,
        model_parameters: Mapping[str, Any] | None = None,
        label: str = "",
    ) -> "ConfigurationSpec":
        parameters = dict(result.model_parameters)
        parameters.update(dict(model_parameters or {}))
        return cls(
            result.experiment,
            result.model_id,
            result.model_name,
            result.scaler_id,
            result.loss_id,
            augmentation_id or result.augmentation_id,
            config,
            parameters,
            label,
        )

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int, experiment: ExperimentRecord | None = None) -> FittedModelBundle:
        return fit_configuration(
            experiment or self.experiment,
            X,
            y,
            model_id=self.model_id,
            scaler_id=self.scaler_id,
            loss_id=self.loss_id,
            augmentation_id=self.augmentation_id,
            config=self.config,
            model_parameters=self.model_parameters,
            random_seed=seed,
        )

    @property
    def description(self) -> str:
        parts = [self.model_name, self.augmentation_id, self.scaler_id]
        if self.loss_id not in {"native", ""}:
            parts.append(self.loss_id)
        if self.model_parameters:
            parts.append(", ".join(f"{k}={v}" for k, v in sorted(self.model_parameters.items())))
        return " · ".join(parts)


@dataclass(frozen=True)
class FeatureVerdict:
    feature: str
    label: str
    pfi_mean: float
    pfi_ci_low: float
    pfi_ci_high: float
    pfi_p: float
    pfi_relative: float
    shap_mean_abs: float
    shap_rank: int
    loco_mean: float
    loco_ci_low: float
    loco_ci_high: float
    loco_p: float
    loco_p_holm: float
    cluster: int
    cluster_members: tuple[str, ...]
    verdict: str
    reason: str


@dataclass
class ExplanationResult:
    task_key: str
    spec: ConfigurationSpec
    feature_names: tuple[str, ...]
    feature_labels: tuple[str, ...]
    target_names: tuple[str, ...]
    X: np.ndarray
    y: np.ndarray
    baseline_fold_nmae: np.ndarray
    pfi_folds: np.ndarray                 # folds x features (delta NMAE)
    cluster_pfi: list[tuple[tuple[int, ...], np.ndarray]]
    loco_folds: np.ndarray | None         # folds x features (delta NMAE)
    loco_note: str
    shap_values: np.ndarray               # rows x features x targets
    shap_rows: np.ndarray                 # row indexes into X
    shap_base: np.ndarray                 # rows x targets
    shap_predictions: np.ndarray          # rows x targets
    correlation: np.ndarray
    clusters: list[tuple[int, ...]]
    linkage: np.ndarray | None
    ale: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]      # grid, effect (grid x targets), counts
    pdp: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]      # grid, pdp (grid x targets), ice (rows x grid x targets)
    verdicts: tuple[FeatureVerdict, ...]
    test_train_ratio: float
    elapsed_seconds: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def keep_features(self) -> tuple[str, ...]:
        return tuple(v.feature for v in self.verdicts if v.verdict.startswith("Keep"))

    @property
    def suggested_reduced_set(self) -> tuple[str, ...]:
        """Inputs worth keeping: every "Keep" input plus, for each correlated
        group that matters jointly, its member with the largest mean |SHAP|."""

        keep = [v.feature for v in self.verdicts if v.verdict.startswith("Keep")]
        for verdict in self.verdicts:
            if verdict.verdict == "Redundant" and verdict.cluster_members:
                members = [v for v in self.verdicts if v.label in verdict.cluster_members]
                if not members or any(member.feature in keep for member in members):
                    continue
                keep.append(max(members, key=lambda item: item.shap_mean_abs).feature)
        order = {name: index for index, name in enumerate(self.feature_names)}
        return tuple(sorted(set(keep), key=lambda name: order[name]))


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _macro_nmae(truth: np.ndarray, prediction: np.ndarray) -> float:
    truth = np.asarray(truth, dtype=float).reshape(len(truth), -1)
    prediction = np.asarray(prediction, dtype=float).reshape(len(prediction), -1)
    scale = np.maximum(np.mean(np.abs(truth), axis=0), 1e-12)
    return float(np.mean(np.mean(np.abs(truth - prediction), axis=0) / scale))


def _chunked_predict(bundle: FittedModelBundle, X: np.ndarray, chunk: int) -> np.ndarray:
    if len(X) <= chunk:
        return np.asarray(bundle.predict(X), dtype=float)
    parts = [np.asarray(bundle.predict(X[start:start + chunk]), dtype=float) for start in range(0, len(X), chunk)]
    return np.concatenate(parts, axis=0)


def permutation_shapley(
    predict: Callable[[np.ndarray], np.ndarray],
    X_explain: np.ndarray,
    background: np.ndarray,
    *,
    orderings: int,
    rng: np.random.Generator,
    chunk_rows: int = 200_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interventional Shapley values by antithetic permutation sampling.

    Returns ``(phi, base, prediction)`` with shapes (n, p, t), (n, t), (n, t).
    For every ordering the marginal contributions telescope, so each row's
    values sum exactly to ``prediction - base``.
    """

    explain = np.asarray(X_explain, dtype=float)
    bg = np.asarray(background, dtype=float)
    n, p = explain.shape
    b = bg.shape[0]
    pairs = max(1, int(math.ceil(orderings / 2)))
    permutations: list[np.ndarray] = []
    for _ in range(pairs):
        order = rng.permutation(p)
        permutations.append(order)
        permutations.append(order[::-1].copy())
    m = len(permutations)
    # Coalition masks: for ordering o, step k includes the first k features.
    masks = np.zeros((m, p + 1, p), dtype=bool)
    for index, order in enumerate(permutations):
        for k in range(1, p + 1):
            masks[index, k, order[:k]] = True
    rows_per_instance = m * (p + 1) * b
    instances_per_chunk = max(1, chunk_rows // max(rows_per_instance, 1))
    phi: np.ndarray | None = None
    base_values: np.ndarray | None = None
    full_values: np.ndarray | None = None
    for start in range(0, n, instances_per_chunk):
        block = explain[start:start + instances_per_chunk]
        nb = len(block)
        # (nb, m, p+1, b, p)
        composite = np.broadcast_to(bg, (nb, m, p + 1, b, p)).copy()
        selector = np.broadcast_to(masks[None, :, :, None, :], composite.shape)
        values = np.broadcast_to(block[:, None, None, None, :], composite.shape)
        composite[selector] = values[selector]
        predictions = np.asarray(predict(composite.reshape(-1, p)), dtype=float)
        if predictions.ndim == 1:
            predictions = predictions[:, None]
        t = predictions.shape[1]
        coalition_values = predictions.reshape(nb, m, p + 1, b, t).mean(axis=3)  # (nb, m, p+1, t)
        increments = np.diff(coalition_values, axis=2)                        # (nb, m, p, t)
        contribution = np.zeros((nb, p, t))
        for index, order in enumerate(permutations):
            contribution[:, order, :] += increments[:, index, :, :]
        contribution /= m
        if phi is None:
            phi = np.zeros((n, p, t))
            base_values = np.zeros((n, t))
            full_values = np.zeros((n, t))
        phi[start:start + nb] = contribution
        base_values[start:start + nb] = coalition_values[:, 0, 0, :]
        full_values[start:start + nb] = coalition_values[:, 0, -1, :]
    assert phi is not None and base_values is not None and full_values is not None
    return phi, base_values, full_values


def _quantile_grid(values: np.ndarray, bins: int) -> np.ndarray:
    unique = np.unique(values[np.isfinite(values)])
    if unique.size <= bins + 1:
        return unique.astype(float)
    grid = np.unique(np.quantile(values, np.linspace(0.0, 1.0, bins + 1)))
    return grid.astype(float)


def accumulated_local_effects(
    predict: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    feature: int,
    bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """First-order ALE (Apley & Zhu, 2020), centred to mean zero."""

    values = X[:, feature]
    grid = _quantile_grid(values, bins)
    if grid.size < 2:
        prediction = np.asarray(predict(X[:1]), dtype=float).reshape(1, -1)
        return grid, np.zeros((max(grid.size, 1), prediction.shape[1])), np.asarray([len(X)])
    bin_index = np.clip(np.searchsorted(grid, values, side="left") - 1, 0, grid.size - 2)
    bin_index[values <= grid[0]] = 0
    lower = X.copy()
    upper = X.copy()
    lower[:, feature] = grid[bin_index]
    upper[:, feature] = grid[bin_index + 1]
    stacked = np.asarray(predict(np.vstack([lower, upper])), dtype=float)
    if stacked.ndim == 1:
        stacked = stacked[:, None]
    difference = stacked[len(X):] - stacked[:len(X)]
    t = difference.shape[1]
    local = np.zeros((grid.size - 1, t))
    counts = np.zeros(grid.size - 1)
    for k in range(grid.size - 1):
        members = bin_index == k
        counts[k] = members.sum()
        if counts[k]:
            local[k] = difference[members].mean(axis=0)
    accumulated = np.vstack([np.zeros((1, t)), np.cumsum(local, axis=0)])
    # Centre: subtract the count-weighted mean of the bin midpoints' effect.
    midpoint = (accumulated[:-1] + accumulated[1:]) / 2.0
    weights = counts / max(counts.sum(), 1.0)
    accumulated -= (midpoint * weights[:, None]).sum(axis=0)
    return grid, accumulated, counts


def partial_dependence(
    predict: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    feature: int,
    bins: int,
    ice_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid = _quantile_grid(X[:, feature], bins)
    if grid.size == 0:
        grid = np.asarray([float(np.nanmean(X[:, feature]))])
    base = X[ice_rows]
    repeated = np.repeat(base[None, :, :], grid.size, axis=0)
    repeated[:, :, feature] = grid[:, None]
    predictions = np.asarray(predict(repeated.reshape(-1, X.shape[1])), dtype=float)
    if predictions.ndim == 1:
        predictions = predictions[:, None]
    ice = predictions.reshape(grid.size, len(ice_rows), -1).transpose(1, 0, 2)
    return grid, ice.mean(axis=0), ice


def correlation_clusters(
    X: np.ndarray, threshold: float
) -> tuple[np.ndarray, list[tuple[int, ...]], np.ndarray | None]:
    p = X.shape[1]
    if p < 2:
        return np.ones((p, p)), [tuple(range(p))] if p else [], None
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = spearmanr(X).statistic
    rho = np.atleast_2d(np.asarray(rho, dtype=float))
    if rho.shape != (p, p):
        rho = np.ones((p, p))
    rho = np.nan_to_num(rho, nan=0.0)
    np.fill_diagonal(rho, 1.0)
    distance = np.clip(1.0 - np.abs(rho), 0.0, None)
    distance = (distance + distance.T) / 2.0
    np.fill_diagonal(distance, 0.0)
    linkage = hierarchy.linkage(squareform(distance, checks=False), method="average")
    labels = hierarchy.fcluster(linkage, t=1.0 - threshold, criterion="distance")
    clusters: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        clusters.setdefault(int(label), []).append(index)
    ordered = sorted((tuple(members) for members in clusters.values()), key=lambda item: item[0])
    return rho, ordered, linkage


# --------------------------------------------------------------------------
# main entry
# --------------------------------------------------------------------------


def explain_configuration(
    spec: ConfigurationSpec,
    X: np.ndarray,
    y: np.ndarray,
    identity: DatasetIdentity,
    *,
    task_key: str,
    settings: ExplanationConfig = ExplanationConfig(),
    progress_callback: ProgressCallback | None = None,
    log: Callable[[str], None] | None = None,
    final_bundle: FittedModelBundle | None = None,
) -> ExplanationResult:
    import time

    started = time.time()
    features = np.asarray(X, dtype=float)
    targets = np.asarray(y, dtype=float)
    if targets.ndim == 1:
        targets = targets[:, None]
    n, p = features.shape
    rng = np.random.default_rng(settings.random_seed)
    notes: list[str] = []
    available = len(np.unique(identity.group_ids)) if identity.group_ids is not None else identity.size
    folds = int(min(settings.folds, available))
    if folds < 2:
        raise ValueError("XAI needs at least two independent observations or groups")
    splits = list(cross_validation_splits(identity, folds, settings.random_seed))
    test_train_ratio = float(np.mean([len(s.test) / max(len(s.train), 1) for s in splits]))

    run_loco = (
        settings.run_drop_column
        and p >= 2
        and p <= settings.drop_column_max_features
        and spec.model_id not in STRUCTURE_DEPENDENT_MODELS
    )
    if not settings.run_drop_column:
        loco_note = "Drop-column refits were switched off."
    elif p < 2:
        loco_note = "Only one input: nothing to drop."
    elif p > settings.drop_column_max_features:
        loco_note = f"Skipped: {p} inputs exceed the limit of {settings.drop_column_max_features}."
    elif spec.model_id in STRUCTURE_DEPENDENT_MODELS:
        loco_note = "Skipped: this architecture depends on the column layout."
    else:
        loco_note = "Re-trained without each input on identical folds."

    shap_budget = min(n, settings.shap_max_rows)
    explain_mask = np.zeros(n, dtype=bool)
    explain_mask[rng.choice(n, size=shap_budget, replace=False)] = True

    rho, clusters, linkage = correlation_clusters(features, settings.correlation_threshold)
    multi_clusters = [cluster for cluster in clusters if len(cluster) > 1]

    total_steps = folds * (1 + (p if run_loco else 0)) + 2
    step = 0

    def tick(label: str) -> None:
        nonlocal step
        step += 1
        if progress_callback is not None:
            progress_callback(ProgressState(step, total_steps, spec.experiment.display_name, f"XAI {label}"))

    baseline = np.zeros(folds)
    pfi = np.zeros((folds, p))
    cluster_scores = [np.zeros(folds) for _ in multi_clusters]
    loco = np.zeros((folds, p)) if run_loco else None
    shap_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []

    for fold_index, split in enumerate(splits):
        seed = settings.random_seed + 1000 * (fold_index + 1)
        tick(f"fold {fold_index + 1}/{folds}: fit")
        bundle = spec.fit(features[split.train], targets[split.train], seed)
        predict = lambda data, model=bundle: _chunked_predict(model, data, settings.prediction_chunk_rows)  # noqa: E731
        X_test = features[split.test]
        y_test = targets[split.test]
        base = _macro_nmae(y_test, predict(X_test))
        baseline[fold_index] = base
        # permutation importance, all features and repeats in one batch
        batches = []
        for feature in range(p):
            for _ in range(settings.permutation_repeats):
                shuffled = X_test.copy()
                shuffled[:, feature] = shuffled[rng.permutation(len(X_test)), feature]
                batches.append(shuffled)
        for cluster in multi_clusters:
            for _ in range(settings.permutation_repeats):
                shuffled = X_test.copy()
                order = rng.permutation(len(X_test))
                shuffled[:, list(cluster)] = shuffled[order][:, list(cluster)]
                batches.append(shuffled)
        stacked = predict(np.vstack(batches)).reshape(len(batches), len(X_test), -1)
        position = 0
        for feature in range(p):
            scores = [
                _macro_nmae(y_test, stacked[position + r]) for r in range(settings.permutation_repeats)
            ]
            position += settings.permutation_repeats
            pfi[fold_index, feature] = float(np.mean(scores)) - base
        for cluster_index, _cluster in enumerate(multi_clusters):
            scores = [
                _macro_nmae(y_test, stacked[position + r]) for r in range(settings.permutation_repeats)
            ]
            position += settings.permutation_repeats
            cluster_scores[cluster_index][fold_index] = float(np.mean(scores)) - base
        # SHAP for this fold's test rows that were sampled for explanation
        rows = split.test[explain_mask[split.test]]
        if rows.size:
            train_rows = split.train
            background = features[rng.choice(train_rows, size=min(settings.shap_background, train_rows.size), replace=False)]
            phi, shap_base, shap_prediction = permutation_shapley(
                predict,
                features[rows],
                background,
                orderings=settings.shap_orderings,
                rng=rng,
                chunk_rows=settings.prediction_chunk_rows,
            )
            shap_parts.append((rows, phi, shap_base, shap_prediction))
        if run_loco and loco is not None:
            for feature in range(p):
                tick(f"fold {fold_index + 1}/{folds}: drop {spec.experiment.input_column_labels[feature]}")
                keep = [index for index in range(p) if index != feature]
                reduced = _reduced_experiment(spec.experiment, keep)
                try:
                    reduced_bundle = spec.fit(features[split.train][:, keep], targets[split.train], seed, experiment=reduced)
                    reduced_score = _macro_nmae(
                        y_test, _chunked_predict(reduced_bundle, X_test[:, keep], settings.prediction_chunk_rows)
                    )
                    loco[fold_index, feature] = reduced_score - base
                except Exception as exc:  # pragma: no cover - model specific
                    loco[fold_index, feature] = np.nan
                    notes.append(f"Drop-column fit failed for {spec.experiment.input_column_labels[feature]}: {exc}")
        if log is not None:
            log(f"  XAI fold {fold_index + 1}/{folds}: NMAE={base:.4g}")

    shap_rows = np.concatenate([part[0] for part in shap_parts]) if shap_parts else np.zeros(0, dtype=int)
    shap_values = np.concatenate([part[1] for part in shap_parts]) if shap_parts else np.zeros((0, p, targets.shape[1]))
    shap_base = np.concatenate([part[2] for part in shap_parts]) if shap_parts else np.zeros((0, targets.shape[1]))
    shap_prediction = np.concatenate([part[3] for part in shap_parts]) if shap_parts else np.zeros((0, targets.shape[1]))
    order = np.argsort(shap_rows)
    shap_rows, shap_values, shap_base, shap_prediction = (
        shap_rows[order], shap_values[order], shap_base[order], shap_prediction[order]
    )

    # Final model for ALE / PDP
    tick("final model for effect curves")
    final = final_bundle or spec.fit(features, targets, settings.random_seed)
    final_predict = lambda data: _chunked_predict(final, data, settings.prediction_chunk_rows)  # noqa: E731
    target_sd = np.maximum(np.std(targets, axis=0), 1e-12)
    shap_importance = (
        np.mean(np.abs(shap_values), axis=0) / target_sd[None, :]
    ).mean(axis=1) if shap_values.size else np.zeros(p)
    top_features = list(np.argsort(-shap_importance)[: min(p, 8)])
    ice_rows = rng.choice(n, size=min(n, settings.ice_rows), replace=False)
    ale: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    pdp: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    tick("effect curves")
    for feature in top_features:
        ale[int(feature)] = accumulated_local_effects(final_predict, features, int(feature), settings.ale_bins)
        pdp[int(feature)] = partial_dependence(final_predict, features, int(feature), settings.ale_bins, ice_rows)

    verdicts = _verdicts(
        spec,
        pfi,
        baseline,
        multi_clusters,
        cluster_scores,
        loco,
        shap_importance,
        test_train_ratio,
    )
    return ExplanationResult(
        task_key=task_key,
        spec=spec,
        feature_names=tuple(spec.experiment.input_columns),
        feature_labels=tuple(spec.experiment.input_column_labels),
        target_names=tuple(spec.experiment.output_column_labels),
        X=features,
        y=targets,
        baseline_fold_nmae=baseline,
        pfi_folds=pfi,
        cluster_pfi=[(cluster, scores) for cluster, scores in zip(multi_clusters, cluster_scores)],
        loco_folds=loco,
        loco_note=loco_note,
        shap_values=shap_values,
        shap_rows=shap_rows,
        shap_base=shap_base,
        shap_predictions=shap_prediction,
        correlation=rho,
        clusters=clusters,
        linkage=linkage,
        ale=ale,
        pdp=pdp,
        verdicts=verdicts,
        test_train_ratio=test_train_ratio,
        elapsed_seconds=time.time() - started,
        notes=notes,
    )


def _reduced_experiment(experiment: ExperimentRecord, keep: Sequence[int]) -> ExperimentRecord:
    columns = tuple(experiment.input_columns[index] for index in keep)
    labels = experiment.input_column_labels
    return ExperimentRecord(
        input_columns=columns,
        output_columns=experiment.output_columns,
        input_labels=tuple(labels[index] for index in keep),
        output_labels=experiment.output_labels,
        valid_rows=experiment.valid_rows,
        dropped_rows=experiment.dropped_rows,
    )


def _one_sided_p(test_mean: float, p_two_sided: float) -> float:
    if not np.isfinite(p_two_sided):
        return float("nan")
    return p_two_sided / 2.0 if test_mean > 0 else 1.0 - p_two_sided / 2.0


def _verdicts(
    spec: ConfigurationSpec,
    pfi: np.ndarray,
    baseline: np.ndarray,
    clusters: Sequence[tuple[int, ...]],
    cluster_scores: Sequence[np.ndarray],
    loco: np.ndarray | None,
    shap_importance: np.ndarray,
    ratio: float,
) -> tuple[FeatureVerdict, ...]:
    labels = spec.experiment.input_column_labels
    names = spec.experiment.input_columns
    p = len(names)
    base_mean = float(np.mean(baseline)) if baseline.size else float("nan")
    pfi_tests = [corrected_resampled_ttest(pfi[:, j], ratio) for j in range(p)]
    pfi_p = [_one_sided_p(test.mean, test.p_value) for test in pfi_tests]
    loco_tests = [corrected_resampled_ttest(loco[:, j], ratio) for j in range(p)] if loco is not None else None
    loco_p = [_one_sided_p(test.mean, test.p_value) for test in loco_tests] if loco_tests else [float("nan")] * p
    loco_holm = holm_adjust(loco_p) if loco_tests else np.full(p, np.nan)
    pfi_holm = holm_adjust(pfi_p)
    cluster_of = {member: index for index, cluster in enumerate(clusters) for member in cluster}
    cluster_significant = {}
    for index, scores in enumerate(cluster_scores):
        test = corrected_resampled_ttest(scores, ratio)
        cluster_significant[index] = _one_sided_p(test.mean, test.p_value) < ALPHA
    shap_order = list(np.argsort(-shap_importance))
    output: list[FeatureVerdict] = []
    for j in range(p):
        pfi_test = pfi_tests[j]
        cluster_index = cluster_of.get(j, -1)
        members = tuple(labels[m] for m in clusters[cluster_index]) if cluster_index >= 0 else ()
        in_useful_cluster = cluster_index >= 0 and cluster_significant.get(cluster_index, False)
        pfi_strong = bool(np.isfinite(pfi_holm[j]) and pfi_holm[j] < ALPHA)
        pfi_weak = bool(np.isfinite(pfi_p[j]) and pfi_p[j] < ALPHA)
        loco_test = loco_tests[j] if loco_tests is not None else None
        loco_strong = bool(loco_test is not None and np.isfinite(loco_holm[j]) and loco_holm[j] < ALPHA)
        loco_weak = bool(loco_test is not None and np.isfinite(loco_p[j]) and loco_p[j] < ALPHA)
        others = ", ".join(member for member in members if member != labels[j])
        if loco_strong:
            verdict = "Keep"
            reason = f"Re-training without it significantly increases the held-out error (drop-column, Holm p={loco_holm[j]:.3g})."
        elif in_useful_cluster:
            verdict = "Redundant"
            reason = f"Correlated with {others}; the group matters jointly, so keep at least one of them."
        elif pfi_strong:
            verdict = "Keep"
            reason = f"Shuffling it significantly increases the held-out error (permutation, Holm p={pfi_holm[j]:.3g})."
        elif pfi_weak or loco_weak:
            verdict = "Keep (weak evidence)"
            reason = "A positive effect that does not survive the multiple-comparison adjustment; more data would settle it."
        elif loco_test is not None and np.isfinite(loco_test.mean) and loco_test.mean < 0:
            verdict = "Candidate for removal"
            reason = "Re-training without it gave a lower held-out error."
        else:
            verdict = "Candidate for removal"
            reason = "No evidence it contributes: shuffling" + (" or removing" if loco_test is not None else "") + " it does not change the held-out error."
        output.append(
            FeatureVerdict(
                feature=names[j],
                label=labels[j],
                pfi_mean=pfi_test.mean,
                pfi_ci_low=pfi_test.ci_low,
                pfi_ci_high=pfi_test.ci_high,
                pfi_p=pfi_p[j],
                pfi_relative=pfi_test.mean / base_mean if base_mean else float("nan"),
                shap_mean_abs=float(shap_importance[j]),
                shap_rank=shap_order.index(j) + 1,
                loco_mean=loco_test.mean if loco_test else float("nan"),
                loco_ci_low=loco_test.ci_low if loco_test else float("nan"),
                loco_ci_high=loco_test.ci_high if loco_test else float("nan"),
                loco_p=loco_p[j],
                loco_p_holm=float(loco_holm[j]),
                cluster=cluster_index,
                cluster_members=members,
                verdict=verdict,
                reason=reason,
            )
        )
    return tuple(output)
