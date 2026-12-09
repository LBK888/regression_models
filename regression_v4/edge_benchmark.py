"""Edge deployment: benchmark small models against the original, pick one, export it.

The original model (the *teacher*) is a saved bundle from a Benchmark Run or
Auto Digging.  Each candidate *variant* is one way of making it small:

* **direct** compression of the teacher itself when its structure allows it
  (an affine model becomes an exact linear layer; a Linear/BatchNorm/ReLU
  network is folded into dense layers; a random or extra forest is kept tree
  by tree and can be cut to fewer trees);
* **distillation** into a small student (linear, MLP, single tree, boosted
  trees) trained on the teacher's answers over a transfer set of training rows
  plus synthetic rows (between near neighbours, and drawn from each input's
  marginal); distilled networks clamp their inputs to that set's range;
* **pruning** of network weights by magnitude, with fine-tuning;
* **quantization** of the result to float16 or to integers.

Accuracy loss is measured honestly: repeated k-fold cross-validation refits
the teacher on each training split, rebuilds every variant from that fold's
teacher only, and scores both on the held-out rows.  Per-fold NMAE
differences (variant minus teacher) are analysed with the corrected resampled
t-test; non-inferiority against a margin set in advance decides which
variants may replace the teacher, with Holm's adjustment across variants.
The recommended variant is the smallest one that fits the device and is
non-inferior.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import stats as _stats

from .domain import EvaluationConfig, EvaluationStrategy
from .edge_devices import DEVICES, DeviceProfile, device as device_profile
from .edge_models import (
    STUDENT_FAMILIES,
    EdgeDenseModel,
    EdgeModel,
    Float32Standardizer,
    Footprint,
    StudentSpace,
    convert_affine_teacher,
    convert_forest_teacher,
    convert_torch_teacher,
    fit_boosted_student,
    fit_linear_student,
    fit_tree_student,
    forest_subset,
    prune_dense,
    train_dense,
    transfer_set,
)
from .metrics import calculate_regression_metrics
from .splitting import DatasetIdentity, cross_validation_splits
from .statistics import ALPHA, TTestResult, corrected_resampled_ttest, holm_adjust

LogCallback = Callable[[str], None]
ProgressCallback = Callable[[int, int, str], None]

TEACHER_KEY = "teacher"


class EdgeCancelled(RuntimeError):
    pass


# ------------------------------------------------------------------ settings
@dataclass(frozen=True)
class EdgeSettings:
    device: str = "esp32"
    students: tuple[str, ...] | None = None      # None: the device's defaults
    precisions: tuple[str, ...] | None = None
    sparsities: tuple[float, ...] | None = None
    include_direct: bool = True
    forest_sizes: tuple[int, ...] = (10, 30)
    folds: int = 5
    repeats: int = 2
    margin_percent: float = 5.0
    transfer_size: int = 0                        # 0: 10 x training rows, within [1000, 3000]
    random_seed: int = 42

    def resolved(self) -> "EdgeSettings":
        profile = device_profile(self.device)
        students = tuple(self.students) if self.students else profile.families
        unknown = [name for name in students if name not in STUDENT_FAMILIES]
        if unknown:
            raise ValueError(f"Unknown student families: {', '.join(unknown)}")
        precisions = tuple(self.precisions) if self.precisions else profile.precisions
        sparsities = tuple(sorted({float(value) for value in (self.sparsities or profile.sparsities)} | {0.0}))
        if any(not 0.0 <= value < 1.0 for value in sparsities):
            raise ValueError("Pruning levels must be in [0, 1)")
        if self.folds < 2 or self.repeats < 1:
            raise ValueError("Use at least 2 folds and 1 repeat")
        if self.margin_percent <= 0:
            raise ValueError("The non-inferiority margin must be positive")
        return replace(self, students=students, precisions=precisions, sparsities=sparsities)

    def to_dict(self) -> dict[str, Any]:
        return {key: (list(value) if isinstance(value, tuple) else value) for key, value in asdict(self).items()}


@dataclass(frozen=True)
class VariantSpec:
    key: str
    source: str          # teacher | direct | distilled
    base: str            # STUDENT_FAMILIES key, or direct_linear / direct_mlp / direct_forest
    precision: str = "float32"
    sparsity: float = 0.0
    trees: int | None = None

    @property
    def base_key(self) -> tuple[str, float, int | None]:
        return (self.base, self.sparsity, self.trees)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# -------------------------------------------------------------------- teacher
@dataclass
class TeacherSource:
    """The saved original model plus the rows it was trained on."""

    bundle: Any
    bundle_path: Path
    meta: dict[str, Any]
    config: EvaluationConfig
    X: np.ndarray
    y: np.ndarray
    identity: DatasetIdentity
    dataset_path: str
    dropped_rows: int

    @property
    def label(self) -> str:
        return str(self.meta.get("model_name") or getattr(self.bundle, "model_name", "teacher"))

    @property
    def feature_names(self) -> tuple[str, ...]:
        names = self.meta.get("feature_labels") or self.bundle.experiment.input_column_labels
        return tuple(str(name) for name in names)

    @property
    def target_names(self) -> tuple[str, ...]:
        names = self.meta.get("target_labels") or self.bundle.experiment.output_column_labels
        return tuple(str(name) for name in names)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.bundle.predict(np.asarray(X, dtype=float)), dtype=float).reshape(len(X), -1)

    def refit(self, X: np.ndarray, y: np.ndarray, seed: int) -> Any:
        from .evaluation import fit_configuration

        bundle = self.bundle
        return fit_configuration(
            bundle.experiment,
            X,
            y,
            model_id=bundle.model_id,
            scaler_id=bundle.scaler_id,
            loss_id=bundle.loss_id,
            augmentation_id=bundle.augmentation_id,
            config=self.config,
            model_parameters=dict(bundle.model_parameters or {}),
            random_seed=seed,
        )


def config_from_manifest(run_folder: str | Path | None) -> EvaluationConfig:
    """The EvaluationConfig the teacher was trained with, when its run recorded it."""

    if not run_folder:
        return EvaluationConfig()
    path = Path(run_folder) / "run_manifest.json"
    try:
        recorded = json.loads(path.read_text(encoding="utf-8")).get("configuration") or {}
    except (OSError, ValueError):
        return EvaluationConfig()
    names = {item.name: item for item in fields(EvaluationConfig)}
    values: dict[str, Any] = {}
    for key, value in recorded.items():
        if key not in names:
            continue
        if key == "strategy":
            try:
                value = EvaluationStrategy(value)
            except ValueError:
                continue
        elif isinstance(value, list):
            value = tuple(value)
        values[key] = value
    try:
        return EvaluationConfig(**values)
    except (TypeError, ValueError):
        return EvaluationConfig()


def load_teacher(
    model_path: str | Path,
    dataset_path: str | Path | None = None,
    *,
    group_column: str | None = None,
    observation_column: str | None = None,
    use_recorded_groups: bool = True,
) -> TeacherSource:
    """Load a saved regression_v4 bundle and rebuild its training matrix."""

    import joblib

    from regression_core import FlexibleDatasetLoader

    from .data_prep import column_ref, prepare_experiment_data

    path = Path(model_path).expanduser().resolve()
    bundle = joblib.load(path)
    if not all(hasattr(bundle, name) for name in ("experiment", "model", "x_scaler", "y_scaler")):
        raise ValueError("Edge deployment needs a model trained by this program (a regression_v4 bundle)")
    if str(getattr(bundle, "model_id", "")).startswith("edge_"):
        raise ValueError("This is already an edge model; choose the original model it came from")
    meta_path = path.with_suffix(".meta.json")
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except ValueError:
            meta = {}
    source = dataset_path or meta.get("dataset_path")
    if not source:
        raise ValueError(
            "This model does not record its training data (it predates this feature); choose the dataset file"
        )
    source = Path(source).expanduser()
    if not source.is_file():
        raise ValueError(f"Training data not found: {source}")
    dataset = FlexibleDatasetLoader().load(source)
    experiment = bundle.experiment

    class _Spec:
        input_columns = tuple(column_ref(name) for name in experiment.input_columns)
        output_columns = tuple(column_ref(name) for name in experiment.output_columns)

    missing = [ref.canonical_name for ref in (*_Spec.input_columns, *_Spec.output_columns)
               if ref.sheet not in dataset.sheets or ref.column not in dataset.sheets[ref.sheet].data.columns]
    if missing:
        raise ValueError("The dataset lacks the model's columns: " + ", ".join(missing))
    group = group_column or (meta.get("group_column") if use_recorded_groups else None)
    observation = observation_column or meta.get("observation_column")
    X, y, identity, dropped = prepare_experiment_data(
        dataset,
        _Spec,
        column_ref(observation) if observation else None,
        column_ref(group) if group else None,
    )
    return TeacherSource(
        bundle=bundle,
        bundle_path=path,
        meta=meta,
        config=config_from_manifest(meta.get("run_folder")),
        X=X,
        y=y,
        identity=identity,
        dataset_path=str(source.resolve()),
        dropped_rows=dropped,
    )


# ------------------------------------------------------------------- outcome
@dataclass
class FoldScore:
    key: str
    repeat: int
    fold: int
    nmae: float
    r2: float
    mae: float
    agreement_r2: float
    agreement_nmae: float
    n_test: int
    n_train: int


@dataclass
class VariantSummary:
    spec: VariantSpec
    label: str
    folds: int
    nmae_mean: float
    nmae_ci: tuple[float, float]
    r2_mean: float
    mae_mean: float
    agreement_r2: float
    delta: TTestResult | None
    relative_loss_percent: float
    ni_p: float
    ni_p_holm: float
    non_inferior: bool
    footprint: Footprint | None
    latency_us: float | None
    fits: bool
    budget_note: str
    build_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.spec.key,
            "label": self.label,
            "source": self.spec.source,
            "base": self.spec.base,
            "precision": self.spec.precision,
            "sparsity": self.spec.sparsity,
            "trees": self.spec.trees,
            "folds": self.folds,
            "mean_fold_nmae": self.nmae_mean,
            "nmae_ci95": list(self.nmae_ci),
            "mean_fold_r2": self.r2_mean,
            "mean_fold_mae": self.mae_mean,
            "agreement_with_teacher_r2": self.agreement_r2,
            "delta_nmae_vs_teacher": None if self.delta is None else self.delta.mean,
            "delta_ci95": None if self.delta is None else [self.delta.ci_low, self.delta.ci_high],
            "delta_p_two_sided": None if self.delta is None else self.delta.p_value,
            "relative_loss_percent": self.relative_loss_percent,
            "non_inferiority_p": self.ni_p,
            "non_inferiority_p_holm": self.ni_p_holm,
            "non_inferior": self.non_inferior,
            "footprint": None if self.footprint is None else self.footprint.to_dict(),
            "estimated_latency_us": self.latency_us,
            "fits_device": self.fits,
            "budget_note": self.budget_note,
            "build_note": self.build_note,
        }


@dataclass
class FinalVariant:
    model: EdgeModel
    x_scaler: Float32Standardizer
    y_scaler: Float32Standardizer


@dataclass
class EdgeOutcome:
    teacher_label: str
    teacher_model_id: str
    teacher_path: str
    dataset_path: str
    experiment: str
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    rows: int
    dropped_rows: int
    grouped: bool
    settings: EdgeSettings
    device: DeviceProfile
    margin: float
    teacher_nmae: float
    summaries: list[VariantSummary]
    scores: list[FoldScore]
    finals: dict[str, FinalVariant]
    oof: dict[str, np.ndarray]           # repetition-1 out-of-fold predictions per variant
    oof_truth: np.ndarray
    recommended: str
    recommendation_reason: str
    direct_notes: list[str]
    elapsed_seconds: float
    teacher_size_bytes: int
    started_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    def summary(self, key: str) -> VariantSummary:
        return next(item for item in self.summaries if item.spec.key == key)

    @property
    def recommended_summary(self) -> VariantSummary:
        return self.summary(self.recommended)

    def to_dict(self) -> dict[str, Any]:
        return {
            "teacher": {
                "label": self.teacher_label,
                "model_id": self.teacher_model_id,
                "path": self.teacher_path,
                "mean_fold_nmae": self.teacher_nmae,
                "size_bytes": self.teacher_size_bytes,
            },
            "dataset": {"path": self.dataset_path, "rows": self.rows, "dropped_rows": self.dropped_rows,
                        "grouped_cv": self.grouped},
            "experiment": self.experiment,
            "inputs": list(self.feature_names),
            "outputs": list(self.target_names),
            "device": self.device.to_dict(),
            "settings": self.settings.to_dict(),
            "non_inferiority_margin_nmae": self.margin,
            "recommended": self.recommended,
            "recommendation_reason": self.recommendation_reason,
            "direct_compression_notes": list(self.direct_notes),
            "variants": [item.to_dict() for item in self.summaries],
            "elapsed_seconds": self.elapsed_seconds,
        }


# ----------------------------------------------------------------- variants
def variant_label(spec: VariantSpec, family_label: str | None = None) -> str:
    if spec.source == "teacher":
        return "Original model"
    names = {
        "direct_linear": "Original as linear",
        "direct_mlp": "Original network",
        "direct_forest": "Original forest",
    }
    name = names.get(spec.base) or family_label or STUDENT_FAMILIES[spec.base]["label"]
    parts = [name]
    if spec.trees:
        parts[0] = f"{name} ({spec.trees} trees)"
    kind = STUDENT_FAMILIES.get(spec.base, {}).get("kind") or spec.base.split("_", 1)[1]
    tree_like = kind in {"tree", "boosted", "forest"}
    parts.append({"float32": "float32", "float16": "float16",
                  "integer": "int16" if tree_like else "int8"}[spec.precision])
    if spec.sparsity > 0:
        parts.append(f"{spec.sparsity * 100:.0f}% pruned")
    if spec.source == "distilled":
        parts.append("distilled")
    return " · ".join(parts)


def plan_variants(settings: EdgeSettings, direct: Mapping[str, Any]) -> list[VariantSpec]:
    """Every combination the settings ask for, teacher first."""

    specs = [VariantSpec(TEACHER_KEY, "teacher", "teacher")]

    def add(source: str, base: str, *, sparsity: float = 0.0, trees: int | None = None) -> None:
        for precision in settings.precisions or ():
            key = f"{base}__{precision}"
            if sparsity > 0:
                key += f"__p{int(round(sparsity * 100))}"
            if trees:
                key += f"__t{trees}"
            specs.append(VariantSpec(key, source, base, precision, sparsity, trees))

    if settings.include_direct:
        if "direct_linear" in direct:
            add("direct", "direct_linear")
        if "direct_mlp" in direct:
            for sparsity in settings.sparsities or (0.0,):
                add("direct", "direct_mlp", sparsity=sparsity)
        if "direct_forest" in direct:
            count = len(direct["direct_forest"].trees)
            sizes = sorted({size for size in settings.forest_sizes if size < count})
            for size in sizes:
                add("direct", "direct_forest", trees=size)
            if count <= 100:
                add("direct", "direct_forest", trees=count)
    for name in settings.students or ():
        kind = STUDENT_FAMILIES[name]["kind"]
        if kind == "linear" and settings.include_direct and "direct_linear" in direct:
            continue  # the original is already exactly linear
        if kind == "mlp":
            for sparsity in settings.sparsities or (0.0,):
                add("distilled", name, sparsity=sparsity)
        else:
            add("distilled", name)
    return specs


# ----------------------------------------------------------------- building
class VariantBuilder:
    """Builds every variant from one teacher and one set of training rows."""

    def __init__(self, teacher_predict: Callable[[np.ndarray], np.ndarray], teacher_bundle: Any,
                 X: np.ndarray, y: np.ndarray, settings: EdgeSettings, seed: int,
                 should_stop: Callable[[], bool]) -> None:
        self.teacher_predict = teacher_predict
        self.teacher_bundle = teacher_bundle
        self.settings = settings
        self.seed = seed
        self.should_stop = should_stop
        self.X = np.asarray(X, dtype=float)
        self.x_scaler = Float32Standardizer.fit_to(X)
        self.y_scaler = Float32Standardizer.fit_to(y)
        self.space = StudentSpace(self.x_scaler.mean_, self.x_scaler.scale_, self.y_scaler.mean_, self.y_scaler.scale_)
        Z = self.x_scaler.exact_transform(X)
        size = settings.transfer_size or int(min(3000, max(1000, 10 * len(X))))
        rng = np.random.default_rng(seed)
        self.transfer = transfer_set(Z, size, rng)
        self.labels = self.space.z_y(teacher_predict(self.space.raw_x(self.transfer)))
        self._bases: dict[tuple[str, float, int | None], EdgeModel | None] = {}
        self.notes: dict[str, str] = {}

    def direct_models(self) -> dict[str, EdgeModel]:
        found: dict[str, EdgeModel] = {}
        for name in ("direct_linear", "direct_mlp", "direct_forest"):
            model = self._base((name, 0.0, None))
            if model is not None:
                found[name] = model
        if "direct_linear" in found:
            # an affine teacher is exactly linear; the network/forest forms add nothing
            found.pop("direct_mlp", None)
        return found

    def _base(self, key: tuple[str, float, int | None]) -> EdgeModel | None:
        if key in self._bases:
            return self._bases[key]
        if self.should_stop():
            raise EdgeCancelled("cancelled")
        name, sparsity, trees = key
        T, Y = self.transfer, self.labels
        model: EdgeModel | None
        try:
            if name == "direct_linear":
                model = convert_affine_teacher(self.teacher_predict, self.space, T)
            elif name == "direct_mlp":
                if sparsity > 0:
                    parent = self._base((name, 0.0, None))
                    model = None if parent is None else prune_dense(
                        parent, sparsity, T, Y, seed=self.seed, should_stop=self.should_stop)
                else:
                    model = convert_torch_teacher(self.teacher_bundle, self.space, T, self.teacher_predict)
            elif name == "direct_forest":
                if trees is None:
                    model = convert_forest_teacher(self.teacher_bundle, self.space, T, self.teacher_predict,
                                                   raw_rows=self.X)
                else:
                    parent = self._base((name, 0.0, None))
                    model = None if parent is None else forest_subset(parent, trees)  # type: ignore[arg-type]
            else:
                family = STUDENT_FAMILIES[name]
                kind = family["kind"]
                if kind == "linear":
                    model = fit_linear_student(T, Y)
                elif kind == "mlp":
                    if sparsity > 0:
                        parent = self._base((name, 0.0, None))
                        model = None if parent is None else prune_dense(
                            parent, sparsity, T, Y, seed=self.seed, should_stop=self.should_stop)  # type: ignore[arg-type]
                    else:
                        layers = train_dense(T, Y, hidden=family["hidden"], seed=self.seed,
                                             should_stop=self.should_stop)
                        # distilled networks stay flat outside the region they were taught on
                        model = EdgeDenseModel(layers, family="mlp", input_range=(T.min(axis=0), T.max(axis=0)))
                elif kind == "tree":
                    model = fit_tree_student(T, Y, family["depth"], self.seed)
                elif kind == "boosted":
                    model = fit_boosted_student(T, Y, estimators=family["estimators"], depth=family["depth"],
                                                seed=self.seed)
                else:  # pragma: no cover
                    raise ValueError(kind)
        except InterruptedError as error:
            raise EdgeCancelled("cancelled") from error
        self._bases[key] = model
        return model

    def build(self, spec: VariantSpec) -> EdgeModel | None:
        base = self._base(spec.base_key)
        if base is None:
            return None
        return base.with_precision(spec.precision, self.transfer)

    def predict(self, model: EdgeModel, X: np.ndarray) -> np.ndarray:
        return self.y_scaler.inverse_transform(model.predict(self.x_scaler.transform(X)))


# ----------------------------------------------------------------- benchmark
def _agreement_r2(teacher: np.ndarray, student: np.ndarray) -> float:
    values = []
    for column in range(teacher.shape[1]):
        spread = float(np.sum((teacher[:, column] - teacher[:, column].mean()) ** 2))
        if spread <= 0:
            continue
        values.append(1.0 - float(np.sum((student[:, column] - teacher[:, column]) ** 2)) / spread)
    return float(np.mean(values)) if values else float("nan")


class EdgeBenchmark:
    def __init__(
        self,
        teacher: TeacherSource,
        settings: EdgeSettings,
        *,
        log: LogCallback | None = None,
        progress: ProgressCallback | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> None:
        self.teacher = teacher
        self.settings = settings.resolved()
        self.device = device_profile(self.settings.device)
        self.log = log or (lambda message: None)
        self.progress = progress or (lambda current, total, label: None)
        self.should_stop = should_stop or (lambda: False)

    def _check(self) -> None:
        if self.should_stop():
            raise EdgeCancelled("cancelled")

    def run(self) -> EdgeOutcome:
        started = time.time()
        settings = self.settings
        teacher = self.teacher
        X, y = teacher.X, teacher.y
        n_splits = settings.folds * settings.repeats
        total = n_splits + 2
        target_names = teacher.target_names

        self.log(f"Edge deployment for {self.device.name}: teacher {teacher.label}, {len(X)} rows, "
                 f"{settings.folds}-fold CV x {settings.repeats} repeats")
        self.progress(0, total, "Checking which compressions apply to the original model")
        full_builder = VariantBuilder(teacher.predict, teacher.bundle, X, y, settings,
                                      settings.random_seed, self.should_stop)
        direct = full_builder.direct_models()
        direct_notes = []
        for name, text in (("direct_linear", "the original model is affine in its inputs: exported exactly as a linear layer"),
                           ("direct_mlp", "the original network is a Linear/BatchNorm/ReLU stack: folded into dense layers"),
                           ("direct_forest", "the original forest is exported tree by tree")):
            if name in direct:
                direct_notes.append(text)
        if not direct_notes:
            direct_notes.append(
                f"{teacher.label} cannot be exported directly; every variant is distilled from it"
            )
        specs = plan_variants(settings, direct)
        self.log(f"{len(specs) - 1} variants: " + ", ".join(variant_label(spec) for spec in specs[1:]))

        scores: list[FoldScore] = []
        oof = {spec.key: np.full(y.shape, np.nan) for spec in specs}
        build_notes: dict[str, str] = {}
        split_index = 0
        for repeat in range(1, settings.repeats + 1):
            splits = list(cross_validation_splits(teacher.identity, settings.folds,
                                                  settings.random_seed + repeat - 1))
            for fold, split in enumerate(splits, start=1):
                self._check()
                split_index += 1
                label = f"Repeat {repeat}, fold {fold}: refitting the original model"
                self.progress(split_index, total, label)
                self.log(label)
                X_train, y_train = X[split.train], y[split.train]
                X_test, y_test = X[split.test], y[split.test]
                fold_seed = settings.random_seed + 1000 * repeat + fold
                fold_teacher = teacher.refit(X_train, y_train, fold_seed)

                def fold_predict(values: np.ndarray, model: Any = fold_teacher) -> np.ndarray:
                    return np.asarray(model.predict(values), dtype=float).reshape(len(values), -1)

                teacher_test = fold_predict(X_test)
                scores.append(self._score(TEACHER_KEY, repeat, fold, y_test, teacher_test, teacher_test,
                                          len(split.train), target_names))
                if repeat == 1:
                    oof[TEACHER_KEY][split.test] = teacher_test
                builder = VariantBuilder(fold_predict, fold_teacher, X_train, y_train, settings, fold_seed,
                                         self.should_stop)
                for spec in specs[1:]:
                    self._check()
                    model = builder.build(spec)
                    if model is None:
                        build_notes.setdefault(spec.key, "could not be built in every fold")
                        continue
                    predicted = builder.predict(model, X_test)
                    scores.append(self._score(spec.key, repeat, fold, y_test, predicted, teacher_test,
                                              len(split.train), target_names))
                    if repeat == 1:
                        oof[spec.key][split.test] = predicted

        self.progress(n_splits + 1, total, "Building the final models from the saved original model")
        self.log("Building every variant on all rows from the saved original model")
        finals: dict[str, FinalVariant] = {}
        for spec in specs[1:]:
            self._check()
            model = full_builder.build(spec)
            if model is not None:
                finals[spec.key] = FinalVariant(model, full_builder.x_scaler, full_builder.y_scaler)
            else:
                build_notes[spec.key] = "could not be built on all rows"

        summaries, teacher_nmae, margin = self._summaries(specs, scores, finals, build_notes)
        recommended, reason = self._recommend(summaries)
        self.progress(total, total, "Benchmark finished")
        return EdgeOutcome(
            teacher_label=teacher.label,
            teacher_model_id=str(teacher.bundle.model_id),
            teacher_path=str(teacher.bundle_path),
            dataset_path=teacher.dataset_path,
            experiment=teacher.bundle.experiment.display_name,
            feature_names=teacher.feature_names,
            target_names=target_names,
            rows=len(X),
            dropped_rows=teacher.dropped_rows,
            grouped=teacher.identity.is_grouped,
            settings=settings,
            device=self.device,
            margin=margin,
            teacher_nmae=teacher_nmae,
            summaries=summaries,
            scores=scores,
            finals=finals,
            oof={key: value for key, value in oof.items() if np.isfinite(value).all()},
            oof_truth=y,
            recommended=recommended,
            recommendation_reason=reason,
            direct_notes=direct_notes,
            elapsed_seconds=time.time() - started,
            teacher_size_bytes=teacher.bundle_path.stat().st_size if teacher.bundle_path.is_file() else 0,
        )

    @staticmethod
    def _score(key: str, repeat: int, fold: int, truth: np.ndarray, predicted: np.ndarray,
               teacher: np.ndarray, n_train: int, names: Sequence[str]) -> FoldScore:
        metrics = calculate_regression_metrics(truth, predicted, names)
        agreement = calculate_regression_metrics(teacher, predicted, names)
        return FoldScore(
            key=key, repeat=repeat, fold=fold, nmae=metrics.nmae, r2=metrics.reported_r2, mae=metrics.mae,
            agreement_r2=_agreement_r2(teacher, predicted), agreement_nmae=agreement.nmae,
            n_test=len(truth), n_train=n_train,
        )

    def _summaries(self, specs: Sequence[VariantSpec], scores: Sequence[FoldScore],
                   finals: Mapping[str, FinalVariant], build_notes: Mapping[str, str]
                   ) -> tuple[list[VariantSummary], float, float]:
        by_key: dict[str, dict[tuple[int, int], FoldScore]] = {}
        for score in scores:
            by_key.setdefault(score.key, {})[(score.repeat, score.fold)] = score
        teacher_scores = by_key.get(TEACHER_KEY, {})
        ratio = float(np.mean([s.n_test / max(1, s.n_train) for s in teacher_scores.values()])) if teacher_scores else 0.25
        teacher_nmae = float(np.mean([s.nmae for s in teacher_scores.values()])) if teacher_scores else float("nan")
        margin = self.settings.margin_percent / 100.0 * teacher_nmae
        provisional = []
        for spec in specs:
            rows = by_key.get(spec.key, {})
            values = [rows[key].nmae for key in sorted(rows)]
            level = corrected_resampled_ttest(values, ratio)
            delta: TTestResult | None = None
            ni_p = float("nan")
            if spec.source != "teacher":
                paired = [rows[key].nmae - teacher_scores[key].nmae for key in sorted(rows) if key in teacher_scores]
                delta = corrected_resampled_ttest(paired, ratio)
                if delta.n >= 2 and np.isfinite(delta.se) and delta.se > 0:
                    ni_p = float(_stats.t.cdf((delta.mean - margin) / delta.se, delta.df))
                elif delta.n >= 1:
                    ni_p = 0.0 if delta.mean < margin else 1.0
            final = finals.get(spec.key)
            footprint = final.model.footprint() if final is not None else None
            latency = self.device.latency_us(footprint, spec.precision) if footprint is not None else None
            if spec.source == "teacher":
                fits = self.device.python_runtime
                note = "" if fits else "needs the full Python stack; not deployable on this device"
            elif footprint is None:
                fits, note = False, build_notes.get(spec.key, "not built")
            else:
                fits, note = self.device.fits(footprint), self.device.budget_note(footprint)
            label = variant_label(spec)
            provisional.append((spec, label, rows, level, delta, ni_p, footprint, latency, fits, note))
        ni_values = [item[5] for item in provisional if item[0].source != "teacher"]
        adjusted = list(holm_adjust(ni_values)) if ni_values else []
        summaries = []
        cursor = 0
        for spec, label, rows, level, delta, ni_p, footprint, latency, fits, note in provisional:
            if spec.source == "teacher":
                p_holm, non_inferior = float("nan"), True
            else:
                p_holm = float(adjusted[cursor])
                cursor += 1
                non_inferior = bool(np.isfinite(p_holm) and p_holm < ALPHA)
            values = list(rows.values())
            relative = (delta.mean / teacher_nmae * 100.0) if (delta is not None and teacher_nmae) else 0.0
            summaries.append(VariantSummary(
                spec=spec,
                label=label,
                folds=len(values),
                nmae_mean=level.mean,
                nmae_ci=(level.ci_low, level.ci_high),
                r2_mean=float(np.mean([row.r2 for row in values])) if values else float("nan"),
                mae_mean=float(np.mean([row.mae for row in values])) if values else float("nan"),
                agreement_r2=float(np.mean([row.agreement_r2 for row in values])) if values else float("nan"),
                delta=delta,
                relative_loss_percent=relative,
                ni_p=ni_p,
                ni_p_holm=p_holm,
                non_inferior=non_inferior,
                footprint=footprint,
                latency_us=latency,
                fits=fits,
                budget_note=note,
                build_note=build_notes.get(spec.key, ""),
            ))
        return summaries, teacher_nmae, margin

    def _recommend(self, summaries: Sequence[VariantSummary]) -> tuple[str, str]:
        candidates = [item for item in summaries
                      if item.spec.source != "teacher" and item.footprint is not None and item.folds > 0]
        fitting = [item for item in candidates if item.fits]
        accepted = [item for item in fitting if item.non_inferior]
        if accepted:
            best = min(accepted, key=lambda item: (item.footprint.flash_bytes, item.nmae_mean,  # type: ignore[union-attr]
                                                   item.spec.source != "direct"))
            return best.spec.key, (
                "the smallest variant that fits the device and is non-inferior to the original model "
                f"(Holm-adjusted p = {best.ni_p_holm:.3g} for a loss below the margin)"
            )
        if fitting:
            best = min(fitting, key=lambda item: item.nmae_mean)
            reason = (
                "no variant met the non-inferiority margin, so the most accurate variant that fits the device "
                f"is recommended; expect about {best.relative_loss_percent:+.1f}% NMAE relative to the original"
            )
            if self.device.python_runtime:
                reason += "; the original model itself also runs on this device"
            return best.spec.key, reason
        if candidates:
            best = min(candidates, key=lambda item: item.footprint.flash_bytes)  # type: ignore[union-attr]
            return best.spec.key, (
                "no variant fits the device budget; the smallest one is shown, but it will not fit as is "
                f"({best.budget_note})"
            )
        raise ValueError("No edge variant could be built for this model")


# ------------------------------------------------------------- persistence
def save_outcome(outcome: EdgeOutcome, output_folder: str | Path) -> dict[str, Path]:
    """Write results JSON/CSVs, every final variant and the recommended bundle."""

    import joblib
    import pandas as pd

    from .evaluation import bundle_metadata, save_fitted_models

    output = Path(output_folder)
    output.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    paths["results_json"] = output / "edge_results.json"
    paths["results_json"].write_text(json.dumps(outcome.to_dict(), ensure_ascii=False, indent=2, default=str),
                                     encoding="utf-8")
    paths["variants_csv"] = output / "edge_variants.csv"
    pd.DataFrame([
        {key: value for key, value in item.to_dict().items() if key not in {"footprint", "nmae_ci95", "delta_ci95"}}
        | ({} if item.footprint is None else item.footprint.to_dict())
        | {"nmae_ci_low": item.nmae_ci[0], "nmae_ci_high": item.nmae_ci[1]}
        | ({} if item.delta is None else {"delta_ci_low": item.delta.ci_low, "delta_ci_high": item.delta.ci_high})
        for item in outcome.summaries
    ]).to_csv(paths["variants_csv"], index=False, encoding="utf-8-sig")
    paths["folds_csv"] = output / "edge_fold_metrics.csv"
    pd.DataFrame([asdict(score) for score in outcome.scores]).to_csv(paths["folds_csv"], index=False,
                                                                      encoding="utf-8-sig")
    paths["variants_joblib"] = output / "edge_variants.joblib"
    joblib.dump({"outcome": outcome}, paths["variants_joblib"])

    teacher_bundle = joblib.load(outcome.teacher_path)
    summary = outcome.recommended_summary
    final = outcome.finals[outcome.recommended]
    edge_bundle = edge_fitted_bundle(teacher_bundle, outcome, outcome.recommended)
    metrics = None
    if outcome.recommended in outcome.oof:
        metrics = calculate_regression_metrics(outcome.oof_truth, outcome.oof[outcome.recommended],
                                               outcome.target_names)
    saved = save_fitted_models(
        [edge_bundle],
        output,
        [bundle_metadata(
            edge_bundle,
            rank=1,
            evidence_stage="edge_benchmark",
            metrics=metrics,
            extra={
                "run_label": output.name,
                "dataset_path": outcome.dataset_path,
                "edge_device": outcome.device.key,
                "edge_variant": summary.spec.key,
                "edge_label": summary.label,
                "edge_precision": final.model.precision_label,
                "edge_footprint": None if summary.footprint is None else summary.footprint.to_dict(),
                "teacher_model": outcome.teacher_path,
                "configuration": summary.label,
            },
        )],
    )
    paths["edge_bundle"] = saved[0]
    return paths


def edge_fitted_bundle(teacher_bundle: Any, outcome: EdgeOutcome, key: str) -> Any:
    from .evaluation import FittedModelBundle

    final = outcome.finals[key]
    summary = outcome.summary(key)
    return FittedModelBundle(
        experiment=teacher_bundle.experiment,
        model_id=f"edge_{key}",
        model_name=f"Edge · {summary.label}",
        model=final.model,
        x_scaler=final.x_scaler,
        y_scaler=final.y_scaler,
        training_rows=outcome.rows,
        evidence_note=(
            f"Edge model for {outcome.device.name}, built from {outcome.teacher_label}; accuracy loss measured "
            f"by {outcome.settings.folds}-fold cross-validation x {outcome.settings.repeats} repeats."
        ),
        loss_id="native",
        scaler_id="standard",
        augmentation_id="original",
        repetition=1,
        model_parameters={
            "device": outcome.device.key,
            "precision": final.model.precision_label,
            "sparsity": summary.spec.sparsity,
            "source": summary.spec.source,
        },
    )


def load_outcome(run_folder: str | Path) -> EdgeOutcome:
    import joblib

    payload = joblib.load(Path(run_folder) / "edge_variants.joblib")
    return payload["outcome"]


def export_variant(outcome: EdgeOutcome, key: str, device_key: str | None, folder: str | Path,
                   bundle_path: str | Path | None = None):
    """Write the device package for one benchmarked variant."""

    from .edge_export import export_package

    if key not in outcome.finals:
        raise ValueError(f"Variant {key!r} has no final model; choose one of: {', '.join(outcome.finals)}")
    profile = DEVICES[device_key] if device_key else outcome.device
    final = outcome.finals[key]
    summary = outcome.summary(key)
    lines = [
        f"Original model: {outcome.teacher_label} — mean fold NMAE {outcome.teacher_nmae:.4g}",
        f"This model: mean fold NMAE {summary.nmae_mean:.4g} "
        f"(95% CI {summary.nmae_ci[0]:.4g}–{summary.nmae_ci[1]:.4g}), R² {summary.r2_mean:.3f}",
    ]
    if summary.delta is not None:
        lines.append(
            f"Change vs original: {summary.delta.mean:+.4g} NMAE ({summary.relative_loss_percent:+.1f}%), "
            f"95% CI {summary.delta.ci_low:+.4g} to {summary.delta.ci_high:+.4g}; "
            + ("non-inferior" if summary.non_inferior else "not shown non-inferior")
            + f" at a margin of {outcome.settings.margin_percent:g}%"
        )
    lines.append(f"Agreement with the original's predictions: R² {summary.agreement_r2:.3f}")
    return export_package(
        final.model,
        final.x_scaler,
        final.y_scaler,
        outcome.feature_names,
        outcome.target_names,
        label=summary.label,
        device=profile,
        folder=folder,
        test_inputs=_test_rows(outcome),
        summary_lines=lines,
        bundle_path=bundle_path,
    )


def _test_rows(outcome: EdgeOutcome) -> np.ndarray:
    final = next(iter(outcome.finals.values()))
    mean = final.x_scaler.mean_
    scale = final.x_scaler.scale_
    rng = np.random.default_rng(0)
    rows = mean + scale * np.clip(rng.normal(size=(6, mean.size)), -2, 2)
    rows[0] = mean
    rows[5] = mean + scale * np.where(np.arange(mean.size) % 2 == 0, 6.0, -6.0)  # far outside: exercises clamping
    return rows


def fold_matrix(outcome: EdgeOutcome) -> dict[str, list[float]]:
    by_key: dict[str, list[float]] = {}
    for score in sorted(outcome.scores, key=lambda s: (s.repeat, s.fold)):
        by_key.setdefault(score.key, []).append(score.nmae)
    return by_key


def is_finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False
