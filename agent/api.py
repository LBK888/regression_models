"""Headless operations shared by the command line and the MCP server.

Every function takes plain values (paths, column names, lists of strings and
numbers) and returns a JSON-ready ``dict``/``list``, so a caller never needs
to know the program's internal classes.  Long operations accept three
callbacks — ``log(message)``, ``progress(current, total, label)`` and
``should_stop() -> bool`` — and run the same workers the window uses, so a
run started here writes exactly the folder, report and model bundles a run
started from the training tab would.
"""

from __future__ import annotations

import csv
import itertools
import json
from datetime import datetime
from pathlib import Path
import sys
from typing import Any, Callable, Mapping, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

LogCallback = Callable[[str], None]
ProgressCallback = Callable[[int, int, str], None]
StopCallback = Callable[[], bool]


class AgentError(ValueError):
    """A problem with the request itself (bad column, unknown model, ...)."""


def _quiet(*_args: Any) -> None:
    return None


def _never() -> bool:
    return False


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    return value


# =============================================================== datasets
def load_dataset(path: str | Path):
    from regression_core import FlexibleDatasetLoader

    source = Path(path).expanduser()
    if not source.is_file():
        raise AgentError(f"Dataset not found: {source}")
    return FlexibleDatasetLoader().load(source)


def inspect_dataset(path: str | Path, *, preview_rows: int = 3) -> dict[str, Any]:
    """Sheets, columns, which columns are numeric enough to train on, and a preview."""

    bundle = load_dataset(path)
    sheets = []
    for name, loaded in bundle.sheets.items():
        profile = loaded.profile
        columns = []
        for column, column_profile in profile.column_profiles.items():
            entry: dict[str, Any] = {
                "name": column,
                "column": f"{name}::{column}",
                "trainable": bool(column_profile.trainable),
                "numeric_ratio": round(float(column_profile.numeric_ratio), 3),
                "missing": int(column_profile.missing),
                "unique": int(column_profile.unique_values),
            }
            if column_profile.trainable:
                import pandas as pd

                values = pd.to_numeric(loaded.data[column], errors="coerce").dropna()
                if len(values):
                    entry.update(min=float(values.min()), max=float(values.max()), mean=float(values.mean()))
            columns.append(entry)
        preview = loaded.data.head(preview_rows).astype(object).where(loaded.data.head(preview_rows).notna(), None)
        sheets.append({
            "sheet": name,
            "rows": int(profile.cleaned_rows),
            "complete_rows": int(profile.valid_complete_rows),
            "header_detected": bool(profile.header_detected),
            "columns": columns,
            "preview": preview.to_dict(orient="records"),
        })
    return _jsonable({
        "path": str(Path(path).expanduser().resolve()),
        "sheets": sheets,
        "hint": "Refer to columns as 'Sheet::Column' (or the bare column name when it is unique). "
                "Only trainable (numeric) columns can be inputs or outputs.",
    })


def resolve_column(bundle: Any, name: str):
    """``Sheet::Column`` or a bare column name that is unique across sheets."""

    from regression_core import ColumnRef

    text = str(name).strip()
    if "::" in text:
        sheet, _sep, column = text.partition("::")
        if sheet in bundle.sheets and column in bundle.sheets[sheet].data.columns:
            return ColumnRef(sheet, column)
        raise AgentError(f"Column {text!r} not found")
    matches = [ColumnRef(sheet, column) for sheet, loaded in bundle.sheets.items()
               for column in loaded.data.columns if str(column) == text]
    if not matches:
        matches = [ColumnRef(sheet, column) for sheet, loaded in bundle.sheets.items()
                   for column in loaded.data.columns if str(column).lower() == text.lower()]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise AgentError(f"Column {text!r} not found; run 'inspect' to list the columns")
    raise AgentError(f"Column {text!r} exists in several sheets; write it as 'Sheet::Column'")


def _split(values: str | Sequence[str] | None) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        return [part.strip() for part in values.split(",") if part.strip()]
    return [str(part).strip() for part in values if str(part).strip()]


def build_experiments(
    bundle: Any,
    inputs: Sequence[str] | str,
    outputs: Sequence[str] | str,
    *,
    always_inputs: Sequence[str] | str = (),
    input_subsets: bool = False,
    each_output: bool = False,
    max_experiments: int = 64,
    min_rows: int = 8,
) -> list[tuple[Any, Any]]:
    """Experiments as (legacy spec, ExperimentRecord) pairs, the form the workers take.

    By default the listed inputs form one input set and the listed outputs one
    joint target.  ``input_subsets`` tries every non-empty subset of
    ``inputs`` (always adding ``always_inputs``); ``each_output`` predicts each
    output on its own instead of jointly.
    """

    from regression_core import ExperimentSpec

    from regression_v4.domain import ExperimentRecord

    input_refs = [resolve_column(bundle, name) for name in _split(inputs)]
    always_refs = [resolve_column(bundle, name) for name in _split(always_inputs)]
    output_refs = [resolve_column(bundle, name) for name in _split(outputs)]
    if not input_refs and not always_refs:
        raise AgentError("Give at least one input column")
    if not output_refs:
        raise AgentError("Give at least one output column")
    overlap = {ref.canonical_name for ref in (*input_refs, *always_refs)} & {ref.canonical_name for ref in output_refs}
    if overlap:
        raise AgentError("A column cannot be both input and output: " + ", ".join(sorted(overlap)))
    if input_subsets and input_refs:
        input_sets = [list(combo) for size in range(1, len(input_refs) + 1)
                      for combo in itertools.combinations(input_refs, size)]
    else:
        input_sets = [input_refs]
    output_sets = [[ref] for ref in output_refs] if each_output else [output_refs]
    jobs = []
    for input_set in input_sets:
        refs = list(dict.fromkeys([*input_set, *always_refs]))
        for output_set in output_sets:
            frame = bundle.build_numeric_frame(tuple(refs) + tuple(output_set))
            valid = int(frame.notna().all(axis=1).sum())
            if valid < min_rows:
                continue
            spec = ExperimentSpec(
                experiment_id=f"EXP_{len(jobs) + 1:05d}",
                input_units=tuple(ref.canonical_name for ref in refs),
                output_units=tuple(ref.canonical_name for ref in output_set),
                input_labels=tuple(ref.column for ref in refs),
                output_labels=tuple(ref.column for ref in output_set),
                input_columns=tuple(refs),
                output_columns=tuple(output_set),
                valid_rows=valid,
                dropped_rows=int(len(frame) - valid),
            )
            jobs.append((spec, ExperimentRecord.from_legacy(spec)))
            if len(jobs) > max_experiments:
                raise AgentError(
                    f"More than {max_experiments} experiments; narrow the inputs or raise max_experiments"
                )
    if not jobs:
        raise AgentError(f"No experiment has at least {min_rows} complete rows")
    return jobs


# ============================================================= algorithms
def list_algorithms() -> list[dict[str, Any]]:
    from regression_v4.models import model_configuration, model_registry

    return [
        {
            "model_id": capability.model_id,
            "name": capability.display_name,
            "availability": capability.availability.value,
            "usable": capability.enabled,
            "note": capability.reason,
            "preset": model_configuration(capability.model_id),
        }
        for capability in model_registry()
    ]


DEFAULT_MODELS = ("mean", "ridge", "pls", "svr_rbf", "random_forest", "extra_trees", "lightgbm", "xgboost",
                  "catboost", "deep_mlp")


def resolve_models(models: Sequence[str] | str | None, *, default: Sequence[str] = DEFAULT_MODELS) -> list[str]:
    from regression_v4.models import model_registry

    usable = [capability.model_id for capability in model_registry() if capability.enabled]
    requested = _split(models) or ["default"]
    if requested == ["all"]:
        return usable
    if requested == ["default"]:
        chosen = [model for model in default if model in usable]
    else:
        unknown = [model for model in requested if model not in usable]
        if unknown:
            raise AgentError("Unknown or unavailable models: " + ", ".join(unknown)
                             + "; run 'algorithms' for the list")
        chosen = requested
    if "mean" not in chosen:
        chosen = ["mean", *chosen]  # the Mean baseline anchors every comparison
    return chosen


# ================================================================ running
_APP = None


def _core_app() -> Any:
    global _APP
    from PyQt6.QtCore import QCoreApplication

    _APP = QCoreApplication.instance() or QCoreApplication([])
    return _APP


def _run_worker(worker: Any, log: LogCallback, progress: ProgressCallback, should_stop: StopCallback) -> Any:
    """Run a training QThread to the end without a window, honouring cancellation."""

    from PyQt6.QtCore import Qt

    _core_app()
    outcome: dict[str, Any] = {}
    direct = Qt.ConnectionType.DirectConnection
    worker.log_message.connect(log, direct)
    worker.progress_changed.connect(progress, direct)
    worker.completed.connect(lambda artifacts: outcome.setdefault("completed", artifacts), direct)
    worker.failed.connect(lambda detail: outcome.setdefault("failed", detail), direct)
    worker.cancelled.connect(lambda message: outcome.setdefault("cancelled", message), direct)
    worker.start()
    while not worker.wait(250):
        if should_stop() and not worker.isInterruptionRequested():
            log("Cancellation requested; stopping at the next safe point")
            worker.requestInterruption()
    if "failed" in outcome:
        raise RuntimeError(str(outcome["failed"]))
    if "cancelled" in outcome:
        raise InterruptedError(str(outcome["cancelled"]))
    return outcome.get("completed")


def new_run_folder(output: str | Path | None, prefix: str = "run") -> Path:
    from project_paths import DEFAULT_OUTPUT_ROOT

    if output:
        folder = Path(output).expanduser().resolve()
        folder.mkdir(parents=True, exist_ok=True)
        return folder
    base = Path(DEFAULT_OUTPUT_ROOT)
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = base / f"{prefix}_{stamp}"
    folder.mkdir()
    return folder


def benchmark_config(
    *,
    folds: int = 3,
    repeats: int = 1,
    seed: int = 42,
    strategy: str = "nested_cv",
    test_size: float = 0.2,
    confirm: bool = False,
    confirm_folds: int = 5,
    confirm_repeats: int = 3,
    confirm_inner_folds: int = 3,
    tuning_budget: int = 8,
    finalists: int = 5,
    augmentations: Sequence[str] | str = (),
    augmentation_policy: str | None = None,
    losses: Sequence[str] | str = ("mse",),
    scalers: Sequence[str] | str = ("standard",),
    epochs: int = 500,
    patience: int = 30,
    refit: bool = True,
    xai: bool = False,
    xai_drop_column: bool = True,
) -> Any:
    from regression_v4.domain import EvaluationConfig, EvaluationStrategy

    try:
        chosen = EvaluationStrategy(strategy)
    except ValueError as error:
        raise AgentError(f"Unknown strategy {strategy!r}: use one of "
                         + ", ".join(item.value for item in EvaluationStrategy)) from error
    augment = tuple(_split(augmentations))
    policy = augmentation_policy or ("compare_separately" if augment else "original_only")
    cv = chosen in {EvaluationStrategy.NESTED_CV, EvaluationStrategy.EXTERNAL_VALIDATION}
    try:
        return EvaluationConfig(
            strategy=chosen,
            test_size=test_size,
            screening_folds=folds,
            repetitions=repeats,
            random_seed=seed,
            run_confirmation=bool(confirm and cv),
            confirmation_folds=confirm_folds,
            confirmation_repeats=confirm_repeats,
            confirmation_inner_folds=confirm_inner_folds,
            confirmation_tuning_budget=tuning_budget,
            finalists_per_task=finalists,
            confirmation_augmentation_ablation=bool(confirm and cv and augment),
            augmentation_policy=policy,
            selected_augmentations=augment if policy != "original_only" else (),
            selected_losses=tuple(_split(losses)) or ("mse",),
            selected_scalers=tuple(_split(scalers)) or ("standard",),
            epochs=epochs,
            patience=patience,
            refit_on_all_data=refit,
            run_xai=bool(xai and chosen != EvaluationStrategy.TRAIN_FINAL_ONLY),
            xai_drop_column=xai_drop_column,
        )
    except ValueError as error:
        raise AgentError(str(error)) from error


def _id_refs(bundle: Any, group: str | None, observation: str | None) -> tuple[Any, Any]:
    group_ref = resolve_column(bundle, group) if group else None
    observation_ref = resolve_column(bundle, observation) if observation else None
    return observation_ref, group_ref


def run_benchmark(
    dataset: str | Path,
    inputs: Sequence[str] | str,
    outputs: Sequence[str] | str,
    *,
    models: Sequence[str] | str | None = None,
    always_inputs: Sequence[str] | str = (),
    input_subsets: bool = False,
    each_output: bool = False,
    group: str | None = None,
    observation: str | None = None,
    output: str | Path | None = None,
    label: str = "",
    log: LogCallback = _quiet,
    progress: ProgressCallback = _quiet,
    should_stop: StopCallback = _never,
    **config_options: Any,
) -> dict[str, Any]:
    """A Benchmark Run: screening (+ optional Confirmation, XAI), report and saved models."""

    from regression_v4.ui import BenchmarkWorker

    bundle = load_dataset(dataset)
    jobs = build_experiments(bundle, inputs, outputs, always_inputs=always_inputs,
                             input_subsets=input_subsets, each_output=each_output)
    observation_ref, group_ref = _id_refs(bundle, group, observation)
    model_ids = resolve_models(models)
    config = benchmark_config(**config_options)
    folder = new_run_folder(output)
    log(f"Benchmark Run: {len(jobs)} experiment(s) x {len(model_ids)} model(s) -> {folder}")
    worker = BenchmarkWorker(bundle, jobs, observation_ref, group_ref, model_ids, config, str(folder),
                             run_label=label or folder.name)
    _run_worker(worker, log, progress, should_stop)
    return summarize_run(folder)


def run_auto_digging(
    dataset: str | Path,
    inputs: Sequence[str] | str,
    outputs: Sequence[str] | str,
    *,
    budget: str = "standard",
    models: Sequence[str] | str | None = "all",
    always_inputs: Sequence[str] | str = (),
    input_subsets: bool = False,
    each_output: bool = False,
    group: str | None = None,
    observation: str | None = None,
    output: str | Path | None = None,
    label: str = "",
    seed: int = 42,
    refit: bool = True,
    xai: bool = True,
    xai_drop_column: bool = True,
    log: LogCallback = _quiet,
    progress: ProgressCallback = _quiet,
    should_stop: StopCallback = _never,
) -> dict[str, Any]:
    """Auto Digging: staged search for the best settings, then report and saved models."""

    from regression_v4.domain import EvaluationConfig, EvaluationStrategy
    from regression_v4.ui import AUTO_DIGGING_BUDGETS, AutoDiggingWorker

    if budget not in AUTO_DIGGING_BUDGETS:
        raise AgentError(f"Unknown budget {budget!r}: use " + ", ".join(AUTO_DIGGING_BUDGETS))
    bundle = load_dataset(dataset)
    jobs = build_experiments(bundle, inputs, outputs, always_inputs=always_inputs,
                             input_subsets=input_subsets, each_output=each_output)
    observation_ref, group_ref = _id_refs(bundle, group, observation)
    model_ids = resolve_models(models)
    config = EvaluationConfig(strategy=EvaluationStrategy.NESTED_CV, random_seed=seed, refit_on_all_data=refit,
                              selected_losses=("mse",), run_xai=xai, xai_drop_column=xai_drop_column)
    folder = new_run_folder(output, prefix="dig")
    log(f"Auto Digging ({budget}): {len(jobs)} experiment(s), {len(model_ids)} model(s) -> {folder}")
    worker = AutoDiggingWorker(bundle, jobs, observation_ref, group_ref, model_ids, config, str(folder),
                               budget=budget, run_label=label or folder.name)
    _run_worker(worker, log, progress, should_stop)
    return summarize_run(folder)


def plan_auto_digging(dataset: str | Path, inputs: Sequence[str] | str, outputs: Sequence[str] | str, *,
                      budget: str = "standard", models: Sequence[str] | str | None = "all",
                      always_inputs: Sequence[str] | str = (), input_subsets: bool = False,
                      each_output: bool = False, group: str | None = None, observation: str | None = None,
                      seed: int = 42, xai: bool = True) -> dict[str, Any]:
    """The stages and fit counts Auto Digging would run, without running them."""

    from regression_v4.auto_digging import DataProfile, PreparedExperiment, plan_auto_digging as plan
    from regression_v4.data_prep import prepare_experiment_data

    bundle = load_dataset(dataset)
    jobs = build_experiments(bundle, inputs, outputs, always_inputs=always_inputs,
                             input_subsets=input_subsets, each_output=each_output)
    observation_ref, group_ref = _id_refs(bundle, group, observation)
    prepared = []
    for spec, record in jobs:
        X, y, identity, _dropped = prepare_experiment_data(bundle, spec, observation_ref, group_ref)
        prepared.append(PreparedExperiment(record, X, y, identity))
    profile = DataProfile.from_prepared(prepared)
    from dataclasses import asdict

    result = plan(profile, resolve_models(models), budget=budget, run_xai=xai, random_seed=seed)
    return _jsonable({"profile": asdict(profile), "plan": result.to_dict()})


# ============================================================ run results
def summarize_run(run_folder: str | Path) -> dict[str, Any]:
    """Where the report is, which configuration won each target, and the saved models."""

    folder = Path(run_folder).expanduser().resolve()
    if not folder.is_dir():
        raise AgentError(f"Run folder not found: {folder}")
    summary: dict[str, Any] = {"run_folder": str(folder)}
    for name, key in (("benchmark_report.pdf", "report_pdf"), ("benchmark_report.md", "report_markdown"),
                      ("edge_report.pdf", "report_pdf"), ("edge_report.md", "report_markdown")):
        if (folder / name).is_file():
            summary[key] = str(folder / name)
    if "report_pdf" not in summary:
        pdfs = sorted(folder.glob("*.pdf"))
        if pdfs:
            summary["report_pdf"] = str(pdfs[0])
    if "report_markdown" not in summary:
        markdowns = sorted(folder.glob("*.md"))
        if markdowns:
            summary["report_markdown"] = str(markdowns[0])
    manifest_path = folder / "run_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary["final_leaders"] = manifest.get("final_leaders")
        if manifest.get("auto_digging_recommendations"):
            summary["auto_digging_recommendations"] = manifest["auto_digging_recommendations"]
        summary["evidence_counts"] = manifest.get("evidence_counts")
        if manifest.get("figure_errors"):
            summary["figure_errors"] = manifest["figure_errors"]
    edge = folder / "edge_results.json"
    if edge.is_file():
        result = json.loads(edge.read_text(encoding="utf-8"))
        summary["edge"] = {
            "device": (result.get("device") or {}).get("key"),
            "recommended": result.get("recommended"),
            "recommendation_reason": result.get("recommendation_reason"),
            "export_folder": (result.get("export") or {}).get("folder"),
            "variants": [
                {key: variant.get(key) for key in ("key", "label", "mean_fold_nmae", "relative_loss_percent",
                                                    "non_inferior", "fits_device")}
                | {"flash_bytes": (variant.get("footprint") or {}).get("flash_bytes")}
                for variant in result.get("variants", [])
            ],
        }
    models = []
    for meta_path in sorted((folder / "models").glob("*.meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        metrics = meta.get("metrics") or {}
        models.append({
            "file": str(meta_path.with_name(meta.get("bundle_file") or meta_path.name.replace(".meta.json", ".joblib"))),
            "rank": meta.get("rank"),
            "target": meta.get("target_task_name"),
            "model": meta.get("model_name"),
            "configuration": meta.get("configuration"),
            "evidence": meta.get("evidence_stage"),
            "nmae": metrics.get("nmae"),
            "reported_r2": metrics.get("reported_r2"),
            "inputs": meta.get("feature_labels"),
            "outputs": meta.get("target_labels"),
        })
    summary["saved_models"] = models
    return _jsonable(summary)


def read_report(run_folder: str | Path, *, max_chars: int = 60000) -> dict[str, Any]:
    """The Markdown text of a run's report (the PDF has the same content)."""

    summary = summarize_run(run_folder)
    path = summary.get("report_markdown")
    if not path:
        raise AgentError("This run folder has no Markdown report")
    text = Path(path).read_text(encoding="utf-8")
    truncated = len(text) > max_chars
    return {"path": path, "truncated": truncated, "text": text[:max_chars]}


def list_runs(limit: int = 20) -> list[dict[str, Any]]:
    from project_paths import DEFAULT_OUTPUT_ROOT

    base = Path(DEFAULT_OUTPUT_ROOT)
    if not base.is_dir():
        return []
    folders = sorted((path for path in base.iterdir() if path.is_dir() and not path.name.startswith("_")),
                     key=lambda path: path.stat().st_mtime, reverse=True)
    rows = []
    for folder in folders[:limit]:
        kind = ("edge" if (folder / "edge_results.json").is_file()
                else "auto_digging" if folder.name.startswith("dig_") else "benchmark")
        rows.append({
            "run_folder": str(folder),
            "kind": kind,
            "modified": datetime.fromtimestamp(folder.stat().st_mtime).isoformat(timespec="seconds"),
            "has_report": any(folder.glob("*.pdf")),
            "saved_models": len(list((folder / "models").glob("*.joblib"))) if (folder / "models").is_dir() else 0,
        })
    return rows


# ================================================================ models
def list_models(*, usable_only: bool = False, probe: bool = False) -> list[dict[str, Any]]:
    from app.model_library import LibraryIndex, scan_library

    rows = []
    for entry in scan_library(LibraryIndex(), probe=probe):
        if usable_only and probe and not entry.usable:
            continue
        rows.append({
            "id": entry.entry_id,
            "path": str(entry.path),
            "run": entry.run_label,
            "name": entry.display_name,
            "model_id": entry.model_id,
            "target": entry.target_task,
            "rank": entry.rank,
            "evidence": entry.evidence_stage,
            "inputs": list(entry.feature_names),
            "outputs": list(entry.target_names),
            "reported_r2": entry.reported_r2,
            "mape_percent": entry.mape_percent,
            "nmae": entry.metrics.get("nmae"),
            "enabled": entry.enabled,
            "status": entry.reason if probe else "not probed",
        })
    return _jsonable(rows)


def resolve_model(reference: str | Path) -> Path:
    """A model file path, or a library id as 'models list' prints it."""

    from project_paths import PROJECT_ROOT as ROOT

    text = str(reference).strip()
    path = Path(text).expanduser()
    if path.is_file():
        return path.resolve()
    candidate = Path(ROOT) / text
    if candidate.is_file():
        return candidate.resolve()
    from app.model_library import LibraryIndex, scan_library

    matches = [entry.path for entry in scan_library(LibraryIndex(), probe=False)
               if entry.entry_id == text or entry.entry_id.endswith(text) or entry.display_name == text]
    if len(matches) == 1:
        return Path(matches[0]).resolve()
    if not matches:
        raise AgentError(f"Model {text!r} not found; run 'models list'")
    raise AgentError(f"{len(matches)} models match {text!r}; use the full id or path")


def model_info(reference: str | Path) -> dict[str, Any]:
    from app.adapters import load_predictor, read_sidecar

    path = resolve_model(reference)
    predictor = load_predictor(path)
    meta = read_sidecar(path)
    keep = ("model_name", "model_id", "target_task_name", "experiment", "evidence_stage", "rank", "configuration",
            "loss", "scaler", "augmentation", "model_parameters", "training_rows", "metrics", "dataset_path",
            "run_folder", "saved_at", "edge_device", "edge_label", "edge_footprint", "evidence_note")
    return _jsonable({
        "path": str(path),
        "kind": predictor.kind,
        "architecture": predictor.architecture,
        "inputs": list(predictor.feature_names),
        "outputs": list(predictor.target_names),
        **{key: meta.get(key) for key in keep if meta.get(key) is not None},
    })


def _rows_to_matrix(rows: Any, feature_names: Sequence[str]) -> np.ndarray:
    if isinstance(rows, (str, Path)) and Path(str(rows)).expanduser().is_file():
        return _csv_matrix(Path(str(rows)).expanduser(), feature_names)
    if isinstance(rows, str):
        rows = json.loads(rows)
    if isinstance(rows, Mapping):
        rows = [rows]
    if not isinstance(rows, list) or not rows:
        raise AgentError("Give rows as a list of {input: value} objects, a list of value lists, or a CSV path")
    if all(isinstance(row, Mapping) for row in rows):
        lookup = _name_lookup(feature_names)
        matrix = []
        for row in rows:
            values = {}
            for key, value in row.items():
                index = lookup.get(_normal(key))
                if index is not None:
                    values[index] = float(value)
            missing = [feature_names[index] for index in range(len(feature_names)) if index not in values]
            if missing:
                raise AgentError("Missing inputs: " + ", ".join(missing))
            matrix.append([values[index] for index in range(len(feature_names))])
        return np.asarray(matrix, dtype=float)
    matrix = np.asarray(rows, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.shape[1] != len(feature_names):
        raise AgentError(f"Each row needs {len(feature_names)} values in this order: {', '.join(feature_names)}")
    return matrix


def _normal(name: Any) -> str:
    import re

    tail = str(name).rsplit("::", 1)[-1]
    return re.sub(r"[^0-9a-z一-鿿]+", "", tail.lower())


def _name_lookup(feature_names: Sequence[str]) -> dict[str, int]:
    return {_normal(name): index for index, name in enumerate(feature_names)}


def _csv_matrix(path: Path, feature_names: Sequence[str]) -> np.ndarray:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        import pandas as pd

        frame = pd.read_excel(path)
        records = frame.to_dict(orient="records")
    else:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            records = list(csv.DictReader(handle))
    lookup = _name_lookup(feature_names)
    matrix = []
    for record in records:
        values: dict[int, float] = {}
        for key, value in record.items():
            index = lookup.get(_normal(key))
            if index is not None and value not in (None, ""):
                values[index] = float(value)
        if len(values) == len(feature_names):
            matrix.append([values[index] for index in range(len(feature_names))])
    if not matrix:
        raise AgentError("No row of the file has every input: " + ", ".join(feature_names))
    return np.asarray(matrix, dtype=float)


def predict(reference: str | Path, rows: Any, *, output_csv: str | Path | None = None) -> dict[str, Any]:
    from app.adapters import load_predictor

    path = resolve_model(reference)
    predictor = load_predictor(path)
    matrix = _rows_to_matrix(rows, predictor.feature_names)
    prediction = predictor.predict(matrix)
    result: dict[str, Any] = {
        "model": str(path),
        "inputs": list(predictor.feature_names),
        "outputs": list(predictor.target_names),
        "rows": int(matrix.shape[0]),
        "predictions": [dict(zip(predictor.target_names, map(float, row))) for row in prediction[:1000]],
    }
    if len(prediction) > 1000:
        result["note"] = "only the first 1000 predictions are listed; use output_csv for all"
    if output_csv:
        target = Path(output_csv).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow([*predictor.feature_names, *predictor.target_names])
            for inputs, outputs in zip(matrix, prediction):
                writer.writerow([*map(float, inputs), *map(float, outputs)])
        result["output_csv"] = str(target.resolve())
    return _jsonable(result)


# ================================================================== edge
def list_devices() -> list[dict[str, Any]]:
    from regression_v4.edge_devices import DEVICES
    from regression_v4.edge_models import STUDENT_FAMILIES

    families = {key: value["label"] for key, value in STUDENT_FAMILIES.items()}
    return _jsonable([profile.to_dict() | {"student_families": families} for profile in DEVICES.values()])


def run_edge(
    model: str | Path,
    *,
    device: str = "esp32",
    dataset: str | Path | None = None,
    group: str | None = None,
    students: Sequence[str] | str | None = None,
    precisions: Sequence[str] | str | None = None,
    pruning: Sequence[float] | str | None = None,
    include_direct: bool = True,
    folds: int = 5,
    repeats: int = 2,
    margin_percent: float = 5.0,
    seed: int = 42,
    output: str | Path | None = None,
    log: LogCallback = _quiet,
    progress: ProgressCallback = _quiet,
    should_stop: StopCallback = _never,
) -> dict[str, Any]:
    """Benchmark compressed / distilled / quantized variants, export the best one, write the report."""

    from regression_v4.edge_benchmark import EdgeCancelled, EdgeSettings
    from regression_v4.edge_pipeline import run_edge_deployment

    levels = None
    if pruning is not None:
        levels = tuple(float(value) for value in (_split(pruning) if isinstance(pruning, str) else pruning))
        levels = tuple(value / 100.0 if value > 1 else value for value in levels)
    try:
        settings = EdgeSettings(
            device=device,
            students=tuple(_split(students)) or None,
            precisions=tuple(_split(precisions)) or None,
            sparsities=levels,
            include_direct=include_direct,
            folds=folds,
            repeats=repeats,
            margin_percent=margin_percent,
            random_seed=seed,
        ).resolved()
    except ValueError as error:
        raise AgentError(str(error)) from error
    path = resolve_model(model)
    folder = new_run_folder(output, prefix=f"edge_{device}")
    no_groups = isinstance(group, str) and group.strip().lower() == "none"
    try:
        run_edge_deployment(path, folder, settings, dataset_path=dataset,
                            group_column=None if no_groups else group, use_recorded_groups=not no_groups,
                            log=log, progress=progress, should_stop=should_stop)
    except EdgeCancelled as error:
        raise InterruptedError("cancelled") from error
    return _jsonable(summarize_run(folder) | {"edge_details": str(folder / "edge_results.json")})


def edge_export(run_folder: str | Path, *, variant: str | None = None, device: str | None = None,
                output: str | Path | None = None) -> dict[str, Any]:
    from regression_v4.edge_pipeline import export_from_run

    try:
        result = export_from_run(run_folder, variant, device, output)
    except ValueError as error:
        raise AgentError(str(error)) from error
    return _jsonable(result.to_dict())


# ================================================================= status
def environment() -> dict[str, Any]:
    """Versions, compute device, folders: what an agent should know before starting."""

    import platform

    from project_paths import DEFAULT_OUTPUT_ROOT, MODEL_LIBRARY_ROOT
    from version import APP_VERSION

    info: dict[str, Any] = {
        "app_version": APP_VERSION,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "project_root": str(PROJECT_ROOT),
        "runs_folder": str(DEFAULT_OUTPUT_ROOT),
        "model_library_folder": str(MODEL_LIBRARY_ROOT),
    }
    try:
        import regression_core

        info["compute_device"] = str(regression_core.DEVICE)
    except Exception as error:  # pragma: no cover - torch missing
        info["compute_device"] = f"unavailable: {error}"
    return info
