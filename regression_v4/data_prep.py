"""Turn a loaded dataset and an experiment's columns into X, y and row identities.

Shared by the training tab, the edge deployment tab and the headless
CLI / MCP interfaces, so all of them drop the same incomplete rows and build
the same observation and group identities.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from regression_core import ColumnRef, DatasetBundle

from .splitting import DatasetIdentity


def column_ref(canonical: str) -> ColumnRef:
    """``"Sheet::Column"`` back to a :class:`ColumnRef`."""

    sheet, separator, column = str(canonical).partition("::")
    if not separator:
        raise ValueError(f"Column names must look like 'Sheet::Column', got {canonical!r}")
    return ColumnRef(sheet, column)


def dataset_source_metadata(
    bundle: DatasetBundle,
    observation_ref: ColumnRef | None,
    group_ref: ColumnRef | None,
    run_label: str = "",
) -> dict[str, Any]:
    """Recorded with every saved model so later tools can find its training data."""

    source = getattr(bundle, "source_path", "") or ""
    return {
        "run_label": run_label,
        "dataset_path": str(Path(source).resolve()) if source else None,
        "observation_column": observation_ref.canonical_name if observation_ref is not None else None,
        "group_column": group_ref.canonical_name if group_ref is not None else None,
    }


def prepare_experiment_data(
    bundle: DatasetBundle,
    spec: Any,
    observation_ref: ColumnRef | None,
    group_ref: ColumnRef | None,
) -> tuple[np.ndarray, np.ndarray, DatasetIdentity, int]:
    refs = spec.input_columns + spec.output_columns
    frame = bundle.build_numeric_frame(refs)
    valid = frame.notna().all(axis=1)
    clean = frame.loc[valid]
    n_inputs = len(spec.input_columns)
    X = clean.iloc[:, :n_inputs].to_numpy(dtype=float, copy=True)
    y = clean.iloc[:, n_inputs:].to_numpy(dtype=float, copy=True)
    if observation_ref is None:
        observation_ids = np.asarray([f"row::{index}" for index in clean.index], dtype=object)
    else:
        observation_series = bundle.get_series(observation_ref).reindex(clean.index)
        if observation_series.isna().any():
            raise ValueError(f"Observation ID {observation_ref.canonical_name} contains missing values")
        observation_ids = observation_series.astype(str).to_numpy(dtype=object)
    group_ids = None
    if group_ref is not None:
        group_series = bundle.get_series(group_ref).reindex(clean.index)
        if group_series.isna().any():
            raise ValueError(f"Group ID {group_ref.canonical_name} contains missing values")
        group_ids = group_series.astype(str).to_numpy(dtype=object)
    return X, y, DatasetIdentity(observation_ids, group_ids), int((~valid).sum())


def prepare_external_experiment_data(
    bundle: DatasetBundle,
    spec: Any,
    column_mapping: Mapping[str, ColumnRef],
    observation_ref: ColumnRef | None = None,
) -> tuple[np.ndarray, np.ndarray, DatasetIdentity, int]:
    """Build an external X/y matrix from an explicit development-to-external mapping."""

    development_refs = tuple(spec.input_columns) + tuple(spec.output_columns)
    missing = [ref.canonical_name for ref in development_refs if ref.canonical_name not in column_mapping]
    if missing:
        raise ValueError("External mapping is incomplete: " + ", ".join(missing))
    mapped_refs = tuple(column_mapping[ref.canonical_name] for ref in development_refs)
    frame = bundle.build_numeric_frame(mapped_refs)
    valid = frame.notna().all(axis=1)
    clean = frame.loc[valid]
    n_inputs = len(spec.input_columns)
    X = clean.iloc[:, :n_inputs].to_numpy(dtype=float, copy=True)
    y = clean.iloc[:, n_inputs:].to_numpy(dtype=float, copy=True)
    if observation_ref is None:
        observation_ids = np.asarray([f"external-row::{index}" for index in clean.index], dtype=object)
    else:
        observation_series = bundle.get_series(observation_ref).reindex(clean.index)
        if observation_series.isna().any():
            raise ValueError(
                f"External Observation ID {observation_ref.canonical_name} contains missing values"
            )
        observation_ids = observation_series.astype(str).to_numpy(dtype=object)
    return X, y, DatasetIdentity(observation_ids), int((~valid).sum())
