# -*- coding: utf-8 -*-
"""Edge deployment: shrink a trained model for a microcontroller, phone or PC.

Pick an original model from the library and a target device; the run builds
smaller variants (direct compression, distilled students, pruning, float16 /
integer quantization), measures their accuracy loss against the original with
repeated cross-validation and a non-inferiority test, recommends the smallest
variant that is good enough and fits the device, exports it in the device's
formats and writes a PDF report.
"""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import traceback
from typing import Any

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from i18n import tr
from project_paths import DEFAULT_OUTPUT_ROOT, ensure_folders
from regression_v4.edge_benchmark import EdgeCancelled, EdgeSettings
from regression_v4.edge_devices import DEVICES, DeviceProfile
from regression_v4.edge_models import STUDENT_FAMILIES

from .model_library import ModelEntry
from .theme import C

PRUNING_LEVELS = (0.5, 0.75, 0.9)
PRECISION_LABELS = {
    "float32": "float32 (no quantization)",
    "float16": "float16 weights",
    "integer": "integer (int8 weights, int16 trees)",
}
_RECORDED = "__recorded__"
_NO_GROUPS = "__none__"


def format_bytes(value: float | None) -> str:
    if value is None:
        return tr("no limit")
    value = float(value)
    for unit, size in (("MB", 1_000_000), ("KB", 1_000)):
        if value >= size:
            return f"{value / size:.3g} {unit}"
    return f"{value:.0f} B"


def format_latency(value: float | None) -> str:
    if value is None:
        return "—"
    if value >= 1000:
        return f"{value / 1000:.3g} ms"
    return f"{value:.3g} µs"


class EdgeWorker(QThread):
    """Runs one edge deployment (benchmark, export, report) off the GUI thread."""

    log_message = pyqtSignal(str)
    progress_changed = pyqtSignal(int, int, str)
    completed = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal(str)

    def __init__(self, model_path: Path, output_folder: Path, settings: EdgeSettings, *,
                 dataset_path: str | None, group_column: str | None, use_recorded_groups: bool) -> None:
        super().__init__()
        self.model_path = model_path
        self.output_folder = output_folder
        self.settings = settings
        self.dataset_path = dataset_path
        self.group_column = group_column
        self.use_recorded_groups = use_recorded_groups

    def run(self) -> None:
        from regression_v4.edge_pipeline import run_edge_deployment

        try:
            result = run_edge_deployment(
                self.model_path,
                self.output_folder,
                self.settings,
                dataset_path=self.dataset_path,
                group_column=self.group_column,
                use_recorded_groups=self.use_recorded_groups,
                log=self.log_message.emit,
                progress=self.progress_changed.emit,
                should_stop=self.isInterruptionRequested,
            )
        except (EdgeCancelled, InterruptedError):
            self.cancelled.emit(tr("Edge deployment cancelled."))
            return
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}")
            return
        self.completed.emit(result)


class EdgePage(QWidget):
    """The edge deployment workspace."""

    run_completed = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        ensure_folders()
        self.entries: list[ModelEntry] = []
        self.worker: EdgeWorker | None = None
        self.result: Any = None
        self.run_folder: Path | None = None
        self.family_boxes: dict[str, QCheckBox] = {}
        self.precision_boxes: dict[str, QCheckBox] = {}
        self.pruning_boxes: dict[float, QCheckBox] = {}
        self._build_ui()
        self.retranslate()
        self._apply_device_defaults()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        settings_widget = QWidget()
        settings_layout = QVBoxLayout(settings_widget)
        settings_layout.setContentsMargins(0, 0, 6, 0)
        settings_layout.setSpacing(10)

        # 1. original model and data
        self.model_box = QGroupBox()
        model_layout = QVBoxLayout(self.model_box)
        self.model_combo = QComboBox()
        self.model_combo.setMinimumWidth(320)
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        model_layout.addWidget(self.model_combo)
        self.model_info = QLabel()
        self.model_info.setWordWrap(True)
        self.model_info.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.model_info.setStyleSheet(f"color: {C['muted']}; font-size: 12px;")
        model_layout.addWidget(self.model_info)
        data_row = QHBoxLayout()
        self.data_caption = QLabel()
        self.data_label = QLabel()
        self.data_label.setWordWrap(True)
        self.data_label.setStyleSheet("font-size: 12px;")
        self.data_button = QPushButton()
        self.data_button.setObjectName("secondaryBtn")
        self.data_button.clicked.connect(self.browse_dataset)
        data_row.addWidget(self.data_caption)
        data_row.addWidget(self.data_label, 1)
        data_row.addWidget(self.data_button)
        model_layout.addLayout(data_row)
        group_row = QHBoxLayout()
        self.group_caption = QLabel()
        self.group_combo = QComboBox()
        self.group_combo.setMinimumWidth(220)
        group_row.addWidget(self.group_caption)
        group_row.addWidget(self.group_combo, 1)
        model_layout.addLayout(group_row)
        settings_layout.addWidget(self.model_box)

        # 2. device
        self.device_box = QGroupBox()
        device_layout = QVBoxLayout(self.device_box)
        self.device_combo = QComboBox()
        for profile in DEVICES.values():
            self.device_combo.addItem(profile.name, profile.key)
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)
        device_layout.addWidget(self.device_combo)
        self.device_info = QLabel()
        self.device_info.setWordWrap(True)
        self.device_info.setTextFormat(Qt.TextFormat.RichText)
        self.device_info.setStyleSheet("font-size: 12px;")
        device_layout.addWidget(self.device_info)
        settings_layout.addWidget(self.device_box)

        # 3. variants
        self.variant_box = QGroupBox()
        variant_layout = QVBoxLayout(self.variant_box)
        self.family_caption = QLabel()
        variant_layout.addWidget(self.family_caption)
        family_grid = QGridLayout()
        for index, key in enumerate(STUDENT_FAMILIES):
            box = QCheckBox()
            self.family_boxes[key] = box
            family_grid.addWidget(box, index // 2, index % 2)
        variant_layout.addLayout(family_grid)
        self.direct_box = QCheckBox()
        self.direct_box.setChecked(True)
        variant_layout.addWidget(self.direct_box)
        self.precision_caption = QLabel()
        variant_layout.addWidget(self.precision_caption)
        for key in PRECISION_LABELS:
            box = QCheckBox()
            self.precision_boxes[key] = box
            variant_layout.addWidget(box)
        self.pruning_caption = QLabel()
        variant_layout.addWidget(self.pruning_caption)
        pruning_row = QHBoxLayout()
        for level in PRUNING_LEVELS:
            box = QCheckBox(f"{level:.0%}")
            self.pruning_boxes[level] = box
            pruning_row.addWidget(box)
        pruning_row.addStretch(1)
        variant_layout.addLayout(pruning_row)
        self.defaults_button = QPushButton()
        self.defaults_button.setObjectName("secondaryBtn")
        self.defaults_button.clicked.connect(self._apply_device_defaults)
        variant_layout.addWidget(self.defaults_button, 0, Qt.AlignmentFlag.AlignLeft)
        settings_layout.addWidget(self.variant_box)

        # 4. evaluation
        self.evaluation_box = QGroupBox()
        evaluation_form = QFormLayout(self.evaluation_box)
        self.folds_spin = QSpinBox()
        self.folds_spin.setRange(2, 10)
        self.folds_spin.setValue(5)
        self.repeats_spin = QSpinBox()
        self.repeats_spin.setRange(1, 10)
        self.repeats_spin.setValue(2)
        self.margin_spin = QDoubleSpinBox()
        self.margin_spin.setRange(0.5, 50.0)
        self.margin_spin.setSingleStep(0.5)
        self.margin_spin.setDecimals(1)
        self.margin_spin.setValue(5.0)
        self.margin_spin.setSuffix(" %")
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 2_000_000_000)
        self.seed_spin.setValue(42)
        self.folds_label = QLabel()
        self.repeats_label = QLabel()
        self.margin_label = QLabel()
        self.seed_label = QLabel()
        evaluation_form.addRow(self.folds_label, self.folds_spin)
        evaluation_form.addRow(self.repeats_label, self.repeats_spin)
        evaluation_form.addRow(self.margin_label, self.margin_spin)
        evaluation_form.addRow(self.seed_label, self.seed_spin)
        self.evaluation_hint = QLabel()
        self.evaluation_hint.setWordWrap(True)
        self.evaluation_hint.setStyleSheet(f"color: {C['muted']}; font-size: 12px;")
        evaluation_form.addRow(self.evaluation_hint)
        settings_layout.addWidget(self.evaluation_box)
        settings_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(settings_widget)
        scroll.setMinimumWidth(440)
        splitter.addWidget(scroll)

        # 5. run and results
        self.run_box = QGroupBox()
        run_layout = QVBoxLayout(self.run_box)
        buttons = QHBoxLayout()
        self.start_button = QPushButton()
        self.start_button.clicked.connect(self.start_run)
        self.stop_button = QPushButton()
        self.stop_button.setObjectName("secondaryBtn")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_run)
        self.open_folder_button = QPushButton()
        self.open_folder_button.setObjectName("secondaryBtn")
        self.open_folder_button.setEnabled(False)
        self.open_folder_button.clicked.connect(self.open_folder)
        self.open_report_button = QPushButton()
        self.open_report_button.setObjectName("secondaryBtn")
        self.open_report_button.setEnabled(False)
        self.open_report_button.clicked.connect(self.open_report)
        self.export_button = QPushButton()
        self.export_button.setObjectName("secondaryBtn")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_selected)
        for button in (self.start_button, self.stop_button, self.open_folder_button, self.open_report_button,
                       self.export_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        run_layout.addLayout(buttons)
        self.progress = QProgressBar()
        run_layout.addWidget(self.progress)
        self.summary_label = QLabel()
        self.summary_label.setWordWrap(True)
        self.summary_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        run_layout.addWidget(self.summary_label)
        self.result_tabs = QTabWidget()
        self.results_table = QTableWidget(0, 0)
        self.results_table.verticalHeader().setVisible(False)
        self.results_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.results_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.results_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results_table.itemSelectionChanged.connect(self._update_export_button)
        self.result_tabs.addTab(self.results_table, "")
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.result_tabs.addTab(self.log_box, "")
        run_layout.addWidget(self.result_tabs, 1)
        splitter.addWidget(self.run_box)
        splitter.setSizes([470, 900])
        layout.addWidget(splitter, 1)

    def retranslate(self) -> None:
        """Re-apply every static string after a language change."""

        self.model_box.setTitle(tr("1. Original model and its training data"))
        self.data_caption.setText(tr("Training data:"))
        self.data_button.setText(tr("Choose…"))
        self.group_caption.setText(tr("Group ID column:"))
        self.device_box.setTitle(tr("2. Target device"))
        self.variant_box.setTitle(tr("3. Smaller variants to try"))
        self.family_caption.setText(tr("Distilled students (trained on the original model's answers):"))
        for key, box in self.family_boxes.items():
            box.setText(tr(STUDENT_FAMILIES[key]["label"]))
        self.direct_box.setText(tr("Also compress the original model directly when its form allows it"))
        self.direct_box.setToolTip(tr(
            "Linear models are exported exactly; Linear/BatchNorm/ReLU networks are folded into dense layers; "
            "random and extra-trees forests are exported tree by tree (and as smaller forests)."
        ))
        self.precision_caption.setText(tr("Number formats (quantization):"))
        for key, box in self.precision_boxes.items():
            box.setText(tr(PRECISION_LABELS[key]))
        self.pruning_caption.setText(tr("Magnitude pruning of neural networks (share of weights removed):"))
        self.defaults_button.setText(tr("Reset to the device's defaults"))
        self.evaluation_box.setTitle(tr("4. Evaluation"))
        self.folds_label.setText(tr("Cross-validation folds:"))
        self.repeats_label.setText(tr("Repeats:"))
        self.margin_label.setText(tr("Non-inferiority margin:"))
        self.seed_label.setText(tr("Random seed:"))
        self.evaluation_hint.setText(tr(
            "Every variant is rebuilt inside each fold from an original model refitted on that fold, then "
            "scored on the held-out rows. A variant is non-inferior when its NMAE is credibly within the margin "
            "(a share of the original's NMAE) of the original's (corrected paired t-test, Holm-adjusted)."
        ))
        self.run_box.setTitle(tr("5. Run and results"))
        self.start_button.setText(tr("▶ Start edge deployment"))
        self.stop_button.setText(tr("Stop"))
        self.open_folder_button.setText(tr("Open the output folder"))
        self.open_report_button.setText(tr("Open the PDF report"))
        self.export_button.setText(tr("Export the selected variant"))
        self.export_button.setToolTip(tr("Export the selected row for the device chosen above"))
        self.result_tabs.setTabText(0, tr("Variants"))
        self.result_tabs.setTabText(1, tr("Run log"))
        self.set_entries(self.entries)
        self._on_device_changed()
        if self.result is not None:
            self._show_result(self.result)
        else:
            self.summary_label.setText(tr(
                "Results appear here: accuracy loss, size and estimated speed of every variant, with the "
                "recommended one marked ★."
            ))

    # -------------------------------------------------------------- models
    def set_entries(self, entries: list[ModelEntry]) -> None:
        current = self.model_combo.currentData()
        self.entries = list(entries)
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        if not self.entries:
            self.model_combo.addItem(tr("(no model trained by this program in the library yet)"), None)
        for entry in self.entries:
            self.model_combo.addItem(f"{entry.run_label} / {entry.summary_line()}", entry.entry_id)
        index = self.model_combo.findData(current) if current else -1
        self.model_combo.setCurrentIndex(max(0, index))
        self.model_combo.blockSignals(False)
        self._on_model_changed()

    def current_entry(self) -> ModelEntry | None:
        entry_id = self.model_combo.currentData()
        return next((entry for entry in self.entries if entry.entry_id == entry_id), None)

    def _on_model_changed(self, _index: int = 0) -> None:
        entry = self.current_entry()
        if entry is None:
            self.model_info.setText(tr("Train a model on tab ① first; edge deployment starts from a saved model."))
            self.dataset_path = None
            self._refresh_dataset()
            return
        nmae = entry.metrics.get("nmae")
        lines = [
            tr("Inputs: {names}", names=", ".join(entry.feature_names) or "—"),
            tr("Outputs: {names}", names=", ".join(entry.target_names) or "—"),
        ]
        if nmae is not None:
            lines.append(tr("NMAE recorded at training: {value}", value=f"{float(nmae):.4g}"))
        self.model_info.setText("\n".join(lines))
        recorded = entry.meta.get("dataset_path")
        self.dataset_path = str(recorded) if recorded else None
        self._refresh_dataset()

    def browse_dataset(self) -> None:
        start = str(Path(self.dataset_path).parent) if self.dataset_path else str(Path.home())
        path, _filter = QFileDialog.getOpenFileName(
            self, tr("Choose the model's training data"), start,
            tr("Data ({patterns})", patterns="*.xlsx *.xls *.csv"),
        )
        if path:
            self.dataset_path = path
            self._refresh_dataset()

    def _refresh_dataset(self) -> None:
        entry = self.current_entry()
        recorded_group = entry.meta.get("group_column") if entry is not None else None
        self.group_combo.clear()
        if recorded_group:
            self.group_combo.addItem(tr("As recorded with the model: {column}", column=recorded_group), _RECORDED)
        self.group_combo.addItem(tr("(none: rows are independent)"), _NO_GROUPS)
        if not self.dataset_path:
            self.data_label.setText(tr("Not recorded with this model: choose the file it was trained on"))
            self.data_label.setStyleSheet(f"color: {C['error']}; font-size: 12px;")
            return
        path = Path(self.dataset_path)
        if not path.is_file():
            self.data_label.setText(tr("Not found: {path}", path=str(path)))
            self.data_label.setStyleSheet(f"color: {C['error']}; font-size: 12px;")
            return
        self.data_label.setText(str(path))
        self.data_label.setStyleSheet("font-size: 12px;")
        try:
            from regression_core import FlexibleDatasetLoader

            dataset = FlexibleDatasetLoader().load(path)
        except Exception:
            return
        for sheet, loaded in dataset.sheets.items():
            for column in loaded.data.columns:
                reference = f"{sheet}::{column}"
                if reference != recorded_group:
                    self.group_combo.addItem(reference, reference)

    # -------------------------------------------------------------- device
    def current_device(self) -> DeviceProfile:
        return DEVICES[self.device_combo.currentData() or "esp32"]

    def _on_device_changed(self, _index: int = 0) -> None:
        profile = self.current_device()
        notes = "".join(f"<li>{tr(note)}</li>" for note in profile.notes)
        formats = ", ".join(profile.formats)
        self.device_info.setText(
            f"<b>{tr(profile.processor)}</b><br>"
            + tr("Budget for the model: {flash} flash, {ram} RAM",
                 flash=format_bytes(profile.flash_budget), ram=format_bytes(profile.ram_budget))
            + "<br>" + tr("Export formats: {formats}", formats=formats)
            + f"<ul style='margin-left:-20px'>{notes}</ul>"
        )

    def _apply_device_defaults(self) -> None:
        profile = self.current_device()
        for key, box in self.family_boxes.items():
            box.setChecked(key in profile.families)
        for key, box in self.precision_boxes.items():
            box.setChecked(key in profile.precisions)
        for level, box in self.pruning_boxes.items():
            box.setChecked(any(abs(level - value) < 1e-9 for value in profile.sparsities))
        self.direct_box.setChecked(True)

    def settings(self) -> EdgeSettings:
        families = tuple(key for key, box in self.family_boxes.items() if box.isChecked())
        precisions = tuple(key for key, box in self.precision_boxes.items() if box.isChecked())
        pruning = (0.0,) + tuple(level for level, box in self.pruning_boxes.items() if box.isChecked())
        return EdgeSettings(
            device=self.current_device().key,
            students=families,
            precisions=precisions,
            sparsities=pruning,
            include_direct=self.direct_box.isChecked(),
            folds=self.folds_spin.value(),
            repeats=self.repeats_spin.value(),
            margin_percent=self.margin_spin.value(),
            random_seed=self.seed_spin.value(),
        ).resolved()

    # ------------------------------------------------------------- running
    def is_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def start_run(self) -> None:
        entry = self.current_entry()
        if entry is None:
            QMessageBox.warning(self, tr("No model selected"),
                                tr("Train a model on tab ① first; edge deployment starts from a saved model."))
            return
        if not self.dataset_path or not Path(self.dataset_path).is_file():
            QMessageBox.warning(self, tr("Training data needed"),
                                tr("Choose the data file the original model was trained on."))
            return
        if not any(box.isChecked() for box in self.precision_boxes.values()):
            QMessageBox.warning(self, tr("Nothing to try"), tr("Tick at least one number format."))
            return
        if not self.direct_box.isChecked() and not any(box.isChecked() for box in self.family_boxes.values()):
            QMessageBox.warning(self, tr("Nothing to try"),
                                tr("Tick at least one student, or direct compression of the original model."))
            return
        try:
            settings = self.settings()
        except ValueError as exc:
            QMessageBox.warning(self, tr("Invalid settings"), str(exc))
            return
        group = self.group_combo.currentData()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_folder = Path(DEFAULT_OUTPUT_ROOT) / f"edge_{settings.device}_{stamp}"
        self.result = None
        self.results_table.setRowCount(0)
        self.log_box.clear()
        self.progress.setValue(0)
        self.summary_label.setText(tr("Running…"))
        self.result_tabs.setCurrentIndex(1)
        self.worker = EdgeWorker(
            entry.path, self.run_folder, settings,
            dataset_path=self.dataset_path,
            group_column=group if group not in (_RECORDED, _NO_GROUPS, None) else None,
            use_recorded_groups=group != _NO_GROUPS,
        )
        self.worker.log_message.connect(self.log_box.appendPlainText)
        self.worker.progress_changed.connect(self._on_progress)
        self.worker.completed.connect(self._on_completed)
        self.worker.failed.connect(self._on_failed)
        self.worker.cancelled.connect(self._on_cancelled)
        self.worker.finished.connect(self._on_worker_finished)
        self._set_running(True)
        self.worker.start()

    def stop_run(self) -> None:
        if self.is_running():
            self.worker.requestInterruption()
            self.log_box.appendPlainText(tr("Stopping at the next safe point…"))
            self.stop_button.setEnabled(False)

    def _set_running(self, running: bool) -> None:
        self.start_button.setEnabled(not running)
        self.stop_button.setEnabled(running)
        for widget in (self.model_box, self.device_box, self.variant_box, self.evaluation_box):
            widget.setEnabled(not running)

    def _on_progress(self, current: int, total: int, label: str) -> None:
        self.progress.setValue(round(100 * current / max(1, total)))
        self.log_box.appendPlainText(f"[{current}/{total}] {label}")

    def _on_worker_finished(self) -> None:
        self._set_running(False)

    def _on_completed(self, result: Any) -> None:
        self.result = result
        self.progress.setValue(100)
        self.open_folder_button.setEnabled(True)
        self.open_report_button.setEnabled(result.report.pdf is not None)
        self._show_result(result)
        self.result_tabs.setCurrentIndex(0)
        self.run_completed.emit(str(result.output_folder))

    def _on_failed(self, details: str) -> None:
        self.log_box.appendPlainText(details)
        self.summary_label.setText(tr("The run failed; see the run log."))
        QMessageBox.critical(self, tr("Edge deployment failed"), details[-3000:])

    def _on_cancelled(self, message: str) -> None:
        self.log_box.appendPlainText(message)
        self.summary_label.setText(message)

    # ------------------------------------------------------------- results
    def _show_result(self, result: Any) -> None:
        outcome = result.outcome
        recommended = outcome.recommended_summary
        self.summary_label.setText(
            tr("★ Recommended for {device}: {variant}", device=outcome.device.name, variant=recommended.label)
            + "\n" + self._reason_text(outcome, recommended)
            + "\n" + tr("Exported to: {path}", path=str(result.export.folder))
        )
        headers = [tr("Variant"), "NMAE", tr("95% CI"), tr("Loss vs original"), tr("Agreement R²"),
                   tr("Non-inferiority p (Holm)"), tr("Non-inferior"), tr("Flash"), "RAM", tr("Est. latency"),
                   tr("Fits the device")]
        rows = outcome.summaries
        self.results_table.clear()
        self.results_table.setColumnCount(len(headers))
        self.results_table.setHorizontalHeaderLabels(headers)
        self.results_table.setRowCount(len(rows))
        bold = QFont()
        bold.setBold(True)
        for row_index, summary in enumerate(rows):
            is_teacher = summary.spec.key == "teacher"
            footprint = summary.footprint
            values = [
                ("★ " if summary.spec.key == outcome.recommended else "") + summary.label,
                f"{summary.nmae_mean:.4f}",
                f"{max(0.0, summary.nmae_ci[0]):.3f} – {summary.nmae_ci[1]:.3f}",
                "—" if is_teacher else f"{summary.relative_loss_percent:+.1f} %",
                f"{summary.agreement_r2:.3f}",
                "—" if is_teacher else f"{summary.ni_p_holm:.3g}",
                "—" if is_teacher else (tr("yes") if summary.non_inferior else tr("no")),
                "—" if footprint is None else format_bytes(footprint.flash_bytes),
                "—" if footprint is None else format_bytes(footprint.ram_bytes),
                format_latency(summary.latency_us),
                tr("yes") if summary.fits else tr("no"),
            ]
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, summary.spec.key)
                if column == 0:
                    tooltip = summary.budget_note or ""
                    if summary.build_note:
                        tooltip = (tooltip + "\n" + summary.build_note).strip()
                    item.setToolTip(tooltip)
                if summary.spec.key == outcome.recommended:
                    item.setFont(bold)
                if column == 10 and not summary.fits:
                    item.setForeground(QColor(C["error"]))
                self.results_table.setItem(row_index, column, item)
        # Size every column to its contents (the table scrolls sideways when narrow),
        # so the variant names are never cut off.
        header = self.results_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setStretchLastSection(False)
        self.results_table.resizeColumnsToContents()
        self._update_export_button()

    @staticmethod
    def _reason_text(outcome: Any, recommended: Any) -> str:
        """Why this variant was recommended, in the interface language (mirrors the benchmark's rule)."""

        if recommended.fits and recommended.non_inferior:
            return tr(
                "It is the smallest variant that fits the device and is non-inferior to the original model "
                "(Holm-adjusted p = {p} for a loss below the margin).",
                p=f"{recommended.ni_p_holm:.3g}",
            )
        if recommended.fits:
            text = tr(
                "No variant met the non-inferiority margin, so the most accurate variant that fits the device is "
                "recommended; expect about {loss} NMAE relative to the original.",
                loss=f"{recommended.relative_loss_percent:+.1f}%",
            )
            if outcome.device.python_runtime:
                text += " " + tr("The original model itself also runs on this device.")
            return text
        return tr("No variant fits the device budget; the smallest one is shown, but it will not fit as is.")

    def selected_key(self) -> str | None:
        items = self.results_table.selectedItems()
        if not items:
            return None
        return items[0].data(Qt.ItemDataRole.UserRole)

    def _update_export_button(self) -> None:
        key = self.selected_key()
        self.export_button.setEnabled(self.result is not None and key is not None and key != "teacher"
                                      and not self.is_running())

    def export_selected(self) -> None:
        if self.result is None:
            return
        key = self.selected_key()
        if key is None or key == "teacher":
            QMessageBox.information(self, tr("Choose a variant"),
                                    tr("Select a smaller variant in the table; the original model is not exported."))
            return
        from regression_v4.edge_pipeline import export_from_run

        device = self.current_device()
        summary = self.result.outcome.summary(key)
        if summary is not None and summary.footprint is not None and not device.fits(summary.footprint):
            answer = QMessageBox.question(
                self, tr("Larger than the device budget"),
                tr("{variant} needs {flash} of flash and {ram} of RAM; the budget for {device} is {budget_flash} and "
                   "{budget_ram}. Export anyway?",
                   variant=summary.label, flash=format_bytes(summary.footprint.flash_bytes),
                   ram=format_bytes(summary.footprint.ram_bytes), device=device.name,
                   budget_flash=format_bytes(device.flash_budget), budget_ram=format_bytes(device.ram_budget)),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        try:
            export = export_from_run(self.result.output_folder, key, device.key)
        except Exception as exc:
            QMessageBox.critical(self, tr("Export failed"), f"{type(exc).__name__}: {exc}")
            return
        self.log_box.appendPlainText(tr("Exported {variant} for {device} to {path}",
                                        variant=key, device=device.name, path=str(export.folder)))
        QMessageBox.information(
            self, tr("Export finished"),
            tr("Exported to:\n{path}\n\nFiles: {count}. The README.md in that folder explains how to build and "
               "call the model on {device}.", path=str(export.folder), count=len(export.files), device=device.name),
        )
        self._open_path(export.folder)

    # --------------------------------------------------------------- files
    def _open_path(self, path: Path) -> None:
        try:
            os.startfile(str(path))  # type: ignore[attr-defined]
        except Exception as exc:
            QMessageBox.warning(self, tr("Could not open the folder"), str(exc))

    def open_folder(self) -> None:
        if self.result is not None:
            self._open_path(self.result.output_folder)

    def open_report(self) -> None:
        if self.result is not None and self.result.report.pdf is not None:
            self._open_path(self.result.report.pdf)

    def can_close(self) -> bool:
        if not self.is_running():
            return True
        answer = QMessageBox.question(
            self, tr("Edge deployment in progress"),
            tr("An edge deployment run is still in progress. Stop it and close?"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return False
        self.stop()
        return True

    def stop(self) -> None:
        if self.is_running():
            self.worker.requestInterruption()
            self.worker.wait(15000)
