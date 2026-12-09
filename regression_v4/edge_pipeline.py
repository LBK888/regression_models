"""One call from a saved model to a benchmarked, exported and reported edge model.

Used by the Edge deployment tab, the command line and the MCP server, so the
three produce the same folder layout:

    <output>/edge_report.pdf / .md        the report
    <output>/edge_results.json            machine-readable results (also returned)
    <output>/edge_variants.csv            one row per variant
    <output>/edge_fold_metrics.csv        one row per variant and fold
    <output>/edge_variants.joblib         every final variant, for later exports
    <output>/models/*.joblib              the recommended model, for the model library
    <output>/export_<device>/             the device package (C, Arduino, numpy, JSON)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable

from .edge_benchmark import (
    EdgeBenchmark,
    EdgeOutcome,
    EdgeSettings,
    export_variant,
    load_outcome,
    load_teacher,
    save_outcome,
)
from .edge_report import EdgeReportArtifacts, build_edge_report


@dataclass
class EdgeRunResult:
    outcome: EdgeOutcome
    output_folder: Path
    paths: dict[str, Path]
    export: Any
    report: EdgeReportArtifacts

    def to_dict(self) -> dict[str, Any]:
        payload = self.outcome.to_dict()
        payload["output_folder"] = str(self.output_folder)
        payload["files"] = {key: str(value) for key, value in self.paths.items()}
        payload["export"] = self.export.to_dict()
        payload["report_pdf"] = str(self.report.pdf) if self.report.pdf else None
        payload["report_markdown"] = str(self.report.markdown)
        return payload


def run_edge_deployment(
    model_path: str | Path,
    output_folder: str | Path,
    settings: EdgeSettings,
    *,
    dataset_path: str | Path | None = None,
    group_column: str | None = None,
    use_recorded_groups: bool = True,
    log: Callable[[str], None] | None = None,
    progress: Callable[[int, int, str], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> EdgeRunResult:
    """Load the original model and its data, benchmark the variants, save, export and report.

    ``group_column`` overrides the group ID column recorded with the model;
    ``use_recorded_groups=False`` with no ``group_column`` ignores groups.
    """

    log = log or (lambda message: None)
    teacher = load_teacher(model_path, dataset_path, group_column=group_column,
                           use_recorded_groups=use_recorded_groups)
    outcome = EdgeBenchmark(teacher, settings, log=log, progress=progress, should_stop=should_stop).run()
    output = Path(output_folder)
    log("Saving results and the recommended model")
    paths = save_outcome(outcome, output)
    log(f"Exporting {outcome.recommended_summary.label} for {outcome.device.name}")
    export = export_variant(outcome, outcome.recommended, None, output / f"export_{outcome.device.key}",
                            paths["edge_bundle"])
    log("Writing the report")
    report = build_edge_report(outcome, output, export=export, bundle_path=paths["edge_bundle"])
    result = EdgeRunResult(outcome, output, paths, export, report)
    paths["results_json"].write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2, default=str),
                                     encoding="utf-8")
    log(f"Edge deployment finished: {report.pdf or report.markdown}")
    return result


def export_from_run(run_folder: str | Path, variant: str | None, device: str | None,
                    output: str | Path | None = None) -> Any:
    """Export another variant (or the same one for another device) from a finished run."""

    outcome = load_outcome(run_folder)
    key = variant or outcome.recommended
    device_key = device or outcome.device.key
    folder = Path(output) if output else Path(run_folder) / f"export_{device_key}_{key}"
    return export_variant(outcome, key, device_key, folder)
