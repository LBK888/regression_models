"""PDF + Markdown report of an edge deployment run.

Same document model and figure style as the master Benchmark Run report:
summary first, then the original model and the device, the results (table,
accuracy-size trade-off, forest plot of the accuracy change, agreement with
the original), the exported package, conclusions, materials and methods
(including the statistics) and references.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

from .edge_benchmark import TEACHER_KEY, EdgeOutcome, VariantSummary  # noqa: E402
from .edge_models import STUDENT_FAMILIES  # noqa: E402
from .report_document import Document  # noqa: E402
from .report_figures import AQUA, BLUE, INK, INK_2, MUTED, ORANGE, PAGE_WIDTH, apply_style, short  # noqa: E402
from .statistics import format_p  # noqa: E402

PURPLE = "#8e5bd0"
FAMILY_COLORS = {"linear": BLUE, "mlp": ORANGE, "tree": AQUA, "ensemble": PURPLE}
FAMILY_NAMES = {"linear": "Linear", "mlp": "Neural network", "tree": "Single tree", "ensemble": "Tree ensemble"}
PRECISION_MARKERS = {"float32": "o", "float16": "s", "integer": "^"}
PRECISION_NAMES = {"float32": "float32", "float16": "float16", "integer": "integer (int8 / int16)"}


@dataclass
class EdgeReportArtifacts:
    markdown: Path
    pdf: Path | None
    figures: list[Path]


def family_group(summary: VariantSummary) -> str:
    base = summary.spec.base
    if base == "direct_linear":
        return "linear"
    if base == "direct_mlp":
        return "mlp"
    if base == "direct_forest":
        return "ensemble"
    kind = STUDENT_FAMILIES.get(base, {}).get("kind", "")
    return {"linear": "linear", "mlp": "mlp", "tree": "tree", "boosted": "ensemble"}.get(kind, "ensemble")


def _bytes(value: int | None) -> str:
    if value is None:
        return "—"
    if value < 10_000:
        return f"{value:,} B"
    if value < 10_000_000:
        return f"{value / 1000:,.1f} kB"
    return f"{value / 1_000_000:,.1f} MB"


def _latency(value: float | None) -> str:
    if value is None:
        return "—"
    if value < 1000:
        return f"{value:,.1f} µs"
    return f"{value / 1000:,.1f} ms"


def _g(value: float, digits: int = 4) -> str:
    return "—" if value is None or not np.isfinite(value) else f"{value:.{digits}g}"


def _ci(low: float, high: float, digits: int = 4, floor: float | None = 0.0) -> str:
    if not (np.isfinite(low) and np.isfinite(high)):
        return "—"
    if floor is not None:
        low = max(floor, low)
    return f"{low:.{digits}g} to {high:.{digits}g}"


def _codes(outcome: EdgeOutcome) -> dict[str, str]:
    ordered = sorted(
        (item for item in outcome.summaries if item.spec.source != "teacher"),
        key=lambda item: (item.footprint.flash_bytes if item.footprint else 1 << 62, item.nmae_mean),
    )
    codes = {TEACHER_KEY: "O"}
    codes.update({item.spec.key: f"V{index}" for index, item in enumerate(ordered, start=1)})
    return codes


# ------------------------------------------------------------------ figures
def tradeoff_figure(outcome: EdgeOutcome, codes: dict[str, str]) -> plt.Figure:
    apply_style()
    figure, axis = plt.subplots(figsize=(PAGE_WIDTH, 4.6))
    rows = [item for item in outcome.summaries if item.spec.source != "teacher" and item.footprint is not None]
    teacher = outcome.summary(TEACHER_KEY)
    axis.axhspan(teacher.nmae_mean, teacher.nmae_mean + outcome.margin, color=BLUE, alpha=0.08, lw=0, zorder=0)
    axis.axhline(teacher.nmae_mean, color=INK, lw=0.9, ls="-", zorder=1)
    for item in rows:
        group = family_group(item)
        color = FAMILY_COLORS[group]
        marker = PRECISION_MARKERS[item.spec.precision]
        hollow = not item.fits
        axis.scatter(item.footprint.flash_bytes, item.nmae_mean, s=46, marker=marker,
                     facecolor="white" if hollow else color, edgecolor=color, linewidth=1.4, zorder=3)
        if item.spec.key == outcome.recommended:
            axis.scatter(item.footprint.flash_bytes, item.nmae_mean, s=200, marker="o", facecolor="none",
                         edgecolor=INK, linewidth=1.0, zorder=4)
            axis.annotate(f"{codes[item.spec.key]} recommended", (item.footprint.flash_bytes, item.nmae_mean),
                          xytext=(8, 10), textcoords="offset points", fontsize=7.5, color=INK, weight="bold")
    # Pareto front (smaller and more accurate)
    front = []
    best = np.inf
    for item in sorted(rows, key=lambda r: (r.footprint.flash_bytes, r.nmae_mean)):
        if item.nmae_mean < best:
            best = item.nmae_mean
            front.append(item)
    if len(front) > 1:
        axis.plot([r.footprint.flash_bytes for r in front], [r.nmae_mean for r in front], color=INK_2,
                  lw=0.8, ls=":", zorder=2)
    if outcome.device.flash_budget and rows:
        largest = max(r.footprint.flash_bytes for r in rows)
        if outcome.device.flash_budget <= largest * 20:
            axis.axvline(outcome.device.flash_budget, color=ORANGE, lw=0.9, ls="--", zorder=1)
            axis.text(outcome.device.flash_budget, axis.get_ylim()[1], " flash budget", color=ORANGE, fontsize=7,
                      ha="left", va="top")
    axis.set_xscale("log")
    axis.set_xlabel("Flash needed for weights and constants (bytes, log scale)")
    axis.set_ylabel("Mean fold NMAE (lower is better)")
    axis.grid(True, axis="both", which="major")
    axis.set_title("Accuracy against model size")
    families_used = sorted({family_group(item) for item in rows}, key=list(FAMILY_COLORS).index)
    precisions_used = [p for p in PRECISION_MARKERS if any(item.spec.precision == p for item in rows)]
    handles = [Line2D([], [], color=FAMILY_COLORS[g], marker="o", ls="", ms=6, label=FAMILY_NAMES[g]) for g in families_used]
    handles += [Line2D([], [], color=INK_2, marker=PRECISION_MARKERS[p], ls="", ms=6, mfc="white",
                       label=PRECISION_NAMES[p]) for p in precisions_used]
    handles += [
        Line2D([], [], color=INK, lw=0.9, label="original model"),
        Line2D([], [], color=BLUE, lw=6, alpha=0.15, label=f"non-inferiority margin (+{outcome.settings.margin_percent:g}%)"),
        Line2D([], [], color=INK_2, marker="o", ls="", ms=6, mfc="white", label="hollow: exceeds the device budget"),
    ]
    axis.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7)
    figure.tight_layout()
    return figure


def delta_figure(outcome: EdgeOutcome, codes: dict[str, str]) -> plt.Figure:
    apply_style()
    rows = sorted(
        (item for item in outcome.summaries if item.spec.source != "teacher" and item.delta is not None),
        key=lambda item: codes.get(item.spec.key, "V999"),
        reverse=False,
    )
    rows = sorted(rows, key=lambda item: int(codes[item.spec.key][1:]))
    height = 0.28 * len(rows) + 1.6
    figure, axis = plt.subplots(figsize=(PAGE_WIDTH, height))
    positions = np.arange(len(rows))[::-1]
    for position, item in zip(positions, rows):
        color = BLUE if item.non_inferior else MUTED
        delta = item.delta
        low, high = delta.ci_low, delta.ci_high
        if np.isfinite(low) and np.isfinite(high):
            axis.plot([low, high], [position, position], color=color, lw=1.8, solid_capstyle="round", zorder=2)
        axis.plot(delta.mean, position, marker=PRECISION_MARKERS[item.spec.precision], color=color, ms=6,
                  mec="white", mew=0.8, zorder=3)
        if item.spec.key == outcome.recommended:
            axis.plot(delta.mean, position, marker="o", ms=12, mfc="none", mec=INK, mew=0.9, zorder=4)
    axis.axvline(0.0, color=INK, lw=0.8, zorder=1)
    axis.axvline(outcome.margin, color=ORANGE, lw=0.9, ls="--", zorder=1)
    axis.set_yticks(positions)
    axis.set_yticklabels([f"{codes[item.spec.key]}  {short(item.label, 52)}" for item in rows], fontsize=7)
    axis.set_xlabel("Change in mean fold NMAE vs the original (variant − original; 95% CI)")
    axis.grid(True, axis="x")
    from matplotlib.transforms import blended_transform_factory

    transform = blended_transform_factory(axis.transAxes, axis.transData)
    axis.text(1.02, positions.max() + 0.8 if len(positions) else 0, "NI Holm p  size", transform=transform,
              fontsize=7, color=INK_2, weight="bold", ha="left", va="bottom")
    for position, item in zip(positions, rows):
        axis.text(1.02, position, f"{format_p(item.ni_p_holm)}  {_bytes(item.footprint.flash_bytes if item.footprint else None)}",
                  transform=transform, fontsize=7, color=INK, ha="left", va="center")
    handles = [
        Line2D([], [], color=BLUE, lw=2, label="non-inferior (Holm-adjusted)"),
        Line2D([], [], color=MUTED, lw=2, label="not shown non-inferior"),
        Line2D([], [], color=ORANGE, lw=0.9, ls="--", label=f"margin +{outcome.margin:.3g} NMAE"),
    ]
    axis.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=7)
    axis.set_title("Accuracy change of each variant", pad=22)
    figure.tight_layout()
    return figure


def agreement_figure(outcome: EdgeOutcome, codes: dict[str, str]) -> plt.Figure | None:
    key = outcome.recommended
    if key not in outcome.oof or TEACHER_KEY not in outcome.oof:
        return None
    apply_style()
    student = outcome.oof[key]
    teacher = outcome.oof[TEACHER_KEY]
    truth = outcome.oof_truth
    target = 0
    name = outcome.target_names[target] if outcome.target_names else "target"
    figure, (left, right) = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 3.6))
    for axis, x, y, title, xlabel, ylabel in (
        (left, teacher[:, target], student[:, target], "Edge model vs original", f"Original prediction ({name})",
         f"Edge model prediction ({name})"),
        (right, truth[:, target], student[:, target], "Edge model vs measured", f"Measured {name}",
         f"Predicted {name}"),
    ):
        low = float(np.nanmin([x.min(), y.min()]))
        high = float(np.nanmax([x.max(), y.max()]))
        pad = 0.04 * (high - low or 1.0)
        axis.plot([low - pad, high + pad], [low - pad, high + pad], color=INK_2, lw=0.8, ls="--", zorder=1)
        if axis is right:
            axis.scatter(truth[:, target], teacher[:, target], s=12, color=MUTED, alpha=0.7, lw=0,
                         label="original", zorder=2)
        axis.scatter(x, y, s=12, color=BLUE, alpha=0.85, lw=0, label="edge model", zorder=3)
        axis.set_xlim(low - pad, high + pad)
        axis.set_ylim(low - pad, high + pad)
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(title)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.grid(True)
    right.legend(loc="upper left", fontsize=7)
    figure.suptitle(f"{codes[key]} {short(outcome.recommended_summary.label, 60)} — out-of-fold predictions, repeat 1",
                    fontsize=8.5, x=0.01, ha="left", color=INK)
    figure.tight_layout()
    return figure


# ------------------------------------------------------------------- report
REFERENCES = [
    "Buciluǎ, C., Caruana, R., & Niculescu-Mizil, A. (2006). Model compression. Proceedings of the 12th ACM "
    "SIGKDD International Conference on Knowledge Discovery and Data Mining, 535–541.",
    "Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the knowledge in a neural network. arXiv:1503.02531.",
    "Han, S., Pool, J., Tran, J., & Dally, W. J. (2015). Learning both weights and connections for efficient "
    "neural networks. Advances in Neural Information Processing Systems 28.",
    "Jacob, B., Kligys, S., Chen, B., et al. (2018). Quantization and training of neural networks for efficient "
    "integer-arithmetic-only inference. Proceedings of CVPR, 2704–2713.",
    "Nadeau, C., & Bengio, Y. (2003). Inference for the generalization error. Machine Learning, 52(3), 239–281.",
    "Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of "
    "Statistics, 6(2), 65–70.",
    "Walker, E., & Nowacki, A. S. (2011). Understanding equivalence and noninferiority testing. Journal of "
    "General Internal Medicine, 26(2), 192–196.",
    "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32.",
    "Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. Annals of Statistics, "
    "29(5), 1189–1232.",
    "Ioffe, S., & Szegedy, C. (2015). Batch normalization: accelerating deep network training by reducing "
    "internal covariate shift. Proceedings of ICML, 448–456.",
]


class EdgeReportBuilder:
    def __init__(self, outcome: EdgeOutcome, output_folder: str | Path, *, export: Any | None = None,
                 bundle_path: str | Path | None = None, title: str = "Edge Deployment Report") -> None:
        self.outcome = outcome
        self.output = Path(output_folder)
        self.export = export
        self.bundle_path = Path(bundle_path) if bundle_path else None
        self.title = title
        self.figures: list[Path] = []

    def build(self) -> EdgeReportArtifacts:
        self.output.mkdir(parents=True, exist_ok=True)
        figure_folder = self.output / "figures"
        figure_folder.mkdir(exist_ok=True)
        doc = Document()
        outcome = self.outcome
        codes = _codes(outcome)
        rec = outcome.recommended_summary
        teacher = outcome.summary(TEACHER_KEY)
        variants = [item for item in outcome.summaries if item.spec.source != "teacher"]
        fitting = [item for item in variants if item.fits]
        accepted = [item for item in fitting if item.non_inferior]

        doc.h1(f"{self.title} — {outcome.device.name}")
        doc.p(
            f"Generated {datetime.now().isoformat(timespec='seconds')}. Original model: {outcome.teacher_label} "
            f"({outcome.experiment}). Data: {Path(outcome.dataset_path).name}, {outcome.rows} complete rows."
        )

        # ---------------------------------------------------------- summary
        doc.h2("Summary")
        size_note = ""
        if outcome.teacher_size_bytes and rec.footprint:
            ratio = outcome.teacher_size_bytes / max(1, rec.footprint.flash_bytes)
            size_note = (f" It needs {_bytes(rec.footprint.flash_bytes)} of flash against "
                         f"{_bytes(outcome.teacher_size_bytes)} for the saved original bundle (about {ratio:,.0f}× smaller).")
        doc.bullets([
            f"Recommended: {codes[rec.spec.key]} {rec.label} — {outcome.recommendation_reason}.{size_note}",
            f"Accuracy: mean fold NMAE {_g(rec.nmae_mean)} (95% CI {_ci(*rec.nmae_ci)}) against {_g(teacher.nmae_mean)} "
            f"for the original; change {rec.delta.mean:+.4g} ({rec.relative_loss_percent:+.1f}%), 95% CI "
            f"{_ci(rec.delta.ci_low, rec.delta.ci_high, floor=None)}."
            if rec.delta is not None else "",
            f"Agreement with the original model's own predictions on held-out rows: R² {_g(rec.agreement_r2, 3)}.",
            (f"On {outcome.device.name}: {rec.footprint.ram_bytes:,} B of working RAM, {rec.footprint.operations:,} "
             f"{rec.footprint.operation_kind}s per prediction, about {_latency(rec.latency_us)} per prediction "
             "(estimated from operation counts).") if rec.footprint else "",
            f"{len(variants)} variants were benchmarked; {len(fitting)} fit the device and {len(accepted)} of those "
            f"are non-inferior to the original at a margin of {outcome.settings.margin_percent:g}% of its NMAE.",
            (f"Exported to {self.export.folder}" if self.export is not None else ""),
        ])

        # ------------------------------------------------------ original
        doc.h2("1. Original model and data")
        doc.table(
            ["Item", "Value"],
            [
                ["Original model", outcome.teacher_label],
                ["Model file", Path(outcome.teacher_path).name],
                ["Experiment", outcome.experiment],
                ["Inputs", ", ".join(outcome.feature_names)],
                ["Outputs", ", ".join(outcome.target_names)],
                ["Rows", f"{outcome.rows} complete rows ({outcome.dropped_rows} incomplete rows dropped)"],
                ["Cross-validation", f"{outcome.settings.folds}-fold × {outcome.settings.repeats} repeats"
                 + (", grouped (rows of one group never split across training and test)" if outcome.grouped else "")],
                ["Direct compression", "; ".join(outcome.direct_notes)],
                ["Original's mean fold NMAE", f"{_g(teacher.nmae_mean)} (95% CI {_ci(*teacher.nmae_ci)})"],
            ],
            caption="The original model and the data it was benchmarked on.",
            widths=[0.28, 0.72],
        )

        # -------------------------------------------------------- device
        doc.h2("2. Target device")
        device = outcome.device
        doc.table(
            ["Item", "Value"],
            [
                ["Device", device.name],
                ["Processor", device.processor],
                ["Floating-point unit", "yes" if device.has_fpu else "no (floating point is emulated in software)"],
                ["Flash budget for the model", _bytes(device.flash_budget) if device.flash_budget else "no limit"],
                ["RAM budget for the model", _bytes(device.ram_budget) if device.ram_budget else "no limit"],
                ["Export formats", ", ".join(device.formats)],
            ],
            caption="Device profile. Budgets are a conservative share of the device, leaving room for the application.",
            widths=[0.32, 0.68],
        )
        doc.bullets(list(device.notes))

        # ------------------------------------------------------- results
        doc.h2("3. Results")
        ordered = sorted(variants, key=lambda item: int(codes[item.spec.key][1:]))
        rows = [[
            "O", "Original model", f"{_g(teacher.nmae_mean)} ({_ci(*teacher.nmae_ci, digits=3)})", "—", "—", "—",
            _bytes(outcome.teacher_size_bytes) + " (bundle)", "—", "—", "yes" if teacher.fits else "no",
        ]]
        for item in ordered:
            delta = item.delta
            rows.append([
                codes[item.spec.key],
                item.label,
                f"{_g(item.nmae_mean)} ({_ci(*item.nmae_ci, digits=3)})",
                "—" if delta is None else f"{delta.mean:+.3g} ({_ci(delta.ci_low, delta.ci_high, digits=3, floor=None)})",
                f"{item.relative_loss_percent:+.1f}%",
                ("NI " if item.non_inferior else "") + format_p(item.ni_p_holm),
                _bytes(item.footprint.flash_bytes if item.footprint else None),
                f"{item.footprint.ram_bytes:,} B" if item.footprint else "—",
                _latency(item.latency_us),
                "yes" if item.fits else ("no: " + item.budget_note if item.budget_note else "no"),
            ])
        doc.table(
            ["Code", "Variant", "NMAE (95% CI)", "Δ vs original (95% CI)", "Rel. Δ", "NI Holm p", "Flash", "RAM",
             "Est. latency", "Fits"],
            rows,
            caption=(
                "Every variant, smallest first. NMAE is the mean over all cross-validation folds; Δ is the paired "
                "per-fold difference to the original (positive = worse). NI Holm p is the Holm-adjusted one-sided "
                f"p-value for 'loss below the margin of {outcome.margin:.3g} NMAE'; 'NI' marks non-inferior variants. "
                "Latency is estimated from operation counts."
            ),
            widths=[0.05, 0.25, 0.12, 0.13, 0.06, 0.08, 0.08, 0.07, 0.08, 0.08],
        )
        figure_tradeoff = tradeoff_figure(outcome, codes)
        path = figure_folder / "edge_tradeoff.png"
        figure_tradeoff.savefig(path, bbox_inches="tight")
        self.figures.append(path)
        doc.figure(figure_tradeoff, path,
                   "Accuracy against size. Each point is one variant; colour is the model family, shape the "
                   "precision; the dotted line joins the Pareto front (no other variant is both smaller and more "
                   "accurate). The black line is the original model and the shaded band its non-inferiority margin.")
        figure_delta = delta_figure(outcome, codes)
        path = figure_folder / "edge_delta.png"
        figure_delta.savefig(path, bbox_inches="tight")
        self.figures.append(path)
        doc.figure(figure_delta, path,
                   "Change in mean fold NMAE against the original model with corrected-resampled 95% confidence "
                   "intervals (Nadeau & Bengio, 2003). Blue variants are non-inferior after Holm's adjustment: their "
                   "loss is credibly below the dashed margin. The ringed variant is the recommendation.")
        figure_agree = agreement_figure(outcome, codes)
        if figure_agree is not None:
            path = figure_folder / "edge_agreement.png"
            figure_agree.savefig(path, bbox_inches="tight")
            self.figures.append(path)
            doc.figure(figure_agree, path,
                       "Out-of-fold predictions of the recommended edge model (first repeat): against the original "
                       "model's predictions for the same held-out rows (left) and against the measured values, with "
                       "the original model in grey (right). Dashed: identity line.")

        # -------------------------------------------------------- package
        doc.h2("4. Exported package")
        if self.export is not None:
            doc.p(f"Folder: {self.export.folder}")
            doc.bullets([str(Path(path).relative_to(self.export.folder)) for path in self.export.files])
            doc.p(
                "In C: include edge_model.h and call edge_predict(input, output) with the raw input values in the "
                "order of Table 1's inputs; the header standardizes them, runs the model and returns outputs in "
                "their original units. Every package carries test vectors and a self-test (main.c on a desktop, "
                "the Arduino sketch on the board) that compares the device's answers with the numbers computed here"
                f" (allowed difference {self.export.tolerance:.3g})."
            )
            if self.export.runtime_max_difference is not None:
                doc.p(f"The numpy runtime was run during export; its largest difference from the benchmark was "
                      f"{self.export.runtime_max_difference:.3g}.")
        if self.bundle_path is not None:
            doc.p(f"The recommended model is also saved as a bundle for this program's model library: "
                  f"{self.bundle_path.name}.")

        # ---------------------------------------------------- conclusions
        doc.h2("5. Conclusions")
        doc.p(self._conclusion(codes))

        # ------------------------------------------------------- methods
        doc.h2("6. Materials and methods")
        self._methods(doc)

        doc.h2("References")
        doc.bullets(REFERENCES)

        markdown_path = self.output / "edge_report.md"
        markdown_path.write_text(doc.markdown(self.output), encoding="utf-8")
        pdf_path: Path | None = self.output / "edge_report.pdf"
        try:
            with PdfPages(pdf_path) as pdf:
                doc.render_pdf(pdf)
        except Exception:  # pragma: no cover - keep the Markdown when the PDF fails
            if pdf_path.exists():
                pdf_path.unlink()
            pdf_path = None
        plt.close("all")
        return EdgeReportArtifacts(markdown_path, pdf_path, self.figures)

    def _conclusion(self, codes: dict[str, str]) -> str:
        outcome = self.outcome
        rec = outcome.recommended_summary
        accepted = [item for item in outcome.summaries if item.spec.source != "teacher" and item.fits and item.non_inferior]
        parts = []
        if rec.non_inferior and rec.fits:
            parts.append(
                f"{codes[rec.spec.key]} ({rec.label}) can replace {outcome.teacher_label} on {outcome.device.name}: "
                f"its accuracy loss is credibly smaller than the pre-set margin of {outcome.settings.margin_percent:g}% "
                f"of the original's NMAE, and it fits the device's budget."
            )
        elif rec.fits:
            parts.append(
                f"No variant was shown to lose less than {outcome.settings.margin_percent:g}% of the original's "
                f"accuracy. The most accurate variant that fits, {codes[rec.spec.key]} ({rec.label}), changes NMAE by "
                f"{rec.relative_loss_percent:+.1f}%; whether that is acceptable is a decision for the application. "
                "More data, more cross-validation repeats or a wider margin would sharpen the comparison."
            )
        else:
            parts.append(
                f"No variant fits {outcome.device.name}'s budget; choose a larger device or a smaller student."
            )
        if len(accepted) > 1:
            parts.append(
                f"{len(accepted)} variants qualify; the recommendation is the smallest, so the others trade flash for "
                "no demonstrated accuracy gain."
            )
        if rec.delta is not None and rec.delta.ci_high < 0:
            parts.append("The edge model is even credibly more accurate than the original on held-out rows, "
                         "a sign that the original over-fits and the smaller model regularizes it.")
        parts.append(
            "Accuracy here is cross-validated on the same data the original came from; confirm the chosen model on "
            "new measurements from the device's own sensors before relying on it."
        )
        return " ".join(parts)

    def _methods(self, doc: Document) -> None:
        outcome = self.outcome
        settings = outcome.settings
        doc.h3("Evaluation design")
        doc.p(
            f"Accuracy loss was estimated with {settings.folds}-fold cross-validation repeated {settings.repeats} "
            f"time(s), each repeat with a new partition (seed {settings.random_seed} + repeat − 1)"
            + (", grouped so that all rows of a group fall in the same fold" if outcome.grouped else "")
            + ". In every fold the original model configuration was refitted on the training rows only, every edge "
            "variant was built from that refitted model and those training rows only, and both were scored on the "
            "held-out rows. No information from a test fold reached any model built for it. The final models were "
            "then built once more from the saved original model and all rows; those are the exported models."
        )
        doc.h3("Variants")
        doc.p(
            "Direct compression re-expresses the original model when its structure allows it. A model whose "
            "predictions are affine in its inputs (for example ridge or PLS regression) was converted exactly to one "
            "linear layer, recovered from its responses to unit input changes and verified on the training rows. A "
            "network made only of linear, batch-normalization, ReLU and dropout layers was folded into dense layers, "
            "absorbing batch normalization into the preceding weights (Ioffe & Szegedy, 2015) and the original "
            "input/output scalers into the first and last layers. A random or extra forest (Breiman, 2001) was "
            "exported tree by tree, optionally keeping only its first trees."
        )
        doc.p(
            "Distillation trained small students on the original model's predictions (Buciluǎ et al., 2006; Hinton "
            "et al., 2015) over a transfer set of "
            f"{settings.transfer_size or 'ten times the training rows (1,000–3,000)'} rows: the training rows; "
            "synthetic rows each a random point between a training row and one of its five nearest neighbours "
            "(70% of the synthetic rows); and rows whose inputs are drawn independently from each input's observed "
            "values (30%), so that the students also learn the original model across the whole input range and not "
            "only next to the training rows. All synthetic rows carry Gaussian jitter of 0.05 standard deviations. "
            "Students: ridge regression with cross-validated penalty; ReLU networks trained with Adam on the squared "
            "error and early stopping on 15% of the transfer set; a CART regression tree; and gradient-boosted "
            "trees fitted per output (Friedman, 2001)."
        )
        doc.p(
            "A distilled network clamps every standardized input to the range its transfer set covered before the "
            "first layer. A ReLU network keeps its outermost slope indefinitely, and a slope learned near the edge "
            "of the data can be steep; clamped, the network is flat beyond the data, as trees are. The clamp is part "
            "of the exported code and of the evaluated arithmetic. Directly compressed models are not clamped, since "
            "they reproduce the original model everywhere."
        )
        doc.p(
            "Pruning removed the smallest-magnitude weights of every network layer to the stated sparsity and "
            "fine-tuned the remaining weights on the transfer set with the mask fixed (Han et al., 2015). Sparse "
            "layers are stored in compressed-sparse-row form when that is smaller than the dense matrix, so pruning "
            "reduces both flash and multiply-accumulates."
        )
        doc.p(
            "Quantization: float16 stores weights at half precision and computes in float32. Integer networks use "
            "symmetric int8 weights with one scale per output neuron and int8 activations with one scale per layer, "
            "calibrated on the transfer set; products are accumulated in int32 and rescaled in float32 (in the spirit "
            "of Jacob et al., 2018). Integer trees compare 16-bit fixed-point inputs (1/256 of a standard deviation) "
            "with 16-bit thresholds and sum 16-bit leaf values. The benchmark evaluates exactly this arithmetic — the "
            "same rounding and the same float32 operations as the generated C code — so the measured accuracy is the "
            "deployed accuracy."
        )
        doc.h3("Size and speed")
        doc.p(
            "Flash is the exact size of the arrays written to the C header (weights, biases, scales, indices and "
            "standardization constants); RAM is the working buffer edge_predict needs; operations are "
            "multiply-accumulates for networks and visited nodes for trees, measured on the transfer set. Latency is "
            "operations × an assumed cost per operation ÷ the clock rate of the device profile; it is an "
            "order-of-magnitude estimate, and the Arduino sketch prints the measured time on the real board."
        )
        doc.h3("Statistics")
        doc.p(
            "For every variant the per-fold differences in NMAE to the original (same folds, paired) were analysed "
            "with the corrected resampled t-test of Nadeau and Bengio (2003), which inflates the variance by the "
            "test/training size ratio to account for overlapping training sets; 95% confidence intervals use the "
            f"same correction. Non-inferiority was tested against a margin fixed before the analysis, "
            f"δ = {settings.margin_percent:g}% of the original's mean fold NMAE (δ = {outcome.margin:.4g}): the "
            "one-sided null hypothesis 'the variant is worse by δ or more' was tested with the corrected t statistic "
            "(Walker & Nowacki, 2011), and the p-values of all variants were adjusted with Holm's (1979) step-down "
            "procedure to keep the family-wise error rate at 5%. A variant is non-inferior when its adjusted p-value "
            "is below 0.05."
        )
        doc.p(
            "Decision rule, fixed in advance: among the variants that fit the device's flash and RAM budgets and are "
            "non-inferior, the one needing the least flash is recommended (ties: lower NMAE, then direct compression). "
            "If none is non-inferior, the most accurate fitting variant is recommended and the expected loss is "
            "stated. Agreement with the original is the R² of the variant's held-out predictions against the "
            "original's predictions for the same rows."
        )
        doc.h3("Software")
        import platform
        import sys

        versions = []
        for name in ("numpy", "scipy", "sklearn", "torch", "matplotlib"):
            try:
                module = __import__(name)
                versions.append(f"{name} {getattr(module, '__version__', '?')}")
            except ImportError:
                continue
        doc.p(f"Python {sys.version.split()[0]} on {platform.platform()}; " + ", ".join(versions) + ".")


def build_edge_report(outcome: EdgeOutcome, output_folder: str | Path, *, export: Any | None = None,
                      bundle_path: str | Path | None = None) -> EdgeReportArtifacts:
    return EdgeReportBuilder(outcome, output_folder, export=export, bundle_path=bundle_path).build()
