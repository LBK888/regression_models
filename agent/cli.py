"""Command line for AI agents and scripts.

Every command prints exactly one JSON document on stdout:

    {"ok": true,  "command": "...", "result": ...}
    {"ok": false, "command": "...", "error": "...", "error_type": "..."}

Progress and log lines go to stderr, so stdout can be parsed as is.  Exit
codes: 0 success, 1 error, 2 bad arguments, 3 cancelled.

Long commands (benchmark, dig, edge run) accept ``--background``: they then
start a job and return its id at once; follow it with ``jobs status <id>``.
Run ``python cli.py <command> --help`` for the options of each command.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import traceback
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

LONG_COMMANDS = {"benchmark", "dig", "edge-run"}


def _utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


class _Console:
    """stderr progress for interactive use; status files when run as a job."""

    def __init__(self, job_dir: str | None, quiet: bool) -> None:
        self.quiet = quiet
        self.reporter = None
        if job_dir:
            from agent.jobs import JobReporter

            self.reporter = JobReporter(job_dir)
        self._last = 0.0

    def log(self, message: str) -> None:
        if self.reporter is not None:
            self.reporter.log(message)
        if not self.quiet:
            print(message, file=sys.stderr, flush=True)

    def progress(self, current: int, total: int, label: str) -> None:
        if self.reporter is not None:
            self.reporter.progress(current, total, label)
        if not self.quiet and time.time() - self._last > 2.0:
            self._last = time.time()
            print(f"[{current}/{total}] {label}", file=sys.stderr, flush=True)

    def should_stop(self) -> bool:
        return self.reporter.should_stop() if self.reporter is not None else False

    def finish(self, state: str, result: Any = None, error: str | None = None) -> None:
        if self.reporter is not None:
            self.reporter.finish(state, result=result, error=error)


# ------------------------------------------------------------------ parser
def _experiment_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("dataset", help="CSV or Excel file")
    parser.add_argument("--inputs", required=True, help="comma-separated input columns ('Sheet::Column' or a unique column name)")
    parser.add_argument("--outputs", required=True, help="comma-separated output columns, predicted jointly")
    parser.add_argument("--always-inputs", default="", help="inputs added to every input subset (with --input-subsets)")
    parser.add_argument("--input-subsets", action="store_true", help="compare every non-empty subset of --inputs")
    parser.add_argument("--each-output", action="store_true", help="one experiment per output instead of a joint one")
    parser.add_argument("--group", help="group ID column: rows of a group never split across training and test")
    parser.add_argument("--observation", help="observation ID column (unique per row)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cli.py",
        description="Regression Models for agents: every command prints one JSON document on stdout.",
    )
    parser.add_argument("--quiet", action="store_true", help="no progress lines on stderr")
    parser.add_argument("--lang", choices=["en", "zh_TW"], help="language of report labels for this call")
    parser.add_argument("--job-dir", help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="command", required=True, metavar="command")

    sub.add_parser("env", help="versions, compute device and folders")
    p = sub.add_parser("inspect", help="sheets, columns and which columns are trainable")
    p.add_argument("dataset")
    p.add_argument("--preview", type=int, default=3, help="rows to preview per sheet")
    sub.add_parser("algorithms", help="model families and whether they are installed")

    p = sub.add_parser("plan-dig", help="what Auto Digging would run (stages, fit counts), without running it")
    _experiment_arguments(p)
    p.add_argument("--budget", default="standard", choices=["quick", "standard", "thorough"])
    p.add_argument("--models", default="all", help="'all', 'default' or comma-separated model ids")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-xai", action="store_true")

    p = sub.add_parser("benchmark", help="Benchmark Run: cross-validated comparison, report and saved models")
    _experiment_arguments(p)
    p.add_argument("--models", default="default", help="'default', 'all' or comma-separated model ids (see 'algorithms')")
    p.add_argument("--strategy", default="nested_cv", help="nested_cv | holdout | train_final_only")
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--repeats", type=int, default=1, help="repeat the cross-validation with new partitions")
    p.add_argument("--test-size", type=float, default=0.2, help="holdout share (strategy holdout)")
    p.add_argument("--confirm", action="store_true", help="run the nested Confirmation stage on the finalists")
    p.add_argument("--confirm-folds", type=int, default=5)
    p.add_argument("--confirm-repeats", type=int, default=3)
    p.add_argument("--confirm-inner-folds", type=int, default=3)
    p.add_argument("--tuning-budget", type=int, default=8)
    p.add_argument("--finalists", type=int, default=5)
    p.add_argument("--augment", default="", help="c_mixup,calibrated_noise,spectral_perturbation,feature_masking,foma")
    p.add_argument("--losses", default="mse", help="mse,huber,mae,log_cosh (neural models)")
    p.add_argument("--scalers", default="standard", help="standard,robust,minmax")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--xai", action="store_true", help="explain the best model of each target")
    p.add_argument("--no-drop-column", action="store_true", help="skip the drop-column (LOCO) part of XAI")
    p.add_argument("--no-refit", action="store_true", help="do not refit the winners on all rows")
    p.add_argument("--out", help="run folder (default: runs/run_<timestamp>)")
    p.add_argument("--label", default="")
    p.add_argument("--background", action="store_true", help="start as a background job and return its id")

    p = sub.add_parser("dig", help="Auto Digging: staged automatic search for the best settings")
    _experiment_arguments(p)
    p.add_argument("--budget", default="standard", choices=["quick", "standard", "thorough"])
    p.add_argument("--models", default="all")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-xai", action="store_true")
    p.add_argument("--no-drop-column", action="store_true")
    p.add_argument("--no-refit", action="store_true")
    p.add_argument("--out")
    p.add_argument("--label", default="")
    p.add_argument("--background", action="store_true")

    p = sub.add_parser("runs", help="recent run folders")
    p.add_argument("--limit", type=int, default=20)
    p = sub.add_parser("summary", help="leaders, saved models and report paths of a run folder")
    p.add_argument("run")
    p = sub.add_parser("report", help="the Markdown text of a run's report")
    p.add_argument("run")
    p.add_argument("--max-chars", type=int, default=60000)

    p = sub.add_parser("models", help="the model library")
    models = p.add_subparsers(dest="models_command", required=True, metavar="action")
    q = models.add_parser("list", help="every saved model")
    q.add_argument("--probe", action="store_true", help="load each model to confirm it can predict (slower)")
    q = models.add_parser("show", help="inputs, outputs and metadata of one model")
    q.add_argument("model", help="file path or library id")

    p = sub.add_parser("predict", help="predict with a saved model")
    p.add_argument("model", help="file path or library id")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--rows", help='JSON: [{"input": value, ...}, ...] or [[v1, v2, ...], ...]')
    source.add_argument("--values", help="one row: comma-separated values in the model's input order")
    source.add_argument("--file", help="CSV or Excel file with one column per input")
    p.add_argument("--out", help="write inputs and predictions to this CSV")

    p = sub.add_parser("edge", help="edge deployment: distil, prune, quantize, benchmark and export")
    edge = p.add_subparsers(dest="edge_command", required=True, metavar="action")
    edge.add_parser("devices", help="target devices, their budgets and defaults")
    q = edge.add_parser("run", help="benchmark small variants of a saved model and export the best")
    q.add_argument("model", help="the original model: file path or library id")
    q.add_argument("--device", default="esp32", help="esp32 | cortex_m | avr | raspberry_pi | phone | pc")
    q.add_argument("--data", help="training data (default: the file recorded with the model)")
    q.add_argument("--group", help="group ID column for grouped CV (default: the one recorded; 'none' to ignore)")
    q.add_argument("--students", help="linear,mlp_tiny,mlp_small,mlp_medium,tree_d4,tree_d6,boosted (default: device's)")
    q.add_argument("--precisions", help="float32,float16,integer (default: device's)")
    q.add_argument("--pruning", help="pruning levels, e.g. 0.5,0.75; 0 for none (default: device's)")
    q.add_argument("--no-direct", action="store_true", help="only distilled students, no direct compression")
    q.add_argument("--folds", type=int, default=5)
    q.add_argument("--repeats", type=int, default=2)
    q.add_argument("--margin", type=float, default=5.0, help="non-inferiority margin, %% of the original's NMAE")
    q.add_argument("--seed", type=int, default=42)
    q.add_argument("--out")
    q.add_argument("--background", action="store_true")
    q = edge.add_parser("export", help="export another variant, or for another device, from a finished edge run")
    q.add_argument("run", help="edge run folder")
    q.add_argument("--variant", help="variant key from the results (default: the recommended one)")
    q.add_argument("--device", help="device to export for (default: the run's device)")
    q.add_argument("--out")

    p = sub.add_parser("jobs", help="background jobs")
    jobs = p.add_subparsers(dest="jobs_command", required=True, metavar="action")
    q = jobs.add_parser("list")
    q.add_argument("--limit", type=int, default=20)
    for name in ("status", "result", "cancel"):
        q = jobs.add_parser(name)
        q.add_argument("job_id")
    return parser


# ---------------------------------------------------------------- handlers
def _experiment_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "inputs": args.inputs,
        "outputs": args.outputs,
        "always_inputs": args.always_inputs,
        "input_subsets": args.input_subsets,
        "each_output": args.each_output,
        "group": args.group,
        "observation": args.observation,
    }


def _command_name(args: argparse.Namespace) -> str:
    for attribute in ("models_command", "edge_command", "jobs_command"):
        value = getattr(args, attribute, None)
        if value:
            return f"{args.command}-{value}"
    return args.command


def _dispatch(args: argparse.Namespace, console: _Console) -> Any:
    from agent import api, jobs

    callbacks: dict[str, Callable[..., Any]] = {
        "log": console.log, "progress": console.progress, "should_stop": console.should_stop,
    }
    command = _command_name(args)
    if command == "env":
        return api.environment()
    if command == "inspect":
        return api.inspect_dataset(args.dataset, preview_rows=args.preview)
    if command == "algorithms":
        return api.list_algorithms()
    if command == "plan-dig":
        return api.plan_auto_digging(args.dataset, budget=args.budget, models=args.models, seed=args.seed,
                                     xai=not args.no_xai, **_experiment_kwargs(args))
    if command == "benchmark":
        return api.run_benchmark(
            args.dataset, models=args.models, output=args.out, label=args.label,
            folds=args.folds, repeats=args.repeats, seed=args.seed, strategy=args.strategy, test_size=args.test_size,
            confirm=args.confirm, confirm_folds=args.confirm_folds, confirm_repeats=args.confirm_repeats,
            confirm_inner_folds=args.confirm_inner_folds, tuning_budget=args.tuning_budget, finalists=args.finalists,
            augmentations=args.augment, losses=args.losses, scalers=args.scalers, epochs=args.epochs,
            patience=args.patience, refit=not args.no_refit, xai=args.xai, xai_drop_column=not args.no_drop_column,
            **_experiment_kwargs(args), **callbacks,
        )
    if command == "dig":
        return api.run_auto_digging(
            args.dataset, budget=args.budget, models=args.models, output=args.out, label=args.label, seed=args.seed,
            refit=not args.no_refit, xai=not args.no_xai, xai_drop_column=not args.no_drop_column,
            **_experiment_kwargs(args), **callbacks,
        )
    if command == "runs":
        return api.list_runs(args.limit)
    if command == "summary":
        return api.summarize_run(args.run)
    if command == "report":
        return api.read_report(args.run, max_chars=args.max_chars)
    if command == "models-list":
        return api.list_models(probe=args.probe)
    if command == "models-show":
        return api.model_info(args.model)
    if command == "predict":
        rows: Any = args.rows or args.file
        if args.values:
            rows = [[float(value) for value in args.values.split(",")]]
        return api.predict(args.model, rows, output_csv=args.out)
    if command == "edge-devices":
        return api.list_devices()
    if command == "edge-run":
        return api.run_edge(
            args.model, device=args.device, dataset=args.data, group=args.group, students=args.students,
            precisions=args.precisions, pruning=args.pruning, include_direct=not args.no_direct, folds=args.folds,
            repeats=args.repeats, margin_percent=args.margin, seed=args.seed, output=args.out, **callbacks,
        )
    if command == "edge-export":
        return api.edge_export(args.run, variant=args.variant, device=args.device, output=args.out)
    if command == "jobs-list":
        return jobs.list_jobs(args.limit)
    if command == "jobs-status":
        return jobs.job_status(args.job_id)
    if command == "jobs-result":
        return jobs.job_result(args.job_id)
    if command == "jobs-cancel":
        return jobs.cancel_job(args.job_id)
    raise ValueError(f"Unhandled command {command}")


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    _utf8_streams()
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    try:
        args = parser.parse_args(raw)
    except SystemExit as exit_:
        return int(exit_.code or 0) if exit_.code in (0, None) else 2
    command = _command_name(args)

    import i18n

    i18n.initialize()
    if args.lang:
        i18n.set_language(args.lang, persist=False)

    if getattr(args, "background", False) and command in LONG_COMMANDS and not args.job_dir:
        from agent.jobs import start_job

        forwarded = [item for item in raw if item != "--background"]
        _emit({"ok": True, "command": command, "result": start_job(command, forwarded),
               "next": "poll with: python cli.py jobs status <job_id>"})
        return 0

    console = _Console(args.job_dir, args.quiet)
    try:
        result = _dispatch(args, console)
    except InterruptedError as error:
        console.finish("cancelled", error=str(error) or "cancelled")
        _emit({"ok": False, "command": command, "error": "cancelled", "error_type": "Cancelled"})
        return 3
    except Exception as error:  # report every failure as JSON
        from agent.api import AgentError

        detail = str(error) or type(error).__name__
        if not isinstance(error, AgentError):
            console.log(traceback.format_exc())
        console.finish("failed", error=detail)
        _emit({"ok": False, "command": command, "error": detail, "error_type": type(error).__name__})
        return 1
    console.finish("done", result=result)
    _emit({"ok": True, "command": command, "result": result})
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
