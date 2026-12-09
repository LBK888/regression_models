"""Model Context Protocol server over stdio, without third-party dependencies.

Speaks JSON-RPC 2.0, one message per line, as the MCP stdio transport
requires: ``initialize``, ``ping``, ``tools/list`` and ``tools/call`` (plus
empty ``resources/list`` and ``prompts/list`` for clients that ask).  Quick
operations answer directly; Benchmark Runs, Auto Digging and edge deployment
start background jobs (see :mod:`agent.jobs`) and return a job id at once,
so a call never blocks the client for minutes.

Register it with an MCP client as::

    command: <project>/.venv/Scripts/python.exe
    args:    [<project>/mcp_server.py]
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import traceback
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

SUPPORTED_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_NAME = "regression-models"

INSTRUCTIONS = """\
Regression Models trains and compares regression models on tabular data (CSV/Excel), writes a \
statistically grounded PDF report, saves the best models, explains them (XAI) and shrinks them \
for edge devices.
Typical flow: inspect_dataset -> start_benchmark or start_auto_digging (returns a job id) -> \
job_status until state is done -> job_result / run_summary / read_report -> predict with a saved \
model -> start_edge_deployment for ESP32, Cortex-M, Arduino Uno, Raspberry Pi, phone or PC.
Columns are named 'Sheet::Column' (or the bare column name when unique). Long jobs take minutes \
to hours: poll job_status every 30-120 s rather than continuously. Rankings use mean per-fold NMAE \
(lower is better); a model whose confidence interval overlaps the Mean baseline is not credibly useful."""


# ----------------------------------------------------------------- schemas
def _string(description: str, **extra: Any) -> dict[str, Any]:
    return {"type": "string", "description": description, **extra}


def _columns(description: str) -> dict[str, Any]:
    return {
        "description": description + " Array of names, or one comma-separated string.",
        "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "string"}],
    }


def _integer(description: str, default: int, minimum: int = 1) -> dict[str, Any]:
    return {"type": "integer", "description": description, "default": default, "minimum": minimum}


def _boolean(description: str, default: bool = False) -> dict[str, Any]:
    return {"type": "boolean", "description": description, "default": default}


EXPERIMENT_PROPERTIES = {
    "dataset": _string("Path to the CSV or Excel file."),
    "inputs": _columns("Input columns, used together."),
    "outputs": _columns("Output (target) columns, predicted jointly."),
    "always_inputs": _columns("Inputs added to every subset when input_subsets is true."),
    "input_subsets": _boolean("Compare every non-empty subset of the inputs (feature-set search)."),
    "each_output": _boolean("One experiment per output instead of one joint model."),
    "group": _string("Group ID column (e.g. a date or subject): rows of one group never split between "
                     "training and test. Strongly recommended for repeated measurements."),
    "observation": _string("Observation ID column, unique per row (optional)."),
}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "environment",
        "description": "Program version, compute device (cpu/cuda) and the runs / model-library folders.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "inspect_dataset",
        "description": "List the sheets and columns of a CSV/Excel file: which columns are numeric (trainable), "
                       "missing values, ranges and a short preview. Call this first to choose inputs and outputs.",
        "inputSchema": {"type": "object", "properties": {
            "path": _string("Path to the CSV or Excel file."),
            "preview_rows": _integer("Rows to preview per sheet.", 3, 0),
        }, "required": ["path"]},
    },
    {
        "name": "list_algorithms",
        "description": "Model families (ridge, PLS, SVR, random forest, gradient boosting, MLPs, TabPFN, ...) with "
                       "their ids and whether they are installed.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "plan_auto_digging",
        "description": "Preview what Auto Digging would do (stages, grids, number of model fits) without running it.",
        "inputSchema": {"type": "object", "properties": {
            **EXPERIMENT_PROPERTIES,
            "budget": _string("quick | standard | thorough", enum=["quick", "standard", "thorough"], default="standard"),
            "models": _columns("'all' (default), 'default' or model ids."),
        }, "required": ["dataset", "inputs", "outputs"]},
    },
    {
        "name": "start_benchmark",
        "description": "Start a Benchmark Run as a background job: repeated cross-validated comparison of models, "
                       "optional nested Confirmation and XAI, a PDF report with statistics, and the best models saved "
                       "to the model library. Returns a job id; poll job_status.",
        "inputSchema": {"type": "object", "properties": {
            **EXPERIMENT_PROPERTIES,
            "models": _columns("'default' (a broad, fast set), 'all', or model ids from list_algorithms."),
            "folds": _integer("Cross-validation folds.", 3, 2),
            "repeats": _integer("Repeat the cross-validation with new partitions (narrower CIs).", 1),
            "confirm": _boolean("Run the nested Confirmation stage on the finalists (slower, more trustworthy)."),
            "augment": _columns("Augmentations to compare: c_mixup, calibrated_noise, spectral_perturbation, "
                                "feature_masking, foma."),
            "xai": _boolean("Explain the best model of each target (SHAP, permutation importance, ALE, drop-column)."),
            "epochs": _integer("Maximum epochs for neural models.", 500),
            "seed": _integer("Random seed.", 42, 0),
            "strategy": _string("nested_cv (default) | holdout | train_final_only", default="nested_cv"),
            "output": _string("Run folder (default: runs/run_<timestamp>)."),
            "label": _string("Run label shown in the model library."),
        }, "required": ["dataset", "inputs", "outputs"]},
    },
    {
        "name": "start_auto_digging",
        "description": "Start Auto Digging as a background job: a staged search (architecture and input set, "
                       "augmentation, patience, scaler/loss, hyperparameters) that converges on the best settings, "
                       "then XAI, a report and the recommended models saved. Returns a job id.",
        "inputSchema": {"type": "object", "properties": {
            **EXPERIMENT_PROPERTIES,
            "budget": _string("quick (~minutes) | standard | thorough (adds nested confirmation)",
                              enum=["quick", "standard", "thorough"], default="standard"),
            "models": _columns("'all' (default), 'default' or model ids."),
            "xai": _boolean("Explain the recommended models.", True),
            "seed": _integer("Random seed.", 42, 0),
            "output": _string("Run folder (default: runs/dig_<timestamp>)."),
            "label": _string("Run label."),
        }, "required": ["dataset", "inputs", "outputs"]},
    },
    {
        "name": "start_edge_deployment",
        "description": "Start an edge-deployment job for a saved model: build smaller variants (direct compression, "
                       "distillation into linear/MLP/tree students, magnitude pruning, float16/int8 quantization), "
                       "benchmark their accuracy loss against the original with cross-validation and a "
                       "non-inferiority test, pick the smallest acceptable one for the device, export it (C header "
                       "+ Arduino sketch, numpy runtime, JSON) and write a PDF report. Returns a job id.",
        "inputSchema": {"type": "object", "properties": {
            "model": _string("The original model: a path or an id from list_models."),
            "device": _string("Target device", enum=["esp32", "cortex_m", "avr", "raspberry_pi", "phone", "pc"],
                              default="esp32"),
            "data": _string("Training data file (default: the one recorded with the model)."),
            "group": _string("Group ID column for grouped cross-validation (default: the one recorded with "
                             "the model; 'none' to ignore groups)."),
            "students": _columns("Student families: linear, mlp_tiny, mlp_small, mlp_medium, tree_d4, tree_d6, "
                                 "boosted (default: the device's)."),
            "precisions": _columns("float32, float16, integer (default: the device's)."),
            "pruning": _columns("Pruning levels such as 0.5, 0.75; 0 for no pruning (default: the device's)."),
            "include_direct": _boolean("Also compress the original model directly when possible.", True),
            "folds": _integer("Cross-validation folds.", 5, 2),
            "repeats": _integer("Cross-validation repeats.", 2),
            "margin_percent": {"type": "number", "description": "Non-inferiority margin, % of the original's NMAE.",
                               "default": 5.0},
            "output": _string("Output folder (default: runs/edge_<device>_<timestamp>)."),
        }, "required": ["model"]},
    },
    {
        "name": "job_status",
        "description": "State (starting/running/done/failed/cancelled), progress and the last log lines of a job.",
        "inputSchema": {"type": "object", "properties": {"job_id": _string("Job id.")}, "required": ["job_id"]},
    },
    {
        "name": "job_result",
        "description": "The result of a finished job: run folder, report paths, leaders and saved models.",
        "inputSchema": {"type": "object", "properties": {"job_id": _string("Job id.")}, "required": ["job_id"]},
    },
    {
        "name": "cancel_job",
        "description": "Ask a running job to stop at its next safe point.",
        "inputSchema": {"type": "object", "properties": {"job_id": _string("Job id.")}, "required": ["job_id"]},
    },
    {
        "name": "list_jobs",
        "description": "Recent background jobs and their states.",
        "inputSchema": {"type": "object", "properties": {"limit": _integer("How many.", 20)}},
    },
    {
        "name": "list_runs",
        "description": "Recent run folders (benchmark, Auto Digging, edge).",
        "inputSchema": {"type": "object", "properties": {"limit": _integer("How many.", 20)}},
    },
    {
        "name": "run_summary",
        "description": "Report paths, final leader per target, Auto Digging recommendations, edge results and saved "
                       "models of a run folder.",
        "inputSchema": {"type": "object", "properties": {"run_folder": _string("Run folder.")},
                        "required": ["run_folder"]},
    },
    {
        "name": "read_report",
        "description": "The Markdown text of a run's report (same content as the PDF): conclusions, statistics, "
                       "methods. Long reports are truncated to max_chars.",
        "inputSchema": {"type": "object", "properties": {
            "run_folder": _string("Run folder."),
            "max_chars": _integer("Maximum characters.", 60000, 1000),
        }, "required": ["run_folder"]},
    },
    {
        "name": "list_models",
        "description": "Every saved model in the model library and run folders, with inputs, outputs and metrics.",
        "inputSchema": {"type": "object", "properties": {
            "probe": _boolean("Load each model to confirm it can predict (slower)."),
        }},
    },
    {
        "name": "model_info",
        "description": "Inputs (in order), outputs and metadata of one saved model.",
        "inputSchema": {"type": "object", "properties": {"model": _string("Path or library id.")},
                        "required": ["model"]},
    },
    {
        "name": "predict",
        "description": "Predict with a saved model. Give rows as a list of {input: value} objects or of value lists "
                       "in the model's input order, or a CSV/Excel file with one column per input.",
        "inputSchema": {"type": "object", "properties": {
            "model": _string("Path or library id."),
            "rows": {"description": "List of objects or of value lists.", "type": "array"},
            "file": _string("CSV or Excel file instead of rows."),
            "output_csv": _string("Also write inputs and predictions to this CSV."),
        }, "required": ["model"]},
    },
    {
        "name": "list_edge_devices",
        "description": "Edge target devices with their flash/RAM budgets, default compression options and export "
                       "formats.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "export_edge_variant",
        "description": "From a finished edge run, export another benchmarked variant, or the same one for another "
                       "device.",
        "inputSchema": {"type": "object", "properties": {
            "run_folder": _string("Edge run folder."),
            "variant": _string("Variant key from the results (default: the recommended one)."),
            "device": _string("Device key (default: the run's device)."),
            "output": _string("Output folder."),
        }, "required": ["run_folder"]},
    },
]


# ----------------------------------------------------------------- handlers
def _list(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ",".join(str(item) for item in value)
    return str(value)


def _experiment_argv(arguments: dict[str, Any]) -> list[str]:
    argv = [str(arguments["dataset"]), "--inputs", _list(arguments.get("inputs")),
            "--outputs", _list(arguments.get("outputs"))]
    if arguments.get("always_inputs"):
        argv += ["--always-inputs", _list(arguments["always_inputs"])]
    if arguments.get("input_subsets"):
        argv.append("--input-subsets")
    if arguments.get("each_output"):
        argv.append("--each-output")
    for key in ("group", "observation"):
        if arguments.get(key):
            argv += [f"--{key}", str(arguments[key])]
    return argv


def _options(arguments: dict[str, Any], mapping: dict[str, str]) -> list[str]:
    argv: list[str] = []
    for key, flag in mapping.items():
        value = arguments.get(key)
        if value is None or value == "" or value == []:
            continue
        argv += [flag, _list(value)]
    return argv


def _start_benchmark(arguments: dict[str, Any]) -> Any:
    from agent.jobs import start_job

    argv = ["benchmark", *_experiment_argv(arguments)]
    argv += _options(arguments, {"models": "--models", "folds": "--folds", "repeats": "--repeats",
                                 "augment": "--augment", "epochs": "--epochs", "seed": "--seed",
                                 "strategy": "--strategy", "output": "--out", "label": "--label"})
    if arguments.get("confirm"):
        argv.append("--confirm")
    if arguments.get("xai"):
        argv.append("--xai")
    return start_job("benchmark", argv)


def _start_dig(arguments: dict[str, Any]) -> Any:
    from agent.jobs import start_job

    argv = ["dig", *_experiment_argv(arguments)]
    argv += _options(arguments, {"budget": "--budget", "models": "--models", "seed": "--seed",
                                 "output": "--out", "label": "--label"})
    if arguments.get("xai") is False:
        argv.append("--no-xai")
    return start_job("dig", argv)


def _start_edge(arguments: dict[str, Any]) -> Any:
    from agent.jobs import start_job

    argv = ["edge", "run", str(arguments["model"])]
    argv += _options(arguments, {"device": "--device", "data": "--data", "group": "--group",
                                 "students": "--students", "precisions": "--precisions", "pruning": "--pruning",
                                 "folds": "--folds", "repeats": "--repeats", "margin_percent": "--margin",
                                 "output": "--out"})
    if arguments.get("include_direct") is False:
        argv.append("--no-direct")
    return start_job("edge", argv)


def _handlers() -> dict[str, Callable[[dict[str, Any]], Any]]:
    from agent import api, jobs

    return {
        "environment": lambda a: api.environment(),
        "inspect_dataset": lambda a: api.inspect_dataset(a["path"], preview_rows=int(a.get("preview_rows", 3))),
        "list_algorithms": lambda a: api.list_algorithms(),
        "plan_auto_digging": lambda a: api.plan_auto_digging(
            a["dataset"], a.get("inputs"), a.get("outputs"), budget=a.get("budget", "standard"),
            models=a.get("models", "all"), always_inputs=a.get("always_inputs") or (),
            input_subsets=bool(a.get("input_subsets")), each_output=bool(a.get("each_output")),
            group=a.get("group"), observation=a.get("observation")),
        "start_benchmark": _start_benchmark,
        "start_auto_digging": _start_dig,
        "start_edge_deployment": _start_edge,
        "job_status": lambda a: jobs.job_status(a["job_id"]),
        "job_result": lambda a: jobs.job_result(a["job_id"]),
        "cancel_job": lambda a: jobs.cancel_job(a["job_id"]),
        "list_jobs": lambda a: jobs.list_jobs(int(a.get("limit", 20))),
        "list_runs": lambda a: api.list_runs(int(a.get("limit", 20))),
        "run_summary": lambda a: api.summarize_run(a["run_folder"]),
        "read_report": lambda a: api.read_report(a["run_folder"], max_chars=int(a.get("max_chars", 60000))),
        "list_models": lambda a: api.list_models(probe=bool(a.get("probe"))),
        "model_info": lambda a: api.model_info(a["model"]),
        "predict": lambda a: api.predict(a["model"], a.get("rows") if a.get("rows") is not None else a.get("file"),
                                         output_csv=a.get("output_csv")),
        "list_edge_devices": lambda a: api.list_devices(),
        "export_edge_variant": lambda a: api.edge_export(a["run_folder"], variant=a.get("variant"),
                                                         device=a.get("device"), output=a.get("output")),
    }


# ----------------------------------------------------------------- protocol
class Server:
    def __init__(self, out: Any) -> None:
        self.out = out
        self._handlers: dict[str, Callable[[dict[str, Any]], Any]] | None = None

    def handlers(self) -> dict[str, Callable[[dict[str, Any]], Any]]:
        if self._handlers is None:
            self._handlers = _handlers()
        return self._handlers

    def send(self, message: dict[str, Any]) -> None:
        data = json.dumps(message, ensure_ascii=False, default=str) + "\n"
        self.out.write(data.encode("utf-8"))
        self.out.flush()

    def reply(self, request_id: Any, result: Any) -> None:
        self.send({"jsonrpc": "2.0", "id": request_id, "result": result})

    def error(self, request_id: Any, code: int, message: str) -> None:
        self.send({"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}})

    def handle(self, message: dict[str, Any]) -> None:
        method = message.get("method")
        request_id = message.get("id")
        is_request = "id" in message
        params = message.get("params") or {}
        if method is None:
            return  # a response to something we never send; ignore
        if not is_request:
            return  # notifications (initialized, cancelled, ...) need no answer
        if method == "initialize":
            requested = str(params.get("protocolVersion", ""))
            version = requested if requested in SUPPORTED_VERSIONS else SUPPORTED_VERSIONS[0]
            from version import APP_VERSION

            self.reply(request_id, {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "title": "Regression Models", "version": APP_VERSION},
                "instructions": INSTRUCTIONS,
            })
        elif method == "ping":
            self.reply(request_id, {})
        elif method == "tools/list":
            self.reply(request_id, {"tools": TOOLS})
        elif method == "tools/call":
            self.call_tool(request_id, params)
        elif method in {"resources/list", "resources/templates/list"}:
            self.reply(request_id, {"resources": [], "resourceTemplates": []} if "templates" in method
                       else {"resources": []})
        elif method == "prompts/list":
            self.reply(request_id, {"prompts": []})
        else:
            self.error(request_id, -32601, f"Method not found: {method}")

    def call_tool(self, request_id: Any, params: dict[str, Any]) -> None:
        name = params.get("name")
        arguments = params.get("arguments") or {}
        handler = self.handlers().get(str(name))
        if handler is None:
            self.error(request_id, -32602, f"Unknown tool: {name}")
            return
        try:
            result = handler(arguments)
            text = json.dumps(result, ensure_ascii=False, indent=1, default=str)
            self.reply(request_id, {"content": [{"type": "text", "text": text}], "isError": False})
        except KeyError as error:
            self.reply(request_id, {"content": [{"type": "text", "text": f"Missing argument: {error}"}],
                                    "isError": True})
        except Exception as error:  # report tool failures to the model, not as protocol errors
            from agent.api import AgentError

            if not isinstance(error, AgentError):
                print(traceback.format_exc(), file=sys.stderr, flush=True)
            self.reply(request_id, {"content": [{"type": "text", "text": f"{type(error).__name__}: {error}"}],
                                    "isError": True})


def main() -> int:
    protocol_in = sys.stdin.buffer
    protocol_out = sys.stdout.buffer
    # Anything a library prints must not corrupt the protocol stream.
    sys.stdout = sys.stderr
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except (AttributeError, OSError, ValueError):
        pass
    import i18n

    i18n.initialize()
    server = Server(protocol_out)
    while True:
        line = protocol_in.readline()
        if not line:
            return 0
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line.decode("utf-8"))
        except ValueError:
            server.send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}})
            continue
        batch = message if isinstance(message, list) else [message]
        for item in batch:
            if isinstance(item, dict):
                try:
                    server.handle(item)
                except Exception as error:  # never let one bad message stop the server
                    if "id" in item:
                        server.error(item.get("id"), -32603, f"Internal error: {error}")


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
