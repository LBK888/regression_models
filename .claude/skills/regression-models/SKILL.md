---
name: regression-models
description: Operate the Regression Models program in this repository through its CLI (cli.py) or MCP server. Use to train and compare regression models on a CSV/Excel table (Benchmark Run, Auto Digging), read a run's report, predict with a saved model, or shrink a model for an edge device (ESP32, Cortex-M, Arduino, Raspberry Pi, phone, PC).
---

# Regression Models for agents

One engine, two interfaces with the same operations:

- **MCP server** `regression-models` (`mcp_server.py`, registered in `.mcp.json`). Use its tools when they are loaded.
- **CLI** `.venv/Scripts/python.exe cli.py <command>` (`cli.bat <command>` on Windows). Every command prints one JSON document on stdout, `{"ok": true, "result": ...}` or `{"ok": false, "error": ...}`; progress goes to stderr. Exit codes: 0 ok, 1 error, 2 bad arguments, 3 cancelled. `cli.py <command> --help` is the authoritative option list.

| Task | CLI | MCP tool |
|---|---|---|
| Columns, types, preview | `inspect FILE` | `inspect_dataset` |
| Model families | `algorithms` | `list_algorithms` |
| Compare models | `benchmark FILE --inputs … --outputs … --background` | `start_benchmark` |
| Automatic search | `plan-dig …`, then `dig … --background` | `plan_auto_digging`, `start_auto_digging` |
| Follow a job | `jobs status ID`, `jobs result ID`, `jobs cancel ID` | `job_status`, `job_result`, `cancel_job` |
| Results of a run | `summary RUN`, `report RUN`, `runs` | `run_summary`, `read_report`, `list_runs` |
| Saved models, prediction | `models list`, `models show M`, `predict M …` | `list_models`, `model_info`, `predict` |
| Edge deployment | `edge devices`, `edge run M --device D --background`, `edge export RUN` | `list_edge_devices`, `start_edge_deployment`, `export_edge_variant` |

## Workflow

1. **Inspect** the table. Done when you know every column's `Sheet::Column` name, which columns are `trainable`, which column(s) the user wants predicted, and whether several rows share one unit (a date, subject, batch, tank, site).
2. **Choose the experiment.**
   - Outputs: what the user wants predicted. When the target is unclear, ask; a guessed target wastes an hour of compute.
   - Inputs: columns that will be available when predicting. Leave out IDs, row numbers, anything computed from the target, and timestamps unless time itself is a predictor.
   - Group column: whenever rows share a unit, pass it (`--group`). Rows of one group then never sit on both sides of a split; without it, scores leak and look better than the model is.
   - `--input-subsets` compares every subset of `--inputs` (2^n − 1 experiments; `--always-inputs` joins every subset). `--each-output` fits one model per output instead of a joint one.
3. **Run** as a background job: `--background` on the CLI, or a `start_*` tool. Both return a `job_id` at once.
   - `benchmark` is a fixed comparison. First look: `--folds 3 --repeats 1`. Evidence worth reporting: `--folds 5 --repeats 3 --confirm --xai`.
   - `dig` (Auto Digging) searches model, input set, augmentation, patience, scaler/loss and hyperparameters in stages. Run `plan-dig` first and tell the user the fit count before a `thorough` budget.
   - Poll `job_status` every 30–120 s. The job is finished when `state` is `done`, `failed` or `cancelled`; then read `job_result`. A failure's cause is in `error` and `log_tail` (full log: `runs/_agent_jobs/<id>/log.txt`).
4. **Report** from `summary` and `report`. Give the user, per target:
   - the winning model with its NMAE and 95% CI;
   - whether that CI clears the Mean baseline;
   - the XAI verdicts on inputs, when XAI ran;
   - the PDF path.
5. **Predict** with `predict MODEL --rows '[{"input": value, …}]'`, or `--file table.csv --out predictions.csv`. `models show MODEL` lists the inputs in order. A model is a file path or the id `models list` prints.

## Reading results honestly

- **NMAE** = MAE ÷ mean |y|, averaged per fold; lower is better and it ranks every table. `reported_r2` is clamped at 0, while `diagnostic_r2` keeps the sign.
- **Mean baseline.** A model whose CI overlaps the Mean baseline's has not credibly learned anything; say so plainly.
- **Wide CIs.** With fewer than about 100 rows or groups, CIs are wide. Two models with overlapping CIs are tied, not ranked.
- **Evidence stage.** `screening` results are optimistic because the same folds tuned and scored the model. `confirmation` (nested) results are the honest estimate; quote those when they exist.

## Edge deployment

`edge run MODEL --device D` starts from a model trained by this program; the model then shrinks for the device in five moves:

- **direct compression** — exact for linear models, folded for Linear/BatchNorm/ReLU networks, tree by tree for random/extra forests;
- **distillation** — linear, MLP, tree and boosted students trained on the original's answers;
- **magnitude pruning**;
- **float16 or integer quantization**;
- **benchmark** — every variant against the original, by repeated cross-validation with a non-inferiority test (margin 5% of the original's NMAE).

The data the model was trained on is read from its metadata. Models saved before that was recorded need `--data FILE`. `--group none` ignores a recorded group column.

- **Devices:** `esp32`, `cortex_m`, `avr` (Arduino Uno class), `raspberry_pi`, `phone`, `pc`. `edge devices` lists their flash/RAM budgets and default students, precisions and pruning.
- **Recommendation:** the smallest variant that fits the device and is non-inferior. Failing that, the most accurate variant that fits. `recommendation_reason` says which case applied. When nothing is non-inferior, tell the user the expected loss (`relative_loss_percent`) instead of calling the small model equivalent.
- **Decisions need the defaults.** Use the defaults of 5 folds × 2 repeats for any real decision. With fewer folds CIs widen until nothing passes non-inferiority.
- **Output folder** `runs/edge_<device>_<time>/`:
  - `edge_report.pdf` / `.md`, `edge_results.json`, `edge_variants.csv`;
  - `models/`, holding the recommended variant as a bundle that `predict` and the GUI can run;
  - `export_<device>/`, holding:
    - `c/edge_model.h`, a header-only C99 model with `edge_predict(input, output)`;
    - `c/main.c`, a self-test;
    - `arduino/`, a sketch;
    - `python/edge_predict.py`, which needs numpy only;
    - `edge_model.json`;
    - `README.md`.
- **Verify an export:**
  - `python python/edge_predict.py --self-test`;
  - compile and run `c/main.c` with `gcc -O2 main.c -lm` or MSVC `cl main.c`.

  Each prints `self-test PASSED`.
- **Another variant or device:** `edge export RUN --variant KEY [--device D]`. Variant keys are in `edge_results.json` → `variants[].key`, e.g. `mlp_small__integer__p50`.

## Where things live

- `runs/`: Benchmark Runs (`run_*`), Auto Digging (`dig_*`), edge runs (`edge_*`).
- `runs/<run>/models/`: saved models from a run.
- `models/`: the model library.
- `runs/_agent_jobs/<job_id>/`: background jobs with `status.json`, `log.txt` and `result.json`.

The GUI (`start.bat`) reads the same folders, so runs started here appear in its model library.
