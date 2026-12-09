"""Write a deployable package for one edge model and one target device.

Formats (which ones are written depends on the device profile):

``c``       ``edge_model.h`` — a dependency-free, header-only C99 library with
            ``edge_predict(const float *input, float *output)``; weights are
            ``const`` (and ``PROGMEM`` on AVR) so they live in flash.  Comes
            with ``edge_test_vectors.h`` and a desktop ``main.c`` self-test.
``arduino`` an Arduino sketch that runs the self-test on the board and shows
            where to plug in live sensor readings.
``numpy``   ``edge_model.npz`` + ``edge_predict.py``, a numpy-only runtime
            (Raspberry Pi, PC) with a CSV command line.
``json``    ``edge_model.json`` — the same arrays for a Kotlin/Swift/JS port.
``bundle``  the ``.joblib`` bundle that this program's library and inference
            tabs load.

Every package records the expected outputs of a few rows, computed with the
exact arithmetic of :mod:`regression_v4.edge_models`, and the numpy runtime is
checked against them before the export is reported as done.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import importlib.util
import json
from pathlib import Path
import re
import shutil
from typing import Any, Sequence

import numpy as np

from .edge_devices import DeviceProfile
from .edge_models import (
    TREE_FIXED_POINT,
    EdgeDenseModel,
    EdgeModel,
    EdgeTreeModel,
    Float32Standardizer,
)


@dataclass
class ExportResult:
    folder: Path
    files: list[Path] = field(default_factory=list)
    tolerance: float = 0.0
    runtime_max_difference: float | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "folder": str(self.folder),
            "files": [str(path) for path in self.files],
            "self_test_tolerance": self.tolerance,
            "numpy_runtime_max_difference": self.runtime_max_difference,
            "notes": list(self.notes),
        }


# ------------------------------------------------------------------ C text
def _c_float(value: float) -> str:
    number = float(np.float32(value))
    if not np.isfinite(number):
        return "0.0f"
    text = "%.9g" % number
    if not any(char in text for char in ".e"):
        text += ".0"
    return text + "f"


def _c_values(values: Any, kind: str) -> list[str]:
    flat = np.asarray(values).reshape(-1)
    if kind == "float":
        return [_c_float(value) for value in flat]
    if kind == "half":
        return [f"0x{int(value):04X}" for value in np.asarray(flat, dtype=np.float16).view(np.uint16)]
    return [str(int(value)) for value in flat]


def _c_array(ctype: str, name: str, values: Any, kind: str, per_line: int = 8, shape: str | None = None) -> str:
    items = _c_values(values, kind) or ["0"]
    rows = [", ".join(items[index:index + per_line]) for index in range(0, len(items), per_line)]
    dims = shape or f"[{len(items)}]"
    return f"static const {ctype} {name}{dims} EDGE_ROM = {{\n    " + ",\n    ".join(rows) + "\n};\n"


_PREAMBLE = """\
#include <stdint.h>

#if defined(__AVR__)
#include <avr/pgmspace.h>
#define EDGE_ROM PROGMEM
#define EDGE_RD_F32(p) pgm_read_float(p)
#define EDGE_RD_I8(p) ((int8_t)pgm_read_byte(p))
#define EDGE_RD_U8(p) ((uint8_t)pgm_read_byte(p))
#define EDGE_RD_I16(p) ((int16_t)pgm_read_word(p))
#define EDGE_RD_U16(p) ((uint16_t)pgm_read_word(p))
#define EDGE_RD_U32(p) ((uint32_t)pgm_read_dword(p))
#else
#define EDGE_ROM
#define EDGE_RD_F32(p) (*(p))
#define EDGE_RD_I8(p) (*(p))
#define EDGE_RD_U8(p) (*(p))
#define EDGE_RD_I16(p) (*(p))
#define EDGE_RD_U16(p) (*(p))
#define EDGE_RD_U32(p) (*(p))
#endif
"""

_HALF = """\
/* IEEE 754 half -> float, so float16 weights need no compiler support. */
static float edge_h2f(uint16_t h)
{
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exponent = (h >> 10) & 0x1Fu;
    uint32_t mantissa = h & 0x3FFu;
    uint32_t bits;
    union { uint32_t u; float f; } value;
    if (exponent == 0u) {
        if (mantissa == 0u) {
            bits = sign;
        } else {
            exponent = 113u;
            while ((mantissa & 0x400u) == 0u) {
                mantissa <<= 1;
                exponent--;
            }
            mantissa &= 0x3FFu;
            bits = sign | (exponent << 23) | (mantissa << 13);
        }
    } else if (exponent == 31u) {
        bits = sign | 0x7F800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    value.u = bits;
    return value.f;
}
"""

_ROUND = """\
/* Half-away-from-zero rounding with saturation, identical to the PC benchmark. */
static int32_t edge_round(float v)
{
    return (int32_t)(v >= 0.0f ? v + 0.5f : v - 0.5f);
}

static int8_t edge_q8(float v)
{
    if (v >= 127.0f) return 127;
    if (v <= -127.0f) return -127;
    return (int8_t)edge_round(v);
}
"""

_ROUND16 = """\
static int16_t edge_q16(float v)
{
    if (v >= 32767.0f) return 32767;
    if (v <= -32767.0f) return -32767;
    return (int16_t)edge_round(v);
}
"""


def _reader(kind: str) -> str:
    return {
        "float": "EDGE_RD_F32({})",
        "half": "edge_h2f(EDGE_RD_U16({}))",
        "int8": "EDGE_RD_I8({})",
        "int16": "EDGE_RD_I16({})",
        "uint8": "EDGE_RD_U8({})",
        "uint16": "EDGE_RD_U16({})",
        "uint32": "EDGE_RD_U32({})",
    }[kind]


def _ctype(kind: str) -> str:
    return {
        "float": "float",
        "half": "uint16_t",
        "int8": "int8_t",
        "int16": "int16_t",
        "uint8": "uint8_t",
        "uint16": "uint16_t",
        "uint32": "uint32_t",
    }[kind]


def _scaler_arrays(x_scaler: Float32Standardizer, y_scaler: Float32Standardizer) -> str:
    return (
        _c_array("float", "edge_x_mean", x_scaler.mean32, "float")
        + _c_array("float", "edge_x_inv_scale", x_scaler.inverse_scale32, "float")
        + _c_array("float", "edge_y_mean", y_scaler.mean32, "float")
        + _c_array("float", "edge_y_scale", y_scaler.scale32, "float")
    )


def _dense_c(model: EdgeDenseModel) -> tuple[str, str]:
    """Arrays and the body of edge_predict for a dense model."""

    weight_kind = {"float32": "float", "float16": "half", "integer": "int8"}[model.precision]
    arrays: list[str] = []
    body: list[str] = []
    integer = model.precision == "integer"
    widths = [model.n_inputs, *model.hidden_sizes, model.n_outputs]
    buffer_type = "int8_t" if integer else "float"
    body.append(f"    {buffer_type} buffer_a[EDGE_MAX_WIDTH];")
    body.append(f"    {buffer_type} buffer_b[EDGE_MAX_WIDTH];")
    body.append(f"    {buffer_type} *src = buffer_a;")
    body.append(f"    {buffer_type} *dst = buffer_b;")
    body.append(f"    {buffer_type} *swap;")
    if integer:
        body.append("    float result[EDGE_N_OUTPUTS];")
    body.append("    uint16_t i, j;")
    body.append("    (void)swap;")
    body.append("    (void)dst;")
    body.append("    for (i = 0; i < EDGE_N_INPUTS; i++) {")
    body.append("        float z = (input[i] - EDGE_RD_F32(&edge_x_mean[i])) * EDGE_RD_F32(&edge_x_inv_scale[i]);")
    if model.input_range is not None:
        low, high = model.input_range
        arrays.append(_c_array("float", "edge_in_low", low, "float"))
        arrays.append(_c_array("float", "edge_in_high", high, "float"))
        body.append("        /* clamp to the range the model was trained on */")
        body.append("        if (z < EDGE_RD_F32(&edge_in_low[i])) z = EDGE_RD_F32(&edge_in_low[i]);")
        body.append("        else if (z > EDGE_RD_F32(&edge_in_high[i])) z = EDGE_RD_F32(&edge_in_high[i]);")
    if integer:
        body.append(f"        src[i] = edge_q8(z * {_c_float(model.compiled[0].input_inverse_scale)});")
    else:
        body.append("        src[i] = z;")
    body.append("    }")
    last = len(model.compiled) - 1
    for index, layer in enumerate(model.compiled):
        number = index + 1
        outputs, inputs = layer.shape
        read = _reader(weight_kind)
        if layer.sparse:
            row_ptr, cols, values = layer.csr()
            pointer_kind = "uint16" if values.size <= 0xFFFF else "uint32"
            column_kind = "uint8" if inputs <= 256 else "uint16"
            arrays.append(_c_array(_ctype(weight_kind), f"edge_w{number}", values, weight_kind))
            arrays.append(_c_array(_ctype(column_kind), f"edge_c{number}", cols, "int"))
            arrays.append(_c_array(_ctype(pointer_kind), f"edge_r{number}", row_ptr, "int"))
        else:
            arrays.append(_c_array(_ctype(weight_kind), f"edge_w{number}", layer.weight_storage, weight_kind))
        arrays.append(_c_array("float", f"edge_b{number}", layer.bias, "float"))
        if integer:
            arrays.append(_c_array("float", f"edge_m{number}", layer.multiplier, "float"))
        activation = "ReLU" if layer.relu else "linear"
        storage = "CSR sparse" if layer.sparse else "dense"
        body.append(f"    /* layer {number}: {outputs} x {inputs}, {activation}, {storage} */")
        body.append(f"    for (j = 0; j < {outputs}; j++) {{")
        accumulator = "int32_t acc = 0;" if integer else "float acc = 0.0f;"
        body.append(f"        {accumulator}")
        if integer:
            term = "(int32_t){w} * (int32_t)src[{col}]"
        else:
            term = "{w} * src[{col}]"
        if layer.sparse:
            pointer = _reader("uint16" if layer.csr()[2].size <= 0xFFFF else "uint32")
            column = _reader("uint8" if inputs <= 256 else "uint16")
            body.append(f"        uint32_t k, end = {pointer.format(f'&edge_r{number}[j + 1]')};")
            body.append(f"        for (k = {pointer.format(f'&edge_r{number}[j]')}; k < end; k++) {{")
            body.append("            acc += " + term.format(w=read.format(f"&edge_w{number}[k]"),
                                                       col=column.format(f"&edge_c{number}[k]")) + ";")
            body.append("        }")
        else:
            body.append(f"        const {_ctype(weight_kind)} *row = edge_w{number} + (uint32_t)j * {inputs}u;")
            body.append(f"        for (i = 0; i < {inputs}; i++) {{")
            body.append("            acc += " + term.format(w=read.format("&row[i]"), col="i") + ";")
            body.append("        }")
        if integer:
            body.append(f"        {{ float v = (float)acc * EDGE_RD_F32(&edge_m{number}[j]) + EDGE_RD_F32(&edge_b{number}[j]);")
            if layer.relu:
                body.append("          if (v < 0.0f) v = 0.0f;")
            if index == last:
                body.append("          result[j] = v; }")
            else:
                scale = model.compiled[index + 1].input_inverse_scale
                body.append(f"          dst[j] = edge_q8(v * {_c_float(scale)}); }}")
        else:
            body.append(f"        acc += EDGE_RD_F32(&edge_b{number}[j]);")
            if layer.relu:
                body.append("        if (acc < 0.0f) acc = 0.0f;")
            body.append("        dst[j] = acc;")
        body.append("    }")
        if not (integer and index == last):
            body.append("    swap = src; src = dst; dst = swap;")
    final = "result[j]" if integer else "src[j]"
    body.append("    for (j = 0; j < EDGE_N_OUTPUTS; j++) {")
    body.append(f"        output[j] = {final} * EDGE_RD_F32(&edge_y_scale[j]) + EDGE_RD_F32(&edge_y_mean[j]);")
    body.append("    }")
    defines = f"#define EDGE_MAX_WIDTH {max(widths)}\n"
    return defines + "".join(arrays), "\n".join(body)


def _tree_c(model: EdgeTreeModel) -> tuple[str, str]:
    nodes = int(model.node_feature.size)
    values = int(model.value_storage.size)
    index_kind = "uint16" if max(nodes, values) <= 0xFFFF else "uint32"
    threshold_kind = {"float32": "float", "float16": "half", "integer": "int16"}[model.precision]
    value_kind = threshold_kind
    integer = model.precision == "integer"
    arrays = [
        f"#define EDGE_N_TREES {len(model.trees)}\n",
        _c_array("int16_t", "edge_node_feature", model.node_feature, "int"),
        _c_array(_ctype(threshold_kind), "edge_node_threshold", model.threshold_storage, threshold_kind),
        _c_array(_ctype(index_kind), "edge_node_left", model.node_left, "int"),
        _c_array(_ctype(index_kind), "edge_node_right", model.node_right, "int"),
        _c_array(_ctype(index_kind), "edge_tree_root", model.tree_root, "int"),
        _c_array("int16_t", "edge_tree_target", model.tree_target, "int"),
        _c_array(_ctype(value_kind), "edge_leaf_value", model.value_storage, value_kind),
        _c_array("float", "edge_base", model.base32, "float"),
    ]
    read_index = _reader(index_kind)
    read_threshold = _reader(threshold_kind)
    read_value = _reader(value_kind)
    index_type = _ctype(index_kind)
    body = []
    body.append("    float z;")
    body.append("    int16_t zq[EDGE_N_INPUTS];" if integer else "    float zs[EDGE_N_INPUTS];")
    body.append("    int32_t acc[EDGE_N_OUTPUTS];" if integer else "    float acc[EDGE_N_OUTPUTS];")
    body.append("    uint16_t i, t;")
    body.append("    for (i = 0; i < EDGE_N_INPUTS; i++) {")
    body.append("        z = (input[i] - EDGE_RD_F32(&edge_x_mean[i])) * EDGE_RD_F32(&edge_x_inv_scale[i]);")
    body.append(f"        zq[i] = edge_q16(z * {_c_float(TREE_FIXED_POINT)});" if integer else "        zs[i] = z;")
    body.append("    }")
    body.append("    for (i = 0; i < EDGE_N_OUTPUTS; i++) acc[i] = 0;")
    body.append("    for (t = 0; t < EDGE_N_TREES; t++) {")
    body.append(f"        {index_type} n = {read_index.format('&edge_tree_root[t]')};")
    body.append("        int16_t f;")
    body.append("        int16_t target;")
    body.append(f"        {index_type} offset;")
    body.append("        while ((f = EDGE_RD_I16(&edge_node_feature[n])) >= 0) {")
    data = "zq" if integer else "zs"
    body.append(f"            if ({data}[f] <= {read_threshold.format('&edge_node_threshold[n]')}) "
                f"n = {read_index.format('&edge_node_left[n]')};")
    body.append(f"            else n = {read_index.format('&edge_node_right[n]')};")
    body.append("        }")
    body.append(f"        offset = {read_index.format('&edge_node_left[n]')};")
    body.append("        target = EDGE_RD_I16(&edge_tree_target[t]);")
    body.append("        if (target < 0) {")
    body.append(f"            for (i = 0; i < EDGE_N_OUTPUTS; i++) acc[i] += {read_value.format('&edge_leaf_value[offset + i]')};")
    body.append("        } else {")
    body.append(f"            acc[target] += {read_value.format('&edge_leaf_value[offset]')};")
    body.append("        }")
    body.append("    }")
    body.append("    for (i = 0; i < EDGE_N_OUTPUTS; i++) {")
    if integer:
        body.append(f"        float r = (float)acc[i] * {_c_float(model.value_scale)} + EDGE_RD_F32(&edge_base[i]);")
    else:
        body.append("        float r = acc[i] + EDGE_RD_F32(&edge_base[i]);")
    body.append("        output[i] = r * EDGE_RD_F32(&edge_y_scale[i]) + EDGE_RD_F32(&edge_y_mean[i]);")
    body.append("    }")
    return "".join(arrays), "\n".join(body)


def c_header(model: EdgeModel, x_scaler: Float32Standardizer, y_scaler: Float32Standardizer,
             feature_names: Sequence[str], target_names: Sequence[str], *, label: str,
             device: DeviceProfile | None = None) -> str:
    footprint = model.footprint()
    lines = [
        "/*",
        f" * edge_model.h — {label}",
        f" * Generated by Regression Models on {datetime.now().isoformat(timespec='seconds')}"
        + (f" for {device.name}." if device else "."),
        " *",
        " * Usage:",
        " *     float input[EDGE_N_INPUTS] = { ... raw values, in the order below ... };",
        " *     float output[EDGE_N_OUTPUTS];",
        " *     edge_predict(input, output);",
        " *",
        " * Inputs (raw units, this order):",
    ]
    lines += [f" *   [{index}] {_comment(name)}" for index, name in enumerate(feature_names)]
    lines.append(" * Outputs:")
    lines += [f" *   [{index}] {_comment(name)}" for index, name in enumerate(target_names)]
    lines += [
        " *",
        f" * Precision {model.precision_label}; {footprint.parameters:,} parameters; "
        f"{footprint.flash_bytes:,} B of flash; {footprint.ram_bytes:,} B of working RAM; "
        f"{footprint.operations:,} {footprint.operation_kind}s per prediction.",
        " * Weights are const (PROGMEM on AVR), so they stay in flash.",
        " */",
        "#ifndef EDGE_MODEL_H",
        "#define EDGE_MODEL_H",
        "",
        _PREAMBLE,
        f"#define EDGE_N_INPUTS {model.n_inputs}",
        f"#define EDGE_N_OUTPUTS {model.n_outputs}",
        "",
    ]
    if isinstance(model, EdgeDenseModel):
        arrays, body = _dense_c(model)
        helpers = (_HALF if model.precision == "float16" else "") + (_ROUND if model.precision == "integer" else "")
    elif isinstance(model, EdgeTreeModel):
        arrays, body = _tree_c(model)
        helpers = (_HALF if model.precision == "float16" else "") + (
            _ROUND + _ROUND16 if model.precision == "integer" else "")
    else:  # pragma: no cover - only two families exist
        raise TypeError(type(model).__name__)
    lines += [_scaler_arrays(x_scaler, y_scaler), arrays, helpers]
    lines += [
        "/* Predict the outputs for one sample of raw inputs. */",
        "static void edge_predict(const float *input, float *output)",
        "{",
        body,
        "}",
        "",
        "#endif /* EDGE_MODEL_H */",
        "",
    ]
    return _ascii_typography("\n".join(lines))


def _comment(text: str) -> str:
    return str(text).replace("*/", "* /")


_TYPOGRAPHY = {"—": "-", "–": "-", "·": "|", "×": "x", "−": "-", "µ": "u"}


def _ascii_typography(text: str) -> str:
    for source, target in _TYPOGRAPHY.items():
        text = text.replace(source, target)
    return text


def test_vectors_header(inputs: np.ndarray, expected: np.ndarray, tolerance: float) -> str:
    rows, n_in = inputs.shape
    n_out = expected.shape[1]
    return "\n".join([
        "/* edge_test_vectors.h - inputs and the outputs the PC computed for them. */",
        "#ifndef EDGE_TEST_VECTORS_H",
        "#define EDGE_TEST_VECTORS_H",
        "",
        f"#define EDGE_TEST_ROWS {rows}",
        f"#define EDGE_TEST_TOLERANCE {_c_float(tolerance)}",
        _c_array("float", "edge_test_input", inputs, "float", per_line=n_in, shape=f"[{rows}][{n_in}]"),
        _c_array("float", "edge_test_expected", expected, "float", per_line=n_out, shape=f"[{rows}][{n_out}]"),
        "#endif /* EDGE_TEST_VECTORS_H */",
        "",
    ])


_MAIN_C = """\
/* Desktop self-test: gcc -O2 -std=c99 -o edge_test main.c -lm && ./edge_test */
#include <math.h>
#include <stdio.h>

#include "edge_model.h"
#include "edge_test_vectors.h"

int main(void)
{
    float output[EDGE_N_OUTPUTS];
    float worst = 0.0f;
    int row, k;
    for (row = 0; row < EDGE_TEST_ROWS; row++) {
        edge_predict(edge_test_input[row], output);
        printf("row %d:", row);
        for (k = 0; k < EDGE_N_OUTPUTS; k++) {
            float difference = fabsf(output[k] - edge_test_expected[row][k]);
            if (difference > worst) worst = difference;
            printf(" %.6g", output[k]);
        }
        printf("\\n");
    }
    printf("max |difference| vs the PC benchmark: %g (tolerance %g)\\n", worst, EDGE_TEST_TOLERANCE);
    if (worst <= EDGE_TEST_TOLERANCE) {
        printf("self-test PASSED\\n");
        return 0;
    }
    printf("self-test FAILED\\n");
    return 1;
}
"""


def arduino_sketch(feature_names: Sequence[str], target_names: Sequence[str]) -> str:
    order = "\n".join(f"  //   input[{index}] = {_comment(name)}" for index, name in enumerate(feature_names))
    outputs = "\n".join(f"  //   output[{index}] = {_comment(name)}" for index, name in enumerate(target_names))
    return _ascii_typography(f"""\
// Edge model sketch: runs the self-test once, then predicts every second.
#include "edge_model.h"
#include "edge_test_vectors.h"

void setup() {{
  Serial.begin(115200);
  while (!Serial) {{ }}
  float input[EDGE_N_INPUTS];
  float output[EDGE_N_OUTPUTS];
  float worst = 0.0f;
  for (uint16_t row = 0; row < EDGE_TEST_ROWS; row++) {{
    for (uint16_t i = 0; i < EDGE_N_INPUTS; i++) input[i] = EDGE_RD_F32(&edge_test_input[row][i]);
    unsigned long started = micros();
    edge_predict(input, output);
    unsigned long elapsed = micros() - started;
    for (uint16_t k = 0; k < EDGE_N_OUTPUTS; k++) {{
      float difference = fabs(output[k] - EDGE_RD_F32(&edge_test_expected[row][k]));
      if (difference > worst) worst = difference;
    }}
    Serial.print(F("row "));
    Serial.print(row);
    Serial.print(F(": "));
    Serial.print(output[0], 6);
    Serial.print(F("  ("));
    Serial.print(elapsed);
    Serial.println(F(" us)"));
  }}
  Serial.print(F("max |difference| vs the PC benchmark: "));
  Serial.println(worst, 6);
  Serial.println(worst <= EDGE_TEST_TOLERANCE ? F("self-test PASSED") : F("self-test FAILED"));
}}

void loop() {{
  float input[EDGE_N_INPUTS] = {{0}};
  float output[EDGE_N_OUTPUTS];
  // Fill input[] with live readings, in raw units and in this order:
{order}
  edge_predict(input, output);
{outputs}
  Serial.println(output[0], 6);
  delay(1000);
}}
""")


# ------------------------------------------------------------- numpy runtime
_RUNTIME = '''\
#!/usr/bin/env python3
"""Numpy-only runtime for edge_model.npz (no PyTorch, no scikit-learn).

    python edge_predict.py input.csv [predictions.csv]   predict every row of a CSV
    python edge_predict.py --self-test                    compare with the PC benchmark

The CSV needs one column per model input (names as in edge_model.npz; extra
columns are ignored).  The arithmetic is the same float32 / int8 / int16
arithmetic the benchmark measured and the C header implements.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _round(values):
    v = np.asarray(values, dtype=np.float32)
    shifted = np.where(v >= 0, v + np.float32(0.5), v - np.float32(0.5)).astype(np.float32)
    return np.trunc(shifted).astype(np.int64)


def _q(values, inverse_scale, limit):
    scaled = (np.asarray(values, dtype=np.float32) * np.float32(inverse_scale)).astype(np.float32)
    return np.clip(_round(scaled), -limit, limit)


class EdgeModel:
    def __init__(self, path=HERE / "edge_model.npz"):
        data = np.load(path, allow_pickle=False)
        self.arrays = {key: data[key] for key in data.files}
        self.meta = json.loads(str(self.arrays.pop("meta")))
        self.feature_names = self.meta["feature_names"]
        self.target_names = self.meta["target_names"]

    def predict(self, X):
        a = self.arrays
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        z = ((X - a["x_mean"]) * a["x_inv_scale"]).astype(np.float32)
        if "in_low" in a:  # clamp to the range the model was trained on
            z = np.minimum(np.maximum(z, a["in_low"]), a["in_high"])
        if self.meta["kind"] == "dense":
            out = self._dense(z)
        else:
            out = self._trees(z)
        return (out.astype(np.float32) * a["y_scale"] + a["y_mean"]).astype(np.float32)

    def _dense(self, z):
        a, meta = self.arrays, self.meta
        layers = meta["layers"]
        if meta["precision"] != "integer":
            current = z
            for index, relu in enumerate(layers):
                weight = a[f"w{index}"].astype(np.float32)
                current = (current @ weight.T + a[f"b{index}"]).astype(np.float32)
                if relu:
                    current = np.maximum(current, np.float32(0.0))
            return current
        quantized = _q(z, a["inv0"], 127)
        for index, relu in enumerate(layers):
            accumulator = quantized @ a[f"w{index}"].astype(np.int64).T
            value = (accumulator.astype(np.float32) * a[f"m{index}"] + a[f"b{index}"]).astype(np.float32)
            if relu:
                value = np.maximum(value, np.float32(0.0))
            if index == len(layers) - 1:
                return value
            quantized = _q(value, a[f"inv{index + 1}"], 127)

    def _trees(self, z):
        a, meta = self.arrays, self.meta
        integer = meta["precision"] == "integer"
        if integer:
            data = _q(z, meta["fixed_point"], 32767)
            thresholds = a["node_threshold"].astype(np.int64)
            values = a["leaf_value"].astype(np.int64)
            accumulator = np.zeros((z.shape[0], len(self.target_names)), dtype=np.int64)
        else:
            data = z
            thresholds = a["node_threshold"].astype(np.float32)
            values = a["leaf_value"].astype(np.float32)
            accumulator = np.zeros((z.shape[0], len(self.target_names)), dtype=np.float32)
        feature, left, right = a["node_feature"], a["node_left"], a["node_right"]
        nodes = np.tile(a["tree_root"], (z.shape[0], 1))
        rows = np.arange(z.shape[0])[:, None]
        while True:
            f = feature[nodes]
            internal = f >= 0
            if not internal.any():
                break
            go_left = data[rows, np.where(internal, f, 0)] <= thresholds[nodes]
            nodes = np.where(internal, np.where(go_left, left[nodes], right[nodes]), nodes)
        offsets = left[nodes]
        for tree, target in enumerate(a["tree_target"]):
            offset = offsets[:, tree]
            if target < 0:
                for output in range(accumulator.shape[1]):
                    accumulator[:, output] = accumulator[:, output] + values[offset + output]
            else:
                accumulator[:, target] = accumulator[:, target] + values[offset]
        if integer:
            return (accumulator.astype(np.float32) * np.float32(meta["value_scale"]) + a["base"]).astype(np.float32)
        return (accumulator + a["base"]).astype(np.float32)


def _self_test(model):
    a = model.arrays
    predicted = model.predict(a["test_input"])
    worst = float(np.max(np.abs(predicted - a["test_expected"])))
    tolerance = float(model.meta["tolerance"])
    print(f"max |difference| vs the PC benchmark: {worst:.3g} (tolerance {tolerance:.3g})")
    return 0 if worst <= tolerance else 1


def main(argv):
    model = EdgeModel()
    if not argv or argv[0] == "--self-test":
        return _self_test(model)
    with open(argv[0], newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    missing = [name for name in model.feature_names if rows and name not in rows[0]]
    if missing:
        print("missing input columns: " + ", ".join(missing), file=sys.stderr)
        return 2
    X = np.asarray([[float(row[name]) for name in model.feature_names] for row in rows], dtype=np.float32)
    predictions = model.predict(X)
    out = open(argv[1], "w", newline="", encoding="utf-8") if len(argv) > 1 else sys.stdout
    writer = csv.writer(out)
    writer.writerow(model.target_names)
    for row in predictions:
        writer.writerow([f"{value:.7g}" for value in row])
    if out is not sys.stdout:
        out.close()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
'''


def _npz_arrays(model: EdgeModel, x_scaler: Float32Standardizer, y_scaler: Float32Standardizer,
                feature_names: Sequence[str], target_names: Sequence[str], tolerance: float,
                inputs: np.ndarray, expected: np.ndarray, label: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    arrays: dict[str, np.ndarray] = {
        "x_mean": x_scaler.mean32,
        "x_inv_scale": x_scaler.inverse_scale32,
        "y_mean": y_scaler.mean32,
        "y_scale": y_scaler.scale32,
        "test_input": inputs.astype(np.float32),
        "test_expected": expected.astype(np.float32),
    }
    meta: dict[str, Any] = {
        "label": label,
        "precision": model.precision,
        "feature_names": list(feature_names),
        "target_names": list(target_names),
        "tolerance": tolerance,
    }
    if isinstance(model, EdgeDenseModel):
        meta["kind"] = "dense"
        meta["layers"] = [bool(layer.relu) for layer in model.compiled]
        if model.input_range is not None:
            arrays["in_low"], arrays["in_high"] = (bound.astype(np.float32) for bound in model.input_range)
        for index, layer in enumerate(model.compiled):
            arrays[f"w{index}"] = layer.weight_storage
            arrays[f"b{index}"] = layer.bias
            if model.precision == "integer":
                arrays[f"m{index}"] = layer.multiplier
                arrays[f"inv{index}"] = np.asarray(layer.input_inverse_scale, dtype=np.float32)
    else:
        assert isinstance(model, EdgeTreeModel)
        meta["kind"] = "trees"
        meta["fixed_point"] = TREE_FIXED_POINT
        meta["value_scale"] = model.value_scale
        arrays.update({
            "node_feature": model.node_feature,
            "node_threshold": model.threshold_storage,
            "node_left": model.node_left,
            "node_right": model.node_right,
            "tree_root": model.tree_root,
            "tree_target": model.tree_target,
            "leaf_value": model.value_storage,
            "base": model.base32,
        })
    return arrays, meta


def _json_ready(arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {"meta": meta, "arrays": {}}
    for key, value in arrays.items():
        value = np.asarray(value)
        payload["arrays"][key] = {
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "data": value.astype(np.float32 if value.dtype == np.float16 else value.dtype).reshape(-1).tolist(),
        }
    return payload


def _safe_folder_name(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", text).strip("_") or "edge_model"


def expected_outputs(model: EdgeModel, x_scaler: Float32Standardizer, y_scaler: Float32Standardizer,
                     inputs: np.ndarray) -> np.ndarray:
    return y_scaler.inverse_transform(model.predict(x_scaler.transform(inputs)))


def export_package(
    model: EdgeModel,
    x_scaler: Float32Standardizer,
    y_scaler: Float32Standardizer,
    feature_names: Sequence[str],
    target_names: Sequence[str],
    *,
    label: str,
    device: DeviceProfile,
    folder: str | Path,
    test_inputs: np.ndarray,
    summary_lines: Sequence[str] = (),
    bundle_path: str | Path | None = None,
) -> ExportResult:
    """Write every format the device profile asks for into ``folder``."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    result = ExportResult(folder)
    inputs = np.asarray(test_inputs, dtype=np.float32)[:8]
    expected = expected_outputs(model, x_scaler, y_scaler, inputs).astype(np.float32)
    scale = np.maximum(np.abs(y_scaler.scale32.astype(float)), 1e-12)
    if model.precision == "integer":
        tolerance = float(0.02 * np.max(scale))
    else:
        tolerance = float(max(1e-4 * np.max(scale), 1e-4 * float(np.max(np.abs(expected))) if expected.size else 0.0))
    result.tolerance = tolerance

    def write(name: str, text: str) -> Path:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        # C sources with non-ASCII input names get a BOM so MSVC reads them as UTF-8.
        needs_bom = path.suffix in {".h", ".c", ".ino"} and not text.isascii()
        path.write_text(text, encoding="utf-8-sig" if needs_bom else "utf-8", newline="\n")
        result.files.append(path)
        return path

    header = c_header(model, x_scaler, y_scaler, feature_names, target_names, label=label, device=device)
    vectors = test_vectors_header(inputs, expected, tolerance)
    if "c" in device.formats or "arduino" in device.formats:
        write("c/edge_model.h", header)
        write("c/edge_test_vectors.h", vectors)
        write("c/main.c", _MAIN_C)
    if "arduino" in device.formats:
        sketch = "edge_model_sketch"
        write(f"arduino/{sketch}/{sketch}.ino", arduino_sketch(feature_names, target_names))
        write(f"arduino/{sketch}/edge_model.h", header)
        write(f"arduino/{sketch}/edge_test_vectors.h", vectors)
    arrays, meta = _npz_arrays(model, x_scaler, y_scaler, feature_names, target_names, tolerance,
                               inputs, expected, label)
    if "numpy" in device.formats:
        npz_path = folder / "python" / "edge_model.npz"
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(npz_path, meta=np.asarray(json.dumps(meta, ensure_ascii=False)), **arrays)
        result.files.append(npz_path)
        runtime = write("python/edge_predict.py", _RUNTIME)
        result.runtime_max_difference = _check_runtime(runtime, npz_path, inputs, expected)
        if result.runtime_max_difference > tolerance:
            result.notes.append(
                f"numpy runtime differs from the benchmark by {result.runtime_max_difference:.3g} (> {tolerance:.3g})"
            )
    if "json" in device.formats:
        write("edge_model.json", json.dumps(_json_ready(arrays, meta), ensure_ascii=False))
    if "bundle" in device.formats and bundle_path is not None and Path(bundle_path).is_file():
        for suffix in (".joblib", ".meta.json"):
            source = Path(bundle_path).with_suffix(suffix)
            if source.is_file():
                target = folder / "bundle" / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                result.files.append(target)
    write("README.md", _readme(model, device, label, feature_names, target_names, tolerance, summary_lines, result))
    return result


def _check_runtime(runtime: Path, npz_path: Path, inputs: np.ndarray, expected: np.ndarray) -> float:
    spec = importlib.util.spec_from_file_location("edge_predict_check", runtime)
    module = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    predicted = module.EdgeModel(npz_path).predict(inputs)
    return float(np.max(np.abs(predicted - expected))) if expected.size else 0.0


def _readme(model: EdgeModel, device: DeviceProfile, label: str, feature_names: Sequence[str],
            target_names: Sequence[str], tolerance: float, summary_lines: Sequence[str],
            result: ExportResult) -> str:
    footprint = model.footprint()
    latency = device.latency_us(footprint, model.precision)
    lines = [
        f"# Edge model for {device.name}",
        "",
        f"**Model:** {label}  ",
        f"**Target:** {device.name} — {device.processor}  ",
        f"**Generated:** {datetime.now().isoformat(timespec='seconds')}",
        "",
        "## Size and speed",
        "",
        "| Item | Value |",
        "| --- | --- |",
        f"| Parameters | {footprint.parameters:,} |",
        f"| Flash (weights and constants) | {footprint.flash_bytes:,} B |",
        f"| Working RAM | {footprint.ram_bytes:,} B |",
        f"| Work per prediction | {footprint.operations:,} {footprint.operation_kind}s |",
        f"| Estimated latency on this device | ~{latency:,.1f} µs (from operation counts, not measured) |",
        "",
    ]
    if summary_lines:
        lines += ["## Accuracy (cross-validated benchmark)", ""] + [f"- {line}" for line in summary_lines] + [""]
    lines += ["## Inputs, in this order (raw units)", "", "| # | Input |", "| --- | --- |"]
    lines += [f"| {index} | {name} |" for index, name in enumerate(feature_names)]
    lines += ["", "## Outputs", "", "| # | Output |", "| --- | --- |"]
    lines += [f"| {index} | {name} |" for index, name in enumerate(target_names)]
    lines += ["", "## Files", ""]
    if "c" in device.formats or "arduino" in device.formats:
        lines += [
            "- `c/edge_model.h` — header-only C99 library, no dependencies: "
            "`edge_predict(const float *input, float *output)`.",
            "- `c/edge_test_vectors.h`, `c/main.c` — desktop self-test: "
            "`gcc -O2 -std=c99 -o edge_test main.c -lm && ./edge_test`.",
        ]
    if "arduino" in device.formats:
        lines.append(
            "- `arduino/edge_model_sketch/` — open in the Arduino IDE, upload, and watch the Serial Monitor "
            "(115200 baud): it runs the self-test and prints the time per prediction."
        )
    if "numpy" in device.formats:
        lines.append(
            "- `python/edge_predict.py` + `edge_model.npz` — numpy-only runtime: "
            "`python edge_predict.py input.csv predictions.csv`, or `--self-test`."
        )
    if "json" in device.formats:
        lines.append("- `edge_model.json` — the same arrays (with dtype and shape) for a port to another language.")
    if any(path.parent.name == "bundle" for path in result.files):
        lines.append("- `bundle/` — the model as a .joblib bundle for this program's model library and inference tabs.")
    lines += ["", "## Notes for this device", ""] + [f"- {note}" for note in device.notes]
    lines += [
        "",
        "## Self-test",
        "",
        f"Every format checks itself against outputs computed on the PC; the allowed difference is {tolerance:.3g} "
        "in output units"
        + (" (two percent of the target's standard deviation, to cover one-step rounding differences "
           "of int8 requantization when a compiler fuses multiply-adds)." if model.precision == "integer" else "."),
    ]
    if result.runtime_max_difference is not None:
        lines.append(f"The numpy runtime was checked during export: max difference {result.runtime_max_difference:.3g}.")
    lines.append("")
    return "\n".join(lines)
