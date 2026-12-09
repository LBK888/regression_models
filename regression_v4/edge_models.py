"""Small deployable models: distillation, pruning, quantization and footprint.

Every edge model works in a standardized space: inputs and targets are
z-scored with the statistics of the rows it was built from, and those
statistics travel with the exported model.  ``predict`` reproduces the
deployed arithmetic rather than an idealized version of it:

* a float16 model is evaluated with its weights rounded to half precision,
* an int8 network quantizes its input and every hidden activation to int8,
  accumulates in int32 and requantizes in float32,
* an integer tree compares 16-bit fixed-point inputs with 16-bit thresholds
  and sums 16-bit leaf values,

using the same float32 operations and the same half-away-from-zero rounding
as the generated C code.  What the edge benchmark measures is therefore what
the exported file computes.

Two families exist.  :class:`EdgeDenseModel` covers linear models and ReLU
multilayer perceptrons (optionally with pruned, sparse weight matrices);
:class:`EdgeTreeModel` covers single trees, random/extra forests and boosted
trees.  Both report a :class:`Footprint` computed from the exact storage the
C exporter emits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Sequence

import numpy as np


PRECISIONS = ("float32", "float16", "integer")
"""Weight/arithmetic precisions; "integer" is int8 for networks, int16 for trees."""

INT8_MAX = 127
INT16_MAX = 32767
TREE_FIXED_POINT = 256.0
"""Integer trees compare round(z * 256) with round(threshold * 256): 1/256 of a standard deviation."""


# ----------------------------------------------------------------- helpers
def round_half_away(values: np.ndarray) -> np.ndarray:
    """``(int)(v >= 0 ? v + 0.5f : v - 0.5f)`` evaluated in float32, as in the C code."""

    v = np.asarray(values, dtype=np.float32)
    shifted = np.where(v >= 0, v + np.float32(0.5), v - np.float32(0.5)).astype(np.float32)
    return np.trunc(shifted).astype(np.int64)


def quantize_int8(values: np.ndarray, inverse_scale: np.ndarray | float) -> np.ndarray:
    scaled = (np.asarray(values, dtype=np.float32) * np.float32(inverse_scale)).astype(np.float32)
    return np.clip(round_half_away(scaled), -INT8_MAX, INT8_MAX)


def _index_bytes(count: int) -> int:
    return 2 if count <= 0xFFFF else 4


@dataclass(frozen=True)
class Footprint:
    """Storage and work of one exported model (one prediction)."""

    parameters: int
    flash_bytes: int
    ram_bytes: int
    operations: int
    operation_kind: str  # "MAC" for networks, "node" for trees

    def to_dict(self) -> dict[str, Any]:
        return {
            "parameters": self.parameters,
            "flash_bytes": self.flash_bytes,
            "ram_bytes": self.ram_bytes,
            "operations": self.operations,
            "operation_kind": self.operation_kind,
        }


# ----------------------------------------------------------------- dense
@dataclass
class DenseLayer:
    """``y = W x + b`` with an optional ReLU.  ``weight`` is (outputs, inputs)."""

    weight: np.ndarray
    bias: np.ndarray
    relu: bool

    def copy(self) -> "DenseLayer":
        return DenseLayer(self.weight.copy(), self.bias.copy(), self.relu)

    @property
    def nonzero(self) -> int:
        return int(np.count_nonzero(self.weight))

    @property
    def sparsity(self) -> float:
        return 1.0 - self.nonzero / max(1, self.weight.size)


@dataclass
class CompiledDenseLayer:
    """One layer exactly as it is stored and evaluated on the device."""

    weight: np.ndarray            # float32 (float32/float16 models) or int8 values
    weight_storage: np.ndarray    # what is written: float32, float16 or int8
    bias: np.ndarray              # float32
    relu: bool
    sparse: bool                  # stored as CSR
    multiplier: np.ndarray | None = None      # int8: s_in * s_w[j]
    input_inverse_scale: float | None = None  # int8: 1 / s_in

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.weight.shape)  # type: ignore[return-value]

    def csr(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rows, cols = np.nonzero(self.weight_storage)
        row_ptr = np.zeros(self.weight.shape[0] + 1, dtype=np.int64)
        np.add.at(row_ptr, rows + 1, 1)
        row_ptr = np.cumsum(row_ptr)
        return row_ptr, cols.astype(np.int64), self.weight_storage[rows, cols]

    def storage_bytes(self, weight_bytes: int) -> tuple[int, bool]:
        outputs, inputs = self.weight.shape
        dense = outputs * inputs * weight_bytes
        nnz = int(np.count_nonzero(self.weight_storage))
        csr = nnz * weight_bytes + nnz * (1 if inputs <= 256 else 2) + (outputs + 1) * _index_bytes(nnz)
        return (csr, True) if csr < dense else (dense, False)


class EdgeModel:
    """Common interface: predict in standardized space, footprint, description."""

    family: str = ""
    precision: str = "float32"
    n_inputs: int = 0
    n_outputs: int = 0

    def predict(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def footprint(self) -> Footprint:  # pragma: no cover - interface
        raise NotImplementedError

    def with_precision(self, precision: str, calibration: np.ndarray) -> "EdgeModel":  # pragma: no cover
        raise NotImplementedError

    @property
    def precision_label(self) -> str:
        return self.precision


class EdgeDenseModel(EdgeModel):
    """Linear model or ReLU MLP, float32 / float16 / int8, dense or CSR-sparse.

    ``input_range`` (low, high), in standardized units, clamps every input
    before the first layer.  Distilled networks use it: they only learned the
    teacher inside the region the transfer set covers, and a ReLU network
    keeps its steepest local slope outside it, while clamped it stays flat
    there, as trees do.
    """

    def __init__(self, layers: Sequence[DenseLayer], *, family: str, precision: str = "float32",
                 calibration: np.ndarray | None = None,
                 input_range: tuple[np.ndarray, np.ndarray] | None = None) -> None:
        if not layers:
            raise ValueError("A dense model needs at least one layer")
        if precision not in PRECISIONS:
            raise ValueError(f"Unknown precision {precision!r}")
        if precision == "integer" and calibration is None:
            raise ValueError("int8 quantization needs calibration inputs")
        self.layers = [layer.copy() for layer in layers]
        self.family = family
        self.precision = precision
        self.n_inputs = int(self.layers[0].weight.shape[1])
        self.n_outputs = int(self.layers[-1].weight.shape[0])
        if input_range is None:
            self.input_low = self.input_high = None
        else:
            low, high = (np.asarray(bound, dtype=np.float32).reshape(-1) for bound in input_range)
            if low.size != self.n_inputs or high.size != self.n_inputs or np.any(low > high):
                raise ValueError("input_range needs one (low <= high) pair per input")
            self.input_low, self.input_high = low, high
        self.compiled = self._compile(calibration)

    # ------------------------------------------------------------ building
    def with_precision(self, precision: str, calibration: np.ndarray) -> "EdgeDenseModel":
        return EdgeDenseModel(self.layers, family=self.family, precision=precision, calibration=calibration,
                              input_range=self.input_range)

    @property
    def input_range(self) -> tuple[np.ndarray, np.ndarray] | None:
        if self.input_low is None or self.input_high is None:
            return None
        return self.input_low, self.input_high

    def clamp(self, X: np.ndarray) -> np.ndarray:
        """Inputs (float32) clamped to ``input_range`` when the model has one."""

        data = np.asarray(X, dtype=np.float32)
        if self.input_low is None:
            return data
        return np.minimum(np.maximum(data, self.input_low), self.input_high)

    @property
    def precision_label(self) -> str:
        return "int8" if self.precision == "integer" else self.precision

    @property
    def hidden_sizes(self) -> tuple[int, ...]:
        return tuple(int(layer.weight.shape[0]) for layer in self.layers[:-1])

    @property
    def sparsity(self) -> float:
        total = sum(layer.weight.size for layer in self.layers)
        nonzero = sum(layer.nonzero for layer in self.layers)
        return 1.0 - nonzero / max(1, total)

    def float_forward(self, X: np.ndarray, *, upto: int | None = None) -> list[np.ndarray]:
        """Float64 activations after each layer (used for calibration)."""

        activations = []
        current = np.asarray(X, dtype=float)
        if self.input_low is not None:
            current = np.clip(current, self.input_low, self.input_high)
        for layer in self.layers[: upto if upto is not None else len(self.layers)]:
            current = current @ layer.weight.T + layer.bias
            if layer.relu:
                current = np.maximum(current, 0.0)
            activations.append(current)
        return activations

    def _compile(self, calibration: np.ndarray | None) -> list[CompiledDenseLayer]:
        compiled: list[CompiledDenseLayer] = []
        if self.precision in {"float32", "float16"}:
            dtype = np.float32 if self.precision == "float32" else np.float16
            for layer in self.layers:
                storage = layer.weight.astype(dtype)
                weight = storage.astype(np.float32)
                item = CompiledDenseLayer(weight, storage, layer.bias.astype(np.float32), layer.relu, False)
                item.sparse = item.storage_bytes(np.dtype(dtype).itemsize)[1]
                compiled.append(item)
            return compiled

        # int8: per-output-row symmetric weights, per-tensor symmetric activations.
        calibration = np.asarray(calibration, dtype=float)
        if self.input_low is not None:
            calibration = np.clip(calibration, self.input_low, self.input_high)
        inputs = [calibration, *self.float_forward(calibration)[:-1]]
        for layer, layer_input in zip(self.layers, inputs):
            peak = float(np.max(np.abs(layer_input))) if layer_input.size else 0.0
            input_scale = peak / INT8_MAX if peak > 0 else 1.0
            row_peak = np.max(np.abs(layer.weight), axis=1)
            weight_scale = np.where(row_peak > 0, row_peak / INT8_MAX, 1.0)
            quantized = np.clip(np.round(layer.weight / weight_scale[:, None]), -INT8_MAX, INT8_MAX).astype(np.int8)
            quantized[layer.weight == 0] = 0  # keep pruned weights exactly zero
            item = CompiledDenseLayer(
                quantized.astype(np.float32),
                quantized,
                layer.bias.astype(np.float32),
                layer.relu,
                False,
                multiplier=(np.float32(input_scale) * weight_scale.astype(np.float32)).astype(np.float32),
                input_inverse_scale=float(np.float32(1.0 / input_scale)),
            )
            item.sparse = item.storage_bytes(1)[1]
            compiled.append(item)
        return compiled

    # ---------------------------------------------------------- inference
    def predict(self, X: np.ndarray) -> np.ndarray:
        current = np.asarray(X, dtype=np.float32)
        if current.ndim == 1:
            current = current.reshape(1, -1)
        current = self.clamp(current)
        last = len(self.compiled) - 1
        if self.precision != "integer":
            for index, layer in enumerate(self.compiled):
                current = (current @ layer.weight.T + layer.bias).astype(np.float32)
                if layer.relu:
                    current = np.maximum(current, np.float32(0.0))
            return current.astype(float)
        quantized = quantize_int8(current, self.compiled[0].input_inverse_scale)
        output = np.zeros((current.shape[0], self.n_outputs), dtype=np.float32)
        for index, layer in enumerate(self.compiled):
            accumulator = quantized @ layer.weight_storage.astype(np.int64).T
            value = (accumulator.astype(np.float32) * layer.multiplier + layer.bias).astype(np.float32)
            if layer.relu:
                value = np.maximum(value, np.float32(0.0))
            if index == last:
                output = value
            else:
                quantized = quantize_int8(value, self.compiled[index + 1].input_inverse_scale)
        return output.astype(float)

    # ---------------------------------------------------------- footprint
    @property
    def weight_bytes(self) -> int:
        return {"float32": 4, "float16": 2, "integer": 1}[self.precision]

    def footprint(self) -> Footprint:
        flash = 4 * (2 * self.n_inputs + 2 * self.n_outputs)  # standardization constants
        if self.input_low is not None:
            flash += 4 * 2 * self.n_inputs  # clamp bounds
        parameters = 0
        operations = 0
        for layer in self.compiled:
            storage, _sparse = layer.storage_bytes(self.weight_bytes)
            flash += storage + 4 * layer.bias.size
            if self.precision == "integer":
                flash += 4 * layer.bias.size + 4  # multipliers + inverse input scale
            nnz = int(np.count_nonzero(layer.weight_storage))
            parameters += nnz + layer.bias.size
            operations += nnz
        widths = [self.n_inputs, *self.hidden_sizes, self.n_outputs]
        widest = max(widths)
        if self.precision == "integer":
            ram = 2 * widest + 4 * self.n_outputs
        else:
            ram = 2 * widest * 4
        return Footprint(parameters, flash, ram, operations, "MAC")

    def describe(self) -> str:
        if self.family == "linear" or not self.hidden_sizes:
            shape = "linear"
        else:
            shape = "MLP " + "-".join(str(size) for size in self.hidden_sizes)
        text = f"{shape} · {self.precision_label}"
        if self.sparsity > 0.005 and shape != "linear":
            text += f" · {self.sparsity * 100:.0f}% pruned"
        return text


# ----------------------------------------------------------------- trees
@dataclass
class TreeArrays:
    """One regression tree in node-array form (sklearn's layout).

    ``value`` holds one row per node; only leaf rows are exported.  ``target``
    is -1 when the tree predicts every output, or the index of the single
    output it contributes to (boosted trees are fitted per target).
    """

    feature: np.ndarray      # int, -1 for leaves
    threshold: np.ndarray    # float64, go left when x <= threshold
    left: np.ndarray
    right: np.ndarray
    value: np.ndarray        # (nodes, outputs_of_this_tree), already multiplied by the tree weight
    target: int = -1

    @property
    def leaves(self) -> np.ndarray:
        return np.where(self.feature < 0)[0]

    def depth(self) -> int:
        depth = np.zeros(self.feature.size, dtype=int)
        best = 0
        for node in range(self.feature.size):
            if self.feature[node] >= 0:
                for child in (self.left[node], self.right[node]):
                    depth[child] = depth[node] + 1
                    best = max(best, depth[child])
        return best


def tree_from_sklearn(estimator: Any, *, weight: float = 1.0, target: int = -1, output_index: int | None = None) -> TreeArrays:
    tree = estimator.tree_
    value = np.asarray(tree.value, dtype=float)[:, :, 0]  # (nodes, n_outputs)
    if output_index is not None:
        value = value[:, [output_index]]
    feature = np.asarray(tree.feature, dtype=int).copy()
    feature[np.asarray(tree.children_left) < 0] = -1
    return TreeArrays(
        feature=feature,
        threshold=np.asarray(tree.threshold, dtype=float).copy(),
        left=np.asarray(tree.children_left, dtype=int).copy(),
        right=np.asarray(tree.children_right, dtype=int).copy(),
        value=value * float(weight),
        target=int(target),
    )


class EdgeTreeModel(EdgeModel):
    """Sum of trees plus a base value, float32 / float16 / int16 fixed point."""

    def __init__(self, trees: Sequence[TreeArrays], base: np.ndarray, *, family: str,
                 n_inputs: int, precision: str = "float32") -> None:
        if precision not in PRECISIONS:
            raise ValueError(f"Unknown precision {precision!r}")
        self.trees = list(trees)
        self.base = np.asarray(base, dtype=float).reshape(-1)
        self.family = family
        self.precision = precision
        self.n_inputs = int(n_inputs)
        self.n_outputs = int(self.base.size)
        self._compile()

    def with_precision(self, precision: str, calibration: np.ndarray) -> "EdgeTreeModel":
        model = EdgeTreeModel(self.trees, self.base, family=self.family, n_inputs=self.n_inputs, precision=precision)
        model.mean_path = model._mean_path(calibration)
        return model

    @property
    def precision_label(self) -> str:
        return "int16" if self.precision == "integer" else self.precision

    @property
    def max_depth(self) -> int:
        return max((tree.depth() for tree in self.trees), default=0)

    def _compile(self) -> None:
        """Flatten every tree into the global node arrays the exporter writes."""

        features, thresholds, lefts, rights, roots, targets, leaf_values = [], [], [], [], [], [], []
        node_offset = 0
        value_offset = 0
        for tree in self.trees:
            roots.append(node_offset)
            targets.append(tree.target)
            width = tree.value.shape[1]
            leaf_offset: dict[int, int] = {}
            for leaf in tree.leaves:
                leaf_offset[int(leaf)] = value_offset
                leaf_values.extend(tree.value[leaf].tolist())
                value_offset += width
            for node in range(tree.feature.size):
                if tree.feature[node] >= 0:
                    features.append(int(tree.feature[node]))
                    thresholds.append(float(tree.threshold[node]))
                    lefts.append(int(tree.left[node]) + node_offset)
                    rights.append(int(tree.right[node]) + node_offset)
                else:
                    features.append(-1)
                    thresholds.append(0.0)
                    lefts.append(leaf_offset[node])
                    rights.append(0)
            node_offset += tree.feature.size
        self.node_feature = np.asarray(features, dtype=np.int16)
        self.node_left = np.asarray(lefts, dtype=np.int64)
        self.node_right = np.asarray(rights, dtype=np.int64)
        self.tree_root = np.asarray(roots, dtype=np.int64)
        self.tree_target = np.asarray(targets, dtype=np.int16)
        raw_thresholds = np.asarray(thresholds, dtype=float)
        raw_values = np.asarray(leaf_values, dtype=float)
        self.base32 = self.base.astype(np.float32)
        self.value_scale = 1.0
        if self.precision == "float32":
            self.threshold_storage = raw_thresholds.astype(np.float32)
            self.value_storage = raw_values.astype(np.float32)
        elif self.precision == "float16":
            self.threshold_storage = raw_thresholds.astype(np.float16)
            self.value_storage = raw_values.astype(np.float16)
        else:
            self.threshold_storage = np.clip(
                round_half_away(raw_thresholds * TREE_FIXED_POINT), -INT16_MAX, INT16_MAX
            ).astype(np.int16)
            peak = float(np.max(np.abs(raw_values))) if raw_values.size else 0.0
            self.value_scale = float(np.float32(peak / INT16_MAX)) if peak > 0 else 1.0
            self.value_storage = np.clip(
                np.round(raw_values / self.value_scale), -INT16_MAX, INT16_MAX
            ).astype(np.int16)
        self.mean_path = float(np.mean([tree.depth() for tree in self.trees])) if self.trees else 0.0

    def _leaf_nodes(self, X: np.ndarray) -> np.ndarray:
        """(samples, trees) global node index of the leaf each sample reaches."""

        if self.precision == "integer":
            data = np.clip(round_half_away(np.asarray(X, dtype=np.float32) * np.float32(TREE_FIXED_POINT)),
                           -INT16_MAX, INT16_MAX)
            thresholds = self.threshold_storage.astype(np.int64)
        else:
            data = np.asarray(X, dtype=np.float32)
            thresholds = self.threshold_storage.astype(np.float32)
        nodes = np.tile(self.tree_root, (data.shape[0], 1))
        rows = np.arange(data.shape[0])[:, None]
        while True:
            feature = self.node_feature[nodes]
            internal = feature >= 0
            if not internal.any():
                return nodes
            safe_feature = np.where(internal, feature, 0)
            go_left = data[rows, safe_feature] <= thresholds[nodes]
            child = np.where(go_left, self.node_left[nodes], self.node_right[nodes])
            nodes = np.where(internal, child, nodes)

    def predict(self, X: np.ndarray) -> np.ndarray:
        data = np.asarray(X, dtype=float)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        leaves = self._leaf_nodes(data)
        offsets = self.node_left[leaves]  # leaf value offsets
        if self.precision == "integer":
            accumulator = np.zeros((data.shape[0], self.n_outputs), dtype=np.int64)
            values = self.value_storage.astype(np.int64)
        else:
            accumulator = np.zeros((data.shape[0], self.n_outputs), dtype=np.float32)
            values = self.value_storage.astype(np.float32)
        for tree_index, target in enumerate(self.tree_target):
            offset = offsets[:, tree_index]
            if target < 0:
                for output in range(self.n_outputs):
                    accumulator[:, output] = accumulator[:, output] + values[offset + output]
            else:
                accumulator[:, target] = accumulator[:, target] + values[offset]
        if self.precision == "integer":
            result = (accumulator.astype(np.float32) * np.float32(self.value_scale) + self.base32).astype(np.float32)
        else:
            result = (accumulator + self.base32).astype(np.float32)
        return result.astype(float)

    def _mean_path(self, calibration: np.ndarray) -> float:
        """Average number of internal nodes visited per tree on calibration rows."""

        if calibration is None or len(calibration) == 0 or not self.trees:
            return self.mean_path
        sample = np.asarray(calibration, dtype=float)[:500]
        depth = np.zeros(self.node_feature.size, dtype=int)
        for root in self.tree_root:
            stack = [int(root)]
            while stack:
                node = stack.pop()
                if self.node_feature[node] >= 0:
                    for child in (self.node_left[node], self.node_right[node]):
                        depth[int(child)] = depth[node] + 1
                        stack.append(int(child))
        leaves = self._leaf_nodes(sample)
        return float(np.mean(depth[leaves]))

    def footprint(self) -> Footprint:
        nodes = int(self.node_feature.size)
        values = int(self.value_storage.size)
        index_bytes = _index_bytes(max(nodes, values))
        threshold_bytes = 4 if self.precision == "float32" else 2
        value_bytes = 4 if self.precision == "float32" else 2
        flash = (
            nodes * (2 + threshold_bytes + 2 * index_bytes)
            + len(self.trees) * (index_bytes + 2)
            + values * value_bytes
            + 4 * self.n_outputs  # base
            + 4 * (2 * self.n_inputs + 2 * self.n_outputs)  # standardization
            + (4 if self.precision == "integer" else 0)
        )
        internal = int(np.count_nonzero(self.node_feature >= 0))
        parameters = internal * 2 + values
        ram = 4 * self.n_inputs + 4 * self.n_outputs
        operations = int(round(self.mean_path * len(self.trees)))
        return Footprint(parameters, flash, ram, max(operations, len(self.trees)), "node")

    def describe(self) -> str:
        names = {"tree": "Decision tree", "forest": "Forest", "boosted": "Boosted trees"}
        name = names.get(self.family, self.family)
        if self.family == "tree":
            text = f"{name} d{self.max_depth}"
        elif self.family == "boosted":
            per_output = max(1, len(self.trees) // max(1, self.n_outputs))
            text = f"{name} {per_output}×d{self.max_depth}"
        else:
            text = f"{name} {len(self.trees)}×d{self.max_depth}"
        return f"{text} · {self.precision_label}"


# ------------------------------------------------------- transfer set
def transfer_set(Z: np.ndarray, size: int, rng: np.random.Generator, *, neighbours: int = 5,
                 jitter: float = 0.05, marginal_share: float = 0.3) -> np.ndarray:
    """Training rows plus synthetic rows on which the teacher is queried.

    Most synthetic inputs are convex combinations of a row and one of its
    nearest neighbours with small Gaussian jitter (in z units), in the spirit
    of MUNGE (Buciluǎ et al., 2006): they stay near the data manifold, where
    the teacher's answers mean something.  The rest (``marginal_share``) draw
    each input independently from its own observed values.  They cover the
    whole box the data spans, which held-out rows often fall into without
    lying near any training row; without them a distilled network matches the
    teacher on the manifold but not there.
    """

    data = np.asarray(Z, dtype=float)
    n = data.shape[0]
    extra = max(0, int(size) - n)
    if extra == 0 or n < 2:
        return data.copy()
    marginal = int(round(extra * min(max(marginal_share, 0.0), 1.0)))
    between = extra - marginal
    distances = ((data[:, None, :] - data[None, :, :]) ** 2).sum(axis=2) if n <= 3000 else None
    k = max(1, min(neighbours, n - 1))
    if distances is not None:
        np.fill_diagonal(distances, np.inf)
        neighbour_table = np.argsort(distances, axis=1)[:, :k]
    else:
        neighbour_table = rng.integers(0, n, size=(n, k))
    first = rng.integers(0, n, size=between)
    second = neighbour_table[first, rng.integers(0, k, size=between)]
    weight = rng.random(between)[:, None]
    synthetic = data[first] + weight * (data[second] - data[first])
    synthetic += rng.normal(0.0, jitter, size=synthetic.shape)
    columns = [data[rng.integers(0, n, size=marginal), column] for column in range(data.shape[1])]
    box = np.column_stack(columns) if marginal else np.empty((0, data.shape[1]))
    box += rng.normal(0.0, jitter, size=box.shape)
    return np.vstack([data, synthetic, box])


# --------------------------------------------------------------- students
STUDENT_FAMILIES: dict[str, dict[str, Any]] = {
    "linear": {"label": "Linear", "kind": "linear"},
    "mlp_tiny": {"label": "MLP 8", "kind": "mlp", "hidden": (8,)},
    "mlp_small": {"label": "MLP 16-8", "kind": "mlp", "hidden": (16, 8)},
    "mlp_medium": {"label": "MLP 32-16", "kind": "mlp", "hidden": (32, 16)},
    "tree_d4": {"label": "Decision tree d4", "kind": "tree", "depth": 4},
    "tree_d6": {"label": "Decision tree d6", "kind": "tree", "depth": 6},
    "boosted": {"label": "Boosted trees 30×d3", "kind": "boosted", "estimators": 30, "depth": 3},
}


def fit_linear_student(X: np.ndarray, Y: np.ndarray) -> EdgeDenseModel:
    from sklearn.linear_model import RidgeCV

    ridge = RidgeCV(alphas=np.logspace(-4, 2, 13)).fit(X, Y)
    weight = np.atleast_2d(np.asarray(ridge.coef_, dtype=float))
    bias = np.atleast_1d(np.asarray(ridge.intercept_, dtype=float))
    return EdgeDenseModel([DenseLayer(weight, bias, False)], family="linear")


def _torch_layers(layers: Sequence[DenseLayer]):
    import torch

    modules = []
    for layer in layers:
        linear = torch.nn.Linear(layer.weight.shape[1], layer.weight.shape[0])
        with torch.no_grad():
            linear.weight.copy_(torch.from_numpy(layer.weight.astype(np.float32)))
            linear.bias.copy_(torch.from_numpy(layer.bias.astype(np.float32)))
        modules.append(linear)
    return modules


def train_dense(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    hidden: Sequence[int] = (),
    initial: Sequence[DenseLayer] | None = None,
    masks: Sequence[np.ndarray] | None = None,
    seed: int = 0,
    epochs: int = 300,
    patience: int = 25,
    learning_rate: float = 3e-3,
    batch_size: int = 128,
    should_stop: Callable[[], bool] | None = None,
) -> list[DenseLayer]:
    """Fit (or fine-tune) a ReLU MLP on CPU with early stopping on 15 % of the rows.

    Students are tiny, so one CPU thread is fastest; more threads only add
    synchronization, which becomes severe when other processes load the CPU.
    """

    import torch

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        return _train_dense(X, Y, hidden=hidden, initial=initial, masks=masks, seed=seed, epochs=epochs,
                            patience=patience, learning_rate=learning_rate, batch_size=batch_size,
                            should_stop=should_stop)
    finally:
        torch.set_num_threads(threads)


def _train_dense(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    hidden: Sequence[int],
    initial: Sequence[DenseLayer] | None,
    masks: Sequence[np.ndarray] | None,
    seed: int,
    epochs: int,
    patience: int,
    learning_rate: float,
    batch_size: int,
    should_stop: Callable[[], bool] | None,
) -> list[DenseLayer]:
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if initial is None:
        sizes = [X.shape[1], *hidden, Y.shape[1]]
        modules = [torch.nn.Linear(sizes[i], sizes[i + 1]) for i in range(len(sizes) - 1)]
        relus = [True] * (len(modules) - 1) + [False]
    else:
        modules = _torch_layers(initial)
        relus = [layer.relu for layer in initial]
    mask_tensors = (
        [torch.from_numpy(np.asarray(mask, dtype=np.float32)) for mask in masks] if masks is not None else None
    )

    def forward(batch):
        current = batch
        for module, relu in zip(modules, relus):
            current = module(current)
            if relu:
                current = torch.relu(current)
        return current

    def apply_masks() -> None:
        if mask_tensors is None:
            return
        with torch.no_grad():
            for module, mask in zip(modules, mask_tensors):
                module.weight.mul_(mask)

    apply_masks()
    order = rng.permutation(X.shape[0])
    n_val = max(1, int(round(0.15 * X.shape[0]))) if X.shape[0] >= 20 else 0
    val_index, train_index = order[:n_val], order[n_val:]
    X_train = torch.from_numpy(np.asarray(X[train_index], dtype=np.float32))
    Y_train = torch.from_numpy(np.asarray(Y[train_index], dtype=np.float32))
    X_val = torch.from_numpy(np.asarray(X[val_index], dtype=np.float32)) if n_val else X_train
    Y_val = torch.from_numpy(np.asarray(Y[val_index], dtype=np.float32)) if n_val else Y_train
    parameters = [p for module in modules for p in module.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=learning_rate, weight_decay=1e-5)
    best_loss = math.inf
    best_state = [(m.weight.detach().clone(), m.bias.detach().clone()) for m in modules]
    waited = 0
    generator = torch.Generator().manual_seed(seed)
    size = X_train.shape[0]
    for _epoch in range(epochs):
        if should_stop is not None and should_stop():
            raise InterruptedError("cancelled")
        permutation = torch.randperm(size, generator=generator)
        for start in range(0, size, batch_size):
            index = permutation[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = torch.mean((forward(X_train[index]) - Y_train[index]) ** 2)
            loss.backward()
            optimizer.step()
            apply_masks()
        with torch.no_grad():
            validation = float(torch.mean((forward(X_val) - Y_val) ** 2))
        if validation < best_loss - 1e-7:
            best_loss = validation
            best_state = [(m.weight.detach().clone(), m.bias.detach().clone()) for m in modules]
            waited = 0
        else:
            waited += 1
            if waited >= patience:
                break
    layers = []
    for (weight, bias), relu in zip(best_state, relus):
        layers.append(DenseLayer(weight.numpy().astype(float), bias.numpy().astype(float), relu))
    if masks is not None:
        for layer, mask in zip(layers, masks):
            layer.weight = layer.weight * mask
    return layers


def magnitude_masks(layers: Sequence[DenseLayer], sparsity: float) -> list[np.ndarray]:
    """Per-layer unstructured magnitude pruning; every output keeps one weight."""

    masks = []
    for layer in layers:
        magnitude = np.abs(layer.weight)
        keep = max(layer.weight.shape[0], int(round(layer.weight.size * (1.0 - sparsity))))
        if keep >= layer.weight.size:
            masks.append(np.ones_like(layer.weight))
            continue
        threshold = np.sort(magnitude.ravel())[::-1][keep - 1]
        mask = (magnitude >= threshold).astype(float)
        # never disconnect a neuron completely
        empty = mask.sum(axis=1) == 0
        if empty.any():
            mask[empty, np.argmax(magnitude[empty], axis=1)] = 1.0
        masks.append(mask)
    return masks


def prune_dense(model: EdgeDenseModel, sparsity: float, X: np.ndarray, Y: np.ndarray, *, seed: int,
                should_stop: Callable[[], bool] | None = None) -> EdgeDenseModel:
    """Magnitude-prune to ``sparsity`` and fine-tune with the mask fixed."""

    masks = magnitude_masks(model.layers, sparsity)
    layers = train_dense(X, Y, initial=model.layers, masks=masks, seed=seed, epochs=120, patience=15,
                         learning_rate=1e-3, should_stop=should_stop)
    return EdgeDenseModel(layers, family=model.family, input_range=model.input_range)


def fit_tree_student(X: np.ndarray, Y: np.ndarray, depth: int, seed: int) -> EdgeTreeModel:
    from sklearn.tree import DecisionTreeRegressor

    estimator = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=5, random_state=seed).fit(X, Y)
    tree = tree_from_sklearn(estimator)
    return EdgeTreeModel([tree], np.zeros(Y.shape[1]), family="tree", n_inputs=X.shape[1])


def fit_boosted_student(X: np.ndarray, Y: np.ndarray, *, estimators: int, depth: int, seed: int,
                        learning_rate: float = 0.1) -> EdgeTreeModel:
    from sklearn.ensemble import GradientBoostingRegressor

    trees: list[TreeArrays] = []
    base = np.zeros(Y.shape[1])
    for output in range(Y.shape[1]):
        booster = GradientBoostingRegressor(
            n_estimators=estimators, max_depth=depth, learning_rate=learning_rate,
            subsample=1.0, random_state=seed,
        ).fit(X, Y[:, output])
        base[output] = float(np.ravel(booster.init_.predict(X[:1]))[0])
        for stage in booster.estimators_[:, 0]:
            trees.append(tree_from_sklearn(stage, weight=booster.learning_rate, target=output))
    return EdgeTreeModel(trees, base, family="boosted", n_inputs=X.shape[1])


# -------------------------------------------------- direct teacher conversion
@dataclass
class Affine:
    """``f(x) = offset + slope * x`` elementwise."""

    offset: np.ndarray
    slope: np.ndarray


def affine_of(function: Callable[[np.ndarray], np.ndarray], dim: int) -> Affine | None:
    """Recover an elementwise affine transform (scalers) and verify it."""

    try:
        zero = np.asarray(function(np.zeros((1, dim))), dtype=float).reshape(-1)
        one = np.asarray(function(np.ones((1, dim))), dtype=float).reshape(-1)
        slope = one - zero
        probe = np.random.default_rng(0).normal(size=(4, dim)) * 3.0
        expected = np.asarray(function(probe), dtype=float)
        if not np.allclose(expected, zero + slope * probe, rtol=1e-6, atol=1e-9):
            return None
        return Affine(zero, slope)
    except Exception:
        return None


class Float32Standardizer:
    """z = (x - mean) * (1/scale) in float32, exactly as the exported C code does it.

    Used as the x/y scaler of a saved edge bundle so that the model library and
    the inference tabs compute the same numbers as the device.
    """

    def __init__(self, mean: np.ndarray, scale: np.ndarray) -> None:
        scale = np.asarray(scale, dtype=float)
        scale = np.where(scale > 0, scale, 1.0)
        self.mean_ = np.asarray(mean, dtype=float)
        self.scale_ = scale
        self.mean32 = self.mean_.astype(np.float32)
        self.scale32 = scale.astype(np.float32)
        self.inverse_scale32 = (np.float32(1.0) / scale.astype(np.float32)).astype(np.float32)

    @classmethod
    def fit_to(cls, data: np.ndarray) -> "Float32Standardizer":
        values = np.asarray(data, dtype=float)
        return cls(values.mean(axis=0), values.std(axis=0))

    def transform(self, X: np.ndarray) -> np.ndarray:
        data = np.asarray(X, dtype=np.float32)
        return ((data - self.mean32) * self.inverse_scale32).astype(np.float32).astype(float)

    def inverse_transform(self, Z: np.ndarray) -> np.ndarray:
        data = np.asarray(Z, dtype=np.float32)
        return (data * self.scale32 + self.mean32).astype(np.float32).astype(float)

    def exact_transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_


@dataclass
class StudentSpace:
    """The z-space an edge model lives in: x = mean + scale * z, y likewise."""

    x_mean: np.ndarray
    x_scale: np.ndarray
    y_mean: np.ndarray
    y_scale: np.ndarray

    @classmethod
    def from_scalers(cls, x_scaler: Any, y_scaler: Any) -> "StudentSpace":
        return cls(
            np.asarray(x_scaler.mean_, dtype=float), np.asarray(x_scaler.scale_, dtype=float),
            np.asarray(y_scaler.mean_, dtype=float), np.asarray(y_scaler.scale_, dtype=float),
        )

    def raw_x(self, Z: np.ndarray) -> np.ndarray:
        return self.x_mean + self.x_scale * np.asarray(Z, dtype=float)

    def z_y(self, Y: np.ndarray) -> np.ndarray:
        return (np.asarray(Y, dtype=float) - self.y_mean) / self.y_scale

    def device_z(self, X_raw: np.ndarray) -> np.ndarray:
        """Inputs standardized the way the device does it (float32, like Float32Standardizer)."""

        return Float32Standardizer(self.x_mean, self.x_scale).transform(X_raw)


def _close(converted: np.ndarray, expected: np.ndarray, tolerance: float) -> bool:
    spread = max(1.0, float(np.max(np.abs(expected))) if expected.size else 1.0)
    return bool(np.max(np.abs(converted - expected)) <= tolerance * spread) if expected.size else False


def convert_affine_teacher(teacher_predict: Callable[[np.ndarray], np.ndarray], space: StudentSpace,
                           calibration: np.ndarray) -> EdgeDenseModel | None:
    """Exact linear model when the teacher is affine in its inputs (Ridge, PLS, ...)."""

    n = space.x_mean.size
    probes = np.vstack([np.zeros((1, n)), np.eye(n)])
    try:
        outputs = space.z_y(np.asarray(teacher_predict(space.raw_x(probes)), dtype=float).reshape(n + 1, -1))
    except Exception:
        return None
    bias = outputs[0]
    weight = (outputs[1:] - bias).T
    model = EdgeDenseModel([DenseLayer(weight, bias, False)], family="linear")
    sample = np.asarray(calibration, dtype=float)[:200]
    expected = space.z_y(np.asarray(teacher_predict(space.raw_x(sample)), dtype=float).reshape(len(sample), -1))
    return model if _close(model.layers[0].bias + sample @ weight.T, expected, 1e-6) else None


def _sequential_modules(module: Any) -> list[Any] | None:
    import torch

    if isinstance(module, torch.nn.Sequential):
        return list(module)
    children = list(module.children())
    if len(children) == 1 and isinstance(children[0], torch.nn.Sequential):
        return list(children[0])
    return None


def convert_torch_teacher(teacher: Any, space: StudentSpace, calibration: np.ndarray,
                          teacher_predict: Callable[[np.ndarray], np.ndarray]) -> EdgeDenseModel | None:
    """Fold a Linear/BatchNorm/ReLU/Dropout stack into dense layers in student z-space."""

    import torch

    network = getattr(teacher.model, "model_", None)
    if network is None:
        return None
    modules = _sequential_modules(network)
    if not modules:
        return None
    layers: list[DenseLayer] = []
    for module in modules:
        if isinstance(module, torch.nn.Linear):
            layers.append(DenseLayer(module.weight.detach().cpu().numpy().astype(float),
                                     module.bias.detach().cpu().numpy().astype(float), False))
        elif isinstance(module, torch.nn.BatchNorm1d):
            if not layers or layers[-1].relu:
                return None
            gamma = module.weight.detach().cpu().numpy().astype(float) if module.affine else 1.0
            beta = module.bias.detach().cpu().numpy().astype(float) if module.affine else 0.0
            mean = module.running_mean.detach().cpu().numpy().astype(float)
            var = module.running_var.detach().cpu().numpy().astype(float)
            factor = gamma / np.sqrt(var + module.eps)
            layers[-1].weight = layers[-1].weight * factor[:, None]
            layers[-1].bias = (layers[-1].bias - mean) * factor + beta
        elif isinstance(module, torch.nn.ReLU):
            if not layers or layers[-1].relu:
                return None
            layers[-1].relu = True
        elif isinstance(module, (torch.nn.Dropout, torch.nn.Identity)):
            continue
        else:
            return None
    if not layers or layers[-1].relu:
        return None
    x_affine = affine_of(teacher.x_scaler.transform, space.x_mean.size)
    y_affine = affine_of(teacher.y_scaler.inverse_transform, space.y_mean.size)
    if x_affine is None or y_affine is None:
        return None
    # teacher input x_t = a + b * x_raw, x_raw = m + s * z  ->  x_t = (a + b m) + (b s) z
    first = layers[0]
    in_slope = x_affine.slope * space.x_scale
    in_offset = x_affine.offset + x_affine.slope * space.x_mean
    first.bias = first.bias + first.weight @ in_offset
    first.weight = first.weight * in_slope[None, :]
    # y_raw = c + d * out, z_y = (y_raw - m_y) / s_y
    last = layers[-1]
    out_slope = y_affine.slope / space.y_scale
    out_offset = (y_affine.offset - space.y_mean) / space.y_scale
    last.weight = last.weight * out_slope[:, None]
    last.bias = last.bias * out_slope + out_offset
    model = EdgeDenseModel(layers, family="mlp")
    sample = np.asarray(calibration, dtype=float)[:300]
    expected = space.z_y(np.asarray(teacher_predict(space.raw_x(sample)), dtype=float).reshape(len(sample), -1))
    return model if _close(model.float_forward(sample)[-1], expected, 1e-3) else None


def _snap_thresholds(trees: Sequence[TreeArrays], teacher_thresholds: Sequence[np.ndarray],
                     teacher_z: np.ndarray, student_z: np.ndarray) -> None:
    """Make every split send the calibration rows the same way the teacher's split does.

    A mapped threshold can fall within one float32 step of a data value (sklearn
    puts thresholds midway between two training values, which may be adjacent
    floats), and then the device's float32 standardization may round that row
    to the other side.  The threshold is moved, at most to the nearest data
    value, so the decisions on the calibration rows match exactly.
    """

    order = [np.argsort(teacher_z[:, column], kind="stable") for column in range(teacher_z.shape[1])]
    sorted_teacher = [teacher_z[order[column], column] for column in range(teacher_z.shape[1])]
    prefix_max = [np.maximum.accumulate(student_z[order[column], column]) for column in range(teacher_z.shape[1])]
    suffix_min = [np.minimum.accumulate(student_z[order[column], column][::-1])[::-1]
                  for column in range(teacher_z.shape[1])]
    for tree, original in zip(trees, teacher_thresholds):
        for node in np.flatnonzero(tree.feature >= 0):
            column = int(tree.feature[node])
            left = int(np.searchsorted(sorted_teacher[column], original[node], side="right"))
            value = np.float32(tree.threshold[node])
            if left > 0:
                value = max(value, np.float32(prefix_max[column][left - 1]))
            if left < len(sorted_teacher[column]):
                lowest_right = np.float32(suffix_min[column][left])
                if value >= lowest_right:
                    value = np.nextafter(lowest_right, np.float32(-np.inf))
            tree.threshold[node] = float(value)


def convert_forest_teacher(teacher: Any, space: StudentSpace, calibration: np.ndarray,
                           teacher_predict: Callable[[np.ndarray], np.ndarray],
                           raw_rows: np.ndarray | None = None) -> EdgeTreeModel | None:
    """Random/Extra forest of sklearn trees, re-expressed in student z-space.

    ``raw_rows`` are the training rows in original units; together with the
    calibration rows they fix splits that sit within float32 rounding of a
    data value (see :func:`_snap_thresholds`).
    """

    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

    forest = teacher.model
    if not isinstance(forest, (RandomForestRegressor, ExtraTreesRegressor)):
        return None
    x_affine = affine_of(teacher.x_scaler.transform, space.x_mean.size)
    y_affine = affine_of(teacher.y_scaler.inverse_transform, space.y_mean.size)
    if x_affine is None or y_affine is None or np.any(x_affine.slope <= 0):
        return None
    count = len(forest.estimators_)
    trees, originals = [], []
    out_slope = y_affine.slope / space.y_scale
    out_offset = (y_affine.offset - space.y_mean) / space.y_scale
    for estimator in forest.estimators_:
        tree = tree_from_sklearn(estimator, weight=1.0 / count)
        originals.append(tree.threshold.copy())
        internal = tree.feature >= 0
        feature = np.where(internal, tree.feature, 0)
        # teacher compares a_f + b_f * x_raw <= t  <=>  z <= ((t - a_f)/b_f - m_f)/s_f
        raw = (tree.threshold - x_affine.offset[feature]) / x_affine.slope[feature]
        tree.threshold = np.where(internal, (raw - space.x_mean[feature]) / space.x_scale[feature], 0.0)
        tree.value = tree.value * out_slope[None, :]
        trees.append(tree)
    raw_calibration = space.raw_x(np.asarray(calibration, dtype=float))
    if raw_rows is not None:
        raw_calibration = np.vstack([np.asarray(raw_rows, dtype=float), raw_calibration])
    # sklearn trees compare float32 inputs, so the teacher's own z is rounded to float32
    teacher_z = np.asarray(teacher.x_scaler.transform(raw_calibration), dtype=np.float32).astype(float)
    _snap_thresholds(trees, originals, teacher_z, space.device_z(raw_calibration))
    model = EdgeTreeModel(trees, out_offset, family="forest", n_inputs=space.x_mean.size, precision="float32")
    check = raw_calibration[:600]
    expected = space.z_y(np.asarray(teacher_predict(check), dtype=float).reshape(len(check), -1))
    converted = model.predict(space.device_z(check))
    agree = np.mean(np.all(np.abs(converted - expected) <= 1e-3 * max(1.0, np.max(np.abs(expected))), axis=1))
    return model if agree >= 0.99 else None


def forest_subset(model: EdgeTreeModel, trees: int, max_depth: int | None = None) -> EdgeTreeModel:
    """Keep the first ``trees`` trees (re-weighted) and optionally cut them at ``max_depth``."""

    count = len(model.trees)
    keep = model.trees[: max(1, min(trees, count))]
    factor = count / len(keep)
    pruned = []
    for tree in keep:
        copy = TreeArrays(tree.feature.copy(), tree.threshold.copy(), tree.left.copy(), tree.right.copy(),
                          tree.value * factor, tree.target)
        if max_depth is not None:
            depth = np.zeros(copy.feature.size, dtype=int)
            for node in range(copy.feature.size):
                if copy.feature[node] >= 0:
                    depth[copy.left[node]] = depth[node] + 1
                    depth[copy.right[node]] = depth[node] + 1
            copy.feature[(depth >= max_depth) & (copy.feature >= 0)] = -1
            copy = _compact_tree(copy)
        pruned.append(copy)
    return EdgeTreeModel(pruned, model.base, family="forest", n_inputs=model.n_inputs, precision=model.precision)


def _compact_tree(tree: TreeArrays) -> TreeArrays:
    """Drop nodes no longer reachable after cutting the depth."""

    order: list[int] = []
    stack = [0]
    while stack:
        node = stack.pop()
        order.append(node)
        if tree.feature[node] >= 0:
            stack.append(int(tree.right[node]))
            stack.append(int(tree.left[node]))
    order.sort()
    remap = {old: new for new, old in enumerate(order)}
    keep = np.asarray(order)
    feature = tree.feature[keep]
    left = np.array([remap.get(int(tree.left[node]), -1) if tree.feature[node] >= 0 else -1 for node in keep])
    right = np.array([remap.get(int(tree.right[node]), -1) if tree.feature[node] >= 0 else -1 for node in keep])
    return TreeArrays(feature, tree.threshold[keep], left, right, tree.value[keep], tree.target)


@dataclass
class EdgeArtifacts:
    """What an exporter needs besides the model: the z-space and the names."""

    model: EdgeModel
    space: StudentSpace
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    label: str
    notes: list[str] = field(default_factory=list)
