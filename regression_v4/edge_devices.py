"""Target devices for edge deployment: budgets, arithmetic costs and defaults.

A profile states how much flash and RAM a model may use on the device, what
its arithmetic costs (cycles per multiply-accumulate or per tree node, used
only for an order-of-magnitude latency estimate), which compression options
make sense there by default, and which export formats are written.

Budgets are deliberately conservative shares of the device, not the whole
chip: the application, the radio stack and the bootloader need the rest.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .edge_models import Footprint


@dataclass(frozen=True)
class DeviceProfile:
    key: str
    name: str
    processor: str
    clock_mhz: float
    has_fpu: bool
    flash_budget: int | None
    ram_budget: int | None
    mac_cycles: dict[str, float]
    node_cycles: dict[str, float]
    families: tuple[str, ...]
    precisions: tuple[str, ...]
    sparsities: tuple[float, ...]
    formats: tuple[str, ...]
    python_runtime: bool
    notes: tuple[str, ...]

    def fits(self, footprint: Footprint) -> bool:
        flash_ok = self.flash_budget is None or footprint.flash_bytes <= self.flash_budget
        ram_ok = self.ram_budget is None or footprint.ram_bytes <= self.ram_budget
        return flash_ok and ram_ok

    def budget_note(self, footprint: Footprint) -> str:
        problems = []
        if self.flash_budget is not None and footprint.flash_bytes > self.flash_budget:
            problems.append(f"flash {footprint.flash_bytes:,} B > {self.flash_budget:,} B")
        if self.ram_budget is not None and footprint.ram_bytes > self.ram_budget:
            problems.append(f"RAM {footprint.ram_bytes:,} B > {self.ram_budget:,} B")
        return "; ".join(problems)

    def latency_us(self, footprint: Footprint, precision: str) -> float:
        """Rough single-core estimate from operation counts (not a measurement)."""

        if footprint.operation_kind == "node":
            cycles = self.node_cycles.get(precision, self.node_cycles["float32"])
        else:
            cycles = self.mac_cycles.get(precision, self.mac_cycles["float32"])
        overhead = 10.0 * self.mac_cycles["float32"]  # standardization and call overhead
        return (footprint.operations * cycles + overhead) / self.clock_mhz

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "name": self.name,
            "processor": self.processor,
            "clock_mhz": self.clock_mhz,
            "has_fpu": self.has_fpu,
            "flash_budget_bytes": self.flash_budget,
            "ram_budget_bytes": self.ram_budget,
            "default_families": list(self.families),
            "default_precisions": list(self.precisions),
            "default_pruning": list(self.sparsities),
            "formats": list(self.formats),
            "runs_python": self.python_runtime,
            "notes": list(self.notes),
        }


DEVICES: dict[str, DeviceProfile] = {
    profile.key: profile
    for profile in (
        DeviceProfile(
            key="esp32",
            name="ESP32 / ESP32-S3",
            processor="Xtensa LX6/LX7, 240 MHz, single-precision FPU, 520 KB SRAM",
            clock_mhz=240.0,
            has_fpu=True,
            flash_budget=1_000_000,
            ram_budget=64_000,
            mac_cycles={"float32": 6.0, "float16": 20.0, "integer": 4.0},
            node_cycles={"float32": 12.0, "float16": 25.0, "integer": 10.0},
            families=("linear", "mlp_small", "mlp_medium", "tree_d6", "boosted"),
            precisions=("float32", "integer"),
            sparsities=(0.0, 0.5),
            formats=("c", "arduino", "json"),
            python_runtime=False,
            notes=(
                "Builds with the Arduino-ESP32 core or ESP-IDF; const arrays stay in flash (.rodata).",
                "Compile with -O2; keep the model call out of interrupt handlers.",
                "ESP32-S3 can accelerate int8 dot products further with Espressif's ESP-NN library.",
            ),
        ),
        DeviceProfile(
            key="cortex_m",
            name="Arm Cortex-M4F (STM32, nRF52, Arduino Nano 33 BLE)",
            processor="Cortex-M4F, ~64 MHz, single-precision FPU, 256 KB SRAM",
            clock_mhz=64.0,
            has_fpu=True,
            flash_budget=256_000,
            ram_budget=32_000,
            mac_cycles={"float32": 3.0, "float16": 15.0, "integer": 2.0},
            node_cycles={"float32": 8.0, "float16": 20.0, "integer": 8.0},
            families=("linear", "mlp_tiny", "mlp_small", "tree_d6", "boosted"),
            precisions=("float32", "integer"),
            sparsities=(0.0, 0.5, 0.75),
            formats=("c", "arduino", "json"),
            python_runtime=False,
            notes=(
                "Builds with Arduino (mbed / STM32duino cores), STM32CubeIDE, Zephyr or plain arm-none-eabi-gcc.",
                "Compile with -O2 -mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard.",
                "int8 layers map onto CMSIS-NN style SMLAD multiply-accumulates.",
            ),
        ),
        DeviceProfile(
            key="avr",
            name="Arduino Uno / AVR ATmega328P",
            processor="8-bit AVR, 16 MHz, no FPU, 32 KB flash, 2 KB SRAM",
            clock_mhz=16.0,
            has_fpu=False,
            flash_budget=16_000,
            ram_budget=512,
            mac_cycles={"float32": 180.0, "float16": 400.0, "integer": 12.0},
            node_cycles={"float32": 80.0, "float16": 200.0, "integer": 20.0},
            families=("linear", "mlp_tiny", "tree_d4"),
            precisions=("integer", "float32"),
            sparsities=(0.0, 0.5),
            formats=("c", "arduino"),
            python_runtime=False,
            notes=(
                "Weights are stored with PROGMEM and read with pgm_read_*, so they use flash, not the 2 KB of SRAM.",
                "There is no FPU: integer models are far faster than float32 here.",
                "Leave at least half of the SRAM for the sketch's own variables and stack.",
            ),
        ),
        DeviceProfile(
            key="raspberry_pi",
            name="Raspberry Pi 4 / 5 (Linux)",
            processor="Cortex-A72/A76, 1.5–2.4 GHz, NEON, 1–8 GB RAM",
            clock_mhz=1500.0,
            has_fpu=True,
            flash_budget=200_000_000,
            ram_budget=256_000_000,
            mac_cycles={"float32": 1.0, "float16": 2.0, "integer": 1.0},
            node_cycles={"float32": 6.0, "float16": 8.0, "integer": 6.0},
            families=("linear", "mlp_small", "mlp_medium", "boosted"),
            precisions=("float32", "float16"),
            sparsities=(0.0,),
            formats=("numpy", "c", "json", "bundle"),
            python_runtime=True,
            notes=(
                "The numpy runtime needs only `pip install numpy`; no PyTorch or scikit-learn.",
                "For lowest latency compile the C version: gcc -O3 -mcpu=native -o edge_test main.c -lm.",
                "The original model also runs here with the full Python stack, at much higher cost.",
            ),
        ),
        DeviceProfile(
            key="phone",
            name="Phone (Android / iOS)",
            processor="ARMv8 big core, ~2.4 GHz",
            clock_mhz=2400.0,
            has_fpu=True,
            flash_budget=20_000_000,
            ram_budget=50_000_000,
            mac_cycles={"float32": 0.6, "float16": 1.0, "integer": 0.5},
            node_cycles={"float32": 4.0, "float16": 5.0, "integer": 4.0},
            families=("linear", "mlp_small", "mlp_medium", "boosted"),
            precisions=("float32", "float16", "integer"),
            sparsities=(0.0,),
            formats=("c", "json"),
            python_runtime=False,
            notes=(
                "Android: add edge_model.h to the NDK/CMake target and call edge_predict through JNI.",
                "iOS: add edge_model.h to the Xcode target and expose it through the bridging header.",
                "edge_model.json carries the same weights for a pure Kotlin/Swift/JavaScript port.",
            ),
        ),
        DeviceProfile(
            key="pc",
            name="PC (Windows / Linux / macOS)",
            processor="x86-64 / Apple silicon, ~3.5 GHz",
            clock_mhz=3500.0,
            has_fpu=True,
            flash_budget=None,
            ram_budget=None,
            mac_cycles={"float32": 0.4, "float16": 0.8, "integer": 0.4},
            node_cycles={"float32": 3.0, "float16": 4.0, "integer": 3.0},
            families=("linear", "mlp_medium", "boosted"),
            precisions=("float32", "float16"),
            sparsities=(0.0,),
            formats=("numpy", "c", "json", "bundle"),
            python_runtime=True,
            notes=(
                "The saved .joblib bundle runs in this program's model library and inference tabs.",
                "edge_predict.py runs anywhere numpy does; the C header builds with gcc, clang or MSVC.",
            ),
        ),
    )
}


def device(key: str) -> DeviceProfile:
    try:
        return DEVICES[key]
    except KeyError as error:
        raise ValueError(f"Unknown device {key!r}; choose from {', '.join(DEVICES)}") from error
