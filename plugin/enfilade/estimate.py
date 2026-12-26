"""Predict memory, graph size and run time for a grid, from measured rates.

The grid is built for real, so the cell count is exact. See USAGE.md for the
model behind the other numbers.
"""
import math
import shutil
import subprocess
import sys
import tempfile

from .pipeline import EXACT_CELL_LIMIT

# Measured on a 4 x 4 km section of central Singapore and on the whole island (2026-10-17).
# Visible fraction of the radius disc (neighbours / π(r/s)²): 0.41 dense core,
# 0.58–0.66 whole island, 0.51 Valdivia at 400 m.
VISIBLE_FRACTION = (0.40, 0.66)
GRAPH_BYTES_PER_EDGE = 2.03  # delta-compressed CSR, per undirected edge
# Undirected edges per second: visibility graph build, and one HyperBall
# iteration at p=10. M4 Pro: 1.0e8 on the section at 5/3/2 m, 0.8e8 whole island.
# 3080 Ti: 3.1e8 with registers in VRAM, 1.9e8 paged (whole island).
REFERENCE_RATES = {
    "Apple M4 Pro (Metal)": {"vis": 1.5e8, "hyperball_p10": 0.9e8},
    "RTX 3080 Ti Laptop (CUDA)": {"vis": 0.8e8, "hyperball_p10": 3.0e8},
}
P_STEP_SLOWDOWN = 3.8  # HyperBall time per +2 in p (measured 3.6× Metal, 3.2–4.4× CUDA)
METAL_WORKING_SET_FRACTION = 0.78  # recommendedMaxWorkingSetSize / RAM on the M4 Pro (40.2 / 51.5 GB)


def _gpu_memory_bytes():
    """Memory the GPU can use, where there's a simple way to know (macOS)."""
    if sys.platform != "darwin":
        return None
    ram = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, check=True).stdout
    return int(ram) * METAL_WORKING_SET_FRACTION


def _times(edges, iterations, precision):
    times = {}
    for machine, rate in REFERENCE_RATES.items():
        hyperball = rate["hyperball_p10"] / P_STEP_SLOWDOWN ** ((precision - 10) / 2)
        times[machine] = [e / rate["vis"] + e * iterations / hyperball for e in edges]
    return times


def _problems(result, backend):
    """Reasons the run won't fit, as sentences."""
    problems = []
    if backend == "wgpu" and result["cells"] > result["gpu_cell_limit"]:
        problems.append(f"The GPU method holds at most {result['gpu_cell_limit']:,} cells at this precision.")
    if backend == "wgpu" and result["gpu_memory_gb"] and result["registers_gb"] > result["gpu_memory_gb"]:
        problems.append(f"It needs {result['registers_gb']:.1f} GB of GPU memory; about "
                        f"{result['gpu_memory_gb']:.0f} GB is available.")
    if result["graph_gb"][1] > result["temp_free_gb"]:
        problems.append(f"The graph could need {result['graph_gb'][1]:.0f} GB of disk; {result['temp_dir']} "
                        f"has {result['temp_free_gb']:.0f} GB free.")
    return problems


def estimate(grid, settings):
    """Predicted size and time as a JSON-friendly dict; ranges are [low, high]."""
    cells, s, p = len(grid.coords), settings.spacing, settings.precision
    radius = settings.radius if settings.radius > 0 else grid.diagonal
    disc = math.pi * (radius / s) ** 2
    edges = [min(cells * f * disc / 2, cells * (cells - 1) / 2) for f in VISIBLE_FRACTION]
    iterations = settings.max_depth or math.ceil(grid.diagonal / radius) + 2
    gpu_memory = _gpu_memory_bytes()
    temp_dir = tempfile.gettempdir()
    result = {
        "cells": cells,
        "radius_m": round(radius, 1),
        "edges": edges,
        "graph_gb": [e * GRAPH_BYTES_PER_EDGE / 1e9 for e in edges],
        "temp_dir": temp_dir,
        "temp_free_gb": shutil.disk_usage(temp_dir).free / 1e9,
        "registers_gb": cells * 2 ** p / 1e9,
        "gpu_cell_limit": 2 ** (35 - p),
        "gpu_memory_gb": gpu_memory / 1e9 if gpu_memory else None,
        "iterations": iterations,
        "iterations_known": settings.max_depth > 0,
        "seconds": _times(edges, iterations, p),
    }
    result["problems"] = _problems(result, settings.backend)
    result["fits"] = not result["problems"]
    return result


def _duration(seconds):
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def report(result, backend):
    """The estimate as lines of text."""
    lines = [
        f"Cells: {result['cells']:,}",
        "Sightlines: {:,.0f} to {:,.0f}".format(*result["edges"]),
        "Graph on disk: {:,.1f} to {:,.1f} GB".format(*result["graph_gb"])
        + f" ({result['temp_free_gb']:,.0f} GB free in {result['temp_dir']})",
    ]
    if backend == "exact":
        lines.append("Time: not predicted for the exact method. It suits up to about "
                     f"{EXACT_CELL_LIMIT:,} cells.")
        return lines
    lines.append(f"Memory for estimates: {result['registers_gb']:,.2f} GB")
    for machine, (low, high) in result["seconds"].items():
        lines.append(f"Time on {machine}: {_duration(low)} to {_duration(high)}")
    if not result["iterations_known"]:
        lines.append(f"With unlimited steps the time is a rough guess (assumes {result['iterations']} rounds).")
    return lines
