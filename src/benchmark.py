"""Benchmark: received-power matrix for a 1000 x 1000 grid and 20 satellites.

Run from the project root:
    python -m src.benchmark [--width 1000 --height 1000 --satellites 20 --out output]

Records execution time and peak traced memory (tracemalloc, which covers
NumPy allocations) to <out>/benchmark.json, and saves heatmaps for one
satellite: a global view and a zoom on its beam.
"""
import argparse
import json
import platform
import time
import tracemalloc
from pathlib import Path

import numpy as np

from src.antenna import GaussianAntenna
from src.grid import Grid
from src.plotting import plot_satellite_heatmap
from src.propagation import grid_received_power_matrix, received_power_matrix, total_received_power
from src.satellite import shell_constellation


def run(width, height, n_satellites, altitude_km, half_power_deg, out_dir, dtype):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    grid = Grid(width, height)
    satellites = shell_constellation(n_satellites, altitude_km,
                                     antenna_factory=lambda: GaussianAntenna(half_power_deg))

    tracemalloc.start()
    t0 = time.perf_counter()
    matrix = grid_received_power_matrix(grid, satellites, dtype=dtype)
    elapsed = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    total = total_received_power(matrix)
    results = {
        "receivers": grid.num_cells,
        "grid": [width, height],
        "satellites": n_satellites,
        "altitude_km": altitude_km,
        "half_power_angle_deg": half_power_deg,
        "dtype": np.dtype(dtype).name,
        "matrix_shape": list(matrix.shape),
        "matrix_mb": matrix.nbytes / 1e6,
        "execution_time_s": elapsed,
        "peak_memory_mb": peak / 1e6,
        "receivers_with_line_of_sight": int(np.count_nonzero(total)),
        "max_total_power": float(total.max()),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }
    (out_dir / "benchmark.json").write_text(json.dumps(results, indent=2))

    # Plot the satellite nearest the equator (least map distortion).
    j = int(np.argmin([abs(s.latitude) for s in satellites]))
    sat = satellites[j]
    plot_satellite_heatmap(grid, matrix[:, j], sat, path=out_dir / f"heatmap_{sat.name}_global.png")
    half_lat = 4.0
    half_lon = half_lat / np.cos(np.radians(sat.latitude))
    zoom = Grid(400, 400, lat_range=(sat.latitude - half_lat, sat.latitude + half_lat),
                lon_range=(sat.longitude - half_lon, sat.longitude + half_lon))
    lat, lon = zoom.receiver_coordinates()
    plot_satellite_heatmap(zoom, received_power_matrix([sat], lat, lon)[:, 0], sat,
                           path=out_dir / f"heatmap_{sat.name}_beam.png", equal_ground_scale=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--width", type=int, default=1000)
    p.add_argument("--height", type=int, default=1000)
    p.add_argument("--satellites", type=int, default=20)
    p.add_argument("--altitude", type=float, default=1200.0, help="km")
    p.add_argument("--half-power", type=float, default=5.0, help="beam half-power angle, deg")
    p.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    p.add_argument("--out", default="output")
    a = p.parse_args()
    results = run(a.width, a.height, a.satellites, a.altitude, a.half_power, a.out, a.dtype)
    for k, v in results.items():
        print(f"{k:30s} {v}")


if __name__ == "__main__":
    main()
