"""Run and check a discharge-driven M1 to M2 transition on a coastal reach."""

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Literal

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

try:
    import hydro
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    import hydro


G = 9.80665
LENGTH = 700_000.0
WIDTH = 533.0
SLOPE = 4.5e-5
MANNING = 0.025
SEA_LEVEL = 0.0
MOUTH_DEPTH = 24.0
DAY = 86_400
SAMPLE_INTERVAL = 10_800
DAYS = np.array([0, 2, 16, 34])
INFLOW = np.array([6_200.0, 6_200.0, 42_000.0, 42_000.0])


def radius(depth):
    return WIDTH * depth / (WIDTH + 2 * depth)


def uniform_discharge(depth):
    return WIDTH * depth * radius(depth) ** (2 / 3) * SLOPE**0.5 / MANNING


def normal_depth(discharge):
    return brentq(lambda h: uniform_discharge(h) - discharge, 0.0, 100.0)


def bed(distance_from_mouth):
    return SEA_LEVEL - MOUTH_DEPTH + SLOPE * distance_from_mouth


def steady_profile(discharge, distance_from_mouth):
    # Integrate the rectangular-channel GVF equation in the upstream direction.
    def slope(_, depth):
        velocity = discharge / (WIDTH * depth)
        friction = (MANNING * velocity / radius(depth) ** (2 / 3)) ** 2
        froude_sq = velocity**2 / (G * depth)
        return (friction - SLOPE) / (1.0 - froude_sq)

    profile = solve_ivp(
        slope,
        (0.0, LENGTH),
        [MOUTH_DEPTH],
        method="DOP853",
        dense_output=True,
        max_step=5_000.0,
        rtol=1e-11,
        atol=1e-12,
    )
    if not profile.success:
        raise RuntimeError(profile.message)
    return profile.sol(distance_from_mouth)[0]


def centers(count):
    return LENGTH * (1 - (np.arange(count) + 0.5) / count)


def prepare(out, count):
    if count < 3:
        raise ValueError("the reach needs at least three cells")
    out.mkdir(parents=True, exist_ok=True)
    distance = centers(count)
    dx = LENGTH / count
    z = bed(distance)
    initial_stage = z + steady_profile(INFLOW[0], distance)
    case_path = out / "case.txt"
    with case_path.open("w") as case:
        print("hydro_case 1", file=case)
        print("time", DAYS[-1] * DAY, SAMPLE_INTERVAL, 180, file=case)
        print("reaches 1", file=case)
        print("coastal", count, file=case)
        for elevation, stage in zip(z, initial_stage):
            print(*(f"{value:.13g}" for value in (dx, elevation, WIDTH, 0.0, MANNING, stage, INFLOW[0])), file=case)
        print("junctions 0\nboundaries 2", file=case)
        print("coastal left discharge", len(DAYS), file=case)
        for day, flow in zip(DAYS, INFLOW):
            print(day * DAY, flow, file=case)
        print("coastal right stage 2", file=case)
        print(0, SEA_LEVEL, file=case)
        print(DAYS[-1] * DAY, SEA_LEVEL, file=case)
        print("gauges", count, file=case)
        for i, r in enumerate(distance):
            print(f"x{i} coastal {LENGTH - r:.13g}", file=case)
    print(f"{count} cells at {dx:g} m")


def read_samples(csv_path):
    data = np.genfromtxt(csv_path, delimiter=",", names=True, dtype=None, encoding="ascii")
    times, counts = np.unique(data["time_s"], return_counts=True)
    expected_times = np.arange(0, DAYS[-1] * DAY + SAMPLE_INTERVAL, SAMPLE_INTERVAL)
    if not np.array_equal(times, expected_times) or not np.all(counts == counts[0]):
        raise ValueError("incomplete or uneven model output")
    count = counts[0]
    shape = (len(times), count)
    expected_gauges = [f"x{i}" for i in range(count)]
    if not np.all(data["gauge"].reshape(shape) == expected_gauges):
        raise ValueError("unexpected model gauge order")
    distance = centers(count)
    depth = data["stage_m"].reshape(shape) - bed(distance)
    discharge = data["discharge_m3_s"].reshape(shape)
    if not np.isfinite(depth).all() or not np.isfinite(discharge).all() or (depth <= 0).any():
        raise ValueError("nonfinite or nonpositive hydraulic state")
    return times, distance, depth, discharge


def assess(out, times, distance, depth, discharge):
    velocity = discharge / (WIDTH * depth)
    froude = np.abs(velocity) / np.sqrt(G * depth)
    threshold = uniform_discharge(MOUTH_DEPTH)
    if froude.max() >= 1:
        raise ValueError("supercritical sampled state")
    low = int(np.searchsorted(times, DAYS[1] * DAY))
    snapshots = []
    for index, target, name in ((low, INFLOW[0], "M1"), (-1, INFLOW[-1], "M2")):
        stage = depth[index]
        normal = normal_depth(target)
        critical = (target**2 / (G * WIDTH**2)) ** (1 / 3)
        if name == "M1":
            correct_profile = critical < normal < MOUTH_DEPTH and np.all(stage > normal) and stage[-1] > stage[0]
        else:
            correct_profile = critical < MOUTH_DEPTH < normal and np.all(stage < normal) and stage[-1] < stage[0]
        if not correct_profile:
            raise ValueError(f"unexpected depth ordering for {name}")
        reference = steady_profile(target, distance)
        error = stage - reference
        relative_flow_error = np.max(np.abs(discharge[index] / target - 1.0))
        day_before = int(np.searchsorted(times, times[index] - DAY))
        daily_drift = np.max(np.abs(stage - depth[day_before]))
        if np.max(np.abs(error)) >= 0.10 or relative_flow_error >= 0.005 or daily_drift >= 0.03:
            raise ValueError(f"Metal did not settle to the {name} steady profile")
        snapshots.append(
            {
                "regime": name,
                "day": float(times[index] / DAY),
                "discharge_m3_s": target,
                "normal_depth_m": normal,
                "critical_depth_m": critical,
                "upstream_sample_depth_m": float(stage[0]),
                "mouth_sample_depth_m": float(stage[-1]),
                "upstream_sample_velocity_m_s": float(velocity[index, 0]),
                "mouth_sample_velocity_m_s": float(velocity[index, -1]),
                "gvf_rmse_m": float(np.sqrt(np.mean(error**2))),
                "gvf_max_error_m": float(np.max(np.abs(error))),
                "max_discharge_relative_error": float(relative_flow_error),
                "daily_max_depth_drift_m": float(daily_drift),
            }
        )
    mouth_flow = discharge[:, -1]
    k = int(np.flatnonzero(mouth_flow >= threshold)[0])
    if k == 0:
        raise ValueError("mouth discharge starts above the steady threshold")
    metrics = {
        "reach_length_m": LENGTH,
        "cells": len(distance),
        "cell_length_m": LENGTH / len(distance),
        "width_m": WIDTH,
        "bed_slope": SLOPE,
        "manning": MANNING,
        "sea_level_m": SEA_LEVEL,
        "mouth_depth_m": MOUTH_DEPTH,
        "steady_switch_discharge_m3_s": threshold,
        "inflow_threshold_day": float(np.interp(threshold, INFLOW[1:3], DAYS[1:3])),
        "mouth_sample_threshold_day": float(
            np.interp(threshold, mouth_flow[k - 1 : k + 1], times[k - 1 : k + 1] / DAY)
        ),
        "max_sampled_froude": float(froude.max()),
        "steady_profiles": snapshots,
    }
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        with (out / "threshold.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["day", "imposed_inflow_m3_s", "near_mouth_flow_m3_s", "steady_threshold_m3_s"])
            writer.writerows(
                zip(times / DAY, np.interp(times / DAY, DAYS, INFLOW), mouth_flow, np.full(len(times), threshold))
            )
    return metrics


def run(
    out: Path | None,
    count: int,
    backend: Literal["metal", "cpu", "cpu-fp32"],
    scheme: Literal["first", "second"],
) -> None:
    if count < 3:
        raise ValueError("the reach needs at least three cells")
    distance = centers(count)
    dx = LENGTH / count
    z = bed(distance)
    initial_stage = z + steady_profile(INFLOW[0], distance)

    net = hydro.Network()
    net.add_reach(
        "coastal",
        dx=dx,
        bed=z,
        width=WIDTH,
        side_slope=0.0,
        manning=MANNING,
        initial_stage=initial_stage,
        initial_discharge=INFLOW[0],
    )
    net.add_series_boundary("coastal", "left", "discharge", times=DAYS * DAY, values=INFLOW)
    net.add_series_boundary(
        "coastal",
        "right",
        "stage",
        times=np.array([0.0, DAYS[-1] * DAY]),
        values=np.array([SEA_LEVEL, SEA_LEVEL]),
    )
    net.add_reach_gauges("coastal", prefix="x")

    start = time.perf_counter()
    result = net.solve(
        duration=float(DAYS[-1] * DAY),
        sample_interval=float(SAMPLE_INTERVAL),
        max_step=180.0,
        backend=backend,
        scheme=scheme,
    )
    wall_seconds = time.perf_counter() - start

    depth = result.stage - z
    discharge = result.discharge
    if not np.isfinite(depth).all() or not np.isfinite(discharge).all() or (depth <= 0).any():
        raise ValueError("nonfinite or nonpositive hydraulic state")

    metrics = assess(out, result.times, distance, depth, discharge)
    print(json.dumps(metrics, indent=2))
    print(
        f"{result.device} | {count} cells | {result.steps} steps | "
        f"{wall_seconds:.4f} s wall | {result.gpu_seconds:.4f} s GPU | "
        f"volume_residual {result.volume_residual:.3e}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("output", type=Path)
    prep.add_argument("--cells", type=int, default=1400)
    score = commands.add_parser("score")
    score.add_argument("output", type=Path)
    run_cmd = commands.add_parser("run")
    run_cmd.add_argument("output", nargs="?", type=Path, default=None)
    run_cmd.add_argument("--cells", type=int, default=1400)
    run_cmd.add_argument("--backend", choices=("metal", "cpu", "cpu-fp32"), default="metal")
    run_cmd.add_argument("--scheme", choices=("first", "second"), default="second")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output, args.cells)
    elif args.command == "score":
        arrays = read_samples(args.output / "hydrographs.csv")
        print(json.dumps(assess(args.output, *arrays), indent=2))
    else:
        run(args.output, args.cells, args.backend, args.scheme)


if __name__ == "__main__":
    main()
