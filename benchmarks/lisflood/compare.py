import argparse
import csv
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import time


NX = 3200
NY = 4
DX = 0.625
T = 60
DT = 0.03125
G = 9.80665


def require(condition, detail):
    if not condition:
        raise RuntimeError(f"Ritter benchmark failed: {detail}")


def write_fixture(directory, adaptive):
    directory.mkdir(parents=True, exist_ok=True)
    header = f"ncols {NX}\nnrows {NY}\nxllcorner 0\nyllcorner 0\ncellsize {DX}\nNODATA_value -9999\n"
    (directory / "bed.asc").write_text(header + ("0 " * NX + "\n") * NY)
    (directory / "start.asc").write_text(header + ("1 " * (NX // 2) + "0 " * (NX // 2) + "\n") * NY)
    (directory / "ritter.par").write_text(
        f"""resroot r
DEMfile bed.asc
startfile start.asc
fv1
fpfric 0.0
sim_time {T}
initial_tstep {10 if adaptive else DT}
{"# Adaptive CFL stepping" if adaptive else "adaptoff"}
massint {T}
saveint {T}
qoutput
output_precision 9
"""
    )


def raster(path):
    with path.open() as source:
        header = dict(source.readline().split() for _ in range(6))
        require(int(header["ncols"]) == NX and int(header["nrows"]) == NY, (path, header))
        values = [[float(value) for value in line.split()] for line in source if line.strip()]
    require(len(values) == NY and all(len(row) == NX for row in values), path)
    return values


def analytic_error(h, q, terminal):
    c = math.sqrt(G)
    depth_l1 = q_l1 = depth_squared = 0.0
    for i, (hi, qi) in enumerate(zip(h, q, strict=True)):
        s = ((i + 0.5) * DX - NX * DX / 2) / terminal
        if s <= -c:
            hr, qr = 1.0, 0.0
        elif s < 2 * c:
            hr = ((2 * c - s) / 3) ** 2 / G
            qr = hr * (2 / 3) * (c + s)
        else:
            hr, qr = 0.0, 0.0
        require(math.isfinite(hi) and math.isfinite(qi) and hi >= 0, (i, hi, qi))
        depth_l1 += abs(hi - hr)
        q_l1 += abs(qi - qr)
        depth_squared += (hi - hr) ** 2
    depth_l1 *= DX / (3 * c * terminal)
    q_l1 *= DX / (3 * c * terminal * c)
    mass_error = abs(sum(h) - NX / 2) / (NX / 2)
    require(depth_l1 < 0.03 and q_l1 < 0.035 and mass_error < 1e-4, (depth_l1, q_l1, mass_error))
    return {
        "depth_l1_scaled": depth_l1,
        "discharge_l1_scaled": q_l1,
        "depth_rmse_m": math.sqrt(depth_squared / NX),
        "relative_volume_residual": mass_error,
    }


def timed_command(command, directory, log_path, environment=None):
    with log_path.open("w") as log:
        begin = time.perf_counter()
        subprocess.run(command, cwd=directory, stdout=log, stderr=subprocess.STDOUT, check=True, env=environment)
        wall = time.perf_counter() - begin
    return wall, log_path.read_text()


def run_lisflood(args, fixture, output):
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    wall, log = timed_command([args.lisflood, "-metal", "-v", "-dirroot", str(output), "ritter.par"],
                              fixture, output / "run.log", env)
    require("LISFLOOD-FP 8.3" in log and "Metal: Using GPU" in log and "Finished." in log,
            output / "run.log")
    mass = (output / "r.mass").read_text().splitlines()[-1].split()
    terminal, steps = float(mass[0]), int(mass[3])
    if args.adaptive:
        require(T <= terminal <= T + DX / math.sqrt(G) and steps > 0, mass)
        require(args.terminal is None or args.terminal == terminal, (terminal, args.terminal))
        args.terminal = terminal
    else:
        require(terminal == T and steps == T / DT, mass)
    h = raster(sorted(output.glob("r-*.wd"))[-1])
    q = raster(sorted(output.glob("r-*.Qx"))[-1])
    transverse = raster(sorted(output.glob("r-*.Qy"))[-1])
    row_spread = max(max(abs(a - b) for a, b in zip(field[0], row, strict=True))
                     for field in (h, q) for row in field)
    require(row_spread < 1e-5, ("transverse row spread", row_spread))
    require(max(abs(value) for row in transverse for value in row) < 1e-5, "transverse discharge")
    return {"backend": "LISFLOOD-FP 8.3 Metal FV1", "wall_s": wall, "solver_s": "", "gpu_s": "",
            "simulated_s": terminal, "steps": steps, **analytic_error(h[NY // 2], q[NY // 2], terminal)}


def run_hydro(args, fixture, output):
    profile = output / "profile.csv"
    command = [args.hydro, args.metallib, profile]
    if args.adaptive:
        command.append(str(args.terminal))
    wall, log = timed_command(command, fixture, output / "run.log")
    timings = re.search(r"solver_seconds=(\S+) gpu_seconds=(\S+) steps=(\d+)", log)
    require(timings is not None, output / "run.log")
    with profile.open() as source:
        data = list(csv.DictReader(source))
    require(len(data) == NX, (profile, len(data)))
    h = [float(row["depth_m"]) for row in data]
    q = [float(row["unit_discharge_m2_s"]) for row in data]
    return {"backend": "hydro Metal 1D", "wall_s": wall, "solver_s": float(timings[1]),
            "gpu_s": float(timings[2]), "simulated_s": args.terminal,
            "steps": int(timings[3]), **analytic_error(h, q, args.terminal)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lisflood", required=True, type=Path)
    parser.add_argument("--hydro", required=True, type=Path)
    parser.add_argument("--metallib", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    for name in ("lisflood", "hydro", "metallib", "out"):
        setattr(args, name, getattr(args, name).resolve())
    args.out.mkdir(parents=True, exist_ok=False)
    fixture = args.out / "fixture"
    args.terminal = None if args.adaptive else T
    write_fixture(fixture, args.adaptive)
    rows = []
    for i in range(args.repeats):
        methods = [("lisflood", run_lisflood), ("hydro", run_hydro)]
        if i % 2 == 1:
            methods.reverse()
        for name, run in methods:
            output = args.out / f"{name}_{i + 1}"
            output.mkdir()
            row = {"repeat": i + 1, **run(args, fixture, output)}
            rows.append(row)
            print(row, flush=True)
    with (args.out / "summary.csv").open("w") as target:
        writer = csv.DictWriter(target, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for backend in dict.fromkeys(row["backend"] for row in rows):
        median = statistics.median(row["wall_s"] for row in rows if row["backend"] == backend)
        print(f"{backend} median process wall {median:.6f} s")


if __name__ == "__main__":
    main()
