"""Prepare and score the USACE Mississippi–Ohio 1985 case."""

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from pyproj import Transformer
from scipy.optimize import brentq, least_squares
from shapely.geometry import LineString, Point, mapping
from shapely.ops import substring, transform


FT = 0.3048
CFS = FT**3
DAY = 86_400
START = datetime(1985, 2, 16)
EVALUATE = datetime(1985, 2, 23)
END = datetime(1985, 3, 31)
REACHES = ("upper_mississippi", "ohio", "lower_mississippi")
ARCHIVE_REACH = {("Mississippi Riv", "Upper"): REACHES[0], ("Ohio River", "Main Stem"): REACHES[1],
                 ("Mississippi Riv", "Lower"): REACHES[2]}
HOLDOUTS = ("thompson_landing", "birds_point", "cairo")
NAMES = {"thompson_landing": "Thompson Landing", "birds_point": "Birds Point", "cairo": "Cairo"}
GAUGE_LOCATIONS = {"thebes": (-89.4631667, 37.22025), "dam53": (-89.041957, 37.203403),
                   "hickman": (-89.205701, 36.569671), "cairo": (-89.1625, 37.0)}
BOUNDARIES = (("thebes_flow", REACHES[0], "left", "discharge", CFS),
              ("dam53_flow", REACHES[1], "left", "discharge", CFS),
              ("hickman", REACHES[2], "right", "stage", FT))
NLDI = "https://api.water.usgs.gov/nldi/linked-data/nwissite"
SOURCES = {
    "workshop.zip": "https://www.hec.usace.army.mil/confluence/rasdocs/rastraining/files/latest/"
                    "349472933/355273080/1/1777312617637/W+-+Calibration.zip",
    "nldi-thebes.json": f"{NLDI}/USGS-07022000/navigation/DM/flowlines?distance=130",
    "nldi-ohio.json": f"{NLDI}/USGS-03611500/navigation/DM/flowlines?distance=90",
}


def fetch(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        path = root / name
        if not path.exists():
            with urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
    with ZipFile(root / "workshop.zip") as source:
        (root / "MissOhioRiv.dss").write_bytes(source.read("MissOhioRiv.dss"))


def chain(flowlines):
    coordinates = []
    for feature in flowlines:
        geometry = feature["geometry"]
        points = geometry["coordinates"]
        if geometry["type"] != "LineString" or len(points) < 2:
            raise ValueError("NLDI route needs connected line strings")
        if coordinates and math.dist(coordinates[-1], points[0]) > 1e-6:
            raise ValueError("NLDI downstream route has a gap or reversed edge")
        coordinates.extend(points[1:] if coordinates else points)
    return LineString(coordinates)


def routes(root):
    upper = json.loads((root / "nldi-thebes.json").read_text())["features"]
    ohio = json.loads((root / "nldi-ohio.json").read_text())["features"]
    ohio_ids = {f["properties"]["nhdplus_comid"] for f in ohio}
    joint = next(f for f in upper if f["properties"]["nhdplus_comid"] in ohio_ids)
    join_lonlat = joint["geometry"]["coordinates"][0]
    project = Transformer.from_crs(4326, 32616, always_xy=True).transform
    a, b = (transform(project, chain(path)) for path in (upper, ohio))
    joint_point = Point(project(*join_lonlat))
    ja, jb = a.project(joint_point), b.project(joint_point)
    if max(a.distance(joint_point), b.distance(joint_point)) > 1:
        raise ValueError("NHDPlus routes disagree at the confluence")
    points = {name: Point(project(*coords)) for name, coords in GAUGE_LOCATIONS.items()}
    snaps = {name: (path.project(points[name]), path.distance(points[name])) for name, path in
             (("thebes", a), ("hickman", a), ("dam53", b), ("cairo", b))}
    if max(offset for _, offset in snaps.values()) > 1500:
        raise ValueError("an observed gauge is too far from its NHDPlus route")
    thebes, hickman, dam, cairo = (snaps[name][0] for name in ("thebes", "hickman", "dam53", "cairo"))
    if not (thebes < ja < hickman and dam < cairo < jb):
        raise ValueError("gauge snaps disagree with upstream-to-downstream station order")
    clipped = {REACHES[0]: substring(a, thebes, ja), REACHES[1]: substring(b, dam, jb),
               REACHES[2]: substring(a, ja, hickman)}
    return clipped, cairo - dam, {name: offset for name, (_, offset) in snaps.items()}, joint["properties"]


def fixed_fields(lines, start, count):
    values = []
    while len(values) < count:
        row = lines[start]
        values.extend(float(row[i:i + 8]) for i in range(0, len(row), 8) if row[i:i + 8].strip())
        start += 1
    if len(values) != count:
        raise ValueError("wrong number of fixed-width HEC-RAS values")
    return np.array(values)


@dataclass
class Survey:
    mile: float
    next_length: float
    points: np.ndarray
    roughness: np.ndarray
    levee: tuple[float, float] | None

    def properties(self, stages):
        """Integrate area, top width, and additive Manning conveyance."""
        x, bed = self.points.T
        totals = np.zeros((len(stages), 3))
        x0, x1, z0, z1 = x[:-1], x[1:], bed[:-1], bed[1:]
        run = x1 - x0
        rise_per_m = np.divide(z1 - z0, run, out=np.zeros_like(run), where=run > 0)
        stages = np.asarray(stages)
        groups = [(np.ones(len(stages), dtype=bool), x[-1])]
        if self.levee:
            station, crest = self.levee
            groups = [(stages < crest, station), (stages >= crest, x[-1])]
        for active_stages, cutoff in groups:
            if not active_stages.any():
                continue
            levels = stages[active_stages, None]
            for j, (left, n) in enumerate(self.roughness):
                next_station = self.roughness[j + 1, 0] if j + 1 < len(self.roughness) else x[-1]
                right = min(cutoff, next_station)
                if right <= left:
                    continue
                a, b = np.maximum(x0, left), np.minimum(x1, right)
                vertical = (run == 0) & (x0 >= left) & (x0 < right)
                segments = (b > a) | vertical
                if right == x[-1]:
                    segments |= (run == 0) & (x0 == right)
                dx = (b - a)[segments]
                za = (z0 + (a - x0) * rise_per_m)[segments]
                zb = (z1 + (b - x1) * rise_per_m)[segments]
                high = levels - np.minimum(za, zb)
                low = levels - np.maximum(za, zb)
                fraction = np.where(low >= 0, 1., np.clip(high / np.maximum(high - low, 1e-12), 0., 1.))
                width = fraction * dx
                area = (0.5 * (np.maximum(high, 0.) + np.maximum(low, 0.)) * width).sum(axis=1)
                perimeter = (fraction * np.hypot(dx, zb - za)).sum(axis=1)
                radius = np.divide(area, perimeter, out=np.zeros_like(area), where=perimeter > 0)
                totals[active_stages] += np.column_stack((area, width.sum(axis=1), area * radius**(2 / 3) / n))
        return totals


def survey_from_archive(archive):
    with ZipFile(archive) as source:
        lines = source.read("MissOhioRiv.g01").decode("latin1").splitlines()
    result = {name: [] for name in REACHES}
    reach = None
    starts = [i for i, line in enumerate(lines) if line.startswith(("River Reach=", "Type RM Length L Ch R"))]
    for start, stop in zip(starts, starts[1:] + [len(lines)]):
        line = lines[start]
        if line.startswith("River Reach="):
            reach = ARCHIVE_REACH[tuple(part.strip() for part in line.split("=", 1)[1].split(","))]
            continue
        fields = [part.strip() for part in line.split("=", 1)[1].split(",")]
        if fields[0] != "1":
            raise ValueError(f"unsupported archive cross-section type {fields[0]}")
        start_xs = next(i for i in range(start + 1, stop) if lines[i].startswith("#Sta/Elev="))
        n = int(lines[start_xs].split("=", 1)[1])
        points = fixed_fields(lines, start_xs + 1, 2 * n).reshape(-1, 2) * FT
        start_n = next(i for i in range(start + 1, stop) if lines[i].startswith("#Mann="))
        n = int(lines[start_n].split("=", 1)[1].split(",")[0])
        roughness = fixed_fields(lines, start_n + 1, 3 * n).reshape(-1, 3)[:, :2].copy()
        roughness[:, 0] *= FT
        if ((np.diff(points[:, 0]) < 0).any() or (roughness[:, 1] <= 0).any()
                or (np.diff(roughness[:, 0]) <= 0).any() or roughness[0, 0] > points[0, 0]):
            raise ValueError("invalid survey geometry or roughness")
        levee = None
        levee_line = next((line for line in lines[start:stop] if line.startswith("Levee=")), None)
        if levee_line:
            left_on, _, _, right_on, station, crest, *_ = levee_line.split("=", 1)[1].split(",")
            if (left_on, right_on) != ("0", "-1"):
                raise ValueError("expected an archive right-bank levee")
            levee = (float(station) * FT, float(crest) * FT)
        result[reach].append(Survey(float(fields[1].rstrip("*")), float(fields[3] or 0) * FT,
                                   points, roughness, levee))
    return result


def stations(sections, route):
    distance = np.r_[0., np.cumsum([s.next_length for s in sections[:-1]])]
    if len(distance) < 2 or (np.diff(distance) <= 0).any():
        raise ValueError("non-monotonic archive channel lengths")
    return distance / distance[-1] * route.length


def steady(distance, conveyances, tailwater, q):
    """Estimate a wet start and a stage range using the Manning slope."""
    levels = np.empty(len(distance))
    levels[-1] = tailwater
    for i in range(len(levels) - 2, -1, -1):
        below = levels[i + 1]
        reach_length = distance[i + 1] - distance[i]
        below_slope = (q / conveyances[i + 1](below))**2

        def residual(z):
            return z - below - 0.5 * reach_length * (below_slope + (q / conveyances[i](z))**2)

        levels[i] = brentq(residual, below, below + 40)
    return levels


def conveyance_curve(section):
    low, high = section.points[:, 1].min(), section.points[:, 1].max()
    levels = np.arange(low, high + 41, 0.05)
    conveyance = section.properties(levels)[:, 2]
    return lambda z: max(1., np.interp(z, levels, conveyance))


def fitted_properties(z, bed, width, side, manning):
    h = np.maximum(z - bed, 0.)
    area = h * (width + side * h)
    wetted = width + 2 * h * np.hypot(1., side)
    conveyance = area * (area / wetted)**(2 / 3) / manning
    return area, width + 2 * side * h, conveyance


def fit_section(section, expected):
    stage = np.linspace(min(expected) - 0.3, max(expected) + 0.3, 32)
    area, top, conveyance = section.properties(stage).T
    if min(area) <= 0 or min(top) <= 0 or min(conveyance) <= 0:
        raise ValueError(f"survey has a dry or undefined fit band at {section.mile}")
    middle = len(stage) // 2
    bed = min(stage[0] - 0.2, stage[middle] - area[middle] / top[middle])
    lower = (min(bed - 10, section.points[:, 1].min() - 20), 0.5, 0.)
    upper = (stage[0] - 0.05, 3 * max(top), 4000.)

    def residual(params):
        a, t, _ = fitted_properties(stage, *params, 1.)
        return np.r_[(a / area - 1), 0.35 * (t / top - 1)]

    fit = least_squares(residual, (bed, top[middle], 0.5), bounds=(lower, upper))
    if not fit.success:
        raise ValueError(f"trapezoid fit failed at {section.mile}")
    a, _, k = fitted_properties(stage, *fit.x, 1.)
    n = float(np.exp(np.median(np.log(k / conveyance))))
    return [*fit.x, n], [max(abs(a / area - 1)), max(abs(k / n / conveyance - 1))]


def observations(root):
    records = {}
    with (root / "gauges.csv").open() as source:
        for row in csv.DictReader(source):
            name = row["gauge"]
            units = row["units"].lower()
            if name == "dam53_flow":
                # The US customary HEC-RAS input references this series without DSS units.
                allowed = ("cfs", "", "(null)")
            else:
                allowed = ("cfs",) if name.endswith("_flow") else ("feet", "ft")
            if units not in allowed:
                raise ValueError(f"unexpected archive units {units!r} for {name}")
            series = records.setdefault(name, {})
            time = datetime.fromisoformat(row["archive_time"])
            value = float(row["value"])
            if time in series or not math.isfinite(value):
                raise ValueError(f"duplicate timestamp or invalid value in {name} at {time}")
            series[time] = value
    # Confirm that the DSS stage is an elevation on the cross-section datum and
    # that the midnight timestamps match the USACE plan's embedded stage series.
    with ZipFile(root / "workshop.zip") as source:
        deck = source.read("MissOhioRiv.u01").decode("latin1")
    hickman = deck.split("Stage Hydrograph= 365", 1)[1].split("DSS Path=", 1)[0].split()
    if len(hickman) != 365 or not np.allclose(
        [records["hickman"][datetime(1984, 10, 2) + timedelta(days=i)] for i in range(365)],
        np.array(hickman, dtype=float), rtol=0., atol=0.002,
    ):
        raise ValueError("Hickman DSS elevations disagree with the USACE stage boundary")
    return records


def write_csv(path, columns, rows):
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(columns)
        writer.writerows(rows)


def prepare(root, out, target_dx):
    if not (math.isfinite(target_dx) and target_dx > 0):
        raise ValueError("target cell length must be finite and positive")
    paths, cairo_distance, snaps, joint = routes(root)
    profiles = survey_from_archive(root / "workshop.zip")
    distances = {r: stations(profiles[r], paths[r]) for r in REACHES}
    curves = {r: [conveyance_curve(section) for section in profiles[r]] for r in REACHES}
    records = observations(root)
    elapsed_days = (END - START).days
    days = [START + timedelta(days=d) for d in range(elapsed_days + 1)]
    q1, q2, tailwater = [
        np.array([records[name][day] * scale for day in days])
        for name, _, _, _, scale in BOUNDARIES
    ]
    flows = dict(zip(REACHES, (q1, q2, q1 + q2)))
    expected = {r: [] for r in REACHES}
    lower = REACHES[2]
    for i, level in enumerate(tailwater):
        downstream = steady(distances[lower], curves[lower], level, flows[lower][i])
        expected[lower].append(downstream)
        for reach in REACHES[:2]:
            expected[reach].append(steady(distances[reach], curves[reach], downstream[0], flows[reach][i]))

    upper = REACHES[0]
    miles = [section.mile for section in profiles[upper]]
    gauges = {
        "thompson_landing": (upper, np.interp(-20.2, -np.array(miles), distances[upper])),
        "birds_point": (upper, np.interp(-1.4, -np.array(miles), distances[upper])),
        "cairo": (REACHES[1], cairo_distance),
    }
    counts = {}
    fit_rows = []
    out.mkdir(parents=True, exist_ok=True)
    with (out / "case.txt").open("w") as case:
        def line(*values):
            print(*values, file=case)

        line("hydro_case", 1)
        line("time", elapsed_days * DAY, 3600, 180)
        line("reaches", len(REACHES))
        for reach in REACHES:
            path = paths[reach]
            count = counts[reach] = max(2, math.ceil(path.length / target_dx))
            dx = path.length / count
            centers = (np.arange(count) + 0.5) * dx
            envelopes = np.array(expected[reach]).T
            fitted = []
            for section, distance, envelope in zip(profiles[reach], distances[reach], envelopes):
                params, errors = fit_section(section, envelope)
                fitted.append(params)
                fit_rows.append([reach, section.mile, distance, *params, *errors])
            properties = [np.interp(centers, distances[reach], p) for p in np.array(fitted).T]
            initial_stage = np.interp(centers, distances[reach], expected[reach][0])
            line(reach, count)
            for bed, width, side, n, stage in zip(*properties, initial_stage):
                line(*(f"{v:.12g}" for v in (dx, bed, width, side, n, stage, flows[reach][0])))
        line("junctions", 1)
        line(upper, "right", REACHES[1], "right", lower, "left")
        line("boundaries", len(BOUNDARIES))
        for (_, reach, side, kind, _), values in zip(BOUNDARIES, (q1, q2, tailwater)):
            line(reach, side, kind, len(values))
            for i, value in enumerate(values):
                line(i * DAY, f"{value:.12g}")
        line("gauges", len(gauges))
        for name, (reach, distance) in gauges.items():
            line(name, reach, f"{distance:.9f}")

    write_csv(out / "section_fits.csv",
              ("reach", "river_mile", "distance_m", "bed_m", "bottom_width_m", "side_slope",
               "manning_n", "max_area_relative_error", "max_conveyance_relative_error"), fit_rows)
    pairs = []
    for name in HOLDOUTS:
        stage = sorted((time, value) for time, value in records[name].items() if EVALUATE <= time < END)
        expected_days = {d.date() for d in days if EVALUATE <= d < END}
        if len(stage) != len(expected_days) or {time.date() for time, _ in stage} != expected_days:
            raise ValueError(f"incomplete evaluation record for {name}")
        pairs.extend((name, time.isoformat(), int((time - START).total_seconds()), ft * FT)
                     for time, ft in stage)
    write_csv(out / "observations.csv", ("gauge", "archive_time", "time_s", "observed_stage_m"), pairs)

    unproject = Transformer.from_crs(32616, 4326, always_xy=True).transform
    features = [{"type": "Feature", "properties": {"reach": name, "length_m": path.length},
                 "geometry": mapping(transform(unproject, path))} for name, path in paths.items()]
    boundary_gauges = {"thebes": (upper, 0.), "dam53": (REACHES[1], 0.), "hickman": (lower, paths[lower].length)}
    for name, (reach, distance) in (gauges | boundary_gauges).items():
        role = "evaluation" if name in gauges else "boundary"
        features.append(
            {"type": "Feature", "properties": {"gauge": name, "reach": reach, "chainage_m": distance, "role": role},
             "geometry": mapping(transform(unproject, paths[reach].interpolate(distance)))}
        )
    (out / "network.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}) + "\n")
    manifest = {
        "start": START.isoformat(), "evaluation_start": EVALUATE.isoformat(), "end": END.isoformat(),
        "sources": {name: {"url": url, "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest()}
                    for name, url in SOURCES.items()},
        "gauges_csv_sha256": hashlib.sha256((root / "gauges.csv").read_bytes()).hexdigest(),
        "confluence": joint,
        "point_to_flowline_offset_m": snaps,
        "reaches": {name: {"length_m": paths[name].length, "cells": counts[name],
                           "dx_m": paths[name].length / counts[name], "archive_sections": len(profiles[name])}
                    for name in REACHES},
        "stage_gauges": {name: {"reach": reach, "distance_m": distance} for name, (reach, distance) in gauges.items()},
        "section_fit_error": {
            key: dict(zip(("median", "p95"), np.percentile([r[column] for r in fit_rows], [50, 95])))
            for key, column in (("max_relative_area", -2), ("max_relative_conveyance", -1))
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{sum(counts.values())} cells over {sum(r.length for r in paths.values()) / 1000:.1f} km")


def score(out, hydrographs, name):
    with hydrographs.open() as source:
        predictions = {(row["gauge"], int(row["time_s"])): float(row["stage_m"])
                       for row in csv.DictReader(source)}
    with (out / "observations.csv").open() as source:
        records = list(csv.DictReader(source))
    pairs = []
    metrics = []
    for gauge in HOLDOUTS:
        samples = [r for r in records if r["gauge"] == gauge]
        times = [r["archive_time"] for r in samples]
        observed = np.array([float(r["observed_stage_m"]) for r in samples])
        modeled = np.array([predictions[(gauge, int(r["time_s"]))] for r in samples])
        if not np.isfinite(modeled).all():
            raise ValueError(f"nonfinite simulated stage at {gauge}")
        error = modeled - observed
        i, j = np.argmax(observed), np.argmax(modeled)
        lag_days = (datetime.fromisoformat(times[j]) - datetime.fromisoformat(times[i])).days
        metrics.append((gauge, len(samples), np.sqrt(np.mean(error**2)), error.mean(),
                        observed[i], modeled[j], modeled[j] - observed[i], times[i], times[j], lag_days))
        pairs.extend((gauge, time, obs, sim, delta)
                     for time, obs, sim, delta in zip(times, observed, modeled, error))
    write_csv(out / f"{name}_stage_metrics.csv",
              ("gauge", "n", "rmse_m", "bias_m", "observed_peak_m", "modeled_peak_m", "peak_error_m",
               "observed_peak_time", "modeled_peak_time", "peak_lag_days"), metrics)
    write_csv(out / f"{name}_paired_stage.csv",
              ("gauge", "archive_time", "observed_stage_m", "modeled_stage_m", "error_m"), pairs)
    return pairs


def plot(out, name, pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "pdf.fonttype": 42})
    figure = plt.figure(figsize=(10.5, 5.6))
    grid = figure.add_gridspec(3, 2, left=0.035, right=0.97, bottom=0.105, top=0.895,
                              width_ratios=(0.95, 1.6), wspace=0.32, hspace=0.29)
    map_axis = figure.add_subplot(grid[:, 0])
    feature_collection = json.loads((out / "network.geojson").read_text())
    project = Transformer.from_crs(4326, 32616, always_xy=True)
    blue, brown, gray = "#245b8a", "#a9541c", "#3d4248"
    labels = NAMES | {"thebes": "Thebes", "dam53": "Lock & Dam 53", "hickman": "Hickman"}
    offsets = {"thebes": (5, 4), "dam53": (4, -13), "hickman": (-6, -12), "thompson_landing": (-32, -20),
               "birds_point": (-6, -14), "cairo": (6, 3)}
    for feature in feature_collection["features"]:
        props = feature["properties"]
        coords = np.asarray(feature["geometry"]["coordinates"])
        xy = np.array(project.transform(*coords.T)) / 1000
        if "gauge" not in props:
            map_axis.plot(*xy, color=blue, lw=1.7, zorder=1)
            continue
        gauge = props["gauge"]
        dx, dy = offsets[gauge]
        evaluation = props["role"] == "evaluation"
        marker, color = ("o", brown) if evaluation else ("s", gray)
        map_axis.scatter(*xy, marker=marker, s=24, facecolor=color if evaluation else "white",
                         edgecolor=color, zorder=3)
        leader = {"arrowstyle": "-", "color": "#8a929a", "lw": 0.6} if gauge == "thompson_landing" else None
        map_axis.annotate(labels[gauge], xy, (dx, dy), textcoords="offset points", arrowprops=leader,
                          ha="left" if dx > 0 else "right", color=gray, fontsize=9)
    map_axis.set_aspect("equal")
    map_axis.margins(x=0.40, y=0.12)
    map_axis.add_artist(AnchoredSizeBar(map_axis.transData, 10, "10 km", loc="lower left",
                                       frameon=False, color=gray, borderpad=0.8, sep=3))
    map_axis.set_axis_off()
    map_axis.legend(handles=[
        Line2D([0], [0], color=blue, lw=1.7, label="NHDPlus model route"),
        Line2D([0], [0], marker="s", ls="", color=gray, mfc="white", label="Boundary gauge"),
        Line2D([0], [0], marker="o", ls="", color=brown, label="Evaluation gauge"),
    ], loc="lower left", bbox_to_anchor=(0.0, 0.16), frameon=False, fontsize=9)

    axes = []
    by_gauge = {gauge: [row for row in pairs if row[0] == gauge] for gauge in HOLDOUTS}
    stage_ranges = {gauge: np.array([row[2:4] for row in points]) for gauge, points in by_gauge.items()}
    span = max(np.ptp(stages) for stages in stage_ranges.values()) + 0.65
    for i, gauge in enumerate(HOLDOUTS):
        axis = figure.add_subplot(grid[i, 1], sharex=axes[0] if axes else None)
        axes.append(axis)
        points = by_gauge[gauge]
        low = stage_ranges[gauge].min() - 0.3
        timestamps = [datetime.fromisoformat(row[1]) for row in points]
        axis.plot(timestamps, [row[3] for row in points], color=blue, lw=1.7, label="Metal")
        axis.scatter(timestamps, [row[2] for row in points], color=brown, s=13, zorder=3, label="Observed")
        axis.text(0.99, 0.95, NAMES[gauge], transform=axis.transAxes, va="top", ha="right", color=gray)
        axis.set_xlim(EVALUATE - timedelta(hours=20), END)
        axis.set_ylim(low, low + span)
        axis.yaxis.set_major_locator(MultipleLocator(3))
        axis.grid(axis="y", color="#e1e3e6", lw=0.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelbottom=i == len(HOLDOUTS) - 1, color=gray)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0., 1.), frameon=False, ncol=2, borderaxespad=0)
    axes[1].set_ylabel("Water-surface elevation (m)")
    ticks = [EVALUATE, *(datetime(1985, 3, day) for day in (1, 8, 15, 22, 29))]
    axes[-1].set_xticks(ticks)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[-1].set_xlabel("1985")
    for extension in ("png", "pdf"):
        figure.savefig(out / f"{name}_stage.{extension}", dpi=300, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("fetch")
    download.add_argument("source", type=Path)
    prep = commands.add_parser("prepare")
    prep.add_argument("source", type=Path)
    prep.add_argument("output", type=Path)
    prep.add_argument("--dx", type=float, default=500.)
    evaluate = commands.add_parser("score")
    evaluate.add_argument("output", type=Path)
    evaluate.add_argument("hydrographs", type=Path)
    evaluate.add_argument("name", choices=("first", "second"))
    evaluate.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.source)
    elif args.command == "prepare":
        prepare(args.source, args.output, args.dx)
    else:
        pairs = score(args.output, args.hydrographs, args.name)
        if args.plot:
            plot(args.output, args.name, pairs)


if __name__ == "__main__":
    main()
