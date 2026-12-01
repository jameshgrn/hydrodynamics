"""Prepare the gauged spring 2025 Lower Mississippi case for Metal."""

import argparse
import csv
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq, least_squares


FT = 0.3048
CFS = FT**3
DAY = 86_400
START = date(2025, 3, 20)
END = date(2025, 5, 25)
REACHES = ("upper", "olga", "venice", "southwest")
OUTLETS = ("east_passes", "lower_passes", "other_head_passes")
LEVELS = np.linspace(-2., 35., 186)


def gauges(inputs):
    archive = json.loads((inputs / "usgs_daily.json").read_text())["value"]["timeSeries"]
    records = {}
    for series in archive:
        _, station, parameter, statistic = series["name"].split(":")
        if statistic == "00003":
            values = series["values"][0]["value"]
            records[station, parameter] = {date.fromisoformat(v["dateTime"][:10]): float(v["value"])
                                           for v in values if float(v["value"]) >= 0}
    return records


def connected_section(offset, elevations, roughness, coastal):
    """Integrate wetted properties of the transect connected to its channel core."""
    valid = np.isfinite(elevations)
    if coastal:
        valid &= abs(offset) <= 650.
    candidates = np.flatnonzero(valid & (abs(offset) <= 330.))
    if not len(candidates):
        raise ValueError("survey transect lacks soundings near the channel axis")
    seed = candidates[np.argmin(elevations[candidates])]
    # Retain the surveyed span containing the channel. In the outer pass the
    # sounding limits close the section laterally.
    left = np.flatnonzero(~valid[:seed])
    right = np.flatnonzero(~valid[seed:])
    lo = left[-1] + 1 if len(left) else 0
    hi = seed + right[0] if len(right) else len(offset)
    z = elevations[lo:hi]
    center = seed - lo
    x = offset[lo:hi]
    if len(z) < 20 or z.min() >= -2:
        raise ValueError("survey transect lacks a connected channel")

    crest_left = np.maximum.accumulate(z[:center + 1][::-1])[::-1][1:]
    crest_right = np.maximum.accumulate(z[center:])[:-1]
    crest = np.r_[crest_left, crest_right]
    connected = LEVELS[:, None] > crest
    high = LEVELS[:, None] - np.minimum(z[1:], z[:-1])
    low = LEVELS[:, None] - np.maximum(z[1:], z[:-1])
    wet = np.where(low >= 0., 1., np.clip(high / np.maximum(high - low, 1e-12), 0., 1.))
    width = wet * np.diff(x) * connected
    area = np.sum(0.5 * (np.maximum(high, 0.) + np.maximum(low, 0.)) * width, axis=1)
    perimeter = np.sum(wet * np.hypot(np.diff(x), np.diff(z)) * connected, axis=1)
    perimeter += np.maximum(0., LEVELS - z[0]) * connected[:, 0]
    perimeter += np.maximum(0., LEVELS - z[-1]) * connected[:, -1]
    radius = np.divide(area, perimeter, out=np.zeros_like(area), where=perimeter > 0.)
    return np.column_stack((area, width.sum(axis=1), area * radius**(2 / 3) / roughness)), float(z.min())


def section_table(inputs, roughness):
    with np.load(inputs / "transects.npz") as data:
        chainage, offset, z, source = (data[key] for key in ("chainage", "offset", "elevation", "source"))
    stations = json.loads((inputs / "survey.json").read_text())["chainage_m"]
    table, thalweg = zip(*(connected_section(offset, row, roughness, s < stations["head_of_passes"])
                           for s, row in zip(chainage, z)))
    table = np.stack(table)
    # Smooth measured hydraulic properties over a 1 km sigma before fitting.
    # Keep the Southwest Pass separate across the branch junction.
    cut = int(np.searchsorted(chainage, stations["head_of_passes"]))
    for subset in (slice(0, cut), slice(cut, None)):
        table[subset] = gaussian_filter1d(table[subset], sigma=1000. / (chainage[1] - chainage[0]), axis=0)
    return stations, chainage, table, np.array(thalweg), np.any(source == 2, axis=1)


def geometry(bed, width, side, n, stage):
    h = np.maximum(stage - bed, 0.)
    area = h * (width + side * h)
    radius = area / (width + 2 * h * np.hypot(1., side))
    return area, width + 2 * side * h, area * radius**(2 / 3) / n


def estimate_stages(chainage, table, segment_edges, fractions, q, sea):
    stage = np.empty(len(chainage))
    stage[0] = sea
    for i in range(1, len(stage)):
        s = 0.5 * (chainage[i - 1] + chainage[i])
        fraction = fractions[np.searchsorted(segment_edges[1:-1], s)]
        flow = q * fraction
        below = stage[i - 1]
        ds = chainage[i] - chainage[i - 1]
        k_below = np.interp(below, LEVELS, table[i - 1, :, 2])

        def residual(z):
            k = np.interp(z, LEVELS, table[i, :, 2])
            return z - below - 0.5 * ds * ((flow / max(k, 1.))**2 + (flow / max(k_below, 1.))**2)

        stage[i] = brentq(residual, below, LEVELS[-1])
    return stage


def fit_pre_flood_roughness(records, stations, chainage, table, edges, remaining, sea, n):
    start, end = date(2025, 1, 5), date(2025, 3, 10)
    q = records["07374000", "00060"]
    br = records["07374000", "00065"]
    bc = records["07374525", "00065"]
    samples = []
    for i in range(0, (end - start).days + 1, 2):
        day = start + timedelta(days=i)
        previous, following = day - timedelta(days=1), day + timedelta(days=1)
        if day in br and day in bc and abs(q[following] - q[previous]) * CFS < 3500:
            samples.append((day, 0.5 * (q[day] + q[previous]) * CFS, br[day] * FT, (bc[day] - 6.58) * FT))
    if len(samples) < 12:
        raise ValueError("too few pre-flood days for a steady roughness fit")
    gauges_at = [stations[k] for k in ("baton_rouge", "belle_chasse")]
    blend = np.clip((chainage - stations["belle_chasse"] + 5000.) / 10000., 0., 1.)
    observed = np.array([s[2:] for s in samples])

    def multipliers(factors):
        lower, upper = factors
        return lower + (upper - lower) * blend

    def residual(factors):
        trial = table.copy()
        trial[:, :, 2] /= multipliers(factors)[:, None]
        stage = [np.interp(gauges_at, chainage, estimate_stages(chainage, trial, edges, remaining, s[1], sea))
                 for s in samples]
        return (stage - observed).ravel()

    fit = least_squares(residual, [0.85, 1.], bounds=([0.45, 0.55], [1.45, 1.50]), loss="soft_l1", f_scale=0.4)
    if not fit.success:
        raise ValueError("pre-flood roughness fit failed")
    note = {"window": [start.isoformat(), end.isoformat()], "dates": [s[0].isoformat() for s in samples],
            "manning_below_belle_chasse": n * fit.x[0], "manning_above_belle_chasse": n * fit.x[1],
            "steady_stage_rmse_m": np.sqrt(np.mean(residual(fit.x).reshape(-1, 2)**2, axis=0)).tolist()}
    return multipliers(fit.x), note


def fit_trapezoid(table, low, high, n):
    stages = np.linspace(low - 0.35, high + 0.35, 25)
    measured = np.array([np.interp(stages, LEVELS, a) for a in table.T])
    if (measured <= 0).any():
        raise ValueError("dry measured section in the fitting range")
    mid = len(stages) // 2
    bed_guess = min(stages[0] - 0.1, stages[mid] - measured[0, mid] / measured[1, mid])

    def residual(p):
        fitted = geometry(p[0], p[1], p[2], np.exp(p[3]), stages)
        e = np.log(np.array(fitted) / measured)
        return (np.array([1., 0.28, 0.8])[:, None] * e).ravel()

    params = least_squares(residual, [bed_guess, measured[1, mid], 0.5, np.log(n)],
                           bounds=([-90., 20., 0., np.log(0.008)],
                                   [stages[0] - 0.04, 4500., 400., np.log(0.12)]),
                           x_scale="jac", max_nfev=400)
    if not params.success:
        raise ValueError("trapezoid fit failed")
    result = params.x.copy()
    result[3] = np.exp(result[3])
    a, _, k = geometry(*result, stages)
    error = np.max(np.abs(np.array([a / measured[0] - 1., k / measured[2] - 1.])), axis=1)
    return result, error


def write_csv(path, header, rows):
    with path.open("w", newline="") as file:
        out = csv.writer(file)
        out.writerow(header)
        out.writerows(rows)


def prepare(inputs, out, dx, sea, roughness, east, lower, southwest, pre_flood_fit):
    if not (0 < dx < np.inf and 0 < roughness < np.inf and LEVELS[0] < sea < LEVELS[-1]
            and east > 0. and lower > 0. and 0 < southwest < 1. - east - lower):
        raise ValueError("invalid cell length, roughness, sea stage, or discharge partition")
    stations, s, table, thalweg, raw_sheets = section_table(inputs, roughness)
    hop = stations["head_of_passes"]
    edges = np.array([0., hop, hop + 16_500., hop + 39_000., s[-1]])
    remaining = np.array([southwest, 1. - east - lower, 1. - east, 1.])
    branch_fractions = (east, lower, remaining[1] - remaining[0])
    records = gauges(inputs)
    multipliers = np.ones(len(s))
    calibration = None
    if pre_flood_fit:
        multipliers, calibration = fit_pre_flood_roughness(records, stations, s, table, edges, remaining, sea, roughness)
        table[:, :, 2] /= multipliers[:, None]
    upstream = records["07374000", "00060"]
    days = (END - START).days
    dates = [START + timedelta(days=i) for i in range(-3, days + 1)]
    flow = np.array([upstream[d] * CFS for d in dates])
    q = flow[3:]
    initial = estimate_stages(s, table, edges, remaining, q[0], sea)
    low = estimate_stages(s, table, edges, remaining, q.min(), sea)
    high = estimate_stages(s, table, edges, remaining, q.max(), sea)
    fitted = [fit_trapezoid(t, lo, hi, roughness * factor)
              for t, lo, hi, factor in zip(table, low, high, multipliers)]
    params, error = (np.stack(x) for x in zip(*fitted))
    out.mkdir(parents=True, exist_ok=True)

    rows, gauges_out, geometry_rows = [], [], []
    case = (out / "case.txt").open("w")
    try:
        def line(*values):
            print(*values, file=case)

        line("hydro_case 1")
        line("time", days * DAY, 3 * 3600, 180)
        line("reaches", len(REACHES) + len(OUTLETS))
        for j, reach in enumerate(REACHES):
            k = len(REACHES) - 1 - j
            down, up = edges[k:k + 2]
            count = int(np.ceil((up - down) / dx))
            step = (up - down) / count
            centers = up - step * (np.arange(count) + 0.5)
            columns = np.column_stack([np.interp(centers, s, v) for v in params.T])
            start_stage = np.interp(centers, s, initial)
            line(reach, count)
            for i, (d, properties, stage) in enumerate(zip(centers, columns, start_stage)):
                gauge = f"{reach}_{i}"
                values = (step, *properties, stage, q[0] * remaining[k])
                line(*(f"{v:.13g}" for v in values))
                gauges_out.append((gauge, reach, up - d))
                geometry_rows.append((gauge, reach, d, *properties))
            rows.append((reach, up, down, count))

        # Short discharge ports represent the grouped distributary losses.
        # Their states are excluded from the longitudinal survey profile.
        for j, (name, fraction) in enumerate(zip(OUTLETS, branch_fractions)):
            d = edges[-2 - j]
            stage = np.interp(d, s, initial)
            line(name, 2)
            for _ in range(2):
                line(1000, -18., 1000., 0., 0.022, f"{stage:.13g}", f"{flow[1] * fraction:.13g}")
        line("junctions", len(OUTLETS))
        for j, name in enumerate(OUTLETS):
            line(REACHES[j], "right", REACHES[j + 1], "left", name, "left")
        line("boundaries", len(OUTLETS) + 2)
        line(REACHES[0], "left", "discharge", len(q))
        for i, value in enumerate(q):
            line(i * DAY, f"{value:.13g}")
        for name, fraction, lag in zip(OUTLETS, branch_fractions, (1.5, 1.75, 2.)):
            line(name, "right", "discharge", len(q))
            delayed = np.interp(np.arange(len(q)) - lag, np.arange(-3, len(q)), flow)
            for i, value in enumerate(delayed):
                line(i * DAY, f"{value * fraction:.13g}")
        line(REACHES[-1], "right", "stage", 2)
        line(0, sea)
        line(days * DAY, sea)
        line("gauges", len(gauges_out))
        for name, reach, distance in gauges_out:
            line(name, reach, f"{distance:.13g}")
    finally:
        case.close()

    write_csv(out / "cells.csv", ("gauge", "reach", "chainage_m", "invert_m", "width_m", "side_slope", "n"),
              geometry_rows)
    write_csv(out / "survey_profile.csv", ("chainage_m", "survey_thalweg_m", "raw_sw_sheet",
                                           "max_relative_area_error", "max_relative_conveyance_error"),
              zip(s, thalweg, raw_sheets.astype(int), *error.T))
    write_csv(out / "inflow.csv", ("date", "time_s", "discharge_m3_s"),
              zip(dates[3:], np.arange(len(q)) * DAY, q))
    write_csv(out / "observed.csv", ("date", "gauge", "stage_m_navd88", "discharge_m3_s"),
              ((day, name, (records[site, "00065"].get(day, np.nan) + offset) * FT,
                records[site, "00060"].get(day, np.nan) * CFS)
               for day in dates[3:] for site, name, offset in
               (("07374000", "baton_rouge", 0.), ("07374525", "belle_chasse", -6.58))))
    manifest = {"start_local_noon": START.isoformat(), "end_local_noon": END.isoformat(),
                "sea_navd88_m": sea, "base_manning": roughness, "stations_m_from_sea": stations,
                "pre_flood_roughness_fit": calibration,
                "outflow_fraction_of_baton_rouge": dict(zip(OUTLETS, branch_fractions)) | {"southwest": southwest},
                "main_reaches": rows, "cells": len(geometry_rows) + 2 * len(OUTLETS)}
    (out / "case.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{manifest['cells']} cells | peak Baton Rouge {q.max():,.0f} m³/s | "
          f"median max fit errors A/K {np.median(error, axis=0)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dx", type=float, default=1000.)
    parser.add_argument("--sea", type=float, default=0.3)
    parser.add_argument("--manning", type=float, default=0.025)
    parser.add_argument("--east-fraction", type=float, default=0.32)
    parser.add_argument("--lower-fraction", type=float, default=0.12)
    parser.add_argument("--southwest-fraction", type=float, default=0.24)
    parser.add_argument("--pre-flood-fit", action="store_true")
    a = parser.parse_args()
    prepare(a.inputs, a.output, a.dx, a.sea, a.manning, a.east_fraction, a.lower_fraction, a.southwest_fraction,
            a.pre_flood_fit)
