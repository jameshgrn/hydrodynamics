"""Compare the flood replay with gauges and measure downstream velocity changes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point

from replay import LEVELS, geometry, section_table
from survey import project


PHASES = {"early": ("2025-04-01", "2025-04-08"), "crest": ("2025-04-28", "2025-05-05")}
BANDS = {"upper": (90., 120.), "above_east_outlets": (40., 58.), "delta": (5., 15.),
         "southwest_inland": (-7., -2.), "southwest_near_gulf": (-27., -20.)}
G = 9.80665


def window(times, dates):
    return (times >= dates[0]) & (times < pd.Timestamp(dates[1]) + pd.Timedelta(days=1))


def load_model(out):
    case = json.loads((out / "case.json").read_text())
    cells = pd.read_csv(out / "cells.csv")
    frames = pd.read_csv(out / "hydrographs.csv")
    times = frames.time_s.unique()
    expected = np.tile(cells.gauge.to_numpy(), len(times))
    if not np.array_equal(frames.gauge.to_numpy(), expected):
        raise ValueError("hydrograph gauge order differs from the case")
    shape = len(times), len(cells)
    stage = frames.stage_m.to_numpy().reshape(shape)
    q = frames.discharge_m3_s.to_numpy().reshape(shape)
    dates = pd.Timestamp(case["start_local_noon"] + " 12:00:00") + pd.to_timedelta(times, unit="s")
    return case, cells, dates, stage, q


def speed_crosscheck(inputs, chainage, stage, q, n):
    _, source_chainage, table, _, _ = section_table(inputs, n)
    right = np.searchsorted(source_chainage, chainage)
    weight = (chainage - source_chainage[right - 1]) / (source_chainage[right] - source_chainage[right - 1])
    area = np.empty_like(stage)
    for i, j in enumerate(right):
        lo = np.interp(stage[:, i], LEVELS, table[j - 1, :, 0])
        hi = np.interp(stage[:, i], LEVELS, table[j, :, 0])
        area[:, i] = lo + weight[i] * (hi - lo)
    if (area <= 0).any():
        raise ValueError("survey gives a dry section at a modeled stage")
    return q / area


def phase_metrics(dates, river_km, speed, survey_speed, depth):
    metrics = {}
    for phase, limits in PHASES.items():
        include = window(dates, limits)
        by_band = {}
        for name, (lo, hi) in BANDS.items():
            where = (river_km >= lo) & (river_km <= hi)
            band = np.ix_(include, where)
            by_band[name] = {"modeled_velocity_m_s": float(np.median(speed[band])),
                             "survey_area_velocity_m_s": float(np.median(survey_speed[band])),
                             "modeled_hydraulic_depth_m": float(np.median(depth[band]))}
        metrics[phase] = by_band
    return metrics


def daily_model(dates, chainage, stage, q, location):
    levels = [np.interp(location, chainage[::-1], frame[::-1]) for frame in stage]
    discharge = [np.interp(location, chainage[::-1], frame[::-1]) for frame in q]
    frame = pd.DataFrame({"date": dates.normalize(), "model_stage_m": levels, "model_q_m3_s": discharge})
    return frame.groupby("date", as_index=False).mean()


def gauge_metrics(inputs, out, case, dates, chainage, stage, q):
    data = pd.read_csv(out / "observed.csv", parse_dates=["date"])
    checks = []
    joined = []
    for gauge, location in case["stations_m_from_sea"].items():
        if gauge == "head_of_passes":
            continue
        sim = daily_model(dates, chainage, stage, q, location)
        combined = sim.merge(data[data.gauge == gauge], on="date", validate="one_to_one")
        validation = combined.date.between("2025-04-01", "2025-05-24")
        heldout = combined[validation]
        error = (heldout.model_stage_m - heldout.stage_m_navd88).dropna()
        report = {"gauge": gauge, "stage_samples": len(error), "stage_rmse_m": float(np.sqrt(np.mean(error**2))),
                  "stage_bias_m": float(error.mean()),
                  "modeled_max_stage_m": float(heldout.model_stage_m.max()),
                  "observed_max_stage_m": float(heldout.stage_m_navd88.max())}
        if gauge == "belle_chasse":
            error = (heldout.model_q_m3_s - heldout.discharge_m3_s).dropna()
            report["q_rmse_m3_s"] = float(np.sqrt(np.mean(error**2)))
        checks.append(report)
        joined.append(combined)
    pd.concat(joined).to_csv(out / "gauge_comparison.csv", index=False)

    # Compare stage changes at Pilottown in its NOAA datum. The local MSL
    # and the NAVD88 survey need no absolute datum tie for this check.
    pilot = json.loads((inputs / "pilot_hourly.json").read_text())
    obs = pd.DataFrame(pilot["data"])
    obs["observed_stage_m"] = pd.to_numeric(obs.v, errors="coerce")
    obs["date"] = (pd.to_datetime(obs.t, utc=True).dt.tz_convert("America/Chicago")
                   .dt.tz_localize(None).dt.normalize())
    mean = obs.groupby("date", as_index=False).observed_stage_m.mean()
    with np.load(inputs / "transects.npz") as sampled:
        xy = sampled["xy"][:, sampled["xy"].shape[1] // 2]
        route = LineString(xy)
        gauge = Point(project([(float(pilot["metadata"]["lon"]), float(pilot["metadata"]["lat"]))])[0])
        offset = route.distance(gauge)
        location = route.project(gauge)
        d = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        location = np.interp(location, d, sampled["chainage"])
    if offset > 1500.:
        raise ValueError(f"Pilottown is {offset:.0f} m from the model route")
    pilot_series = daily_model(dates, chainage, stage, q, location).merge(mean, on="date", validate="one_to_one")
    for c in ("model_stage_m", "observed_stage_m"):
        base = pilot_series.loc[pilot_series.date.between(*PHASES["early"]), c].mean()
        pilot_series[c + "_anomaly"] = pilot_series[c] - base
    pilot_series.to_csv(out / "pilottown_comparison.csv", index=False)
    ev = pilot_series.date.between("2025-04-01", "2025-05-24")
    err = pilot_series.loc[ev, "model_stage_m_anomaly"] - pilot_series.loc[ev, "observed_stage_m_anomaly"]
    checks.append({"gauge": "pilottown", "chainage_m": location, "route_offset_m": offset,
                   "stage_change_rmse_m": float(np.sqrt(np.mean(err**2))),
                   "stage_change_bias_m": float(err.mean())})
    return checks


def diagnose(inputs, out):
    case, cells, dates, stage, q = load_model(out)
    s = cells.chainage_m.to_numpy()
    r = (s - case["stations_m_from_sea"]["head_of_passes"]) / 1000
    params = [cells[c].to_numpy() for c in ("invert_m", "width_m", "side_slope", "n")]
    area, width, _ = geometry(*params, stage)
    if not np.isfinite(stage).all() or (area <= 0).any():
        raise ValueError("invalid replay state")
    u = q / area
    depth = area / width
    survey_u = speed_crosscheck(inputs, s, stage, q, case["base_manning"])
    survey = pd.read_csv(out / "survey_profile.csv")
    survey_r = (survey.chainage_m - case["stations_m_from_sea"]["head_of_passes"]) / 1000
    fit_reach = (r >= 40.) & (r <= 120.)
    bed_reach = survey_r.between(40., 120.)
    slopes = {"survey_thalweg": float(np.polyfit(survey_r[bed_reach], survey.survey_thalweg_m[bed_reach], 1)[0])}
    for phase, limits in PHASES.items():
        median = np.median(stage[window(dates, limits)], axis=0)
        slopes[phase + "_water_surface"] = float(np.polyfit(r[fit_reach], median[fit_reach], 1)[0])
    metrics = {"phases": phase_metrics(dates, r, u, survey_u, depth),
               "band_limits_km_above_head_of_passes": BANDS,
               "slopes_40_to_120_km_above_hop_m_per_km": slopes,
               "max_sampled_froude": float(np.max(np.abs(u) / np.sqrt(G * depth))),
               "gauge_checks": gauge_metrics(inputs, out, case, dates, s, stage, q)}
    (out / "diagnostics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    np.savez_compressed(out / "plot_data.npz", river_km=r, stage=stage, q=q, velocity=u,
                        survey_area_velocity=survey_u, dates=dates.to_numpy())
    for phase, bands in metrics["phases"].items():
        print(phase, {k: round(v["modeled_velocity_m_s"], 3) for k, v in bands.items()},
              "survey area", {k: round(v["survey_area_velocity_m_s"], 3) for k, v in bands.items()})
    for gauge in metrics["gauge_checks"]:
        print(gauge)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    diagnose(args.inputs, args.output)
