"""Animate the surveyed bed, modeled stage and velocity, and gauged flood."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, median_filter

from diagnose import BANDS, PHASES, window


BLUE = "#176580"
ORANGE = "#b45225"
BROWN = "#795e3d"
INK = "#27313b"
GRAY = "#69747b"


def style(axis, y):
    axis.set_ylabel(y)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e7e9eb", linewidth=0.65)
    axis.set_axisbelow(True)


def render(out):
    case = json.loads((out / "case.json").read_text())
    with np.load(out / "plot_data.npz") as data:
        r, stage, velocity, dates = (data[k] for k in ("river_km", "stage", "velocity", "dates"))
    dates = pd.DatetimeIndex(dates)
    chainage = case["stations_m_from_sea"]
    hop = chainage["head_of_passes"] / 1000
    sea = case["sea_navd88_m"]
    upper = chainage["baton_rouge"] / 1000 - hop
    belle = chainage["belle_chasse"] / 1000 - hop
    survey = pd.read_csv(out / "survey_profile.csv")
    ground_km = survey.chainage_m.to_numpy() / 1000 - hop
    ground = median_filter(survey.survey_thalweg_m.to_numpy(), size=3, mode="nearest")
    # The endpoint stage is prescribed at the jetty. Upstream stage is the
    # value in the cell adjacent to the discharge boundary.
    surface_km = np.r_[upper, r, -hop]
    surface = np.column_stack((stage[:, 0], stage, np.full(len(dates), sea)))
    displayed_ground = np.interp(surface_km, ground_km, ground)
    cells = pd.read_csv(out / "cells.csv")
    speed = velocity.copy()
    for reach in cells.reach.unique():
        mask = (cells.reach == reach).to_numpy()
        distance = abs(np.diff(r[mask])).mean()
        speed[:, mask] = gaussian_filter1d(speed[:, mask], sigma=1.5 / distance, axis=1)
    low = window(dates, PHASES["early"])
    early = np.median(speed[low], axis=0)
    observed = pd.read_csv(out / "observed.csv", parse_dates=["date"])
    stages = observed.pivot(index="date", columns="gauge", values="stage_m_navd88")
    inflow = pd.read_csv(out / "inflow.csv", parse_dates=["date"])
    inflow["noon"] = inflow.date + pd.Timedelta(hours=12)
    q = np.interp(dates.view("int64"), inflow.noon.astype("int64"), inflow.discharge_m3_s)
    shown = np.flatnonzero((dates >= "2025-04-01") & (dates < "2025-05-25") & (dates.hour % 6 == 0))
    plateau = shown[np.isclose(q[shown], q[shown].max(), rtol=1e-6)]
    peak_index = int(plateau[len(plateau) // 2])

    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 1, figsize=(11.2, 7.6), gridspec_kw={"height_ratios": [1.8, 1.05, 0.8]})
    fig.subplots_adjust(left=0.10, right=0.965, top=0.87, bottom=0.09, hspace=0.81)
    profile, speeds, hydrograph = axes
    fig.text(0.10, 0.968, "Lower Mississippi · spring 2025 flood", color=INK, fontsize=16, va="top")
    date_label = fig.text(0.965, 0.969, "", color=INK, ha="right", va="top", fontsize=11)
    floor = 5 * np.floor((ground.min() - 2.) / 5.)
    profile.fill_between(ground_km, floor, ground, color="#d8c8ae", linewidth=0)
    profile.fill_between([-hop - 27, -hop], floor, sea, color="#c6e5ef", linewidth=0)
    profile.plot(ground_km, ground, color=BROWN, lw=1.05, zorder=3, label="Surveyed thalweg")
    stage_line, = profile.plot(surface_km, surface[0], color=BLUE, lw=1.85, zorder=4, label="Metal water surface")
    gauge_dots = profile.scatter([upper, belle], [0., 0.], color=ORANGE, marker="o", s=18, zorder=5,
                                 clip_on=False, label="USGS daily stage")
    profile.hlines(sea, -hop - 27, -hop, color=BLUE, lw=1.3)
    profile.vlines(-hop, floor, sea, color=GRAY, ls=":", lw=0.7)
    profile.text(-hop - 13.5, sea + 2, f"Gulf\n{sea:.2f} m", ha="center", va="bottom", color=INK, fontsize=8)
    profile.set(xlim=(upper + 10, -hop - 27), ylim=(floor, max(23., np.nanmax(stage) + 7.)))
    profile.set_xticks([350, 300, 250, 200, 150, 100, 50, 0])
    style(profile, "Elevation (m NAVD88)")
    profile.legend(loc="lower left", bbox_to_anchor=(-0.011, 1.02), frameon=False, ncol=3)
    for x, label, align in ((upper, "Baton Rouge", "left"), (belle, "Belle Chasse", "center"),
                            (0., "Head of Passes", "center")):
        profile.text(x, profile.get_ylim()[1] - 2., label, ha=align, va="top", fontsize=8.5, color=INK)

    speeds.plot(r, early, color=GRAY, ls="--", lw=1.0, label="Early April median")
    speed_line, = speeds.plot(r, speed[0], color=BLUE, lw=1.65, label="Replay velocity")
    for name, color in (("upper", "#deebef"), ("above_east_outlets", "#edf0ee"), ("delta", "#f2e6dc")):
        speeds.axvspan(*BANDS[name], color=color, alpha=0.8, zorder=0)
    for x in (39., 16.5, 0.):
        speeds.axvline(x, color=GRAY, ls=":", lw=0.7)
    speeds.set(xlim=(145., -hop), ylim=(0, 1.06 * speed[:, r <= 145.].max()),
               xlabel="River distance above Head of Passes (km)")
    speeds.set_xticks([140, 120, 100, 80, 60, 40, 20, 0, -20])
    style(speeds, "Mean velocity (m/s)")
    speeds.legend(loc="lower left", bbox_to_anchor=(-0.011, 1.02), frameon=False, ncol=2)
    speeds.text(39., 0.035 * speeds.get_ylim()[1], "Neptune + other outlets", ha="left", color=INK, fontsize=8)
    speeds.text(0., 0.035 * speeds.get_ylim()[1], "Southwest Pass", ha="left", color=INK, fontsize=8)

    hydrograph.plot(inflow.noon, inflow.discharge_m3_s / 1000, color=INK, lw=1.6)
    hydrograph.axvspan(pd.Timestamp(PHASES["early"][0]), pd.Timestamp(PHASES["early"][1]) + pd.Timedelta(days=1),
                       color="#deebef", zorder=0)
    hydrograph.axvspan(pd.Timestamp(PHASES["crest"][0]), pd.Timestamp(PHASES["crest"][1]) + pd.Timedelta(days=1),
                       color="#f2e6dc", zorder=0)
    cursor = hydrograph.axvline(dates[shown[0]], color=ORANGE, lw=1.25)
    hydrograph.set(xlim=(dates[shown[0]], dates[shown[-1]]), ylim=(11., 38.),
                   xlabel="Baton Rouge gauge · 2025")
    hydrograph.set_xticks(pd.date_range(dates[shown[0]].normalize(), dates[shown[-1]], freq="7D"))
    hydrograph.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    style(hydrograph, "Inflow (10³ m³/s)")
    water = None

    def update(i):
        nonlocal water
        date_label.set_text(f"{dates[i]:%b %d}    ·    {q[i]:,.0f} m³/s at Baton Rouge")
        stage_line.set_ydata(surface[i])
        if water is not None:
            water.remove()
        water = profile.fill_between(surface_km, displayed_ground, surface[i], color="#badde9",
                                     linewidth=0, zorder=2)
        y = stages.loc[dates[i].normalize(), ["baton_rouge", "belle_chasse"]].to_numpy()
        gauge_dots.set_offsets(np.column_stack(([upper, belle], y)))
        speed_line.set_ydata(speed[i])
        cursor.set_xdata([dates[i], dates[i]])

    frames = [shown[0]] * 22
    for i in shown:
        frames.extend([i] * (32 if i == peak_index else 1))
    frames.extend([shown[-1]] * 20)
    update(peak_index)
    fig.savefig(out / "crest.png", dpi=170, facecolor="white")
    animation = FuncAnimation(fig, update, frames=frames, cache_frame_data=False)
    writer = FFMpegWriter(fps=24, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    animation.save(out / "lower_mississippi_2025.mp4", writer=writer, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    render(parser.parse_args().output)
