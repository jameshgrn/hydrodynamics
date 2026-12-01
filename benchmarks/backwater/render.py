"""Render the simulated Metal profiles and the time-dependent transition."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.lines import Line2D
import numpy as np

from transition import (DAY, DAYS, INFLOW, LENGTH, MOUTH_DEPTH, SEA_LEVEL, WIDTH, bed, normal_depth,
                        read_samples, steady_profile, uniform_discharge)


BLUE = "#176a83"
ORANGE = "#b14d23"
INK = "#27313b"
GRAY = "#69717a"


def format_axis(axis, xlabel, ylabel):
    axis.set(xlabel=xlabel, ylabel=ylabel)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", lw=0.6, color="#e5e8eb")
    axis.set_axisbelow(True)


def profiles(out, times, distance, depth, discharge):
    figure, (depth_ax, speed_ax) = plt.subplots(1, 2, figsize=(10.2, 4.1))
    figure.subplots_adjust(left=0.083, right=0.97, top=0.84, bottom=0.17, wspace=0.33)
    x = distance / 1000
    dots = np.linspace(len(x) // 20, len(x) * 19 // 20, 9, dtype=int)
    for index, q, color, label in (
        (np.searchsorted(times, DAYS[1] * DAY), INFLOW[0], BLUE, "6,200 m³/s · M1"),
        (-1, INFLOW[-1], ORANGE, "42,000 m³/s · M2"),
    ):
        reference = steady_profile(q, distance)
        depth_ax.plot(x, depth[index], lw=1.8, color=color, label=label)
        depth_ax.scatter(x[dots], reference[dots], s=15, facecolor="white", edgecolor=color, zorder=4)
        depth_ax.axhline(normal_depth(q), ls="--", lw=0.9, color=color, alpha=0.72)
        speed_ax.plot(x, discharge[index] / (WIDTH * depth[index]), lw=1.8, color=color)
        speed_ax.scatter(x[dots], q / (WIDTH * reference[dots]), s=15,
                         facecolor="white", edgecolor=color, zorder=4)

    depth_ax.set_ylim(7.8, 34.2)
    speed_ax.set_ylim(0.3, 3.55)
    depth_ax.scatter(0., MOUTH_DEPTH, marker="o", color=INK, s=14, zorder=5, clip_on=False)
    depth_ax.annotate("Fixed mouth depth", (0., MOUTH_DEPTH), (-9, 0), textcoords="offset points",
                      va="center", ha="right", color=INK, fontsize=9)
    for axis, ylabel in ((depth_ax, "Water depth (m)"), (speed_ax, "Mean flow velocity (m/s)")):
        format_axis(axis, "Distance upstream of mouth (km)", ylabel)
        axis.set_xlim(LENGTH / 1000, 0.)
        axis.set_xticks([600, 400, 200, 0])
    legend, _ = depth_ax.get_legend_handles_labels()
    legend.extend([
        Line2D([], [], color=GRAY, lw=0.9, ls="--", label="Normal depth"),
        Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=GRAY, label="Steady reference"),
    ])
    figure.legend(handles=legend, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.50, 0.97))
    for ext in ("pdf", "png"):
        figure.savefig(out / f"profiles.{ext}", dpi=300, facecolor="white")
    plt.close(figure)


def animate(out, times, distance, depth, discharge):
    figure, (profile_ax, flow_ax) = plt.subplots(2, 1, figsize=(10, 6.4),
                                                 gridspec_kw={"height_ratios": [1.9, 1.]})
    figure.subplots_adjust(left=0.104, right=0.965, bottom=0.105, top=0.835, hspace=0.69)
    title = figure.text(0.104, 0.945, "", color=INK, fontsize=15, va="top")
    status = figure.text(0.965, 0.950, "", color=INK, fontsize=10, va="top", ha="right")
    x = np.r_[distance / 1000, 0.]
    channel_bed = bed(x * 1000)
    surface = np.column_stack((depth + channel_bed[:-1], np.full(len(times), SEA_LEVEL)))
    levels = np.linspace(0., 55., 11_001)
    uniform = np.interp(discharge, uniform_discharge(levels), levels)
    normal_surface = channel_bed + np.column_stack((uniform, uniform[:, -1]))
    sea_edge, plot_floor = -85., -29.
    profile_ax.fill_between([0., sea_edge], plot_floor, SEA_LEVEL, color="#c3e4ef", zorder=1)
    profile_ax.fill_between(x, plot_floor, channel_bed, color="#d9c8ad", zorder=1)
    actual, = profile_ax.plot(x, surface[0], color=BLUE, lw=1.9, zorder=4, label="Water surface")
    reference, = profile_ax.plot(x, normal_surface[0], color=GRAY, ls="--", lw=1.15,
                                 zorder=4, label="Normal-flow surface")
    profile_ax.plot(x, channel_bed, color="#795d3e", lw=1.45, zorder=4, label="River bed")
    profile_ax.hlines(SEA_LEVEL, sea_edge, 0., color=BLUE, lw=1.3, zorder=4)
    profile_ax.scatter(0., SEA_LEVEL, s=15, color=BLUE, zorder=5)
    profile_ax.vlines(0., plot_floor, SEA_LEVEL, color=GRAY, lw=0.7, ls=":", zorder=3)
    profile_ax.text(sea_edge / 2, SEA_LEVEL + 1.9, "Sea level\n0 m", ha="center",
                    va="bottom", color=INK, fontsize=9, zorder=5)
    format_axis(profile_ax, "Distance upstream of mouth (km)", "Elevation (m)")
    profile_ax.set(xlim=(LENGTH / 1000, sea_edge), ylim=(plot_floor, 43.))
    profile_ax.set_xticks([700, 600, 500, 400, 300, 200, 100, 0])
    profile_ax.legend(loc="lower left", bbox_to_anchor=(-0.013, 1.015), ncol=3, frameon=False)

    day = times / DAY
    threshold = uniform_discharge(MOUTH_DEPTH)
    mouth_flow = discharge[:, -1]
    switch_frame = int(np.argmin(np.abs(mouth_flow - threshold)))
    flow_ax.plot(day, np.interp(day, DAYS, INFLOW) / 1e3, color=INK, lw=1.6, label="Inflow")
    flow_ax.plot(day, mouth_flow / 1e3, color=BLUE, lw=1.6, label="Near mouth")
    flow_ax.axhline(threshold / 1e3, lw=1.0, ls="--", color=GRAY,
                    label="Steady switch threshold")
    cursor = flow_ax.axvline(day[0], color=ORANGE, lw=1.25)
    flow_ax.legend(loc="lower left", bbox_to_anchor=(-0.013, 1.015), ncol=3, frameon=False)
    format_axis(flow_ax, "Simulation day", "Discharge (10³ m³/s)")
    flow_ax.set(xlim=(day[0], day[-1]), ylim=(2., 46.))
    fills = []

    def update(i):
        if day[i] >= DAYS[-1] - 2:
            phase = "High flow · M2 drawdown"
        elif day[i] <= DAYS[1]:
            phase = "Low flow · M1 backwater"
        elif i == switch_frame:
            phase = "Mouth near normal depth"
        elif day[i] < DAYS[2]:
            phase = "Rising inflow"
        else:
            phase = "High inflow held"
        title.set_text(f"Day {day[i]:04.1f}    {phase}")
        status.set_text(f"Near-mouth flow  {mouth_flow[i]:,.0f} m³/s\n"
                        f"Normal depth  {uniform[i, -1]:.1f} m   ·   Mouth depth  {MOUTH_DEPTH:g} m")
        actual.set_ydata(surface[i])
        reference.set_ydata(normal_surface[i])
        cursor.set_xdata([day[i], day[i]])
        for fill in fills:
            fill.remove()
        fills[:] = [
            profile_ax.fill_between(x, channel_bed, surface[i], color="#c3e4ef", linewidth=0, zorder=2),
            profile_ax.fill_between(x, normal_surface[i], surface[i], where=surface[i] >= normal_surface[i],
                                    color=BLUE, alpha=0.23, interpolate=True, linewidth=0, zorder=3),
            profile_ax.fill_between(x, normal_surface[i], surface[i], where=surface[i] < normal_surface[i],
                                    color=ORANGE, alpha=0.21, interpolate=True, linewidth=0, zorder=3),
        ]

    frames = ([0] * 18 + list(range(switch_frame)) + [switch_frame] * 22
              + list(range(switch_frame + 1, len(day))) + [len(day) - 1] * 30)
    animation = FuncAnimation(figure, update, frames=frames, cache_frame_data=False)
    writer = FFMpegWriter(fps=24, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    animation.save(out / "coastal_switch.mp4", writer=writer, dpi=140)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10, "pdf.fonttype": 42})
    samples = read_samples(args.output / "hydrographs.csv")
    profiles(args.output, *samples)
    if args.video:
        animate(args.output, *samples)


if __name__ == "__main__":
    main()
