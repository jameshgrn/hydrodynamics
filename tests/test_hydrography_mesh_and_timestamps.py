"""Tests for `Network.from_hydrography` (discretization, slope bed conditioning,
LineString snapping) and `datetime64` / `epoch` timestamp support."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import pytest
from shapely.geometry import LineString, Point

import hydro


def _reach_bed_and_stage(net: hydro.Network, reach: str) -> tuple[np.ndarray, np.ndarray]:
    idx = list(net._reaches).index(reach)
    cells = net._cells[idx]
    state = net._initial[idx]
    w = cells["width"]
    z = cells["side_slope"]
    a = state["area"]
    h = 2.0 * a / (w + np.sqrt(w * w + 4.0 * z * a))
    return cells["bed"].copy(), cells["bed"] + h


def test_from_hydrography_geopandas_slope_conditioning_and_point_snapping() -> None:
    # Projected metric CRS (UTM Zone 15N, metres):
    #   trib_nw (1,000 m) + trib_ne (1,000 m) -> upper_main (1,000 m) -> lower_main (1,500 m)
    gdf_reaches = gpd.GeoDataFrame(
        {
            "reach": ["trib_nw", "trib_ne", "upper_main", "lower_main"],
            "to_reach": ["upper_main", "upper_main", "lower_main", None],
            "slope": [3.0e-4, 2.0e-4, 1.5e-4, 1.0e-4],
            "width": [18.0, 16.0, 32.0, 36.0],
            "side_slope": [0.5, 0.5, 0.5, 0.5],
            "manning": [0.030, 0.030, 0.027, 0.026],
            "geometry": [
                LineString([(0.0, 2500.0), (0.0, 1500.0)]),
                LineString([(1000.0, 1500.0), (0.0, 1500.0)]),
                LineString([(0.0, 1500.0), (0.0, 500.0)]),
                LineString([(0.0, 500.0), (0.0, -1000.0)]),
            ],
        },
        crs="EPSG:32615",
    )

    # Unreferenced USGS gauge Points offset 35-45 m laterally from reach centerlines.
    gdf_gauges = gpd.GeoDataFrame(
        {
            "name": ["g_trib_ne_mid", "g_upper_mid", "g_lower_km1"],
            "geometry": [
                Point(500.0, 1535.0),  # 500 m along trib_ne (from (1000,1500) -> (0,1500))
                Point(-40.0, 1000.0),  # 500 m along upper_main
                Point(45.0, -500.0),  # 1,000 m along lower_main
            ],
        },
        crs="EPSG:32615",
    )

    boundaries = {
        "reach": ["trib_nw", "trib_ne", "lower_main"],
        "end": ["left", "left", "right"],
        "kind": ["discharge", "discharge", "stage"],
        "base": [25.0, 20.0, 7.8],
    }
    # Mix a snapped (x, y) point lateral inflow (no reach/distance_m!) with a distributed reach source.
    sources = {
        "name": ["outfall_pipe", "local_runoff"],
        "reach": [None, "lower_main"],
        "x": [25.0, np.nan],
        "y": [1000.0, np.nan],
        "base": [5.0, 4.0],
    }

    net = hydro.Network.from_hydrography(
        gdf_reaches,
        max_dx=250.0,
        outlet_bed=5.0,
        boundaries=boundaries,
        gauges=gdf_gauges,
        sources=sources,
        max_snap_distance_m=100.0,
    )

    assert [net._reaches[r].count for r in ("trib_nw", "trib_ne", "upper_main", "lower_main")] == [4, 4, 4, 6]
    assert net._serial_links == [("upper_main", "lower_main")]

    # Topological slope integration from outlet_bed = 5.0 m:
    # lower_main: 5.0 -> 5.15 m; upper_main: 5.15 -> 5.30 m; trib_nw: 5.30 -> 5.60 m; trib_ne: 5.30 -> 5.50 m.
    bed_nw, _ = _reach_bed_and_stage(net, "trib_nw")
    bed_ne, _ = _reach_bed_and_stage(net, "trib_ne")
    bed_up, _ = _reach_bed_and_stage(net, "upper_main")
    bed_lo, _ = _reach_bed_and_stage(net, "lower_main")
    assert float(bed_lo[-1]) == pytest.approx(5.0 + 0.5 * 250.0 * 1.0e-4)
    assert float(bed_up[-1] - bed_lo[0]) == pytest.approx(0.5 * 250.0 * (1.5e-4 + 1.0e-4))
    assert float(bed_nw[0]) > float(bed_ne[0]) > float(bed_up[0])

    # Verify snapped gauge locations.
    gauge_locs = {g.name: (g.reach, g.distance_m) for g in net._gauges}
    assert gauge_locs["g_trib_ne_mid"] == ("trib_ne", pytest.approx(500.0))
    assert gauge_locs["g_upper_mid"] == ("upper_main", pytest.approx(500.0))
    assert gauge_locs["g_lower_km1"] == ("lower_main", pytest.approx(1000.0))

    net.warm_start()
    assert net.inspect(duration=1800.0) == ()

    res = net.solve(duration=1800.0, sample_interval=300.0, backend="cpu", scheme="second")
    # Total steady outflow at lower_main = 25 + 20 + 5 + 4 = 54 m3/s; g_lower_km1 is at 2/3 of lower_main -> 50 + 2/3*4
    assert float(res.discharge[-1, 2]) == pytest.approx(50.0 + 4.0 * (1000.0 / 1500.0), rel=2e-3)
    assert float(np.max(np.abs(res.stage[-1] - res.stage[0]))) < 0.02
    assert res.volume_residual < 1e-11

    # Off-network gauge beyond max_snap_distance_m fails fast with reach and distance context.
    far_gauge = gpd.GeoDataFrame({"name": ["off_river"], "geometry": [Point(350.0, 1000.0)]}, crs="EPSG:32615")
    with pytest.raises(ValueError, match="350.00 m.*max_snap_distance_m"):
        hydro.Network.from_hydrography(
            gdf_reaches,
            boundaries=boundaries,
            gauges=far_gauge,
            max_snap_distance_m=100.0,
        )

    # Geographic CRS (degrees) without metric length_m must fail fast.
    geo_reaches = gdf_reaches.set_crs("EPSG:4326", allow_override=True)
    with pytest.raises(ValueError, match="geographic CRS"):
        hydro.Network.from_hydrography(geo_reaches, boundaries=boundaries)


def test_from_hydrography_bed_modes_and_validation_errors() -> None:
    reaches_up_dn = {
        "reach": ["r1", "r2"],
        "from_node": [10, 20],
        "to_node": [20, 30],
        "length_m": [600.0, 400.0],
        "dx": [200.0, 100.0],
        "up_bed": [2.6, 2.0],
        "dn_bed": [2.0, 1.6],
        "width": [12.0, 14.0],
        "initial_depth": [1.8, 1.8],
    }
    bounds = {
        "reach": ["r1", "r2"],
        "end": ["left", "right"],
        "kind": ["discharge", "stage"],
        "base": [15.0, 3.6],
    }
    net = hydro.Network.from_hydrography(reaches_up_dn, boundaries=bounds)
    assert [net._reaches["r1"].count, net._reaches["r2"].count] == [3, 4]
    net.warm_start()
    assert net.inspect() == ()

    # Single-reach flat bed mode with explicit cell count and no topology columns.
    single = hydro.Network.from_hydrography(
        {"reach": ["canal"], "length_m": [500.0], "cells": [5], "bed": [1.0], "width": [10.0]},
        boundaries={"reach": ["canal", "canal"], "end": ["left", "right"], "kind": ["wall", "wall"]},
    )
    assert single._reaches["canal"].count == 5

    # Validation errors: conflicting bed modes, negative slope, directed cycle, missing topology.
    with pytest.raises(ValueError, match="one bed mode"):
        hydro.Network.from_hydrography(
            {"reach": ["r"], "length_m": [100.0], "width": [10.0], "bed": [0.0], "slope": [1e-4]},
            boundaries={"reach": ["r", "r"], "end": ["left", "right"], "kind": ["wall", "wall"]},
        )
    with pytest.raises(ValueError, match="non-negative"):
        hydro.Network.from_hydrography(
            {"reach": ["r"], "length_m": [100.0], "width": [10.0], "slope": [-1e-4]},
            boundaries={"reach": ["r", "r"], "end": ["left", "right"], "kind": ["wall", "wall"]},
        )
    with pytest.raises(ValueError, match="cycle"):
        hydro.Network.from_hydrography(
            {
                "reach": ["a", "b"],
                "from_node": ["n1", "n2"],
                "to_node": ["n2", "n1"],
                "length_m": [100.0, 100.0],
                "width": [10.0, 10.0],
                "slope": [1e-3, 1e-3],
            }
        )
    with pytest.raises(ValueError, match="topology"):
        hydro.Network.from_hydrography(
            {"reach": ["a", "b"], "length_m": [100.0, 100.0], "width": [10.0, 10.0], "bed": [0.0, 0.0]}
        )


def test_datetime64_epoch_imperative_tabular_duckdb_polars_xarray_and_bundles(tmp_path: Path) -> None:
    # 1. Imperative API with nanosecond epoch, tz-aware Pandas DatetimeIndex (-06:00), and ISO strings.
    epoch_str = "2025-03-01T12:00:00.123456789Z"
    net = hydro.Network(epoch=epoch_str)
    net.add_reach(
        "main",
        dx=100.0,
        bed=np.linspace(1.0, 0.0, 20),
        width=20.0,
        side_slope=0.5,
        manning=0.028,
        initial_stage=3.0,
    )
    # 06:00-06:00 == 12:00Z!
    cst_times = pd.to_datetime(
        [
            "2025-03-01T06:00:00.123456789-06:00",
            "2025-03-01T08:00:00.123456789-06:00",
            "2025-03-01T10:00:00.123456789-06:00",
        ]
    )
    net.add_series_boundary("main", "left", "discharge", times=cst_times, values=[30.0, 45.0, 35.0])
    net.add_pulse_boundary("main", "right", "stage", base=2.8)
    net.add_lateral_series(
        "main",
        times=["2025-03-01T06:00:00.123456789-06:00", "2025-03-01T10:00:00.123456789-06:00"],
        values=[4.0, 8.0],
        name="storm_drain",
    )
    net.add_gauge("mid", "main", 1000.0)

    # Warm-start at +2h timestamp (Q_in = 45, Q_lat = 6 -> downstream Q = 51).
    net.warm_start(t0=datetime(2025, 3, 1, 14, 0, 0, tzinfo=timezone.utc) + timedelta(microseconds=123456))
    assert net.inspect(duration=np.timedelta64(4, "h")) == ()

    res = net.solve(duration=timedelta(hours=4), sample_interval=timedelta(minutes=30), backend="cpu")
    assert res.epoch == np.datetime64("2025-03-01T12:00:00.123456789", "ns")
    assert res.timestamps is not None
    assert len(res.timestamps) == 9
    assert res.timestamps[0] == np.datetime64("2025-03-01T12:00:00.123456789", "ns")
    assert res.timestamps[-1] == np.datetime64("2025-03-01T16:00:00.123456789", "ns")

    # Zero-copy DuckDB query on `timestamp` column via Arrow PyCapsule.
    con = duckdb.connect()
    rows = con.sql("SELECT COUNT(*), MIN(timestamp), MAX(timestamp) FROM res").fetchall()
    assert len(rows) == 1
    assert rows[0][0] == 9

    df_pd = res.to_dataframe()
    df_pl = pl.DataFrame(res)
    ds_xr = res.to_xarray()
    assert "timestamp" in df_pd.columns
    assert "timestamp" in df_pl.columns
    assert "timestamp" in ds_xr.coords
    assert ds_xr.attrs["epoch"] == epoch_str

    # Round-trip exact nanosecond epoch through to_tables/from_tables and save/load bundle.
    re_tbl = hydro.Network.from_tables(**net.to_tables())
    assert re_tbl.epoch == net.epoch
    bundle = net.save(tmp_path / "ts_bundle")
    re_bnd = hydro.Network.load(bundle)
    assert re_bnd.epoch == net.epoch

    # Ensemble timestamps & mixed-epoch rejection.
    ens = hydro.sweep_ensemble(
        net,
        {"run_id": ["low", "high"], "manning_scale": [0.9, 1.1]},
        duration=np.timedelta64(2, "h"),
        sample_interval=np.timedelta64(30, "m"),
        backend="cpu",
    )
    assert ens.epoch == net.epoch
    assert ens.timestamps is not None and len(ens.timestamps) == 5
    assert "timestamp" in ens.to_dataframe().columns
    assert "timestamp" in ens.to_polars().columns
    assert "timestamp" in ens.to_xarray().coords
    ens_counts = con.sql("SELECT run_id, COUNT(timestamp) FROM ens GROUP BY run_id ORDER BY run_id").fetchall()
    assert ens_counts == [("high", 5), ("low", 5)]

    net_no_epoch = hydro.Network()
    net_no_epoch.add_reach("r", dx=50.0, bed=0.0, width=10.0, initial_stage=2.0, cells=4)
    net_no_epoch.add_wall("r", "left")
    net_no_epoch.add_wall("r", "right")
    with pytest.raises(ValueError, match="same epoch"):
        hydro.solve_ensemble([net, net_no_epoch], duration=60.0, sample_interval=30.0, backend="cpu")

    # 2. Automatic epoch inference in from_hydrography when USGS starts 15 min earlier than NOAA.
    b_series_rel = con.sql(
        """
        SELECT 'main' AS reach, 'left' AS "end", 'discharge' AS kind,
               TIMESTAMPTZ '2025-05-01 11:45:00Z' AS timestamp, 25.0 AS value
        UNION ALL
        SELECT 'main', 'left', 'discharge', TIMESTAMPTZ '2025-05-01 15:00:00Z', 35.0
        UNION ALL
        SELECT 'main', 'right', 'stage', TIMESTAMPTZ '2025-05-01 12:00:00Z', 2.6
        UNION ALL
        SELECT 'main', 'right', 'stage', TIMESTAMPTZ '2025-05-01 15:00:00Z', 2.7
        """
    )
    auto_net = hydro.Network.from_hydrography(
        {"reach": ["main"], "length_m": [1000.0], "slope": [2e-4], "width": [18.0]},
        max_dx=200.0,
        boundary_series=b_series_rel,
        gauges={"gauge": ["mid"], "reach": ["main"], "distance_m": [500.0]},
    )
    assert auto_net.epoch == np.datetime64("2025-05-01T12:00:00", "ns")
    auto_net.warm_start()
    auto_res = auto_net.solve(duration=timedelta(hours=3), sample_interval=timedelta(hours=1), backend="cpu")
    assert auto_res.timestamps is not None
    assert auto_res.timestamps[0] == np.datetime64("2025-05-01T12:00:00", "ns")
    assert auto_res.timestamps[-1] == np.datetime64("2025-05-01T15:00:00", "ns")

    # 3. Timestamp validation errors.
    with pytest.raises(TypeError, match="epoch"):
        hydro.Network(epoch=12345)
    with pytest.raises(ValueError, match="NaT"):
        hydro.Network(epoch=np.datetime64("NaT", "ns"))
    with pytest.raises(ValueError, match="no epoch"):
        net_no_epoch.warm_start(t0="2025-05-01T00:00:00Z")
    with pytest.raises(ValueError, match="exactly one of 'time_s' or 'timestamp'"):
        hydro.Network.from_hydrography(
            {"reach": ["main"], "length_m": [200.0], "bed": [0.0], "width": [10.0]},
            boundaries={"reach": ["main"], "end": ["right"], "kind": ["wall"]},
            boundary_series={
                "reach": ["main", "main"],
                "end": ["left", "left"],
                "kind": ["discharge", "discharge"],
                "time_s": [0.0, 60.0],
                "timestamp": ["2025-05-01T00:00:00Z", "2025-05-01T00:01:00Z"],
                "value": [10.0, 12.0],
            },
        )


def test_serial_sliver_coalescing_physics_remapping_and_edges() -> None:
    """Verify min_reach_length_m coalesces headwater, interior, confluence-stub, and outlet slivers."""
    reaches = {
        "reach": [
            "m_head_sliver",
            "m_upper",
            "m_mid_sliver",
            "m_mid",
            "t_main",
            "t_mouth_sliver",
            "m_lower",
            "m_out_sliver",
        ],
        "from_node": [0, 1, 2, 3, 20, 21, 10, 11],
        "to_node": [1, 2, 3, 10, 21, 10, 11, 12],
        "slope": [4e-4] * 8,
        "width": [40.0, 40.0, 40.0, 40.0, 20.0, 20.0, 55.0, 55.0],
        "manning": [0.03] * 8,
        "geometry": [
            LineString([(0.0, 0.0), (30.0, 0.0)]),
            LineString([(30.0, 0.0), (1000.0, 0.0)]),
            LineString([(1000.0, 0.0), (1025.0, 0.0)]),
            LineString([(1025.0, 0.0), (2000.0, 0.0)]),
            LineString([(2000.0, 800.0), (2000.0, 45.0)]),
            LineString([(2000.0, 45.0), (2000.0, 0.0)]),
            LineString([(2000.0, 0.0), (2960.0, 0.0)]),
            LineString([(2960.0, 0.0), (3000.0, 0.0)]),
        ],
    }
    boundaries = {
        "reach": ["m_head_sliver", "t_main", "m_out_sliver"],
        "end": ["left", "left", "right"],
        "kind": ["discharge", "discharge", "stage"],
        "base": [60.0, 25.0, 3.5],
        "amplitude": [20.0, 0.0, 0.0],
        "start": [0.0, 0.0, 0.0],
        "duration": [900.0, 0.0, 0.0],
    }
    sources = {
        "name": ["sliver_runoff", "lower_span"],
        "reach": ["m_mid_sliver", "m_lower"],
        "base": [5.0, 3.0],
        "start_m": [None, 100.0],
        "end_m": [None, 500.0],
    }
    gauges = {
        "name": ["g_mid", "g_trib_mouth", "g_out"],
        "x": [1500.0, 2000.0, 2800.0],
        "y": [4.0, 20.0, -3.0],
    }

    net_raw = hydro.Network.from_hydrography(
        reaches,
        max_dx=250.0,
        min_reach_length_m=0.0,
        outlet_bed=0.0,
        boundaries=boundaries,
        sources=sources,
        gauges=gauges,
        max_snap_distance_m=25.0,
    )
    net_coal = hydro.Network.from_hydrography(
        reaches,
        max_dx=250.0,
        min_reach_length_m=150.0,
        outlet_bed=0.0,
        boundaries=boundaries,
        sources=sources,
        gauges=gauges,
        max_snap_distance_m=25.0,
    )

    case_raw = net_raw.to_case()
    case_coal = net_coal.to_case()
    assert float(case_raw.cells["dx"].min()) == pytest.approx(25.0)
    assert float(case_coal.cells["dx"].min()) >= 150.0
    assert len(net_coal._reaches) == 4  # 4 slivers (< 150 m) absorbed; 4 long reaches preserved

    net_raw.warm_start()
    net_coal.warm_start()
    res_raw = net_raw.solve(duration=3600.0, sample_interval=300.0, backend="cpu", scheme="second")
    res_coal = net_coal.solve(duration=3600.0, sample_interval=300.0, backend="cpu", scheme="second")

    # Coalescing 25-45 m slivers into ~250 m cells cuts explicit RK2 steps dramatically while matching physics.
    assert res_coal.steps < 0.25 * res_raw.steps
    assert res_coal.discharge[0, 2] == pytest.approx(60.0 + 25.0 + 5.0 + 3.0, abs=0.05)
    assert res_coal.discharge[-1, 2] == pytest.approx(60.0 + 25.0 + 5.0 + 3.0, abs=0.25)
    assert np.allclose(res_coal.stage, res_raw.stage, atol=0.02)
    assert np.allclose(res_coal.discharge, res_raw.discharge, rtol=0.02, atol=0.5)

    # Short coupler between two degree-3 junctions must NOT collapse across junctions.
    coupler_reaches = {
        "reach": ["in1", "in2", "coupler", "out1", "out2"],
        "from_node": [0, 1, 2, 3, 3],
        "to_node": [2, 2, 3, 4, 5],
        "length_m": [400.0, 400.0, 50.0, 400.0, 400.0],
        "bed": [0.0] * 5,
        "width": [20.0] * 5,
    }
    coupler_b = {
        "reach": ["in1", "in2", "out1", "out2"],
        "end": ["left", "left", "right", "right"],
        "kind": ["discharge", "discharge", "stage", "stage"],
        "base": [15.0, 15.0, 2.5, 2.5],
    }
    net_coupler = hydro.Network.from_hydrography(
        coupler_reaches,
        max_dx=200.0,
        min_reach_length_m=150.0,
        boundaries=coupler_b,
    )
    assert "coupler" in net_coupler._reaches
    assert len(net_coupler._reaches) == 5

    # Single short reach stays intact; negative/NaN min_reach_length_m fails fast.
    single = hydro.Network.from_hydrography(
        {"reach": ["only"], "length_m": [40.0], "bed": [0.0], "width": [10.0]},
        min_reach_length_m=200.0,
        boundaries={"reach": ["only", "only"], "end": ["left", "right"], "kind": ["wall", "wall"]},
    )
    assert len(single._reaches) == 1

    with pytest.raises(ValueError, match="min_reach_length_m"):
        hydro.Network.from_hydrography(
            {"reach": ["only"], "length_m": [40.0], "bed": [0.0], "width": [10.0]},
            min_reach_length_m=-10.0,
        )
    with pytest.raises(ValueError, match="min_reach_length_m"):
        hydro.Network.from_hydrography(
            {"reach": ["only"], "length_m": [40.0], "bed": [0.0], "width": [10.0]},
            min_reach_length_m=float("nan"),
        )
