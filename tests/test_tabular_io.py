"""Tests for station metadata, derived hydraulics, and tabular/Arrow/DuckDB/xarray I/O."""

from __future__ import annotations

import warnings

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from shapely.geometry import LineString
import xarray as xr

import hydro


def test_duckdb_sql_topology_and_direct_result_query() -> None:
    con = duckdb.connect()
    # Build a 5-reach network with a 3-way confluence (in1, in2 -> mid) and a 3-way bifurcation (mid -> out1, out2).
    cells_rel = con.sql(
        """
        WITH reaches_cfg AS (
            SELECT 'in1' AS reach, 0 AS reach_ord, 20 AS n_cells, 40.0 AS dx, 0.6 AS bed, 10.0 AS width
            UNION ALL SELECT 'in2', 1, 20, 40.0, 0.6, 8.0
            UNION ALL SELECT 'mid', 2, 20, 40.0, 0.3, 16.0
            UNION ALL SELECT 'out1', 3, 20, 40.0, 0.0, 10.0
            UNION ALL SELECT 'out2', 4, 20, 40.0, 0.0, 10.0
        )
        SELECT
            r.reach,
            i AS cell_index,
            r.dx,
            r.bed,
            r.width,
            0.5 AS side_slope,
            0.03 AS manning,
            2.5 AS initial_stage,
            0.0 AS initial_discharge
        FROM reaches_cfg r
        CROSS JOIN generate_series(0, 19) AS t(i)
        ORDER BY r.reach_ord, i
        """
    )
    reaches_rel = con.sql(
        """
        SELECT 'in1' AS reach, 'n_in1' AS from_node, 'n_conf' AS to_node
        UNION ALL SELECT 'in2', 'n_in2', 'n_conf'
        UNION ALL SELECT 'mid', 'n_conf', 'n_bif'
        UNION ALL SELECT 'out1', 'n_bif', 'n_out1'
        UNION ALL SELECT 'out2', 'n_bif', 'n_out2'
        """
    )
    boundaries_rel = con.sql(
        """
        SELECT 'in1' AS reach, 'left' AS "end", 'discharge' AS kind, 0.0 AS base, 0.0 AS amplitude, 0.0 AS start, 0.0 AS duration
        UNION ALL SELECT 'in2', 'left', 'wall', 0.0, 0.0, 0.0, 0.0
        UNION ALL SELECT 'out1', 'right', 'stage', 2.5, 0.0, 0.0, 0.0
        UNION ALL SELECT 'out2', 'right', 'stage', 2.5, 0.0, 0.0, 0.0
        """
    )
    series_rel = con.sql(
        """
        SELECT 'in1' AS reach, 'left' AS "end", 0.0 AS time_s, 0.0 AS value
        UNION ALL SELECT 'in1', 'left', 900.0, 12.0
        UNION ALL SELECT 'in1', 'left', 300.0, 12.0
        """
    )
    gauges_rel = con.sql(
        """
        SELECT 'g_mid' AS gauge, 'mid' AS reach, 400.0 AS distance_m
        UNION ALL SELECT 'g_out1', 'out1', 200.0
        """
    )

    net = hydro.Network.from_tables(
        cells_rel,
        reaches=reaches_rel,
        boundaries=boundaries_rel,
        boundary_series=series_rel,
        gauges=gauges_rel,
    )
    res = net.solve(duration=900.0, sample_interval=180.0, backend="cpu", scheme="second")

    summary = con.sql(
        "SELECT gauge, MAX(stage_m) AS max_stage, MAX(froude) AS max_froude FROM res GROUP BY gauge ORDER BY gauge"
    ).fetchall()
    assert [row[0] for row in summary] == ["g_mid", "g_out1"]
    assert summary[0][1] > 2.5
    assert summary[0][2] > 0.0

    arrow_from_capsule = pa.table(res)
    pl_from_capsule = pl.DataFrame(res)
    assert isinstance(pl_from_capsule, pl.DataFrame)
    assert arrow_from_capsule.num_rows == len(res.times) * 2
    assert pl_from_capsule.shape == (len(res.times) * 2, 10)


def test_geopandas_pandas_polars_pyarrow_xarray_interop() -> None:
    n = 12
    gdf_cells = gpd.GeoDataFrame(
        {
            "reach": ["main"] * n,
            "dx": np.full(n, 50.0),
            "bed": np.full(n, 0.4),
            "width": np.full(n, 10.0),
            "side_slope": np.full(n, 0.5),
            "manning": np.full(n, 0.03),
            "initial_stage": np.full(n, 2.4),
            "geometry": [LineString([(i * 50.0, 0.0), ((i + 1) * 50.0, 0.0)]) for i in range(n)],
        }
    )
    df_bounds = pd.DataFrame(
        {
            "reach": ["main", "main"],
            "end": ["left", "right"],
            "kind": ["discharge", "stage"],
            "base": [10.0, 2.4],
            "amplitude": [5.0, 0.0],
            "start": [0.0, 0.0],
            "duration": [300.0, 0.0],
        }
    )
    pl_gauges = pl.DataFrame(
        {
            "name": ["g0", "g1"],
            "reach": ["main", "main"],
            "distance_m": [125.0, 450.0],
        }
    )

    net = hydro.Network.from_tables(
        gdf_cells,
        boundaries=df_bounds,
        gauges=pl_gauges,
    )
    res = net.solve(duration=300.0, sample_interval=60.0, backend="cpu", scheme="second")

    pdf = res.to_dataframe()
    assert list(pdf.columns) == [
        "time_s",
        "gauge",
        "reach",
        "distance_m",
        "bed_m",
        "stage_m",
        "depth_m",
        "discharge_m3_s",
        "velocity_m_s",
        "froude",
    ]
    assert len(pdf) == len(res.times) * 2

    pl_df = res.to_polars()
    assert pl_df.columns == list(pdf.columns)
    assert pl_df.height == len(pdf)

    arrow_tbl = res.to_arrow()
    assert arrow_tbl.schema.metadata is not None
    assert arrow_tbl.schema.metadata[b"device"].decode("utf-8") == res.device
    assert int(arrow_tbl.schema.metadata[b"steps"].decode("utf-8")) == res.steps
    assert float(arrow_tbl.schema.metadata[b"volume_residual"].decode("utf-8")) == res.volume_residual

    ds = res.to_xarray()
    assert isinstance(ds, xr.Dataset)
    assert dict(ds.sizes) == {"time": len(res.times), "gauge": 2}
    assert ds["stage"].attrs["units"] == "m"
    assert ds["discharge"].attrs["units"] == "m3 s-1"
    assert ds["velocity"].attrs["units"] == "m s-1"
    assert ds["froude"].attrs["units"] == "1"
    assert "reach" in ds.coords
    assert "distance_m" in ds.coords
    assert ds.attrs["steps"] == res.steps
    np.testing.assert_allclose(ds["stage"].to_numpy(), res.stage)
    np.testing.assert_allclose(ds["depth"].to_numpy(), res.depth)
    np.testing.assert_allclose(ds["discharge"].to_numpy(), res.discharge)
    np.testing.assert_allclose(ds["velocity"].to_numpy(), res.velocity)
    np.testing.assert_allclose(ds["froude"].to_numpy(), res.froude)

    # Also verify PyArrow RecordBatch ingestion works cleanly.
    rb_cells = pa.RecordBatch.from_pydict(
        {
            "reach": ["main"] * n,
            "dx": np.full(n, 50.0),
            "bed": np.full(n, 0.4),
            "width": np.full(n, 10.0),
            "initial_stage": np.full(n, 2.4),
        }
    )
    net_rb = hydro.Network.from_tables(rb_cells, boundaries=pa.Table.from_pandas(df_bounds))
    res_rb = net_rb.solve(duration=60.0, sample_interval=60.0, backend="cpu", scheme="second")
    assert res_rb.stage.shape == (2, 0)


def test_to_tables_from_tables_round_trip() -> None:
    net = hydro.Network()
    net.add_reach("a", dx=40.0, bed=0.6, width=8.0, side_slope=0.5, manning=0.03, initial_stage=2.5, cells=24)
    net.add_reach("b", dx=25.0, bed=0.3, width=14.0, side_slope=0.5, manning=0.03, initial_stage=2.5, cells=36)
    net.add_reach("c", dx=50.0, bed=0.0, width=22.0, side_slope=0.5, manning=0.03, initial_stage=2.5, cells=30)
    net.add_junction("a", "right", "b", "right", "c", "left")
    net.add_series_boundary(
        "a",
        "left",
        "discharge",
        times=[0.0, 300.0, 900.0, 1800.0],
        values=[0.0, 12.0, 12.0, 4.0],
    )
    net.add_wall("b", "left")
    net.add_pulse_boundary("c", "right", "stage", base=2.5, amplitude=0.2, start=100.0, duration=400.0)
    net.add_gauge("a_c9", "a", 380.0)
    net.add_gauge("a_mid", "a", 400.0)
    net.add_reach_gauges("b", distances_m=[0.0, 450.0, 900.0], prefix="b_")

    tables = net.to_tables()
    assert set(tables) == {"cells", "junctions", "boundaries", "boundary_series", "gauges"}
    rebuilt = hydro.Network.from_tables(**tables)

    orig_res = net.solve(duration=1800.0, sample_interval=180.0, backend="cpu", scheme="second")
    round_res = rebuilt.solve(duration=1800.0, sample_interval=180.0, backend="cpu", scheme="second")

    assert round_res.stations == orig_res.stations
    assert np.array_equal(round_res.stage, orig_res.stage)
    assert np.array_equal(round_res.discharge, orig_res.discharge)
    assert np.array_equal(round_res.final_area, orig_res.final_area)
    assert np.array_equal(round_res.final_discharge, orig_res.final_discharge)


def test_derived_hydraulics_and_dry_cells_and_low_level_solve() -> None:
    stations = (
        hydro.GaugeStation(
            name="wet",
            bed_m=1.0,
            width_m=10.0,
            side_slope=0.5,
            location=hydro.GaugeLocation(reach="r", distance_m=25.0),
        ),
        hydro.GaugeStation(
            name="dry",
            bed_m=2.0,
            width_m=8.0,
            side_slope=0.0,
            location=hydro.GaugeLocation(reach="r", distance_m=75.0),
        ),
        hydro.GaugeStation(
            name="near_dry",
            bed_m=1.0,
            width_m=4.0,
            side_slope=1.0,
            location=hydro.GaugeLocation(reach="r", distance_m=125.0),
        ),
    )
    res = hydro.Result(
        device="cpu",
        steps=1,
        gpu_seconds=0.0,
        boundary_volume=0.0,
        gross_boundary_volume=0.0,
        volume_residual=0.0,
        times=np.array([0.0, 10.0]),
        stage=np.array([[3.0, 2.0, 1.0 + hydro.DRY_DEPTH * 0.5], [3.0, 1.8, 1.0]]),
        discharge=np.array([[44.0, 1.0, 0.001], [0.0, 0.0, 0.0]]),
        final_area=np.zeros(3),
        final_discharge=np.zeros(3),
        stations=stations,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        depth = res.depth
        area = res.area
        top_width = res.top_width
        velocity = res.velocity
        froude = res.froude

    # Wet cell at t=0: h=2.0, A = 2*(10 + 0.5*2) = 22.0, B = 10 + 2*0.5*2 = 12.0, u = 44/22 = 2.0
    assert depth[0, 0] == pytest.approx(2.0)
    assert area[0, 0] == pytest.approx(22.0)
    assert top_width[0, 0] == pytest.approx(12.0)
    assert velocity[0, 0] == pytest.approx(2.0)
    expected_c = np.sqrt(hydro.GRAVITY * 22.0 / 12.0)
    assert froude[0, 0] == pytest.approx(2.0 / expected_c)

    # Dry and below-DRY_DEPTH cells must yield exactly 0 velocity & Froude without NaN or warnings.
    assert depth[1, 1] == 0.0
    assert velocity[0, 1] == 0.0
    assert velocity[1, 1] == 0.0
    assert velocity[0, 2] == 0.0
    assert froude[0, 1] == 0.0
    assert froude[1, 1] == 0.0
    assert froude[0, 2] == 0.0
    assert not np.isnan(velocity).any()
    assert not np.isnan(froude).any()

    # Low-level solve produces stations with location=None and Arrow nulls for reach/distance_m.
    net = hydro.Network()
    net.add_reach("r", dx=20.0, bed=0.0, width=5.0, side_slope=0.5, initial_stage=1.5, cells=4)
    net.add_wall("r", "left")
    net.add_wall("r", "right")
    case = net.to_case()
    case.gauges = np.array([1, 2], dtype=np.uint32)
    low_res = hydro.solve(case, duration=60.0, sample_interval=30.0, backend="cpu", scheme="first")
    assert low_res.gauge_names == ("cell_1", "cell_2")
    assert all(s.location is None for s in low_res.stations)
    low_arrow = low_res.to_arrow()
    assert low_arrow["reach"].null_count == len(low_res.times) * 2
    assert low_arrow["distance_m"].null_count == len(low_res.times) * 2
    low_ds = low_res.to_xarray()
    assert "reach" not in low_ds.coords
    assert "distance_m" not in low_ds.coords


def test_empty_gauges_result_exports() -> None:
    net = hydro.Network()
    net.add_reach("r", dx=20.0, bed=0.0, width=5.0, initial_stage=1.5, cells=4)
    net.add_wall("r", "left")
    net.add_wall("r", "right")
    res = net.solve(duration=60.0, sample_interval=30.0, backend="cpu", scheme="second")
    t_len = len(res.times)
    assert res.gauge_names == ()
    assert res.depth.shape == (t_len, 0)
    assert res.area.shape == (t_len, 0)
    assert res.top_width.shape == (t_len, 0)
    assert res.velocity.shape == (t_len, 0)
    assert res.froude.shape == (t_len, 0)
    assert len(res.to_dataframe()) == 0
    assert res.to_arrow().num_rows == 0
    assert res.to_polars().height == 0
    ds = res.to_xarray()
    assert dict(ds.sizes) == {"time": t_len, "gauge": 0}


def test_from_tables_cell_index_sorting_and_validation_errors() -> None:
    ordered_cells = {
        "reach": ["r1", "r1", "r1", "r1"],
        "dx": [20.0, 20.0, 20.0, 20.0],
        "bed": [0.4, 0.3, 0.2, 0.1],
        "width": [10.0, 10.0, 10.0, 10.0],
        "initial_stage": [2.0, 2.0, 2.0, 2.0],
    }
    bounds = {
        "reach": ["r1", "r1"],
        "end": ["left", "right"],
        "kind": ["wall", "wall"],
    }
    shuffled_cells = {
        "reach": ["r1", "r1", "r1", "r1"],
        "cell_index": [2, 0, 3, 1],
        "dx": [20.0, 20.0, 20.0, 20.0],
        "bed": [0.2, 0.4, 0.1, 0.3],
        "width": [10.0, 10.0, 10.0, 10.0],
        "initial_stage": [2.0, 2.0, 2.0, 2.0],
    }
    res_ord = hydro.Network.from_tables(ordered_cells, boundaries=bounds).solve(
        duration=60.0, sample_interval=30.0, backend="cpu", scheme="second"
    )
    res_shuf = hydro.Network.from_tables(shuffled_cells, boundaries=bounds).solve(
        duration=60.0, sample_interval=30.0, backend="cpu", scheme="second"
    )
    assert np.array_equal(res_ord.final_area, res_shuf.final_area)

    # Interleaved reach rows without cell_index must fail.
    interleaved_cells = {
        "reach": ["r1", "r2", "r1", "r2"],
        "dx": [20.0, 20.0, 20.0, 20.0],
        "bed": [0.0, 0.0, 0.0, 0.0],
        "width": [5.0, 5.0, 5.0, 5.0],
        "initial_stage": [1.0, 1.0, 1.0, 1.0],
    }
    with pytest.raises(ValueError, match="not contiguous"):
        hydro.Network.from_tables(interleaved_cells)

    # Passing both reaches and junctions must fail.
    with pytest.raises(ValueError, match="not both"):
        hydro.Network.from_tables(
            ordered_cells,
            reaches={"reach": ["r1"], "from_node": ["a"], "to_node": ["b"]},
            junctions={"reach_1": [], "end_1": [], "reach_2": [], "end_2": [], "reach_3": [], "end_3": []},
        )

    # Consistent degree-2 node wires a serial link; opposing orientations fail naming the node.
    two_cells = {
        "reach": ["r1", "r1", "r2", "r2"],
        "dx": [20.0, 20.0, 20.0, 20.0],
        "bed": [0.0, 0.0, 0.0, 0.0],
        "width": [5.0, 5.0, 5.0, 5.0],
        "initial_stage": [1.0, 1.0, 1.0, 1.0],
    }
    serial_net = hydro.Network.from_tables(
        two_cells,
        reaches={"reach": ["r1", "r2"], "from_node": ["n0", "n_mid"], "to_node": ["n_mid", "n2"]},
        boundaries={"reach": ["r1", "r2"], "end": ["left", "right"], "kind": ["wall", "wall"]},
    )
    assert serial_net._serial_links == [("r1", "r2")]
    with pytest.raises(ValueError, match="n_mid.*degree 2"):
        hydro.Network.from_tables(
            two_cells,
            reaches={"reach": ["r1", "r2"], "from_node": ["n0", "n2"], "to_node": ["n_mid", "n_mid"]},
            boundaries={"reach": ["r1", "r2"], "end": ["left", "left"], "kind": ["wall", "wall"]},
        )

    # Mixed-orientation degree-4 node auto-splits; single-sided degree-4 node fails naming the node.
    four_cells = {
        "reach": ["r1", "r2", "r3", "r4"],
        "dx": [20.0, 20.0, 20.0, 20.0],
        "bed": [0.0, 0.0, 0.0, 0.0],
        "width": [5.0, 5.0, 5.0, 5.0],
        "initial_stage": [1.0, 1.0, 1.0, 1.0],
    }
    hub_net = hydro.Network.from_tables(
        four_cells,
        reaches={
            "reach": ["r1", "r2", "r3", "r4"],
            "from_node": ["n1", "n2", "n_hub", "n_hub"],
            "to_node": ["n_hub", "n_hub", "n3", "n4"],
        },
        boundaries={
            "reach": ["r1", "r2", "r3", "r4"],
            "end": ["left", "left", "right", "right"],
            "kind": ["wall", "wall", "wall", "wall"],
        },
    )
    assert len(hub_net._junctions) == 2
    with pytest.raises(ValueError, match="n_hub.*degree 4"):
        hydro.Network.from_tables(
            four_cells,
            reaches={
                "reach": ["r1", "r2", "r3", "r4"],
                "from_node": ["n1", "n2", "n3", "n4"],
                "to_node": ["n_hub", "n_hub", "n_hub", "n_hub"],
            },
        )

    # Unassigned boundary port must fail immediately inside from_tables.
    with pytest.raises(ValueError, match="unassigned"):
        hydro.Network.from_tables(
            ordered_cells,
            boundaries={"reach": ["r1"], "end": ["left"], "kind": ["wall"]},
        )

    # Conflicting boundary_series amplitude or kind must fail.
    with pytest.raises(ValueError, match="amplitude"):
        hydro.Network.from_tables(
            ordered_cells,
            boundaries={
                "reach": ["r1", "r1"],
                "end": ["left", "right"],
                "kind": ["discharge", "wall"],
                "base": [0.0, 0.0],
                "amplitude": [5.0, 0.0],
                "start": [0.0, 0.0],
                "duration": [60.0, 0.0],
            },
            boundary_series={
                "reach": ["r1", "r1"],
                "end": ["left", "left"],
                "time_s": [0.0, 60.0],
                "value": [0.0, 1.0],
            },
        )

    # cell_index gaps must fail.
    with pytest.raises(ValueError, match="cell_index"):
        hydro.Network.from_tables(
            {
                "reach": ["r1", "r1"],
                "cell_index": [0, 2],
                "dx": [20.0, 20.0],
                "bed": [0.0, 0.0],
                "width": [5.0, 5.0],
                "initial_stage": [1.0, 1.0],
            },
            boundaries=bounds,
        )
