"""Tests for batched ensemble simulation and table-driven parameter sweeps."""

from __future__ import annotations

import duckdb
import numpy as np
import polars as pl
import pyarrow as pa
import pytest
import xarray as xr

import hydro
from hydro._ensemble import EnsembleResult, solve_ensemble, sweep_ensemble


def _make_junction_network() -> hydro.Network:
    """Build a 3-reach network with discordant dx, series+pulse+wall boundaries, and interpolated gauges."""
    net = hydro.Network()
    net.add_reach(
        "a",
        dx=40.0,
        bed=0.6,
        width=8.0,
        side_slope=0.5,
        manning=0.03,
        initial_stage=2.5,
        cells=24,
    )
    net.add_reach(
        "b",
        dx=25.0,
        bed=0.3,
        width=14.0,
        side_slope=0.5,
        manning=0.03,
        initial_stage=2.5,
        cells=36,
    )
    net.add_reach(
        "c",
        dx=50.0,
        bed=0.0,
        width=22.0,
        side_slope=0.5,
        manning=0.03,
        initial_stage=2.5,
        cells=30,
    )
    net.add_junction("a", "right", "b", "right", "c", "left")
    net.add_series_boundary(
        "a",
        "left",
        "discharge",
        times=[0.0, 300.0, 900.0, 1800.0],
        values=[0.0, 12.0, 12.0, 4.0],
    )
    net.add_pulse_boundary("b", "left", "discharge", base=2.0, amplitude=3.0, start=120.0, duration=480.0)
    net.add_pulse_boundary("c", "right", "stage", base=2.5)

    # Mix cell-center and interpolated gauges across reaches
    net.add_gauge("a_c9", "a", 380.0)
    net.add_gauge("a_mid", "a", 400.0)
    net.add_gauge("b_mid", "b", 450.0)
    net.add_gauge("c_mid", "c", 750.0)
    return net


def _make_single_reach_network(*, cells: int = 20, with_wall: bool = False) -> hydro.Network:
    net = hydro.Network()
    net.add_reach(
        "main",
        dx=50.0,
        bed=0.5,
        width=10.0,
        side_slope=0.5,
        manning=0.03,
        initial_stage=2.5,
        cells=cells,
    )
    net.add_pulse_boundary("main", "left", "discharge", base=8.0, amplitude=6.0, start=0.0, duration=600.0)
    if with_wall:
        net.add_wall("main", "right")
    else:
        net.add_pulse_boundary("main", "right", "stage", base=2.5)
    net.add_gauge("g0", "main", 225.0)
    net.add_gauge("g1", "main", 500.0)
    return net


def test_bit_exact_identical_twins() -> None:
    net = _make_junction_network()
    single = net.solve(duration=1800.0, sample_interval=180.0, backend="cpu", scheme="second")
    ens = solve_ensemble(
        [net, net, net],
        duration=1800.0,
        sample_interval=180.0,
        backend="cpu",
        scheme="second",
    )

    assert isinstance(ens, EnsembleResult)
    assert ens.run_ids == ("run_0", "run_1", "run_2")
    assert len(ens.results) == 3
    assert ens.steps == single.steps
    assert ens.total_volume_residual < 1e-12

    for member in ens.results:
        assert member.stations == single.stations
        assert np.array_equal(member.times, single.times)
        assert np.array_equal(member.stage, single.stage)
        assert np.array_equal(member.discharge, single.discharge)
        assert np.array_equal(member.final_area, single.final_area)
        assert np.array_equal(member.final_discharge, single.final_discharge)


def test_sweep_duckdb_calibration_and_exports_and_immutability() -> None:
    base_net = _make_junction_network()
    # Snapshot internal buffers to verify zero mutation
    cells_snap = [arr.copy() for arr in base_net._cells]
    init_snap = [arr.copy() for arr in base_net._initial]
    bounds_snap = list(base_net._boundaries)
    samples_snap = [arr.copy() for arr in base_net._boundary_samples]

    con = duckdb.connect()
    scales = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]
    params_rel = con.sql(
        "SELECT 'm_' || CAST(i AS VARCHAR) AS run_id, scale AS manning_scale "
        "FROM (VALUES " + ", ".join(f"({i}, {s})" for i, s in enumerate(scales)) + ") AS t(i, scale)"
    )

    observed = base_net.solve(duration=1200.0, sample_interval=120.0, backend="cpu", scheme="second")

    ens_res = sweep_ensemble(
        base_net,
        params_rel,
        duration=1200.0,
        sample_interval=120.0,
        backend="cpu",
        scheme="second",
    )

    # Base network must remain completely untouched
    for a, b in zip(base_net._cells, cells_snap):
        assert np.array_equal(a, b)
    for a, b in zip(base_net._initial, init_snap):
        assert np.array_equal(a, b)
    assert base_net._boundaries == bounds_snap
    for a, b in zip(base_net._boundary_samples, samples_snap):
        assert np.array_equal(a, b)

    t_count = len(observed.times)
    g_count = len(observed.stations)
    assert ens_res.run_ids == tuple(f"m_{i}" for i in range(8))
    assert ens_res.stage.shape == (8, t_count, g_count)
    assert ens_res.depth.shape == (8, t_count, g_count)
    assert ens_res.discharge.shape == (8, t_count, g_count)
    assert ens_res.velocity.shape == (8, t_count, g_count)
    assert ens_res.froude.shape == (8, t_count, g_count)
    assert ens_res.times.shape == (t_count,)

    # Direct DuckDB SQL calibration query over EnsembleResult via __arrow_c_stream__
    ranked = con.sql(
        """
        SELECT
            e.run_id,
            SQRT(AVG(POWER(e.stage_m - o.stage_m, 2))) AS rmse
        FROM ens_res e
        JOIN observed o
          ON e.time_s = o.time_s AND e.gauge = o.gauge
        GROUP BY e.run_id
        ORDER BY rmse ASC
        """
    ).fetchall()
    assert len(ranked) == 8
    assert ranked[0][0] == "m_3"
    # Shared global CFL dt across packed realizations differs slightly from standalone solve
    assert ranked[0][1] < 1e-5
    assert ranked[0][1] < 0.01 * ranked[1][1]

    # Verify Arrow, Pandas, Polars, and xarray exports
    arrow_tbl = ens_res.to_arrow()
    expected_cols = [
        "run_id",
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
    assert arrow_tbl.column_names == expected_cols
    assert arrow_tbl.schema.field("run_id").type == pa.string()
    assert arrow_tbl.schema.field("run_id").nullable is False
    assert arrow_tbl.num_rows == 8 * t_count * g_count

    pdf = ens_res.to_dataframe()
    assert list(pdf.columns) == expected_cols
    assert len(pdf) == 8 * t_count * g_count

    pl_df = ens_res.to_polars()
    assert isinstance(pl_df, pl.DataFrame)
    assert pl_df.columns == expected_cols
    assert pl_df.height == 8 * t_count * g_count

    ds = ens_res.to_xarray()
    assert isinstance(ds, xr.Dataset)
    assert ds["stage"].dims == ("run", "time", "gauge")
    assert dict(ds.sizes) == {"run": 8, "time": t_count, "gauge": g_count}
    assert list(ds.coords["run"].to_numpy()) == list(ens_res.run_ids)
    np.testing.assert_allclose(ds["stage"].to_numpy(), ens_res.stage)
    np.testing.assert_allclose(ds["discharge"].to_numpy(), ens_res.discharge)
    np.testing.assert_allclose(ds["depth"].to_numpy(), ens_res.depth)
    np.testing.assert_allclose(ds["velocity"].to_numpy(), ens_res.velocity)
    np.testing.assert_allclose(ds["froude"].to_numpy(), ens_res.froude)


def test_sweep_all_supported_parameter_columns() -> None:
    base_net = _make_junction_network()
    params = {
        "run_id": ["baseline", "perturbed"],
        "manning": [0.03, 0.04],
        "manning:b": [0.03, 0.05],
        "bed_offset": [0.0, 0.5],
        "bed_offset:c": [0.0, 1.0],
        "width_scale": [1.0, 1.5],
        "width_scale:a": [1.0, 2.0],
        "inflow_scale": [1.0, 1.25],
        "boundary_scale:c:right": [1.0, 1.1],
    }

    ens = sweep_ensemble(
        base_net,
        params,
        duration=360.0,
        sample_interval=180.0,
        backend="cpu",
        scheme="second",
    )
    baseline_ref = base_net.solve(duration=360.0, sample_interval=180.0, backend="cpu", scheme="second")

    # Row 0 matches baseline closely (shared global CFL dt is governed by Row 1's faster wave speed)
    np.testing.assert_allclose(ens.results[0].stage, baseline_ref.stage, atol=1e-4)
    np.testing.assert_allclose(ens.results[0].discharge, baseline_ref.discharge, atol=1e-3)

    # Row 1 shifts bed_m while keeping initial water depth unchanged, and scales width_m
    ds = ens.to_xarray()
    assert ds["bed_m"].dims == ("run", "gauge")
    assert ds["width_m"].dims == ("run", "gauge")
    np.testing.assert_allclose(ens.depth[1, 0], ens.depth[0, 0], atol=1e-12)
    # Gauges: a_c9, a_mid (reach a: bed +0.5, width *2.0), b_mid (reach b: bed +0.5, width *1.5), c_mid (reach c: bed +1.0)
    np.testing.assert_allclose(
        [s.bed_m for s in ens.results[1].stations],
        [1.1, 1.1, 0.8, 1.0],
    )
    np.testing.assert_allclose(
        [s.width_m for s in ens.results[1].stations],
        [16.0, 16.0, 21.0, 33.0],
    )
    # Initial stage shifted by exact bed offset
    np.testing.assert_allclose(ens.stage[1, 0] - ens.stage[0, 0], [0.5, 0.5, 0.5, 1.0], atol=1e-12)


def test_heterogeneous_ensemble_and_validation_errors() -> None:
    net1 = _make_single_reach_network(cells=16)
    net2 = _make_single_reach_network(cells=24)
    net2.add_gauge("g2", "main", 800.0)

    het = solve_ensemble(
        [net1, net2],
        run_ids=["short", "long"],
        duration=300.0,
        sample_interval=150.0,
        backend="cpu",
        scheme="second",
    )
    assert het.results[0].stage.shape == (3, 2)
    assert het.results[1].stage.shape == (3, 3)

    with pytest.raises(ValueError, match="uniform gauge count"):
        _ = het.stage
    with pytest.raises(ValueError, match="uniform gauge count"):
        _ = het.depth
    with pytest.raises(ValueError, match="uniform gauge count"):
        _ = het.discharge
    with pytest.raises(ValueError, match="uniform gauge count"):
        _ = het.velocity
    with pytest.raises(ValueError, match="uniform gauge count"):
        _ = het.froude
    with pytest.raises(ValueError, match="uniform gauge count"):
        het.to_xarray()

    # Heterogeneous Arrow/DataFrame/DuckDB exports work cleanly
    tbl = het.to_arrow()
    assert tbl.num_rows == 3 * 2 + 3 * 3
    con = duckdb.connect()
    counts = con.sql("SELECT run_id, COUNT(*) FROM het GROUP BY run_id ORDER BY run_id").fetchall()
    assert counts == [("long", 9), ("short", 6)]

    # Same gauge count but different gauge names must fail in to_xarray()
    net_renamed = _make_single_reach_network(cells=16)
    net_renamed_2 = hydro.Network()
    net_renamed_2.add_reach("main", dx=50.0, bed=0.5, width=10.0, initial_stage=2.5, cells=16)
    net_renamed_2.add_pulse_boundary("main", "left", "discharge", base=8.0)
    net_renamed_2.add_pulse_boundary("main", "right", "stage", base=2.5)
    net_renamed_2.add_gauge("other_a", "main", 225.0)
    net_renamed_2.add_gauge("other_b", "main", 500.0)
    het_names = solve_ensemble([net_renamed, net_renamed_2], duration=120.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match="uniform gauge names"):
        het_names.to_xarray()

    # Empty networks & invalid run_ids
    with pytest.raises(ValueError, match="must not be empty"):
        solve_ensemble([], duration=60.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match="unique"):
        solve_ensemble([net1, net1], run_ids=["dup", "dup"], duration=60.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match="length"):
        solve_ensemble([net1, net1], run_ids=["only_one"], duration=60.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match="non-empty"):
        solve_ensemble([net1], run_ids=[""], duration=60.0, sample_interval=60.0, backend="cpu")

    # sweep_ensemble validation errors
    with pytest.raises(ValueError, match="unsupported parameter column"):
        sweep_ensemble(net1, {"unknown_col": [1.0]}, duration=60.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match="must not be empty"):
        sweep_ensemble(net1, {"manning_scale": []}, duration=60.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match="> 0.0"):
        sweep_ensemble(net1, {"manning_scale": [0.0]}, duration=60.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match="> 0.0"):
        sweep_ensemble(net1, {"width_scale": [-1.0]}, duration=60.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match=">= 0.0"):
        sweep_ensemble(net1, {"manning": [-0.01]}, duration=60.0, sample_interval=60.0, backend="cpu")
    with pytest.raises(ValueError, match="unknown reach"):
        sweep_ensemble(net1, {"manning:nope": [0.03]}, duration=60.0, sample_interval=60.0, backend="cpu")

    wall_net = _make_single_reach_network(cells=16, with_wall=True)
    with pytest.raises(ValueError, match="wall boundary"):
        sweep_ensemble(
            wall_net, {"boundary_scale:main:right": [1.0]}, duration=60.0, sample_interval=60.0, backend="cpu"
        )
    junc_net = _make_junction_network()
    with pytest.raises(ValueError, match="not a boundary"):
        sweep_ensemble(junc_net, {"boundary_scale:a:right": [1.0]}, duration=60.0, sample_interval=60.0, backend="cpu")


@pytest.mark.metal
def test_metal_ensemble_parity() -> None:
    base_net = _make_junction_network()
    scales = np.linspace(0.75, 1.35, 16)
    params = {
        "run_id": [f"r_{i}" for i in range(16)],
        "manning_scale": scales,
    }

    cpu_ens = sweep_ensemble(
        base_net,
        params,
        duration=1200.0,
        sample_interval=240.0,
        backend="cpu",
        scheme="second",
    )
    try:
        metal_ens = sweep_ensemble(
            base_net,
            params,
            duration=1200.0,
            sample_interval=240.0,
            backend="metal",
            scheme="second",
        )
    except RuntimeError as exc:
        if "no Metal device available" in str(exc):
            pytest.skip("no Metal device available")  # ty: ignore[invalid-argument-type, too-many-positional-arguments]
        raise

    assert metal_ens.device
    assert metal_ens.stage.shape == cpu_ens.stage.shape
    assert metal_ens.total_volume_residual < 1e-4
    assert float(np.max(np.abs(metal_ens.stage - cpu_ens.stage))) < 0.02
    assert float(np.max(np.abs(metal_ens.discharge - cpu_ens.discharge))) < 0.25
