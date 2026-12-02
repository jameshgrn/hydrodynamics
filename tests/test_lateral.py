"""Tests for time-varying lateral inflows and losses across solver, warm-start, I/O, and ensembles."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import hydro
from hydro.mcp import handle_mcp_message


def test_point_and_distributed_lateral_conservation_and_refinement() -> None:
    def run_mesh(cells: int) -> tuple[hydro.Result, hydro.Result]:
        length = 2000.0
        dx = length / cells
        net = hydro.Network()
        net.add_reach(
            "main",
            dx=dx,
            bed=np.linspace(2.0, 0.0, cells),
            width=12.0,
            side_slope=0.5,
            manning=0.03,
            initial_stage=np.linspace(4.0, 2.0, cells),
            initial_discharge=18.0,
        )
        net.add_pulse_boundary("main", "left", "discharge", base=18.0)
        net.add_pulse_boundary("main", "right", "stage", base=2.0)
        # Point tributary inflow at x = 500 m
        net.add_lateral_pulse(
            "main", base=4.0, amplitude=3.0, start=60.0, duration=300.0, distance_m=500.0, name="trib"
        )
        # Distributed runoff inflow from 600 m to 1400 m (800 m * 0.005 m2/s = 4.0 m3/s peak)
        net.add_lateral_series(
            "main",
            times=[0.0, 300.0, 600.0],
            values=[0.002, 0.005, 0.002],
            start_m=600.0,
            end_m=1400.0,
            per_meter=True,
            name="runoff",
        )
        # Distributed irrigation/crevasse diversion from 1400 m to 1800 m (-3.5 m3/s total)
        net.add_lateral_pulse("main", base=-3.5, start_m=1400.0, end_m=1800.0, name="diversion")
        net.add_gauge("up", "main", 250.0)
        net.add_gauge("mid", "main", 1100.0)
        net.add_gauge("dn", "main", 1900.0)

        r1 = net.solve(duration=600.0, sample_interval=120.0, backend="cpu", scheme="first")
        r2 = net.solve(duration=600.0, sample_interval=120.0, backend="cpu", scheme="second")
        return r1, r2

    coarse_1, coarse_2 = run_mesh(40)
    fine_1, fine_2 = run_mesh(160)

    assert coarse_1.volume_residual < 1e-12
    assert coarse_2.volume_residual < 1e-12
    assert fine_1.volume_residual < 1e-12
    assert fine_2.volume_residual < 1e-12
    # Downstream discharge reflects net lateral gain (+4 + ~2.8 - 3.5 > 0 on average)
    assert float(fine_2.discharge[-1, 2]) > float(fine_2.discharge[-1, 0])
    # Stage agreement across 4x mesh refinement
    assert float(np.max(np.abs(coarse_2.stage - fine_2.stage))) < 0.03


def test_lateral_outflow_preserves_streamwise_velocity_and_clamps_dry_bed() -> None:
    # Closed tank starting with uniform moving water u = 0.5 m/s in a frictionless flat channel:
    # removing mass laterally should remove u * dA momentum rather than accelerating u!
    net = hydro.Network()
    net.add_reach(
        "tank",
        dx=20.0,
        bed=0.0,
        width=10.0,
        manning=0.0,
        initial_area=20.0,
        initial_discharge=10.0,  # u = 0.5 m/s
        cells=40,
    )
    net.add_wall("tank", "left")
    net.add_wall("tank", "right")
    net.add_lateral_pulse("tank", base=-40.0)  # -1.0 m3/s per cell across 40 cells
    net.add_gauge("center", "tank", 400.0)

    res = net.solve(duration=10.0, sample_interval=5.0, max_step=1.0, backend="cpu", scheme="first")
    assert res.volume_residual < 1e-13
    # Center cell (20 cells from walls) is outside the 10-step stencil cone of both walls!
    center_u = float(res.velocity[-1, 0])
    assert abs(center_u - 0.5) < 1e-14

    # Now drain the closed still tank past complete dryness (-100 m3/s * 120 s = -12,000 m3 > initial 4,000 m3)
    dry_tank = hydro.Network()
    dry_tank.add_reach("tank", dx=20.0, bed=0.0, width=10.0, manning=0.03, initial_area=10.0, cells=20)
    dry_tank.add_wall("tank", "left")
    dry_tank.add_wall("tank", "right")
    dry_tank.add_lateral_pulse("tank", base=-100.0)
    dry_tank.add_gauge("center", "tank", 200.0)

    for scheme in ("first", "second"):
        drained = dry_tank.solve(
            duration=120.0,
            sample_interval=30.0,
            max_step=2.0,
            backend="cpu",
            scheme=scheme,
        )
        assert drained.volume_residual < 1e-12
        assert abs(drained.boundary_volume - (-4000.0)) < 1e-5
        assert float(np.max(drained.final_area)) < 1e-7
        assert float(np.max(np.abs(drained.final_discharge))) == 0.0


def test_warm_start_with_lateral_inflow_and_diversion_on_loop_network() -> None:
    net = hydro.Network()
    net.add_reach("up", dx=50.0, bed=np.linspace(3.0, 2.2, 16), width=20.0, manning=0.03, initial_stage=5.0)
    net.add_reach("north", dx=50.0, bed=np.linspace(2.2, 1.2, 20), width=12.0, manning=0.03, initial_stage=4.5)
    net.add_reach("south", dx=50.0, bed=np.linspace(2.2, 1.2, 20), width=12.0, manning=0.035, initial_stage=4.5)
    net.add_reach("down", dx=50.0, bed=np.linspace(1.2, 0.2, 16), width=24.0, manning=0.03, initial_stage=4.0)

    net.add_junction("up", "right", "north", "left", "south", "left")
    net.add_junction("north", "right", "south", "right", "down", "left")
    net.add_pulse_boundary("up", "left", "discharge", base=40.0)
    net.add_pulse_boundary("down", "right", "stage", base=3.5)

    # +12 m3/s tributary along north branch, -7 m3/s diversion along south branch -> net +45 m3/s in down reach
    net.add_lateral_pulse("north", base=12.0, start_m=100.0, end_m=900.0, name="north_gain")
    net.add_lateral_pulse("south", base=-7.0, start_m=200.0, end_m=800.0, name="south_loss")
    net.add_gauge("g_up", "up", 400.0)
    net.add_gauge("g_north", "north", 500.0)
    net.add_gauge("g_south", "south", 500.0)
    net.add_gauge("g_down", "down", 400.0)

    net.warm_start()
    diags = net.inspect(duration=1800.0)
    assert not [d for d in diags if d.severity == "error"], diags

    res = net.solve(duration=1800.0, sample_interval=300.0, backend="cpu", scheme="second")
    # Downstream steady discharge must converge to 40 + 12 - 7 = 45 m3/s
    assert abs(float(res.discharge[-1, 3]) - 45.0) < 0.15
    # Warm-started network remains near steady equilibrium from t = 0
    assert float(np.max(np.abs(res.stage[-1] - res.stage[0]))) < 0.02


def test_lateral_validation_and_diagnostics() -> None:
    net = hydro.Network()
    net.add_reach("r", dx=25.0, bed=0.0, width=10.0, manning=0.03, initial_stage=2.0, cells=8)
    net.add_wall("r", "left")
    net.add_pulse_boundary("r", "right", "stage", base=2.0)

    with pytest.raises(ValueError):
        net.add_lateral_pulse("missing", base=1.0)
    with pytest.raises(ValueError):
        net.add_lateral_pulse("r", base=1.0, distance_m=50.0, start_m=0.0, end_m=100.0)
    with pytest.raises(ValueError):
        net.add_lateral_pulse("r", base=1.0, distance_m=50.0, per_meter=True)
    with pytest.raises(ValueError):
        net.add_lateral_pulse("r", base=1.0, distance_m=500.0)
    with pytest.raises(ValueError):
        net.add_lateral_pulse("r", base=1.0, start_m=120.0, end_m=80.0)

    net.add_lateral_pulse("r", base=1.0, name="dup")
    with pytest.raises(ValueError):
        net.add_lateral_pulse("r", base=2.0, name="dup")

    net.add_lateral_series("r", times=[0.0, 60.0], values=[1.0, 2.0], distance_m=50.0, name="short_series")
    diags = net.inspect(duration=180.0)
    codes = {d.code for d in diags}
    assert "lateral_series_coverage" in codes

    # Excessive withdrawal warning on shallow reach
    shallow = hydro.Network()
    shallow.add_reach("r", dx=25.0, bed=0.0, width=5.0, manning=0.03, initial_stage=0.05, cells=4)
    shallow.add_wall("r", "left")
    shallow.add_wall("r", "right")
    shallow.add_lateral_pulse("r", base=-50.0, name="pump")
    warn_codes = {d.code for d in shallow.inspect(duration=60.0)}
    assert "lateral_excess_withdrawal" in warn_codes


def test_lateral_tabular_bundle_and_mcp_roundtrip(tmp_path: Path) -> None:
    net = hydro.Network()
    net.add_reach("main", dx=40.0, bed=np.linspace(1.0, 0.0, 20), width=15.0, manning=0.028, initial_stage=3.0)
    net.add_pulse_boundary("main", "left", "discharge", base=25.0)
    net.add_pulse_boundary("main", "right", "stage", base=3.0)
    net.add_lateral_pulse("main", base=-4.0, distance_m=300.0, name="neptune")
    net.add_lateral_series(
        "main",
        times=[0.0, 180.0, 360.0],
        values=[0.01, 0.03, 0.01],
        start_m=100.0,
        end_m=600.0,
        per_meter=True,
        name="rain",
    )
    net.add_gauge("out", "main", 760.0)
    net.warm_start()

    tables = net.to_tables()
    assert "sources" in tables and "source_series" in tables
    from_tbl = hydro.Network.from_tables(**tables)

    bundle_dir = tmp_path / "lat_bundle"
    net.save(bundle_dir)
    assert (bundle_dir / "sources.parquet").is_file()
    assert (bundle_dir / "source_series.parquet").is_file()
    from_bundle = hydro.Network.load(bundle_dir)

    r_orig = net.solve(duration=360.0, sample_interval=60.0, backend="cpu", scheme="second")
    r_tbl = from_tbl.solve(duration=360.0, sample_interval=60.0, backend="cpu", scheme="second")
    r_bun = from_bundle.solve(duration=360.0, sample_interval=60.0, backend="cpu", scheme="second")

    assert np.array_equal(r_orig.stage, r_tbl.stage)
    assert np.array_equal(r_orig.discharge, r_tbl.discharge)
    assert np.array_equal(r_orig.stage, r_bun.stage)
    assert np.array_equal(r_orig.discharge, r_bun.discharge)

    mcp_resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {
                "name": "hydro_solve",
                "arguments": {
                    "bundle_dir": str(bundle_dir),
                    "duration": 360.0,
                    "sample_interval": 60.0,
                    "backend": "cpu",
                    "sql": "SELECT ROUND(MAX(discharge_m3_s), 3) AS q_max FROM res",
                },
            },
        }
    )
    assert mcp_resp is not None
    assert mcp_resp["result"]["isError"] is False


@pytest.mark.metal
def test_lateral_ensemble_sweep_and_metal_parity() -> None:
    net = hydro.Network()
    net.add_reach(
        "main", dx=25.0, bed=np.linspace(1.5, 0.0, 48), width=16.0, side_slope=0.5, manning=0.03, initial_stage=3.2
    )
    net.add_pulse_boundary("main", "left", "discharge", base=35.0)
    net.add_pulse_boundary("main", "right", "stage", base=3.2)
    net.add_lateral_series(
        "main",
        times=[0.0, 300.0, 600.0],
        values=[-8.0, -14.0, -8.0],
        distance_m=600.0,
        name="neptune_pass",
    )
    net.add_lateral_pulse("main", base=5.0, start_m=100.0, end_m=500.0, name="local_runoff")
    net.add_gauge("below_diversion", "main", 1000.0)
    net.warm_start()

    with pytest.raises(ValueError, match="neptune_typo"):
        hydro.sweep_ensemble(
            net,
            {"source_scale:neptune_typo": [1.0]},
            duration=120.0,
            sample_interval=60.0,
            backend="cpu",
        )
    with pytest.raises(ValueError):
        hydro.sweep_ensemble(
            net,
            {"lateral_scale": [-0.5]},
            duration=120.0,
            sample_interval=60.0,
            backend="cpu",
        )

    params = {
        "run_id": ["no_diversion", "half_diversion", "full_diversion", "heavy_diversion"],
        "source_scale:neptune_pass": [0.0, 0.5, 1.0, 1.5],
        "lateral_scale": [1.0, 1.0, 1.0, 1.0],
    }
    cpu_ens = hydro.sweep_ensemble(net, params, duration=600.0, sample_interval=120.0, backend="cpu", scheme="second")
    # Stronger diversion monotonically lowers downstream discharge and stage
    final_q = cpu_ens.discharge[:, -1, 0]
    assert np.all(np.diff(final_q) < -2.0)

    try:
        metal_ens = hydro.sweep_ensemble(
            net, params, duration=600.0, sample_interval=120.0, backend="metal", scheme="second"
        )
    except RuntimeError as exc:
        if "no Metal device available" in str(exc):
            pytest.skip("no Metal device available")  # ty: ignore[invalid-argument-type, too-many-positional-arguments]
        raise

    assert metal_ens.total_volume_residual < 1e-5
    assert float(np.max(np.abs(metal_ens.stage - cpu_ens.stage))) < 5e-3
    assert float(np.max(np.abs(metal_ens.discharge - cpu_ens.discharge))) < 0.05
