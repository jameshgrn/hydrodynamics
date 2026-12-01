"""Tests for pre-flight `inspect_network` diagnostics and C++ runtime error pinpointing."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import hydro
from hydro._diagnostics import Diagnostic, inspect_network


def _clean_junction_network() -> hydro.Network:
    net = hydro.Network()
    net.add_reach(
        "a",
        dx=40.0,
        bed=0.0,
        width=10.0,
        side_slope=0.5,
        manning=0.03,
        initial_stage=2.5,
        initial_discharge=10.0,
        cells=10,
    )
    net.add_reach(
        "b",
        dx=40.0,
        bed=0.0,
        width=10.0,
        side_slope=0.5,
        manning=0.03,
        initial_stage=2.5,
        initial_discharge=5.0,
        cells=10,
    )
    net.add_reach(
        "c",
        dx=40.0,
        bed=0.0,
        width=15.0,
        side_slope=0.5,
        manning=0.03,
        initial_stage=2.5,
        initial_discharge=15.0,
        cells=10,
    )
    net.add_junction("a", "right", "b", "right", "c", "left")
    net.add_series_boundary(
        "a",
        "left",
        "discharge",
        times=[0.0, 600.0, 1200.0],
        values=[10.0, 12.0, 10.0],
    )
    net.add_wall("b", "left")
    net.add_pulse_boundary("c", "right", "stage", base=2.5)
    return net


def test_clean_network_and_validation_errors() -> None:
    net = _clean_junction_network()
    assert inspect_network(net, duration=1200.0) == ()

    with pytest.raises(ValueError, match="duration"):
        inspect_network(net, duration=0.0)
    with pytest.raises(ValueError, match="duration"):
        inspect_network(net, duration=float("nan"))

    incomplete = hydro.Network()
    incomplete.add_reach("r", dx=20.0, bed=0.0, width=5.0, initial_stage=1.0, cells=4)
    incomplete.add_wall("r", "left")
    with pytest.raises(ValueError, match="unassigned"):
        inspect_network(incomplete)


def test_dry_open_port_and_wall_exemption() -> None:
    net = hydro.Network()
    net.add_reach("r", dx=50.0, bed=0.0, width=5.0, initial_area=[0.0, 5.0, 5.0, 0.0])
    net.add_pulse_boundary("r", "left", "stage", base=1.0)
    net.add_wall("r", "right")

    diags = inspect_network(net)
    assert len(diags) == 1
    diag = diags[0]
    assert isinstance(diag, Diagnostic)
    assert diag.severity == "error"
    assert diag.code == "dry_open_port"
    assert diag.reach == "r"
    assert diag.cell_index == 0
    assert diag.distance_m == 0.0
    assert "dry initial state" in diag.message
    assert diag.hint

    payload = diag.to_dict()
    assert payload == {
        "severity": "error",
        "code": "dry_open_port",
        "reach": "r",
        "message": diag.message,
        "hint": diag.hint,
        "cell_index": 0,
        "distance_m": 0.0,
    }

    with pytest.raises(FrozenInstanceError):
        diag.severity = "warning"  # type: ignore[misc]


def test_supercritical_and_near_critical_open_ports() -> None:
    # For width=1, side_slope=0, depth=1 -> area=1, c = sqrt(9.80665) ~= 3.131557 m/s.
    c = float(np.sqrt(hydro.GRAVITY * 1.0))

    sup = hydro.Network()
    sup.add_reach("r", dx=25.0, bed=0.0, width=1.0, initial_area=1.0, initial_discharge=1.2 * c, cells=4)
    sup.add_pulse_boundary("r", "left", "stage", base=1.0)
    sup.add_wall("r", "right")

    sup_diags = inspect_network(sup)
    assert [d.code for d in sup_diags] == ["supercritical_open_port"]
    assert sup_diags[0].severity == "error"
    assert sup_diags[0].cell_index == 0

    near = hydro.Network()
    near.add_reach("r", dx=25.0, bed=0.0, width=1.0, initial_area=1.0, initial_discharge=0.90 * c, cells=4)
    near.add_pulse_boundary("r", "left", "discharge", base=0.90 * c)
    near.add_wall("r", "right")

    near_diags = inspect_network(near)
    assert [d.code for d in near_diags] == ["near_critical_open_port"]
    assert near_diags[0].severity == "warning"
    assert near_diags[0].cell_index == 0


def test_stage_below_invert_pulse_and_series() -> None:
    pulse = hydro.Network()
    pulse.add_reach("r", dx=20.0, bed=1.5, width=4.0, initial_stage=2.5, cells=4)
    pulse.add_pulse_boundary("r", "left", "stage", base=2.5, amplitude=-1.2, start=10.0, duration=40.0)
    pulse.add_wall("r", "right")

    diags = inspect_network(pulse)
    assert [d.code for d in diags] == ["stage_below_invert"]
    assert diags[0].severity == "error"
    assert diags[0].cell_index == 0

    series = hydro.Network()
    series.add_reach("r", dx=20.0, bed=1.5, width=4.0, initial_stage=2.5, cells=4)
    series.add_wall("r", "left")
    series.add_series_boundary("r", "right", "stage", times=[0.0, 50.0, 100.0], values=[2.5, 1.4, 2.5])

    s_diags = inspect_network(series, duration=100.0)
    assert [d.code for d in s_diags] == ["stage_below_invert"]
    assert s_diags[0].cell_index == 3
    assert s_diags[0].distance_m == 80.0


def test_boundary_series_coverage() -> None:
    late_start = hydro.Network()
    late_start.add_reach("r", dx=20.0, bed=0.0, width=4.0, initial_stage=2.0, cells=4)
    late_start.add_series_boundary("r", "left", "discharge", times=[10.0, 100.0], values=[1.0, 1.0])
    late_start.add_wall("r", "right")

    assert inspect_network(late_start, duration=None) == ()
    diags = inspect_network(late_start, duration=100.0)
    assert [d.code for d in diags] == ["boundary_series_coverage"]
    assert diags[0].severity == "error"

    short_end = hydro.Network()
    short_end.add_reach("r", dx=20.0, bed=0.0, width=4.0, initial_stage=2.0, cells=4)
    short_end.add_series_boundary("r", "left", "discharge", times=[0.0, 80.0], values=[1.0, 1.0])
    short_end.add_wall("r", "right")

    diags_end = inspect_network(short_end, duration=100.0)
    assert [d.code for d in diags_end] == ["boundary_series_coverage"]


def test_steep_bed_step() -> None:
    net = hydro.Network()
    net.add_reach(
        "stepped",
        dx=30.0,
        bed=[2.0, 2.0, 0.5, 0.5],
        width=6.0,
        initial_stage=3.0,
    )
    net.add_wall("stepped", "left")
    net.add_wall("stepped", "right")

    diags = inspect_network(net)
    assert [d.code for d in diags] == ["steep_bed_step"]
    assert diags[0].severity == "warning"
    assert diags[0].reach == "stepped"
    assert diags[0].cell_index == 1
    assert diags[0].distance_m == 60.0


def test_junction_stage_mismatch_and_flow_imbalance() -> None:
    bad = hydro.Network()
    bad.add_reach("a", dx=40.0, bed=0.0, width=10.0, initial_stage=2.5, initial_discharge=10.0, cells=4)
    bad.add_reach("b", dx=40.0, bed=0.0, width=10.0, initial_stage=2.8, initial_discharge=10.0, cells=4)
    bad.add_reach("c", dx=40.0, bed=0.0, width=15.0, initial_stage=2.5, initial_discharge=5.0, cells=4)
    bad.add_junction("a", "right", "b", "right", "c", "left")
    bad.add_wall("a", "left")
    bad.add_wall("b", "left")
    bad.add_wall("c", "right")

    diags = inspect_network(bad)
    codes = [d.code for d in diags]
    assert codes == ["junction_stage_mismatch", "junction_flow_imbalance"]
    assert all(d.severity == "warning" for d in diags)


def test_junction_dry_open_port() -> None:
    bad = hydro.Network()
    bad.add_reach("a", dx=40.0, bed=0.0, width=10.0, initial_stage=2.5, cells=4)
    bad.add_reach("b", dx=40.0, bed=0.0, width=10.0, initial_area=0.0, cells=4)
    bad.add_reach("c", dx=40.0, bed=0.0, width=15.0, initial_stage=2.5, cells=4)
    bad.add_junction("a", "right", "b", "right", "c", "left")
    bad.add_wall("a", "left")
    bad.add_wall("b", "left")
    bad.add_wall("c", "right")

    diags = inspect_network(bad)
    assert [d.code for d in diags] == ["dry_open_port"]
    assert diags[0].reach == "b"
    assert diags[0].cell_index == 7


@pytest.mark.parametrize("backend", ["cpu", "cpu-fp32"])
@pytest.mark.parametrize("scheme", ["first", "second"])
def test_runtime_cpu_flux_failure_pinpointing(backend: str, scheme: str) -> None:
    dry = hydro.Network()
    dry.add_reach("r", dx=50.0, bed=0.0, width=1.0, initial_area=[0.0, 2.0, 2.0, 2.0])
    dry.add_pulse_boundary("r", "left", "stage", base=2.0)
    dry.add_wall("r", "right")

    with pytest.raises(RuntimeError) as dry_exc:
        dry.solve(
            duration=60.0,
            sample_interval=30.0,
            backend=backend,  # type: ignore[arg-type]
            scheme=scheme,  # type: ignore[arg-type]
        )
    dry_msg = str(dry_exc.value)
    assert "CPU solver found an unsupported or nonfinite boundary or junction flux" in dry_msg
    assert "boundary 0" in dry_msg
    assert "cell 0 left" in dry_msg
    assert "depth=0.000000 m" in dry_msg

    sup = hydro.Network()
    sup.add_reach("r", dx=50.0, bed=0.0, width=1.0, initial_area=1.0, initial_discharge=5.0, cells=4)
    sup.add_pulse_boundary("r", "left", "stage", base=1.0)
    sup.add_wall("r", "right")

    with pytest.raises(RuntimeError) as sup_exc:
        sup.solve(
            duration=60.0,
            sample_interval=30.0,
            backend=backend,  # type: ignore[arg-type]
            scheme=scheme,  # type: ignore[arg-type]
        )
    sup_msg = str(sup_exc.value)
    assert "CPU solver found an unsupported or nonfinite boundary or junction flux" in sup_msg
    assert "boundary 0" in sup_msg
    assert "cell 0 left" in sup_msg
    assert "Fr=" in sup_msg
    assert "supercritical adjacent state" in sup_msg


def test_runtime_cpu_prescribed_stage_drop_and_junction_pinpointing() -> None:
    drop = hydro.Network()
    drop.add_reach("r", dx=40.0, bed=1.2, width=4.0, initial_stage=2.2, cells=4)
    drop.add_series_boundary("r", "left", "stage", times=[0.0, 10.0, 60.0], values=[2.2, 1.0, 1.0])
    drop.add_wall("r", "right")

    with pytest.raises(RuntimeError) as drop_exc:
        drop.solve(duration=60.0, sample_interval=30.0, backend="cpu", scheme="first")
    drop_msg = str(drop_exc.value)
    assert "boundary 0" in drop_msg
    assert "cell 0 left" in drop_msg
    assert "prescribed depth=" in drop_msg
    assert "bed=1.200000 m" in drop_msg

    jnet = hydro.Network()
    jnet.add_reach("a", dx=40.0, bed=0.0, width=10.0, initial_stage=2.0, cells=4)
    jnet.add_reach("b", dx=40.0, bed=0.0, width=10.0, initial_area=0.0, cells=4)
    jnet.add_reach("c", dx=40.0, bed=0.0, width=10.0, initial_stage=2.0, cells=4)
    jnet.add_junction("a", "right", "b", "right", "c", "left")
    jnet.add_wall("a", "left")
    jnet.add_wall("b", "left")
    jnet.add_wall("c", "right")

    with pytest.raises(RuntimeError) as j_exc:
        jnet.solve(duration=60.0, sample_interval=30.0, backend="cpu", scheme="first")
    j_msg = str(j_exc.value)
    assert "junction 0" in j_msg
    assert "ports 1, 3, 4" in j_msg
    assert "cells 3, 7, 8" in j_msg
    assert "depth=0.000000 m" in j_msg
