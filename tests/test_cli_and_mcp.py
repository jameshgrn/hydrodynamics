"""Tests for Parquet/JSON case bundles, JSON-first CLI, and stdio MCP server."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import duckdb
import numpy as np
import pyarrow.parquet as pq
import pytest

import hydro
from hydro._bundle import load_network, save_network, schema_spec
from hydro.cli import main as cli_main
from hydro.mcp import handle_mcp_message

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYTHON_DIR = _REPO_ROOT / "python"


def _make_junction_network() -> hydro.Network:
    net = hydro.Network()
    net.add_reach(
        "in1",
        dx=50.0,
        bed=0.5,
        width=10.0,
        side_slope=0.5,
        manning=0.03,
        initial_stage=2.5,
        initial_discharge=0.0,
        cells=10,
    )
    net.add_reach(
        "in2",
        dx=50.0,
        bed=0.5,
        width=8.0,
        side_slope=0.5,
        manning=0.03,
        initial_stage=2.5,
        initial_discharge=0.0,
        cells=10,
    )
    net.add_reach(
        "main",
        dx=50.0,
        bed=0.2,
        width=14.0,
        side_slope=0.5,
        manning=0.03,
        initial_stage=2.5,
        initial_discharge=0.0,
        cells=12,
    )
    net.add_junction("in1", "right", "in2", "right", "main", "left")
    net.add_series_boundary(
        "in1",
        "left",
        "discharge",
        times=[0.0, 120.0, 600.0],
        values=[2.0, 8.0, 8.0],
    )
    net.add_wall("in2", "left")
    net.add_pulse_boundary("main", "right", "stage", base=2.5)
    net.add_gauge("g_in1", "in1", 250.0)
    net.add_gauge("g_main", "main", 300.0)
    return net


def _make_simple_network() -> hydro.Network:
    net = hydro.Network()
    net.add_reach(
        "reach_a",
        dx=50.0,
        bed=0.0,
        width=10.0,
        side_slope=0.0,
        manning=0.02,
        initial_stage=2.0,
        initial_discharge=0.0,
        cells=12,
    )
    net.add_pulse_boundary("reach_a", "left", "discharge", base=5.0)
    net.add_pulse_boundary("reach_a", "right", "stage", base=2.0)
    net.add_gauge("mid", "reach_a", 300.0)
    return net


def test_bundle_roundtrip_and_duckdb_parquet_query(tmp_path: Path) -> None:
    net = _make_junction_network()
    bundle_dir = tmp_path / "junction_case"
    saved = save_network(net, bundle_dir)
    assert saved == bundle_dir.resolve()

    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "hydro_network"
    assert manifest["version"] == 1
    assert manifest["reaches"] == ["in1", "in2", "main"]
    assert manifest["row_counts"] == {
        "cells": 32,
        "junctions": 1,
        "boundaries": 2,
        "boundary_series": 3,
        "gauges": 2,
    }

    for name in ("cells", "junctions", "boundaries", "boundary_series", "gauges"):
        assert (bundle_dir / f"{name}.parquet").is_file()

    con = duckdb.connect()
    try:
        rows = con.sql(
            f"""
            SELECT reach, COUNT(*) AS n_cells, SUM(dx) AS length_m
            FROM '{(bundle_dir / "cells.parquet").as_posix()}'
            GROUP BY reach
            ORDER BY reach
            """
        ).fetchall()
    finally:
        con.close()
    assert rows == [("in1", 10, 500.0), ("in2", 10, 500.0), ("main", 12, 600.0)]

    reloaded = load_network(bundle_dir)
    res_orig = net.solve(duration=240.0, sample_interval=60.0, backend="cpu", scheme="second")
    res_loaded = reloaded.solve(duration=240.0, sample_interval=60.0, backend="cpu", scheme="second")
    assert res_orig.gauge_names == res_loaded.gauge_names
    np.testing.assert_allclose(res_orig.stage, res_loaded.stage)
    np.testing.assert_allclose(res_orig.discharge, res_loaded.discharge)


def test_bundle_empty_optional_tables_and_validation_errors(tmp_path: Path) -> None:
    simple = _make_simple_network()
    simple_dir = tmp_path / "simple_case"
    save_network(simple, simple_dir)
    reloaded = load_network(simple_dir)
    assert list(reloaded._reaches.keys()) == ["reach_a"]

    unassigned = hydro.Network()
    unassigned.add_reach("r", dx=10.0, bed=0.0, width=5.0, initial_stage=1.0, cells=4)
    with pytest.raises(ValueError, match="unassigned reach endpoints"):
        save_network(unassigned, tmp_path / "unassigned")

    with pytest.raises(FileNotFoundError, match="bundle directory"):
        load_network(tmp_path / "missing_dir")

    no_manifest = tmp_path / "no_manifest"
    no_manifest.mkdir()
    with pytest.raises(FileNotFoundError, match="manifest"):
        load_network(no_manifest)

    bad_fmt = tmp_path / "bad_fmt"
    bad_fmt.mkdir()
    (bad_fmt / "manifest.json").write_text(json.dumps({"format": "other", "version": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported bundle format"):
        load_network(bad_fmt)

    bad_ver = tmp_path / "bad_ver"
    bad_ver.mkdir()
    (bad_ver / "manifest.json").write_text(json.dumps({"format": "hydro_network", "version": 99}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported bundle version"):
        load_network(bad_ver)


def test_cli_schema_inspect_warm_start_and_solve(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle_dir = tmp_path / "case_bundle"
    save_network(_make_junction_network(), bundle_dir)

    assert cli_main(["schema"]) == 0
    schema_out = json.loads(capsys.readouterr().out)
    assert schema_out == schema_spec()
    assert schema_out["units"]["discharge"] == "m3/s"

    assert cli_main(["inspect", str(bundle_dir), "--duration", "300"]) == 0
    inspect_out = json.loads(capsys.readouterr().out)
    assert inspect_out["ok"] is True
    assert inspect_out["error_count"] == 0
    assert isinstance(inspect_out["diagnostics"], list)

    warm_dir = tmp_path / "warm_bundle"
    assert cli_main(["warm-start", str(bundle_dir), "--out", str(warm_dir), "--t0", "0.0"]) == 0
    warm_out = json.loads(capsys.readouterr().out)
    assert warm_out["ok"] is True
    assert Path(warm_out["bundle"]) == warm_dir.resolve()
    assert warm_out["reaches"] == ["in1", "in2", "main"]
    assert (warm_dir / "manifest.json").is_file()

    out_parquet = tmp_path / "hydrographs.parquet"
    sql = "SELECT gauge, MAX(stage_m) AS peak FROM res GROUP BY gauge ORDER BY gauge"
    assert (
        cli_main(
            [
                "solve",
                str(bundle_dir),
                "--duration",
                "300",
                "--sample-interval",
                "60",
                "--backend",
                "cpu",
                "--scheme",
                "second",
                "--output",
                str(out_parquet),
                "--sql",
                sql,
            ]
        )
        == 0
    )
    solve_out = json.loads(capsys.readouterr().out)
    assert solve_out["ok"] is True
    assert solve_out["steps"] > 0
    assert solve_out["gauges"] == ["g_in1", "g_main"]
    assert solve_out["sample_count"] == 6
    assert Path(solve_out["output"]) == out_parquet.resolve()
    assert [row["gauge"] for row in solve_out["query_rows"]] == ["g_in1", "g_main"]
    assert all(row["peak"] > 2.0 for row in solve_out["query_rows"])

    tbl = pq.read_table(out_parquet)
    assert tbl.num_rows == 12

    # Default backend ("auto") selects CPU FP64 on small bundles without requiring --backend.
    assert cli_main(["solve", str(bundle_dir), "--duration", "120", "--sample-interval", "60"]) == 0
    auto_cli_out = json.loads(capsys.readouterr().out)
    assert auto_cli_out["ok"] is True
    assert auto_cli_out["device"].startswith("CPU FP64")


def test_cli_json_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    code_missing = cli_main(["inspect", str(tmp_path / "missing")])
    assert code_missing == 1
    err_missing = json.loads(capsys.readouterr().out)
    assert err_missing["ok"] is False
    assert err_missing["error_type"] == "FileNotFoundError"

    code_bad_args = cli_main(["solve", str(tmp_path)])
    assert code_bad_args == 1
    err_args = json.loads(capsys.readouterr().out)
    assert err_args["ok"] is False
    assert err_args["error_type"] == "ValueError"

    # Supercritical port condition should emit structured JSON error and non-zero exit code.
    supercritical = hydro.Network()
    supercritical.add_reach(
        "steep",
        dx=50.0,
        bed=0.0,
        width=5.0,
        manning=0.02,
        initial_stage=0.5,
        initial_discharge=30.0,
        cells=8,
    )
    supercritical.add_pulse_boundary("steep", "left", "discharge", base=30.0)
    supercritical.add_pulse_boundary("steep", "right", "stage", base=0.5)
    super_dir = tmp_path / "supercritical"
    save_network(supercritical, super_dir)

    code_super = cli_main(["solve", str(super_dir), "--duration", "60", "--sample-interval", "30", "--backend", "cpu"])
    assert code_super in (1, 2)
    err_super = json.loads(capsys.readouterr().out)
    assert err_super["ok"] is False
    assert err_super["error_type"] in ("ValueError", "RuntimeError")

    # Supercritical open-port inspection should return exit code 1 with structured diagnostics.
    code_inspect_err = cli_main(["inspect", str(super_dir)])
    inspect_err_out = json.loads(capsys.readouterr().out)
    assert code_inspect_err == 1
    assert inspect_err_out["ok"] is False
    assert inspect_err_out["error_count"] >= 1
    assert len(inspect_err_out["diagnostics"]) >= 1


def test_mcp_protocol_and_tools(tmp_path: Path) -> None:
    init_resp = handle_mcp_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["id"] == 1
    assert init_resp["result"]["protocolVersion"] == "2024-11-05"
    assert init_resp["result"]["capabilities"] == {"tools": {}}
    assert init_resp["result"]["serverInfo"]["name"] == "hydro"

    assert handle_mcp_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    ping_resp = handle_mcp_message({"jsonrpc": "2.0", "id": 2, "method": "ping"})
    assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}

    list_resp = handle_mcp_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
    assert list_resp is not None
    tool_names = [t["name"] for t in list_resp["result"]["tools"]]
    assert tool_names == [
        "hydro_schema",
        "hydro_inspect",
        "hydro_warm_start",
        "hydro_solve",
        "hydro_fit_transect",
    ]
    for tool in list_resp["result"]["tools"]:
        assert tool["inputSchema"]["type"] == "object"

    unknown_resp = handle_mcp_message({"jsonrpc": "2.0", "id": 4, "method": "nonexistent/method"})
    assert unknown_resp is not None
    assert unknown_resp["error"]["code"] == -32601

    schema_resp = handle_mcp_message(
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "hydro_schema", "arguments": {}}}
    )
    assert schema_resp is not None
    assert schema_resp["result"]["isError"] is False
    schema_payload = json.loads(schema_resp["result"]["content"][0]["text"])
    assert schema_payload["format"] == "hydro_network"

    inline_tables = {
        "cells": {
            "reach": ["main"] * 8,
            "dx": [50.0] * 8,
            "bed": [0.2] * 8,
            "width": [10.0] * 8,
            "manning": [0.03] * 8,
            "initial_stage": [2.2] * 8,
            "initial_discharge": [0.0] * 8,
        },
        "boundaries": {
            "reach": ["main", "main"],
            "end": ["left", "right"],
            "kind": ["discharge", "stage"],
            "base": [6.0, 2.2],
        },
        "gauges": {
            "name": ["g_mid"],
            "reach": ["main"],
            "distance_m": [200.0],
        },
    }

    inspect_resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {"name": "hydro_inspect", "arguments": {"tables": inline_tables, "duration": 180.0}},
        }
    )
    assert inspect_resp is not None
    assert inspect_resp["result"]["isError"] is False
    inspect_payload = json.loads(inspect_resp["result"]["content"][0]["text"])
    assert inspect_payload["ok"] is True

    solve_resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "hydro_solve",
                "arguments": {
                    "tables": inline_tables,
                    "duration": 180.0,
                    "sample_interval": 60.0,
                    "backend": "cpu",
                    "scheme": "second",
                    "sql": "SELECT gauge, COUNT(*) AS n, MAX(stage_m) AS peak FROM res GROUP BY gauge",
                },
            },
        }
    )
    assert solve_resp is not None
    assert solve_resp["result"]["isError"] is False
    solve_payload = json.loads(solve_resp["result"]["content"][0]["text"])
    assert solve_payload["ok"] is True
    assert solve_payload["gauges"] == ["g_mid"]
    assert solve_payload["sample_count"] == 4
    assert len(solve_payload["query_rows"]) == 1
    assert solve_payload["query_rows"][0]["n"] == 4
    assert "stage" not in solve_payload

    bundle_dir = tmp_path / "mcp_bundle"
    save_network(_make_simple_network(), bundle_dir)
    warm_resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "hydro_warm_start",
                "arguments": {"bundle_dir": str(bundle_dir), "out_dir": str(tmp_path / "mcp_warm")},
            },
        }
    )
    assert warm_resp is not None
    assert warm_resp["result"]["isError"] is False
    assert json.loads(warm_resp["result"]["content"][0]["text"])["ok"] is True

    fit_resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "hydro_fit_transect",
                "arguments": {
                    "stations_m": [0.0, 2.0, 4.0, 12.0, 14.0, 16.0],
                    "elevations_m": [5.0, 3.0, 0.0, 0.0, 3.0, 5.0],
                    "stage_range": [1.0, 4.0],
                    "manning": 0.03,
                },
            },
        }
    )
    assert fit_resp is not None
    assert fit_resp["result"]["isError"] is False
    fit_payload = json.loads(fit_resp["result"]["content"][0]["text"])
    assert fit_payload["ok"] is True

    err_resp = handle_mcp_message(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "hydro_inspect", "arguments": {"bundle_dir": str(tmp_path / "does_not_exist")}},
        }
    )
    assert err_resp is not None
    assert err_resp["result"]["isError"] is True
    err_payload = json.loads(err_resp["result"]["content"][0]["text"])
    assert err_payload["ok"] is False
    assert err_payload["error_type"] == "FileNotFoundError"


def test_mcp_and_cli_subprocess_stdio() -> None:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = f"{_PYTHON_DIR}{os.pathsep}{existing_pp}" if existing_pp else str(_PYTHON_DIR)

    cli_proc = subprocess.run(
        [sys.executable, "-m", "hydro", "schema"],
        cwd=_REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(cli_proc.stdout)["format"] == "hydro_network"

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "hydro_schema", "arguments": {}}},
    ]
    stdin_payload = "\n".join(json.dumps(req) for req in requests) + "\n"
    mcp_proc = subprocess.run(
        [sys.executable, "-m", "hydro.mcp"],
        cwd=_REPO_ROOT,
        env=env,
        input=stdin_payload,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [line for line in mcp_proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 4
    responses = [json.loads(line) for line in lines]
    assert [r["id"] for r in responses] == [1, 2, 3, 4]
    assert responses[0]["result"]["protocolVersion"] == "2024-11-05"
    assert responses[1]["result"] == {}
    assert len(responses[2]["result"]["tools"]) == 5
    assert responses[3]["result"]["isError"] is False
