"""Zero-dependency JSON-RPC 2.0 stdio Model Context Protocol (MCP) server for `hydro`."""

from __future__ import annotations

from collections.abc import Mapping
import json
import sys
from typing import TYPE_CHECKING, Any, TextIO, cast

from ._bundle import load_network, schema_spec
from .cli import _inspect_payload, _json_safe, _solve_payload, _warm_start_payload

if TYPE_CHECKING:
    from . import Network
    from ._core import Backend, Scheme

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "hydro", "version": "0.1.0"}

_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "hydro_schema",
        "description": "Return the self-describing hydro network/result schema, SI units, orientation, and port rules.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "hydro_inspect",
        "description": "Inspect a hydro network bundle directory or inline tables for topology and hydraulic issues.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bundle_dir": {
                    "type": "string",
                    "description": "Path to a saved hydro network Parquet/JSON bundle directory.",
                },
                "tables": {
                    "type": "object",
                    "description": "Inline Network.from_tables() dict (cells, plus optional reaches/junctions/boundaries/boundary_series/gauges).",
                },
                "duration": {
                    "type": "number",
                    "description": "Optional simulation duration in seconds for boundary coverage validation.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "hydro_warm_start",
        "description": "Compute steady-state initial conditions across a saved hydro network bundle.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bundle_dir": {
                    "type": "string",
                    "description": "Path to a saved hydro network Parquet/JSON bundle directory.",
                },
                "out_dir": {
                    "type": "string",
                    "description": "Optional output directory (defaults to overwriting bundle_dir).",
                },
                "t0": {
                    "type": "number",
                    "default": 0.0,
                    "description": "Reference time in seconds for evaluating boundary conditions.",
                },
            },
            "required": ["bundle_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "hydro_solve",
        "description": "Solve a 1D Saint-Venant network from a bundle directory or inline tables, returning summary metrics and optional DuckDB SQL rows.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bundle_dir": {
                    "type": "string",
                    "description": "Path to a saved hydro network Parquet/JSON bundle directory.",
                },
                "tables": {
                    "type": "object",
                    "description": "Inline Network.from_tables() dict (cells, plus optional reaches/junctions/boundaries/boundary_series/gauges).",
                },
                "duration": {
                    "type": "number",
                    "description": "Simulation duration in seconds.",
                },
                "sample_interval": {
                    "type": "number",
                    "description": "Output sampling interval in seconds.",
                },
                "backend": {
                    "type": "string",
                    "enum": ["auto", "metal", "cpu", "cpu-fp32"],
                    "default": "auto",
                    "description": "Solver backend ('auto' selects CPU on small meshes and Metal at scale).",
                },
                "scheme": {
                    "type": "string",
                    "enum": ["first", "second"],
                    "default": "second",
                    "description": "Spatial/temporal reconstruction scheme.",
                },
                "max_step": {
                    "type": "number",
                    "default": 180.0,
                    "description": "Maximum solver step size in seconds.",
                },
                "cfl": {
                    "type": "number",
                    "default": 0.45,
                    "description": "CFL safety factor.",
                },
                "output_parquet": {
                    "type": "string",
                    "description": "Optional path to write full sampled hydrographs as Parquet.",
                },
                "sql": {
                    "type": "string",
                    "description": "Optional DuckDB SQL query over table `res`.",
                },
            },
            "required": ["duration", "sample_interval"],
            "additionalProperties": False,
        },
    },
    {
        "name": "hydro_fit_transect",
        "description": "Fit an equivalent trapezoidal cross-section from surveyed station-elevation points.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "stations_m": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Cross-stream station distances in meters.",
                },
                "elevations_m": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Bed elevations in meters corresponding to stations_m.",
                },
                "stage_range": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "Target [min_stage_m, max_stage_m] stage range.",
                },
                "manning": {
                    "oneOf": [
                        {"type": "number"},
                        {
                            "type": "array",
                            "items": {
                                "type": "array",
                                "items": {"type": "number"},
                                "minItems": 2,
                                "maxItems": 2,
                            },
                        },
                    ],
                    "description": "Positive scalar Manning n or (M, 2) array of [left_station_m, manning_n] pairs.",
                },
                "levee": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 2,
                    "maxItems": 2,
                    "description": "Optional [levee_station_m, crest_elevation_m] levee encroachment.",
                },
            },
            "required": ["stations_m", "elevations_m", "stage_range", "manning"],
            "additionalProperties": False,
        },
    },
]

_ALLOWED_TABLE_KEYS = frozenset({"cells", "reaches", "junctions", "boundaries", "boundary_series", "gauges"})


def _normalize_table_arg(table: Any, label: str) -> Any:
    if isinstance(table, list):
        if not table:
            return {}
        first = table[0]
        if not isinstance(first, Mapping):
            raise ValueError(f"tables[{label!r}] row list must contain JSON objects")
        first_map = dict(first.items())
        keys = list(first_map.keys())
        key_set = set(keys)
        cols: dict[str, list[Any]] = {str(k): [] for k in keys}
        for i, row in enumerate(table):
            if not isinstance(row, Mapping):
                raise ValueError(f"tables[{label!r}] row list must contain JSON objects")
            row_map = dict(row.items())
            if set(row_map.keys()) != key_set:
                raise ValueError(f"tables[{label!r}] row {i} keys {sorted(row_map.keys())} do not match {sorted(keys)}")
            for k in keys:
                cols[str(k)].append(row_map[k])
        return cols
    return table


def _network_from_args(args: Mapping[str, Any]) -> Network:
    from . import Network

    bundle_dir = args.get("bundle_dir")
    tables = args.get("tables")
    if (bundle_dir is None) == (tables is None):
        raise ValueError("specify exactly one of 'bundle_dir' or 'tables'")
    if bundle_dir is not None:
        if not isinstance(bundle_dir, str) or not bundle_dir:
            raise ValueError("'bundle_dir' must be a non-empty string")
        return load_network(bundle_dir)

    if not isinstance(tables, Mapping):
        raise ValueError("'tables' must be a JSON object")
    unknown = sorted(set(tables.keys()) - _ALLOWED_TABLE_KEYS)
    if unknown:
        raise ValueError(f"unknown keys in 'tables': {unknown}")
    if "cells" not in tables:
        raise ValueError("'tables' must contain a 'cells' table")

    normalized = {k: _normalize_table_arg(v, k) for k, v in tables.items() if v is not None}
    return Network.from_tables(
        normalized["cells"],
        reaches=normalized.get("reaches"),
        junctions=normalized.get("junctions"),
        boundaries=normalized.get("boundaries"),
        boundary_series=normalized.get("boundary_series"),
        gauges=normalized.get("gauges"),
    )


def _as_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"'{name}' must be a number, got {value!r}")
    return float(value)


def _as_pair(value: Any, name: str) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"'{name}' must be a 2-element [min, max] array")
    return (_as_float(value[0], f"{name}[0]"), _as_float(value[1], f"{name}[1]"))


def _dispatch_tool(name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    if name == "hydro_schema":
        if arguments:
            raise ValueError(f"hydro_schema takes no arguments, got {sorted(arguments)}")
        return cast("dict[str, Any]", _json_safe(schema_spec()))

    if name == "hydro_inspect":
        net = _network_from_args(arguments)
        dur_raw = arguments.get("duration")
        duration = _as_float(dur_raw, "duration") if dur_raw is not None else None
        payload, _ = _inspect_payload(net, duration=duration)
        return payload

    if name == "hydro_warm_start":
        bundle_dir = arguments.get("bundle_dir")
        if not isinstance(bundle_dir, str) or not bundle_dir:
            raise ValueError("'bundle_dir' must be a non-empty string")
        out_dir = arguments.get("out_dir")
        if out_dir is not None and (not isinstance(out_dir, str) or not out_dir):
            raise ValueError("'out_dir' must be a non-empty string when provided")
        t0 = _as_float(arguments.get("t0", 0.0), "t0")
        return _warm_start_payload(bundle_dir, out_dir=out_dir, t0=t0)

    if name == "hydro_solve":
        if "duration" not in arguments or "sample_interval" not in arguments:
            raise ValueError("hydro_solve requires 'duration' and 'sample_interval'")
        net = _network_from_args(arguments)
        duration = _as_float(arguments["duration"], "duration")
        sample_interval = _as_float(arguments["sample_interval"], "sample_interval")
        backend = arguments.get("backend", "auto")
        scheme = arguments.get("scheme", "second")
        max_step = _as_float(arguments.get("max_step", 180.0), "max_step")
        cfl = _as_float(arguments.get("cfl", 0.45), "cfl")
        output_parquet = arguments.get("output_parquet")
        if output_parquet is not None and (not isinstance(output_parquet, str) or not output_parquet):
            raise ValueError("'output_parquet' must be a non-empty string when provided")
        sql = arguments.get("sql")
        if sql is not None and not isinstance(sql, str):
            raise ValueError("'sql' must be a string when provided")
        return _solve_payload(
            net,
            duration=duration,
            sample_interval=sample_interval,
            backend=cast("Backend", backend),
            scheme=cast("Scheme", scheme),
            max_step=max_step,
            cfl=cfl,
            output=output_parquet,
            sql=sql,
        )

    if name == "hydro_fit_transect":
        from ._hydraulics import fit_transect

        for req in ("stations_m", "elevations_m", "stage_range", "manning"):
            if req not in arguments:
                raise ValueError(f"hydro_fit_transect requires '{req}'")
        stage_range = _as_pair(arguments["stage_range"], "stage_range")
        levee_raw = arguments.get("levee")
        levee = _as_pair(levee_raw, "levee") if levee_raw is not None else None
        fitted = fit_transect(
            arguments["stations_m"],
            arguments["elevations_m"],
            stage_range=stage_range,
            manning=arguments["manning"],
            levee=levee,
        )
        return {"ok": True, **cast("dict[str, Any]", _json_safe(fitted.to_dict()))}

    raise ValueError(f"unknown tool {name!r}")


def _jsonrpc_result(msg_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _jsonrpc_error(msg_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def handle_mcp_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one parsed JSON-RPC 2.0 MCP message and return a response dict or None."""
    if not isinstance(msg, dict):
        return _jsonrpc_error(None, -32600, "Invalid Request: message must be a JSON object")

    has_id = "id" in msg
    msg_id = msg.get("id")
    if msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str):
        return _jsonrpc_error(msg_id if has_id else None, -32600, "Invalid Request")

    method: str = msg["method"]
    raw_params = msg.get("params")
    if raw_params is None:
        params: dict[str, Any] = {}
    elif isinstance(raw_params, dict):
        params = raw_params
    else:
        return _jsonrpc_error(msg_id, -32602, "Invalid params: expected object") if has_id else None

    if method == "notifications/initialized" or (method.startswith("notifications/") and not has_id):
        return None

    if not has_id:
        return None

    if method == "initialize":
        return _jsonrpc_result(
            msg_id,
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        )

    if method == "ping":
        return _jsonrpc_result(msg_id, {})

    if method == "tools/list":
        return _jsonrpc_result(msg_id, {"tools": _TOOL_DEFINITIONS})

    if method == "tools/call":
        tool_name = params.get("name")
        arguments = params.get("arguments", {})
        if not isinstance(tool_name, str) or not tool_name:
            return _jsonrpc_error(msg_id, -32602, "Invalid params: 'name' must be a non-empty string")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            return _jsonrpc_error(msg_id, -32602, "Invalid params: 'arguments' must be an object")

        try:
            payload = _dispatch_tool(tool_name, arguments)
            return _jsonrpc_result(
                msg_id,
                {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2, allow_nan=False)}],
                    "isError": False,
                },
            )
        except Exception as exc:
            err_payload = {
                "ok": False,
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
            return _jsonrpc_result(
                msg_id,
                {
                    "content": [{"type": "text", "text": json.dumps(err_payload, indent=2, allow_nan=False)}],
                    "isError": True,
                },
            )

    return _jsonrpc_error(msg_id, -32601, f"Method not found: {method}")


def serve_stdio(stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
    """Serve MCP JSON-RPC 2.0 messages line-by-line over stdio."""
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout

    for raw_line in in_stream:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            resp: dict[str, Any] | None = _jsonrpc_error(None, -32700, f"Parse error: {exc}")
        else:
            resp = handle_mcp_message(msg)
        if resp is not None:
            out_stream.write(json.dumps(resp, allow_nan=False) + "\n")
            out_stream.flush()


if __name__ == "__main__":
    serve_stdio()
