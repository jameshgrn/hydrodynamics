"""JSON-first CLI for inspecting, warm-starting, and solving `hydro` network bundles."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import date, datetime
from decimal import Decimal
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn, cast

from ._bundle import load_network, save_network, schema_spec

if TYPE_CHECKING:
    from . import Network
    from ._core import Backend, Result, Scheme


class _JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise ValueError(message)


def _json_safe(value: Any) -> Any:
    """Convert NumPy/Arrow/DuckDB scalar values into strict JSON-serializable Python values."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Decimal):
        val = float(value)
        return val if math.isfinite(val) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "item") and callable(value.item):
        return _json_safe(value.item())
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _query_result_sql(result: Result, sql: str) -> list[dict[str, Any]]:
    """Run a DuckDB SQL query over `res` (registered as an Arrow table) and return JSON-safe row dicts."""
    import duckdb

    con = duckdb.connect()
    try:
        con.register("res", result.to_arrow())
        rel = con.sql(sql)
        if rel is None:
            return []
        columns = list(rel.columns)
        rows = rel.fetchall()
        return [{col: _json_safe(val) for col, val in zip(columns, row)} for row in rows]
    finally:
        con.close()


def _solve_payload(
    network: Network,
    *,
    duration: float,
    sample_interval: float,
    backend: Backend = "auto",
    scheme: Scheme = "second",
    max_step: float = 180.0,
    cfl: float = 0.45,
    output: str | Path | None = None,
    sql: str | None = None,
) -> dict[str, Any]:
    """Run `network.solve(...)`, optionally write Parquet output or run SQL, and return JSON payload."""
    res = network.solve(
        duration=duration,
        sample_interval=sample_interval,
        max_step=max_step,
        cfl=cfl,
        backend=backend,
        scheme=scheme,
    )
    payload: dict[str, Any] = {
        "ok": True,
        "device": res.device,
        "steps": int(res.steps),
        "gpu_seconds": _json_safe(res.gpu_seconds),
        "boundary_volume": _json_safe(res.boundary_volume),
        "gross_boundary_volume": _json_safe(res.gross_boundary_volume),
        "volume_residual": _json_safe(res.volume_residual),
        "gauges": list(res.gauge_names),
        "sample_count": len(res.times),
    }
    if output is not None:
        import pyarrow.parquet as pq

        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(res.to_arrow(), out_path)
        payload["output"] = str(out_path.resolve())
    if sql is not None:
        payload["query_rows"] = _query_result_sql(res, sql)
    return payload


def _inspect_payload(network: Network, *, duration: float | None = None) -> tuple[dict[str, Any], int]:
    from ._diagnostics import inspect_network

    diags = inspect_network(network, duration=duration)
    error_count = sum(1 for d in diags if d.severity == "error")
    warning_count = sum(1 for d in diags if d.severity == "warning")
    payload = {
        "ok": error_count == 0,
        "error_count": error_count,
        "warning_count": warning_count,
        "diagnostics": [_json_safe(d.to_dict()) for d in diags],
    }
    return payload, (0 if error_count == 0 else 1)


def _warm_start_payload(
    bundle_dir: str | Path,
    *,
    out_dir: str | Path | None = None,
    t0: float = 0.0,
) -> dict[str, Any]:
    from ._hydraulics import warm_start_network

    net = load_network(bundle_dir)
    warm_start_network(net, t0=t0)
    target = out_dir if out_dir is not None else bundle_dir
    out_path = save_network(net, target)
    return {
        "ok": True,
        "bundle": str(out_path),
        "reaches": list(net._reaches.keys()),
    }


def _build_parser() -> _JsonArgumentParser:
    parser = _JsonArgumentParser(prog="hydro", description="1D Saint-Venant river network solver CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("schema", help="Print the self-describing network and output schema as JSON.")

    inspect_p = subparsers.add_parser("inspect", help="Inspect a Parquet/JSON bundle for hydraulic/topology issues.")
    inspect_p.add_argument("bundle_dir", help="Path to the hydro network bundle directory.")
    inspect_p.add_argument("--duration", type=float, default=None, help="Optional simulation duration in seconds.")

    warm_p = subparsers.add_parser("warm-start", help="Compute steady initial conditions for a network bundle.")
    warm_p.add_argument("bundle_dir", help="Path to the hydro network bundle directory.")
    warm_p.add_argument("--out", dest="out_dir", default=None, help="Optional output bundle directory.")
    warm_p.add_argument("--t0", type=float, default=0.0, help="Reference time in seconds for boundary evaluation.")

    solve_p = subparsers.add_parser("solve", help="Solve a network bundle and return structured JSON summary.")
    solve_p.add_argument("bundle_dir", help="Path to the hydro network bundle directory.")
    solve_p.add_argument("--duration", type=float, required=True, help="Simulation duration in seconds.")
    solve_p.add_argument("--sample-interval", type=float, required=True, help="Output sampling interval in seconds.")
    solve_p.add_argument(
        "--backend",
        choices=("auto", "metal", "cpu", "cpu-fp32"),
        default="auto",
        help="Execution backend (default: auto).",
    )
    solve_p.add_argument(
        "--scheme",
        choices=("first", "second"),
        default="second",
        help="Numerical flux reconstruction scheme (default: second).",
    )
    solve_p.add_argument("--max-step", type=float, default=180.0, help="Maximum time step in seconds.")
    solve_p.add_argument("--cfl", type=float, default=0.45, help="CFL safety number.")
    solve_p.add_argument("--output", default=None, help="Optional Parquet output path for sampled hydrographs.")
    solve_p.add_argument("--sql", default=None, help="Optional DuckDB SQL query over table `res`.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the `hydro` CLI and emit structured JSON to stdout."""
    parser = _build_parser()
    try:
        args = parser.parse_args(list(argv) if argv is not None else None)
        if args.command == "schema":
            print(json.dumps(_json_safe(schema_spec()), indent=2, allow_nan=False))
            return 0
        if args.command == "inspect":
            net = load_network(args.bundle_dir)
            payload, code = _inspect_payload(net, duration=args.duration)
            print(json.dumps(payload, indent=2, allow_nan=False))
            return code
        if args.command == "warm-start":
            payload = _warm_start_payload(args.bundle_dir, out_dir=args.out_dir, t0=args.t0)
            print(json.dumps(payload, indent=2, allow_nan=False))
            return 0
        if args.command == "solve":
            net = load_network(args.bundle_dir)
            payload = _solve_payload(
                net,
                duration=args.duration,
                sample_interval=args.sample_interval,
                backend=cast("Backend", args.backend),
                scheme=cast("Scheme", args.scheme),
                max_step=args.max_step,
                cfl=args.cfl,
                output=args.output,
                sql=args.sql,
            )
            print(json.dumps(payload, indent=2, allow_nan=False))
            return 0
        raise ValueError(f"unknown command {args.command!r}")
    except SystemExit as exc:
        if exc.code == 0 or exc.code is None:
            return 0
        err_payload = {
            "ok": False,
            "error_type": "SystemExit",
            "message": f"CLI exited with code {exc.code}",
        }
        print(json.dumps(err_payload, indent=2, allow_nan=False))
        return 1
    except Exception as exc:
        err_payload = {
            "ok": False,
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        print(json.dumps(err_payload, indent=2, allow_nan=False))
        return 1 if isinstance(exc, (ValueError, FileNotFoundError, TypeError)) else 2
