"""Parquet/JSON case bundle serialization and self-describing schema helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._core import DRY_DEPTH, GRAVITY
from ._time import format_epoch_iso

if TYPE_CHECKING:
    from . import Network

BUNDLE_FORMAT = "hydro_network"
BUNDLE_VERSION = 1
BUNDLE_TABLES: tuple[str, ...] = (
    "cells",
    "junctions",
    "boundaries",
    "boundary_series",
    "gauges",
)


def save_network(network: Network, directory: str | Path) -> Path:
    """Validate `network` and write a Parquet + manifest.json case bundle to `directory`."""
    import pyarrow.parquet as pq

    network._validate_ports_assigned()
    bundle_dir = Path(directory)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    tables = network.to_tables()
    row_counts: dict[str, int] = {}
    for name in BUNDLE_TABLES:
        tbl = tables[name]
        pq.write_table(tbl, bundle_dir / f"{name}.parquet")
        row_counts[name] = int(tbl.num_rows)

    for name in ("links", "sources", "source_series"):
        parquet_path = bundle_dir / f"{name}.parquet"
        if name in tables:
            tbl = tables[name]
            pq.write_table(tbl, parquet_path)
            row_counts[name] = int(tbl.num_rows)
        elif parquet_path.exists():
            parquet_path.unlink()

    manifest: dict[str, Any] = {
        "format": BUNDLE_FORMAT,
        "version": BUNDLE_VERSION,
        "reaches": list(network._reaches.keys()),
        "row_counts": row_counts,
    }
    if network.epoch is not None:
        manifest["epoch"] = format_epoch_iso(network.epoch)
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return bundle_dir.resolve()


def load_network(directory: str | Path) -> Network:
    """Load a `Network` from a Parquet + manifest.json case bundle directory."""
    import pyarrow.parquet as pq

    from . import Network

    bundle_dir = Path(directory)
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"bundle directory does not exist: {bundle_dir}")

    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"bundle manifest not found: {manifest_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in bundle manifest {manifest_path}: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError(f"bundle manifest {manifest_path} must be a JSON object")
    if manifest.get("format") != BUNDLE_FORMAT:
        raise ValueError(
            f"unsupported bundle format {manifest.get('format')!r} in {manifest_path}; expected {BUNDLE_FORMAT!r}"
        )
    if manifest.get("version") != BUNDLE_VERSION:
        raise ValueError(
            f"unsupported bundle version {manifest.get('version')!r} in {manifest_path}; expected {BUNDLE_VERSION}"
        )

    tables: dict[str, Any] = {}
    for name in BUNDLE_TABLES:
        parquet_path = bundle_dir / f"{name}.parquet"
        if not parquet_path.is_file():
            raise FileNotFoundError(f"missing bundle table {parquet_path}")
        tables[name] = pq.read_table(parquet_path)

    links_path = bundle_dir / "links.parquet"
    sources_path = bundle_dir / "sources.parquet"
    source_series_path = bundle_dir / "source_series.parquet"
    return Network.from_tables(
        tables["cells"],
        junctions=tables["junctions"],
        links=pq.read_table(links_path) if links_path.is_file() else None,
        boundaries=tables["boundaries"],
        boundary_series=tables["boundary_series"],
        gauges=tables["gauges"],
        sources=pq.read_table(sources_path) if sources_path.is_file() else None,
        source_series=pq.read_table(source_series_path) if source_series_path.is_file() else None,
        epoch=manifest.get("epoch"),
    )


def schema_spec() -> dict[str, Any]:
    """Return a self-describing schema and physics contract for `hydro` networks and outputs."""
    return {
        "format": BUNDLE_FORMAT,
        "version": BUNDLE_VERSION,
        "constants": {
            "gravity_m_s2": GRAVITY,
            "dry_depth_m": DRY_DEPTH,
        },
        "units": {
            "length": "m",
            "area": "m2",
            "discharge": "m3/s",
            "velocity": "m/s",
            "time": "s",
            "manning": "s/m^(1/3)",
            "side_slope": "dimensionless (horizontal:vertical)",
            "froude": "dimensionless",
        },
        "conventions": {
            "reach_orientation": "Cells are ordered from 'left' (x = 0) to 'right' (x = sum(dx)).",
            "discharge_sign": "Positive discharge flows from 'left' toward 'right'.",
            "cross_section": (
                "Active trapezoidal conveyance with bottom width b, side slope z, active area h*(b + z*h), "
                "plus optional off-channel dead storage z_s * max(0, h - h_s)^2 above storage_depth h_s."
            ),
            "open_port_rules": {
                "wet_depth_min_m": DRY_DEPTH,
                "froude_limit": 1.0,
                "rule": f"Open stage/discharge ports must stay wet (depth > {DRY_DEPTH} m) and subcritical (Fr < 1).",
            },
            "topology": (
                "Every reach 'left' and 'right' endpoint must be assigned to a boundary, "
                "a serial reach link, or a three-way junction."
            ),
        },
        "input_tables": {
            "cells": {
                "description": "Per-cell geometry and initial hydraulic state ordered along each reach.",
                "columns": {
                    "reach": {"type": "string", "required": True, "constraints": "non-empty reach identifier"},
                    "cell_index": {
                        "type": "int64",
                        "required": False,
                        "constraints": "0..N-1 per reach; required if reach rows are not contiguous",
                    },
                    "dx": {"type": "float64", "required": True, "unit": "m", "constraints": "> 0"},
                    "bed": {"type": "float64", "required": True, "unit": "m"},
                    "width": {"type": "float64", "required": True, "unit": "m", "constraints": "> 0"},
                    "side_slope": {"type": "float64", "required": False, "default": 0.0, "constraints": ">= 0"},
                    "manning": {
                        "type": "float64",
                        "required": False,
                        "unit": "s/m^(1/3)",
                        "default": 0.0,
                        "constraints": ">= 0",
                    },
                    "storage_depth": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "default": 0.0,
                        "constraints": ">= 0",
                    },
                    "storage_slope": {
                        "type": "float64",
                        "required": False,
                        "default": 0.0,
                        "constraints": ">= 0",
                    },
                    "initial_stage": {
                        "type": "float64",
                        "required": "exactly one of initial_stage or initial_area",
                        "unit": "m",
                        "constraints": ">= bed",
                    },
                    "initial_area": {
                        "type": "float64",
                        "required": "exactly one of initial_stage or initial_area",
                        "unit": "m2",
                        "constraints": ">= 0",
                    },
                    "initial_discharge": {
                        "type": "float64",
                        "required": False,
                        "unit": "m3/s",
                        "default": 0.0,
                        "constraints": "must be 0 when dry",
                    },
                },
            },
            "reaches": {
                "description": (
                    "Optional graph-topology table via shared nodes ('from_node', 'to_node') or "
                    "directed downstream pointers ('to_reach'); mutually exclusive with junctions/links."
                ),
                "columns": {
                    "reach": {"type": "string", "required": True},
                    "from_node": {
                        "type": "string|int64",
                        "required": "required in node mode",
                        "constraints": "assigned to reach 'left'",
                    },
                    "to_node": {
                        "type": "string|int64",
                        "required": "required in node mode",
                        "constraints": "assigned to reach 'right'",
                    },
                    "to_reach": {
                        "type": "string|list<string>|null",
                        "required": "required in pointer mode",
                        "constraints": "downstream reach(es) connected to reach 'right'; null/empty for outlets",
                    },
                },
                "constraints": (
                    "Degree-1 nodes remain open for boundaries; consistent degree-2 nodes wire cell-to-cell "
                    "serial links; degree-3 nodes wire 3-way junctions; degree-4+ nodes split automatically "
                    "into cascaded 3-way junctions."
                ),
            },
            "links": {
                "description": "Optional explicit serial reach links connecting upstream 'right' to downstream 'left'.",
                "columns": {
                    "upstream_reach": {"type": "string", "required": True},
                    "downstream_reach": {"type": "string", "required": True},
                },
            },
            "junctions": {
                "description": "Explicit three-way junctions connecting three distinct reach endpoints.",
                "columns": {
                    "reach_1": {"type": "string", "required": True},
                    "end_1": {"type": "string", "required": True, "enum": ["left", "right"]},
                    "reach_2": {"type": "string", "required": True},
                    "end_2": {"type": "string", "required": True, "enum": ["left", "right"]},
                    "reach_3": {"type": "string", "required": True},
                    "end_3": {"type": "string", "required": True, "enum": ["left", "right"]},
                },
                "constraints": "Must include both 'left' and 'right' reach ends.",
            },
            "boundaries": {
                "description": "Wall and analytical cosine-pulse boundary conditions at open reach endpoints.",
                "columns": {
                    "reach": {"type": "string", "required": True},
                    "end": {"type": "string", "required": True, "enum": ["left", "right"]},
                    "kind": {"type": "string", "required": True, "enum": ["wall", "stage", "discharge"]},
                    "base": {"type": "float64", "required": "required for stage/discharge pulse", "unit": "m or m3/s"},
                    "amplitude": {"type": "float64", "required": False, "default": 0.0, "unit": "m or m3/s"},
                    "start": {"type": "float64", "required": False, "default": 0.0, "unit": "s"},
                    "duration": {"type": "float64", "required": False, "default": 0.0, "unit": "s"},
                },
            },
            "boundary_series": {
                "description": "Piecewise-linear time-series boundary conditions at open reach endpoints.",
                "columns": {
                    "reach": {"type": "string", "required": True},
                    "end": {"type": "string", "required": True, "enum": ["left", "right"]},
                    "kind": {
                        "type": "string",
                        "required": "required unless provided in boundaries",
                        "enum": ["stage", "discharge"],
                    },
                    "time_s": {
                        "type": "float64|timestamp",
                        "required": "exactly one of time_s or timestamp",
                        "unit": "s",
                        "constraints": "strictly increasing, >= 2 rows per endpoint",
                    },
                    "timestamp": {
                        "type": "timestamp[ns, tz=UTC]|string",
                        "required": "exactly one of time_s or timestamp",
                        "constraints": "strictly increasing UTC/ISO-8601 timestamps",
                    },
                    "value": {"type": "float64", "required": True, "unit": "m or m3/s"},
                },
            },
            "gauges": {
                "description": "Optional spatial observation stations interpolated along reaches.",
                "columns": {
                    "name": {"type": "string", "required": "exactly one of name or gauge", "constraints": "unique"},
                    "gauge": {"type": "string", "required": "exactly one of name or gauge", "constraints": "unique"},
                    "reach": {"type": "string", "required": True},
                    "distance_m": {
                        "type": "float64",
                        "required": True,
                        "unit": "m",
                        "constraints": "[0, reach_length]",
                    },
                },
            },
            "sources": {
                "description": "Optional point or reach-distributed pulse/constant lateral inflows or losses.",
                "columns": {
                    "name": {"type": "string", "required": False, "constraints": "unique when provided"},
                    "reach": {"type": "string", "required": True},
                    "distance_m": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "constraints": "[0, reach_length] for point sources; cannot combine with start_m/end_m",
                    },
                    "start_m": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "default": 0.0,
                        "constraints": "interval start in [0, end_m)",
                    },
                    "end_m": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "default": "reach_length",
                        "constraints": "interval end in (start_m, reach_length]",
                    },
                    "per_meter": {
                        "type": "bool",
                        "required": False,
                        "default": False,
                        "constraints": "false for total m3/s, true for m2/s per meter along interval",
                    },
                    "base": {"type": "float64", "required": True, "unit": "m3/s or m2/s"},
                    "amplitude": {"type": "float64", "required": False, "default": 0.0, "unit": "m3/s or m2/s"},
                    "start": {"type": "float64", "required": False, "default": 0.0, "unit": "s"},
                    "duration": {"type": "float64", "required": False, "default": 0.0, "unit": "s"},
                },
            },
            "source_series": {
                "description": "Optional piecewise-linear time-series lateral inflows or losses.",
                "columns": {
                    "name": {"type": "string", "required": False, "constraints": "unique per series when provided"},
                    "reach": {"type": "string", "required": True},
                    "distance_m": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "constraints": "[0, reach_length] for point sources; cannot combine with start_m/end_m",
                    },
                    "start_m": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "default": 0.0,
                        "constraints": "interval start in [0, end_m)",
                    },
                    "end_m": {
                        "type": "float64",
                        "required": False,
                        "unit": "m",
                        "default": "reach_length",
                        "constraints": "interval end in (start_m, reach_length]",
                    },
                    "per_meter": {
                        "type": "bool",
                        "required": False,
                        "default": False,
                        "constraints": "false for total m3/s, true for m2/s per meter along interval",
                    },
                    "time_s": {
                        "type": "float64|timestamp",
                        "required": "exactly one of time_s or timestamp",
                        "unit": "s",
                        "constraints": "strictly increasing, >= 2 rows per source",
                    },
                    "timestamp": {
                        "type": "timestamp[ns, tz=UTC]|string",
                        "required": "exactly one of time_s or timestamp",
                        "constraints": "strictly increasing UTC/ISO-8601 timestamps",
                    },
                    "value": {"type": "float64", "required": True, "unit": "m3/s or m2/s"},
                },
            },
        },
        "output_hydrograph": {
            "description": "Long-format Arrow/Parquet/DuckDB table returned by `Result.to_arrow()`.",
            "columns": {
                "timestamp": {
                    "type": "timestamp[ns, tz=UTC]",
                    "nullable": False,
                    "present": "included when Network/Result has a non-null epoch",
                },
                "time_s": {"type": "float64", "nullable": False, "unit": "s"},
                "gauge": {"type": "string", "nullable": False},
                "reach": {"type": "string", "nullable": True},
                "distance_m": {"type": "float64", "nullable": True, "unit": "m"},
                "bed_m": {"type": "float64", "nullable": False, "unit": "m"},
                "stage_m": {"type": "float64", "nullable": False, "unit": "m"},
                "depth_m": {"type": "float64", "nullable": False, "unit": "m"},
                "discharge_m3_s": {"type": "float64", "nullable": False, "unit": "m3/s"},
                "velocity_m_s": {"type": "float64", "nullable": False, "unit": "m/s"},
                "froude": {"type": "float64", "nullable": False, "unit": "1"},
            },
        },
    }
