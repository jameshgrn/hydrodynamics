# Agent Guide (`hydro`)

Apple-silicon Metal + multicore CPU solver for unsteady 1D Saint-Venant open-channel flow on connected river networks.

## Core Invariants & Units

- **SI units everywhere**: length/elevation/stage/depth in `m`, area in `m²`, discharge in `m³/s`, velocity in `m/s`, time in `s`, Manning roughness $n$ in `s/m^(1/3)` (`g = 9.80665 m/s²`).
- **Reach orientation**: each reach runs from `"left"` (index `0`, `distance_m = 0`) to `"right"` (index `count - 1`, `distance_m = length`). `discharge` is signed along the reach (**positive toward `"right"`**, negative on flow reversal).
- **Open-port validity**: `stage` boundaries, `discharge` boundaries, and 3-way `junctions` use linearized outgoing characteristics and **require wet (`depth > 1e-5 m`) and subcritical (`Fr < 1`) adjacent states**. Interior cells support wetting and drying (`depth = 0`) and transcritical jumps; reflecting `"wall"` boundaries support dry/supercritical cells.
- **Workflow rule for real rivers**: always run `net.warm_start()` (1D steady backwater GVF) and `net.inspect(duration=...)` before `net.solve(...)` unless exact initial conditions are already known.

## Build & Selective Testing

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# Fast targeted checks (do not run multi-minute accuracy sweeps routinely):
ctest --test-dir build -L cpu --output-on-failure
ctest --test-dir build -L metal --output-on-failure
uv run pytest -q tests/test_python_api.py
uv run ruff check python tests benchmarks
uv run ty check python tests
```

## Python API (`python/hydro`)

### 1. Fit bathymetry, warm-start, inspect, and solve

```python
import duckdb
import hydro

# Optional: fit surveyed (station_m, elevation_m) transect to trapezoid
sec = hydro.fit_transect(stations_m, elevations_m, stage_range=(2.0, 12.0), manning=0.028)

net = hydro.Network()
net.add_reach("main", dx=250.0, bed=bed_z, width=sec.width_m, side_slope=sec.side_slope,
              manning=sec.manning, storage_depth=4.5, storage_slope=20.0, initial_stage=bed_z + 2.0)
net.add_series_boundary("main", "left", "discharge", times=[0.0, 86400.0], values=[800.0, 2400.0])
net.add_pulse_boundary("main", "right", "stage", base=10.0)
# Optional point or distributed lateral inflows (> 0) and diversions/losses (< 0):
net.add_lateral_series("main", times=[0.0, 86400.0], values=[-120.0, -350.0], distance_m=3000.0, name="diversion")
net.add_lateral_pulse("main", base=25.0, start_m=500.0, end_m=2500.0, name="runoff")
net.add_gauge("mid", "main", distance_m=5000.0)

net.warm_start()  # Computes steady GVF initial_area & initial_discharge in-place
diags = net.inspect(duration=86400.0)
assert not [d for d in diags if d.severity == "error"], diags

res = net.solve(duration=86400.0, sample_interval=900.0, backend="auto", scheme="second")
# backend="auto" (default) picks "cpu" below 640 cells (2nd-order) / 1,024 cells (1st-order) and "metal" above.

# Zero-copy SQL query directly over Result via Arrow PyCapsule:
con = duckdb.connect()
con.sql("SELECT gauge, MAX(stage_m) AS crest_m, MAX(froude) AS max_fr FROM res GROUP BY gauge").show()
ds = res.to_xarray()  # or res.to_dataframe(), res.to_polars(), res.to_arrow()
```

### 2. Tabular & Hydrography Input (`Network.from_tables` / `Network.from_hydrography`)

Pass dicts, Pandas/Polars/GeoPandas DataFrames, PyArrow tables, or DuckDB relations (with optional `epoch=...` or `timestamp` columns in `boundary_series` / `source_series` so `Result` / `EnsembleResult` carry UTC `timestamps`):
- `Network.from_hydrography(reaches, max_dx=500.0, min_reach_length_m=0.0, ...)`: discretizes 1-row-per-reach tables (`reach`, `width`, `length_m` or metric `LineString` `geometry`, `from_node`/`to_node` or `to_reach`, optional `side_slope`, `manning`, `storage_depth`, `storage_slope`, and `slope` [topologically integrated from `outlet_bed`] or `up_bed`/`dn_bed` or `bed`), optionally coalesces short serial sliver reaches (`< min_reach_length_m`), and snaps `Point` / `(x, y)` `gauges`, `sources`, and `source_series` onto reach centerlines.
- `cells` (required for `from_tables`): `reach`, `dx`, `bed`, `width`, `initial_stage` (or `initial_area`), optional `cell_index`, `side_slope`, `manning`, `storage_depth`, `storage_slope`, `initial_discharge`.
- Topology (pass `reaches` **or** explicit `junctions`/`links`):
  - `reaches`: `reach` plus either (`from_node`, `to_node`) or directed `to_reach` (scalar, list, or multi-row edge list; degree-1 external ports, degree-2 cell-to-cell serial links, degree-3 junctions, degree-4+ auto-split into 3-way junctions).
  - `junctions` / `links`: explicit 3-way `junctions` (`reach_1..3`, `end_1..3`) and/or serial `links` (`upstream_reach`, `downstream_reach`, matching `net.add_link(up, dn)`).
- `boundaries`: `reach`, `end` (`"left"|"right"`), `kind` (`"wall"|"stage"|"discharge"`), optional `base`, `amplitude`, `start`, `duration`.
- `boundary_series`: `reach`, `end`, `time_s` (or `timestamp`), `value`, optional `kind`.
- `sources` (optional): `reach`, `base`, optional `name`, `distance_m` (point) or `start_m`/`end_m` (interval), `per_meter`, `amplitude`, `start`, `duration`.
- `source_series` (optional): `reach`, `time_s` (or `timestamp`), `value`, optional `name`, `distance_m`, `start_m`, `end_m`, `per_meter`.
- `gauges`: `name` (or `gauge`), `reach`, `distance_m` (or `Point` `geometry` / `x`, `y` in `from_hydrography`).

Save/load self-contained Parquet+JSON bundles with `net.save("case_dir")` and `hydro.Network.load("case_dir")`.

### 3. Single-Dispatch GPU Ensembles (`sweep_ensemble` / `solve_ensemble`)

Pack hundreds of parameter realizations into one GPU launch to saturate Apple Silicon:

```python
params = {"run_id": ["low_n", "base", "high_n"], "manning_scale": [0.85, 1.0, 1.15]}
ens = hydro.sweep_ensemble(net, params, duration=86400.0, sample_interval=900.0, backend="metal")
# Query all runs at once in DuckDB:
con.sql("SELECT run_id, gauge, MAX(stage_m) FROM ens GROUP BY run_id, gauge").show()
```
Supported `sweep_ensemble` parameter columns: `run_id`, `manning_scale`, `manning`, `manning:<reach>`, `bed_offset`, `bed_offset:<reach>`, `width_scale`, `width_scale:<reach>`, `inflow_scale`, `boundary_scale:<reach>:<end>`, `lateral_scale`, `source_scale:<name>`.

### 4. Ensemble Kalman & SWOT Swath Inversion (`eki_update` / `project_swath_observations`)

Assimilate gauge or satellite water-surface elevation (`WSE`) observations across batched `solve_ensemble` runs:

```python
macro_edges = hydro.decompose_macro_edges(reaches_df)  # Maximal degree-2 chains between junctions/ports

# Project single-pass SWOT WSE into (bias, xtrk_roll) nuisance modes + roll-free orthogonal WSE:
g_proj, y_proj, sig_proj, orth_slice = hydro.project_swath_observations(
    g_pass, y_pass, sigma_orth=0.05, xtrk_m=xtrk_dist_m, sigma_bias=0.16, sigma_roll_per_10km=0.14
)
alpha = hydro.morozov_inflation(g_proj, y_proj, sig_proj, target_rmse=0.06, eval_mask=orth_slice)
if alpha is not None:
    u_ens = hydro.eki_update(u_ens, g_proj, y_proj, sig_proj, alpha=alpha, svd_tol=0.0, rng=42)
```

## JSON CLI & MCP Server

```sh
# Machine-readable JSON CLI:
uv run python -m hydro schema
uv run python -m hydro inspect path/to/bundle --duration 86400
uv run python -m hydro warm-start path/to/bundle
uv run python -m hydro solve path/to/bundle --duration 86400 --sample-interval 900 \
  --backend metal --scheme second --output out.parquet \
  --sql "SELECT gauge, MAX(stage_m) AS peak_stage_m FROM res GROUP BY gauge"

# Zero-dependency stdio MCP server (exposes hydro_schema, hydro_inspect,
# hydro_warm_start, hydro_solve, hydro_fit_transect):
uv run python -m hydro.mcp
```
