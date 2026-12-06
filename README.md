# Hydrodynamics

An Apple-silicon solver for unsteady 1D open-channel flow on connected river networks. It advances wetted area and signed discharge with the full Saint-Venant equations, Manning friction, and three-way junctions. The synthetic cases exercise backwater, reversal, tributary confluences, and a branch that splits and rejoins.

## Build and run

Use CMake and Xcode with its Metal Toolchain component. Xcode can install that component with `xcodebuild -downloadComponent MetalToolchain`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure

./build/hydro run --cells 100000 --output hydrographs.csv
./build/hydro run --cells 100000 --split-rejoin --output split-rejoin.csv
./build/hydro run --scheme second --cells 100000 --output second-order.csv
./build/hydro benchmark --backend all --repeats 3 --output-dir bench-results/reproduction
```

`run` defaults to first-order Metal. `--scheme second` selects the MUSCL-SSPRK2 solver on either Metal or CPU. The default benchmark uses the 100,000- and 1,000,000-cell confluence cases, with Metal and FP64 CPU. `--backend all` also runs the multicore FP32 CPU solver. Each backend writes the same time-major CSV with stage in metres and signed discharge in cubic metres per second. The default event runs for 72 simulated hours and records the gauges every 15 minutes, including the initial and final states. `--seed`, `--cells`, `--hours`, and `--sample-seconds` control the synthetic case and outputs. Use `ctest --test-dir build -L cpu` on machines without a Metal device.

The solver accepts arrays of reaches through `Case` in `include/hydro/model.hpp`. Each cell uses a trapezoidal active channel (`width`, `side_slope`), optional compound off-channel dead storage (`storage_depth`, `storage_slope`, contributing to continuity area above bankfull or bench thresholds without entering active Manning conveyance), bed elevation, length, and Manning coefficient, plus optional point or distributed lateral inflows and diversions. External ports prescribe stage, discharge, or a reflecting wall. Open ports and junctions use a linearized outgoing characteristic and require wet, subcritical adjacent states. Junctions enforce a common stage and conserve signed volume flux. Interior cells support wetting and drying. The CLI generates its geometry and forcing from the seed.

`hydro_observed` loads reach geometry and tabulated stage and discharge series, and supports `--backend metal|cpu|cpu-fp32`. Python scripts can also build, warm-start, inspect, and solve networks or single-dispatch GPU ensembles directly in memory through `python/hydro` (ingesting NumPy arrays, Pandas/Polars/GeoPandas DataFrames, PyArrow tables, or DuckDB SQL relations via `Network.from_tables` and 1-row-per-reach hydrography via `Network.from_hydrography`, fitting survey transects with `fit_transect`, launching batched ensembles with `sweep_ensemble` and `solve_ensemble`, assimilating gauge or SWOT swath `WSE` ensembles with `project_swath_observations`, `morozov_inflation`, `eki_update`, and `decompose_macro_edges`, saving/loading Parquet+JSON case bundles, exposing a JSON CLI via `python -m hydro` and stdio MCP server via `python -m hydro.mcp`, and exporting `Result`/`EnsembleResult` directly to DuckDB SQL via Arrow PyCapsule, Pandas, Polars, PyArrow, or xarray; see [AGENTS.md](AGENTS.md)).

### Observed and satellite river benchmarks

- **March 1985 Mississippi–Ohio flood**: NHDPlus flowlines, USACE cross-sections, and three withheld stage gauges. [Reproduction and results](benchmarks/observed/README.md)
- **Coastal backwater M1-to-M2 transition**: Rising inflow against a fixed sea level compared with steady gradually varied flow references. [Reproduction and steady reference](benchmarks/backwater/README.md)
- **Lower Mississippi replay and blind real-SWOT ES-MDA inversion (`Dec 2024 – May 2025`, `392 km`)**: Includes both the CoNED/eHydro survey replay (`replay.py`) and a bathymetry-blind ES-MDA inversion (`swot_real_inversion.py`) assimilating 40 Collection-D SWOT `RiverSP` Node passes (`925` 5-km bins) from a flat 14 m prior, recovering the Belle Chasse M1 backwater scour trough (`19.6 ± 0.7 m` vs. `21.1 m` USGS ADCP) and held-out hourly Belle Chasse stage (`RMSE = 16.1 cm`, `NSE = 0.97`) and discharge (`NSE = 0.98`). [Setup and reproduction](benchmarks/lower_mississippi/README.md)
- **December 2025 Willamette River Basin flood (`154` NHDPlus `COMID`s, `283 km`)**: Compares boundary-ADCP hydraulic geometry (`replay.py`) against a zero-ADCP `SWORD v17c + rivercircuits + BASED v2` prior with Williams meander-belt compound dead storage (`sword_prior.py`), reaching blind Salem discharge `NSE = 0.929`, absolute `NAVD88` stage `NSE = 0.938`, and excess flood-wave kurtosis `-0.05` (`-0.60` observed). [Reproduction and results](benchmarks/willamette/README.md)
- **Jan–Feb 2025 Northern Sacramento–San Joaquin Delta (`64` `COMID`s, `173 km`, multi-loop tidal distributary)**: Evaluates tidal flow reversals (`Q < 0`) transitioning into a `2,175 m³/s` flood pulse across five withheld interior distributary stations under zero-ADCP forward routing (`Stage NSE = 0.947–0.984`, `sword_prior.py`), stage-only Morozov EKI (`2.43 pp` blind 4-branch MAE, `Blind Q NSE = 0.801–0.988`, `stage_eki.py`), and interior-gauge-blind Collection-D SWOT `RiverSP` Node swath EKI (`3.96 pp` blind 4-branch MAE, `Sutter Q NSE = 0.901`, `Lower Sacramento Q NSE = 0.969`, `real_swot_eki.py`). [Reproduction and results](benchmarks/sacramento_delta/README.md)

## Numerics and verification

The first-order CPU and Metal paths share the conservative finite-volume update, hydrostatic reconstruction, asymmetric two-wave HLL flux, and exact quadratic Manning friction step. The second-order CPU and Metal paths share limited MUSCL reconstruction of stage, velocity, and section geometry with a two-stage unsplit IMEX-RK2 update and stiffness-blended quadratic Manning drag. Both Metal paths keep Kahan-compensated wetted-area state, adaptive time steps, endpoint fluxes, water budgets, SIMD-lane interior flux exchange, and hydrograph sampling on the GPU. The host encodes batches and reads back progress at batch boundaries. [Hydrostatic reconstruction](https://publications.imp.fu-berlin.de/478/1/file_2004_siam.pdf)

`hydro verify` checks endpoint and CFL validation, discordant-bed junctions, steady Manning flow, still water over uneven geometry, the Ritter dry-bed dam break, backwater against a constant-tailwater control, a threefold spatial refinement, conservation through splits and rejoins, and CPU/Metal agreement. [SWASHES analytical cases](https://arxiv.org/abs/1110.0288)

`hydro verify --scheme second` checks still water, wetting, steady Manning flow, split/rejoin storage invariance, and CPU/Metal agreement in the higher-order solver. The accuracy race also verifies convergence on two exact smooth solutions and compares elapsed time across grids that meet the same hydrograph targets. [Accuracy race](benchmarks/accuracy/README.md)

Benchmark wall time starts with a prepared case and includes solver initialization, the time loop, final-state validation, and writing the hydrograph CSV. CPU and GPU use the same output schedule. The benchmark gates require a water balance residual below 0.1% of gross boundary volume, a maximum sampled stage difference of 5 cm, a maximum pointwise discharge difference of 2% of each gauge's peak absolute reference flow, and arrival within one output interval. These precision checks use the same mesh. The refinement test checks the effect of spatial discretization separately.

## Network benchmark on M3 Max

The confluence cases used seed 1, 72 simulated hours, and 15-minute output. The table gives medians from three serial runs per backend on a 40-core M3 Max running on battery. Each CPU backend used 16 work tiles.

| Cells | Metal FP32 | CPU FP32 | CPU FP64 | Speedup over CPU FP32 |
| ---: | ---: | ---: | ---: | ---: |
| 100,000 | 0.435 s | 4.476 s | 4.431 s | 10.29× |
| 1,000,000 | 3.252 s | 31.886 s | 34.477 s | 9.80× |

The million-cell network advanced through 11,945 time steps. Metal and FP64 sampled stages differed by at most 0.0172 mm, with a Metal water balance residual of 2.24 parts per million of gross boundary volume. The split/rejoin fixture ran in 3.309 s at one million cells in a separate single Metal run. The full run log, hydrographs, hardware details, and timings are in `bench-results/final`. Split/rejoin receipts are in `bench-results/final-split` and `bench-results/final-split-large`.

## GPU tuning and external comparisons

The Metal update shares each interior face's flux between neighboring SIMD lanes. A halo lane covers the boundary between SIMD groups, and the link table handles cells with noncontiguous neighbors. The same dispatch computes the next step's CFL bounds and reuses the updated depth for Manning drag and the wave speed. The optimization receipts under `bench-results/variant-comparison` include the initial solver, fused CFL, SIMD flux exchange, depth reuse, and neighbor-state exchange. The last of these gave similar or slower elapsed time in these cases. The threadgroup sweep is in `bench-results/group-width`.

In two timestamped million-cell runs, the cell update accounted for 86.5–87.3% of sampled GPU pass time, endpoints accounted for 7.4–7.9%, and CFL selection accounted for 5.3–5.6%. The profiled windows used separate passes for timestamping and took about 14% longer than neighboring batches. The native counter set provided timing. [Profile and reproduction](bench-results/optimization/profile/README.md)

Implicit-neighbor trials compared explicit links, packed endpoint masks, and one-word cell descriptors over six balanced rounds. The two packed variants reproduced the hydrographs byte-for-byte. At a million cells their median wall times were 4.03 and 3.94 s against 4.19 s for the explicit layout, with three and four paired wins respectively. Both variants had higher median time at 100,000 cells. The production solver uses explicit links. [Paired timings](bench-results/optimization/link-race/summary.txt)

On the 2 km reflecting-channel Ritter case, hydro took 0.096 s and LISFLOOD-FP 8.3 Metal FV1 took 0.615 s in adaptive mode. These are five-run process medians with both solvers passing the analytical depth, discharge, and water balance checks. The 2D run used four identical transverse rows and wrote its standard rasters. [Reproduction and accuracy metrics](benchmarks/lisflood/README.md)

The small SPRNT compatibility case uses equal junction beds and proportional cross-sections so SPRNT's fixed junction area ratios correspond to a common stage. After 9× refinement, maximum stage difference was 3.91 mm. The outlet-adjacent discharge trace differed by 3.38% of its peak absolute flow, above the 2% comparison gate. The pinned build and gauge evidence are in `bench-results/external/sprnt`. [SPRNT implementation](https://github.com/frank-y-liu/SPRNT/tree/bf101cc0fd22e26afb027611ceb57b056a9d35c3)
