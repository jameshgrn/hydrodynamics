# Accuracy-matched Metal race

Both methods solve the full Saint-Venant equations on a fixed network of 63 reaches. The 12-hour event starts from still water, raises the downstream stage to cause reversal, and then brings in discharge pulses at the headwaters. Each grid samples the same continuous reach lengths, bed elevations, trapezoidal sections, roughness, and forcing. Eight gauges are interpolated at fixed physical positions every five minutes.

## Reproduce

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure

build/hydro_accuracy reference bench-results/accuracy-reproduction
build/hydro_accuracy race build/hydro.metallib bench-results/accuracy-reproduction
```

Reference generation runs the FP64 CPU solver at 2,048 and 4,096 cells per reach. This step can take several minutes. It accepts the finer reference only when the pair agrees within 1 cm of stage, 0.4% of each station's peak absolute discharge, and 60 s of arrival time. The benchmark identifies the reference fixture and FP64 sources by a build fingerprint. A fresh output directory is required when that fingerprint changes.

The two Metal methods have the same gates against the accepted reference. Maximum sampled stage error must be at most 5 cm. Maximum sampled discharge error must be at most 2% of each gauge's peak absolute reference discharge, with a 1 m³/s normalization floor. Early tailwater arrival must agree within 300 s, volume residual must be below 0.1% of gross boundary flow, and the near-outlet gauge must see both signs of discharge. Arrival is the first rising crossing of 25% of the early stage crest at the upstream main-stem gauge.

The sweep starts at eight cells per reach and advances through the prescribed resolution ladder. It times up to two passing resolutions per method in three serial repeats, alternating method order, with solver setup, output validation, and gauge CSV writes included. `race.csv` contains each trial and its errors. The reported winner is the faster median among the repeated passing grids for each method.

## Numerical checks

The higher-order path uses limited reconstruction of stage, velocity, and cross-section geometry, followed by two SSPRK2 stages and a split Manning drag update. Reconstruction falls back to the cell state near dry fronts or steep gradients. The open-port and junction closures require wet, subcritical adjacent flow. Both RK stages, boundary fluxes, and time-step selection run on Metal.

`hydro_accuracy convergence` compares both schemes to an exact periodic nonlinear simple wave before shock formation and an exact Bernoulli steady flow in a smooth variable trapezoidal channel. Separate `hydro verify --scheme second` checks cover dry lake balance, Ritter wetting, and split/rejoin reversal. The hydrograph gates measure agreement at the sampled gauges. The analytical and wet/dry checks cover separate aspects of the solution. [Conservative Saint-Venant formulation](https://hess.copernicus.org/articles/23/1281/2019/hess-23-1281-2019.html) · [Hydrostatic reconstruction](https://publications.imp.fu-berlin.de/478/1/file_2004_siam.pdf)

## M3 Max results

The 2,048 to 4,096 reference refinement moved sampled stage by at most 0.288 mm, scaled discharge by 0.287%, and the early arrival by 0.231 s. Both Metal methods passed the frozen gates.

| Method | Cells per reach | Total cells | Time steps | Median wall | Max stage error | Max scaled Q error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First order | 512 | 32,256 | 30,570 | 0.6464 s | 1.61 mm | 1.764% |
| Second order | 16 | 1,008 | 2,195 | 0.1083 s | 1.10 mm | 1.599% |
| Second order | 24 | 1,512 | 3,308 | 0.1732 s | 0.68 mm | 0.630% |

Second order reached the common tolerance 5.97× faster on this event. The accepted reference, grid sweep, hydrographs, and repeat timings are in `bench-results/optimization/final/matched`. Both FP64 grids and the refinement check are in `bench-results/optimization/accuracy`.

The 72-hour million-cell fixture uses a different, fixed grid. In single runs it took 2.10 s with first order and 10.06 s with second order. Second order completed 13,425 steps, reproduced flow reversal, and had a volume residual of 0.0205 parts per billion of gross boundary flow. The fixed-grid check and the accuracy race measure different workloads.

Two launch-fusion trials reproduced the same hydrographs and gave mixed timing results across the matched grid and a 100,000-cell test. The production solver fuses MUSCL face reconstruction into the two RK update passes in threadgroup memory and evaluates endpoint reconstructions on demand. The earlier paired launch trials are in `bench-results/optimization/second-fast/pairs`.
