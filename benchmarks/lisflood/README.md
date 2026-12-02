# Reflecting-channel comparison with LISFLOOD-FP

This case follows the dry-bed Ritter test shipped with LISFLOOD-FP 8.3. The channel is 2 km long with 3,200 longitudinal cells at 0.625 m spacing. A 1 m water column covers the upstream half at the start. The bed is flat and frictionless. Closed boundaries and uniform initial conditions across the channel preserve one-dimensional flow. LISFLOOD-FP solves a 3,200 × 4 raster and hydro solves a 3,200-cell channel with the same 2.5 m width. [LISFLOOD-FP 8.3 archive](https://doi.org/10.5281/zenodo.13121119) · [SWASHES analytical solutions](https://arxiv.org/abs/1110.0288)

The comparison checks cell-centered depth and longitudinal unit discharge against Ritter's solution. It requires scaled L1 depth and discharge errors below 0.03 and 0.035 respectively, normalizing by the length of the rarefaction fan and the reference depth and discharge scales. Relative volume residual must stay below 0.01%. It also verifies that the LISFLOOD-FP transverse rows agree and transverse discharge stays below `1e-5 m²/s`.

The fixed-step test uses 1,920 steps of 1/32 s in both solvers. The adaptive test uses each solver's CFL condition and runs hydro to the final time reported by LISFLOOD-FP. Each row in the receipts measures one process from launch through writing output. LISFLOOD-FP writes its standard maximum-depth and mass files in addition to the state rasters. Hydro writes a one-dimensional profile. The script excludes the analytical comparison and fixture preparation from timing.

## Reproduce on Apple silicon

Install Xcode, CMake, Homebrew `libomp` and `netcdf`, and Python 3.10 or later. From the repository root, use a fresh scratch directory under `bench-results/external` and build the native binaries.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 8

external="$PWD/bench-results/external/repro"
mkdir -p "$external"
curl --fail --location \
  https://zenodo.org/records/13121119/files/LISFLOOD-FP-8.3.zip \
  -o "$external/LISFLOOD-FP-8.3.zip"
printf '%s  %s\n' f9ea2753482da1e730ba34645a2b9b773d05d0a401a3524f79825b76ec7a4e8d \
  "$external/LISFLOOD-FP-8.3.zip" | shasum -a 256 -c
unzip -q "$external/LISFLOOD-FP-8.3.zip" -d "$external"
release="$external/LISFLOOD-FP-8.3"
libomp="$(brew --prefix libomp)"
cmake -S "$release/source" -B "$release/build" -DCMAKE_BUILD_TYPE=Release \
  -D_CONFIG="$release/config.float.cmake" \
  -DOpenMP_CXX_FLAGS="-Xclang -fopenmp -I$libomp/include" \
  -DOpenMP_C_FLAGS="-Xclang -fopenmp -I$libomp/include" \
  -DOpenMP_CXX_LIB_NAMES=omp -DOpenMP_C_LIB_NAMES=omp \
  -DOpenMP_omp_LIBRARY="$libomp/lib/libomp.dylib"
cmake --build "$release/build" -j 8 --target lisflood

xcrun clang++ -std=c++20 -O3 -fobjc-arc -I include \
  benchmarks/lisflood/hydro_ritter.cpp src/model.cpp src/metal.mm \
  -framework Metal -framework Foundation -o "$external/hydro_ritter"
```

Run both modes serially. The script uses one OpenMP thread for LISFLOOD-FP on this small grid and alternates solver order across the five repetitions.

```sh
uv run python benchmarks/lisflood/compare.py --lisflood "$release/build/lisflood" \
  --hydro "$external/hydro_ritter" --metallib build/hydro.metallib --out "$external/fixed"
uv run python benchmarks/lisflood/compare.py --lisflood "$release/build/lisflood" \
  --hydro "$external/hydro_ritter" --metallib build/hydro.metallib --out "$external/adaptive" --adaptive
```

## M3 Max results

| Test | Simulated time | LISFLOOD-FP Metal | Hydro Metal | Speedup | Depth RMSE (LISFLOOD-FP / hydro) |
|---|---:|---:|---:|---:|---:|
| Fixed step | 60.000 s | 0.986946 s | 0.091892 s | 10.74× | 2.388 / 3.184 mm |
| Adaptive CFL | 60.004 s | 0.615284 s | 0.095874 s | 6.42× | 2.166 / 3.053 mm |

The table uses median process wall time from five repetitions per mode. The adaptive case took 1,067 steps in LISFLOOD-FP and 1,146 in hydro. The receipts are in `bench-results/external/ritter-final/fixed/summary.csv` and `bench-results/external/ritter-final/adaptive/summary.csv`, alongside each run's logs and final fields. The hydro shader was `build/hydro.metallib` with SHA-256 `8a93182eba820a22bacd7ba0fb789aa8f401ff1aa066e21dc514d7bd25bfa0e1`.
