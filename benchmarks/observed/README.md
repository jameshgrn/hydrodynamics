# March 1985 Mississippi–Ohio flood

The case reconstructs the flood around the Mississippi–Ohio confluence at Cairo, Illinois. It runs from February 16 to March 31, 1985, with seven days of spin-up. Scoring uses 36 daily observations per gauge, February 23 through March 30. The native Metal solver interpolates the boundary series linearly at its adaptive time steps. [USACE calibration workshop and data](https://www.hec.usace.army.mil/confluence/rasdocs/rastraining/latest/hec-ras-classes/prospect/1d-unsteady-flow-2026)

| Role | Location | Record |
| --- | --- | --- |
| Inflow | Thebes on the upper Mississippi | Archived discharge |
| Inflow | Lock and Dam 53 tailwater on the Ohio | Archived discharge |
| Tailwater | Hickman on the lower Mississippi | Observed water-surface elevation |
| Evaluation | Thompson Landing, Birds Point, and Cairo | Observed water-surface elevation |

The three reaches span 152.3 km along NHDPlus V2 downstream mainstem flowlines. We clip the routes at the published locations for Thebes, Lock and Dam 53, and Hickman. The Hickman gauge coordinate is 1.12 km from the projected NHDPlus centerline. Thompson Landing and Birds Point use the workshop river stations. Cairo uses the published Ohio River gauge location, which projects 3.5 km upstream of the NHDPlus confluence. [USGS NLDI navigation](https://api.water.usgs.gov/docs/nldi/navigation/) · [Lock and Dam 53 site](https://www.loc.gov/pictures/item/il1095/) · [Hickman gauge](https://rivergages.mvr.usace.army.mil/WaterControl/stationinfo2.cfm?dt=E&sid=MS113) · [Cairo gauge](https://rivergages.mvr.usace.army.mil/WaterControl/stationinfo2.cfm?dt=E&sid=OH111)

The NHDPlus routes provide chainage and connectivity. The workshop's 135 cross-sections provide channel elevations and Manning roughness. Within each reach, we scale the archived channel distances to the NHDPlus length. We integrate the archived transects and fit trapezoids to area and top width over a stage range estimated from the boundary data. Each effective Manning coefficient comes from the archived section's conveyance over that range. We use the supplied baseline roughness and withhold the three evaluation series from fitting, initialization, and forcing. The trapezoids simplify overbank storage and conveyance. [Workshop model and calibration notes](https://www.hec.usace.army.mil/confluence/rasdocs/rastraining/files/latest/217581256/217581334/1/1729729420357/WSolution%2B-%2BCalibration%2Bfor%2Bthe%2BMiss%2B-%2BOhio.pdf)

We keep DSS timestamps in the archive's clock and convert elevations and discharges from the US customary deck to SI. The Hickman DSS series matches the 365 daily elevations embedded in the USACE plan to within 0.002 ft. The Lock and Dam 53 discharge DSS record lacks unit metadata. We use ft³/s based on the archive's US customary flow setup. Thompson Landing samples are at 08:00. Birds Point and Cairo samples are at 00:00. Scores pair model and gauge values at those times.

## Reproduce

Build on Apple silicon with Xcode's Metal Toolchain and CMake. Python 3.10+ needs NumPy, SciPy, Shapely, and PyProj. Matplotlib is used for the figure. HEC-DSS is used only to extract the archived observations.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure

python3 -m pip install numpy scipy shapely pyproj matplotlib

data=bench-results/observed
inputs="$data/inputs"
python3 benchmarks/observed/cairo.py fetch "$inputs"

dss="$data/tools/hec-dss"
mkdir -p "$data/tools"
git clone https://github.com/HydrologicEngineeringCenter/hec-dss.git "$dss"
git -C "$dss" checkout f14554de39a0bfe9c5c0b150e5fd66cfb78d289c
cmake -S "$dss" -B "$dss/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$dss/build" --parallel --target heclib
cc -O2 -I "$dss/heclib/heclib_c/src/headers" benchmarks/observed/extract_dss.c \
  "$dss/build/heclib/heclib_c/libheclib.a" "$dss/build/_deps/zlib-build/libz.a" \
  -o "$data/tools/extract_dss"
"$data/tools/extract_dss" "$inputs/MissOhioRiv.dss" "$inputs/gauges.csv"

case_dir="$data/cairo-1985-500m"
python3 benchmarks/observed/cairo.py prepare "$inputs" "$case_dir" --dx 500
for scheme in first second; do
  build/hydro_observed "$case_dir/case.txt" build/hydro.metallib \
    "$case_dir/${scheme}_hydrographs.csv" "$scheme"
  python3 benchmarks/observed/cairo.py score "$case_dir" "$case_dir/${scheme}_hydrographs.csv" "$scheme"
done
python3 benchmarks/observed/cairo.py score "$case_dir" "$case_dir/second_hydrographs.csv" second --plot
```

Repeat preparation with `--dx 250` and a separate output directory for the refinement. The manifest records source URLs and hashes, cross-section fit errors, cell lengths, and gauge locations. `network.geojson` contains the clipped routes and model gauge positions. The solver CSV contains hourly model stage and discharge. The paired CSV and metrics use the daily stage observations.

## Results

| Metal scheme | Cells | Wall time on M3 Max | Thompson Landing RMSE | Birds Point RMSE | Cairo RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| First order, 500 m | 305 | 5.62 s | 2.11 m | 0.92 m | 0.66 m |
| Second order, 500 m | 305 | 28.99 s | 1.73 m | 0.76 m | 0.48 m |
| Second order, 250 m | 610 | 60.23 s | 1.66 m | 0.73 m | 0.47 m |

Wall times are single runs from solver setup through writing the hourly hydrographs. On the 500 m second-order grid, the daily Cairo crest was 97.50 m on March 6 against the observed 97.44 m on the same day. Thompson Landing's mean stage bias was +1.69 m at 500 m and +1.62 m at 250 m. The 500 m second-order water balance residual was 1.86 parts per million of gross boundary volume. Stage at the three evaluation gauges is the validation target for this reconstruction with observed tailwater.
