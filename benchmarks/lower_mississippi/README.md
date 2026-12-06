# Spring 2025 Lower Mississippi replay

The model follows 398.5 km of the Lower Mississippi from Baton Rouge through Head of Passes and Southwest Pass to the vicinity of East Jetty. The second-order Metal solver advances the Saint-Venant equations from March 20 to May 25, 2025. The video shows April 1 through May 24. The USGS daily mean inflow at Baton Rouge reached 35,113 m³/s at the crest. Daily inflows are assigned to local noon and interpolated between days. [Baton Rouge gauge](https://waterdata.usgs.gov/monitoring-location/USGS-07374000)

## Survey geometry

The route starts from `swot-backwater/data/derived/mississippi_v17c_nodes.geojson`. The distal extension follows the deep fairway in the project's USACE Southwest Pass sounding sheets. The main river geometry comes from 798 transverse profiles of USGS CoNED elevation sampled at roughly 500 m longitudinal spacing and 5 m across the channel. CoNED incorporates USACE bank-to-bank bathymetry. The model samples the 4 m overview of the NAVD88 grid. The last 19 sections are beyond the CoNED footprint. They use the project's raw USACE eHydro XYZ sheets from 2013, with the local USACE tie of 0 ft NAVD88 to +2.97 ft MLG. All transects have survey support at the center. [CoNED metadata and survey lineage](https://www.fisheries.noaa.gov/inport/item/67613/full-list) · [Southwest Pass survey datum](https://hydrosurvey.mvn.usace.army.mil/navdata/SW_05_SWPX_20241220_CS.pdf)

The preprocessing integrates the area and Manning conveyance of each surveyed section connected to the channel core. It smooths those properties longitudinally with a 1 km Gaussian standard deviation, separately above and below Head of Passes, then fits the solver's trapezoidal sections across the event stage range. The video shows the surveyed thalweg with a three-sample median. The speed calculation uses mean section discharge divided by fitted wetted area. A second calculation uses the surveyed area at the modeled stage. The displayed velocity uses a 1.5 km Gaussian standard deviation within each model reach. Numerical comparisons use the unsmoothed cell values.

## Forcing and checks

The Gulf boundary stays at **+0.30 m NAVD88**, a rounded local mean-sea-level proxy. Head of Passes stage evolves within the model. Three grouped discharge outlets represent the eastern distributaries around Neptune and Fort St. Philip, lower passes around Venice, and South Pass and Pass a Loutre at Head of Passes. The nominal shares of Baton Rouge inflow are 32%, 12%, and 32%, leaving 24% for Southwest Pass. The prescribed outlet series lag the upstream forcing by 1.5 to 2 days. The eastern and Southwest Pass shares are bracketed with 30% and 30% in the higher-throughflow case and 39% and 18% in the lower-throughflow case. These shares represent field-based ranges and grouped losses. The model resolves the main channel and Southwest Pass, with short discharge reaches representing the grouped outlets. [Measured delta flow partitions](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0320502) · [2025 Neptune Pass measurements](https://www.stateofthecoast.org/wp-content/uploads/2025/05/2025_Session-58_Alex-Kolker.pdf)

The pre-flood roughness fit uses January 5 through March 10 stage at Baton Rouge and Belle Chasse with a steady calculation and measured upstream flows. Two effective Manning coefficients are fitted, with a 10 km blend across Belle Chasse. The nominal fitted base values are 0.0289 upstream and 0.0190 downstream. April and May stage readings are withheld. The scoring compares daily mean stage at Baton Rouge and Belle Chasse, Belle Chasse discharge, and the stage change from early April at NOAA Pilottown. The datum-free Pilottown comparison uses each series' own early-April mean. [Belle Chasse gauge](https://waterdata.usgs.gov/monitoring-location/USGS-07374525) · [NOAA Pilottown gauge](https://tidesandcurrents.noaa.gov/stationhome.html?id=8760721)

The diagnosis compares early April (April 1–8) with the crest (April 28–May 5). It uses medians in bands 90–120, 40–58, and 5–15 km above Head of Passes. The first two bands are above the modeled eastern diversion, and the third is below the grouped eastern and lower losses. A separate comparison looks along Southwest Pass. A velocity change in one segment is a drawdown indicator. The surveyed bed and water-surface trends provide additional context for the M1 and M2 labels.

## Result

| Median modeled velocity | Early April | Crest |
| --- | ---: | ---: |
| 90–120 km above Head of Passes | 0.93 m/s | 1.83 m/s |
| 40–58 km above Head of Passes | 0.92 m/s | 1.91 m/s |
| 5–15 km above Head of Passes | 0.67 m/s | 1.38 m/s |

The 250 m case gives a small velocity reversal above the eastern outlets. The 500 m case gives the same signs. The three pre-flood-fitted partition cases show early slowing of 0.02–0.03 m/s in the 1 km runs and crest acceleration of 0.004–0.06 m/s. Recomputing velocity with the surveyed wetted area gives a smaller reversal in the 250 m case, from −0.004 m/s in early April to +0.047 m/s at the crest. A uniform Manning coefficient gives slight acceleration in early April. The local low-flow sign therefore depends on roughness and on the section representation.

Across the wider delta comparison, velocity falls downstream in both periods and across the tested partitions. In Southwest Pass, the model speeds up toward the Gulf in both periods. The water-surface slope over 40–120 km above Head of Passes rises from 0.007 to 0.026 m/km. The linear trend of the surveyed thalweg is 0.056 m/km over that interval. The irregular bed and grouped lateral losses leave a reach-wide M1 to M2 switch unresolved.

The 250 m case has a maximum sampled Froude number of 0.166 and a volume residual of 26 parts per million of gross boundary volume. Daily stage RMSE over April 1–May 24 is 1.49 m at Baton Rouge and 0.64 m at Belle Chasse. Pilottown stage-change RMSE is 0.26 m. The 250 m run took 140 s on the M3 Max with profile output.

## Reproduce

Build the Metal solver with the main CMake build. The preprocessing uses NumPy, SciPy, pandas, Shapely, PyProj, Rasterio, and Requests. The animation uses Matplotlib and FFmpeg. The CoNED script reads only the tiles needed for the transects.

```sh
swot="${SWOT_DIR:-../swot-backwater}"
results=bench-results/lower-mississippi
inputs="$results/inputs"
mkdir -p "$inputs"
curl -fLsS 'https://waterservices.usgs.gov/nwis/dv/?format=json&sites=07374000,07374525&startDT=2024-11-01&endDT=2025-07-01&parameterCd=00060,00065&siteStatus=all' \
  -o "$inputs/usgs_daily.json"
curl -fLsS 'https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?begin_date=20250319&end_date=20250526&station=8760721&product=hourly_height&datum=MSL&units=metric&time_zone=gmt&format=json&application=research' \
  -o "$inputs/pilot_hourly.json"
uv run python -B benchmarks/lower_mississippi/survey.py "$swot" "$inputs"

out="$results/checked-quarter-km"
uv run python -B benchmarks/lower_mississippi/replay.py "$inputs" "$out" --pre-flood-fit --dx 250
build/hydro_observed "$out/case.txt" build/hydro.metallib "$out/hydrographs.csv" second
uv run python -B benchmarks/lower_mississippi/diagnose.py "$inputs" "$out"
uv run python -B benchmarks/lower_mississippi/video.py "$out"
```

`survey.json` records the CoNED tile names, local survey sheets, and gauge chainage. Each case writes its own geometry and setup to `cells.csv` and `case.json`. The diagnostic outputs include `diagnostics.json`, daily `gauge_comparison.csv`, and `pilottown_comparison.csv`. The animation is `lower_mississippi_2025.mp4`.

## Blind Real-SWOT ES-MDA Inversion (`swot_real_inversion.py`)

`benchmarks/lower_mississippi/swot_real_inversion.py` withholds all CoNED/eHydro bathymetry and all interior gauges over the 152-day December 18, 2024 – May 19, 2025 window (`Q = 5,741 -> 35,396 m³/s`), assimilating only 40 Collection-D SWOT `L2_HR_RiverSP_Node` overpasses (`925` 5-km `EGM2008` super-observations, `DOI: 10.5067/SWOT-RIVERSP-D`), static SWORD/GRWL prior widths, Baton Rouge hourly inflow (`USGS 07374000`), and NOAA Pilots Station East hourly Gulf stage (`8760922`) across 4 geometric ES-MDA rounds (`96` ensemble members per round on Metal):

```sh
uv run python benchmarks/lower_mississippi/swot_real_inversion.py
```

Starting from a spatially flat `14.0 m` low-flow hydraulic depth prior everywhere along the `392 km` corridor, the SWOT-only Saint-Venant posterior recovers the submerged Nittrouer M1 backwater scour trough at Belle Chasse (`19.6 ± 0.7 m` vs. `21.1 m` USGS ADCP and `20.0 m` CoNED/eHydro, where normal-flow pair inversion predicts `11.1 m`) and predicts 3,317 hours of withheld Belle Chasse continuous stage to `16.1 cm` RMSE (`NSE = 0.97`) and ADVM discharge to `1,047 m³/s` RMSE (`NSE = 0.98`).
