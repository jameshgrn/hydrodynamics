# Coastal M1 to M2 transition

This idealized reach has a 700 km rectangular channel, a width of 533 m, a bed slope of 4.5 cm/km, and a Manning coefficient of 0.025. The mouth bed is at −24 m and the imposed coastal stage is 0 m. The length and friction were chosen for a controlled experiment. The slope, width, and low and high discharges use the scales of the idealized Mississippi example in Lamb et al. (2012). [Coastal backwater and drawdown mechanism](https://authors.library.caltech.edu/records/51jxk-zb130)

The run starts from the 6,200 m³/s steady solution, holds inflow there for two days, ramps it linearly to 42,000 m³/s on day 16, then holds it through day 34. Both meshes use the second-order Metal Saint-Venant solver and write profiles every three hours. An independent integration of the steady gradually varied flow equation provides the reference at the two plateaus. [USACE flow profile classification](https://www.publications.usace.army.mil/Portals/76/Publications/EngineerManuals/EM_1110-2-1416.pdf)

| Settled flow | Normal depth | Critical depth | Mouth depth | Flow toward the mouth |
| --- | ---: | ---: | ---: | --- |
| 6,200 m³/s · M1 | 9.74 m | 2.40 m | 24 m | Deepens and slows |
| 42,000 m³/s · M2 | 31.64 m | 8.59 m | 24 m | Gets shallower and speeds up |

The steady switch occurs at 26,964 m³/s, the discharge for which the Manning normal depth is 24 m. Inflow crosses that value on day 10.12. The discharge sampled 250 m upstream of the mouth in the 500 m grid crosses it on day 11.99. This interval measures the lag between those two threshold crossings in the transient run. The M1 and M2 labels describe the settled profiles. The maximum sampled Froude number is 0.214.

| Cell length | Cells | M1 max depth error | M2 max depth error | Volume residual as share of gross boundary volume |
| --- | ---: | ---: | ---: | ---: |
| 1,000 m | 700 | 0.78 mm | 1.45 mm | 3.16 × 10⁻⁹ |
| 500 m | 1,400 | 0.37 mm | 0.40 mm | 2.43 × 10⁻⁹ |

The switch and lag are consistent across the two grids, and Kahan-compensated wetted-area updates give clean spatial refinement below half a millimetre on the 500 m grid. The table reports the errors against the independent steady reference at the cell centers. Running directly in memory through `hydro.Network` (`uv run python benchmarks/backwater/transition.py run --cells 1400`) took 12.6 s wall time on an M3 Max, including steady-reference integration and scoring.

## Reproduce

Build `libhydro_c.dylib`, `hydro_observed`, and `hydro.metallib` with the main CMake build. The scripts use Python with NumPy, SciPy, and Matplotlib. FFmpeg is used for the optional video.

```sh
uv run python benchmarks/backwater/transition.py run --cells 700
uv run python benchmarks/backwater/transition.py run --cells 1400
```

To write the full 3-hour profile CSVs for plotting and video rendering:

```sh
for count in 700 1400; do
  out="bench-results/backwater/cells-$count"
  uv run python benchmarks/backwater/transition.py prepare "$out" --cells "$count"
  build/hydro_observed "$out/case.txt" build/hydro.metallib "$out/hydrographs.csv" second
  uv run python benchmarks/backwater/transition.py score "$out"
done
uv run python benchmarks/backwater/render.py bench-results/backwater/cells-1400 --video
```

`profiles.png` and `profiles.pdf` show the two settled profiles and the independent reference. `coastal_switch.mp4` shows the bed, water surface, normal-flow elevation at the local discharge, and fixed coastal stage on one axis. The video pauses at the sample closest to the near-mouth threshold crossing. Its lower panel tracks the upstream and near-mouth discharges through the ramp.
