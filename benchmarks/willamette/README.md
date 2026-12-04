# December 2025 Willamette River Basin flood (NHDPlus V2 + USGS)

Blind unsteady 1D Saint-Venant validation across 154 unmodified NHDPlus V2 `COMID` flowlines (283.4 km total channel length in `EPSG:32610`, 141 zero-loss serial links, and 6 tributary 3-way junctions) from Harrisburg to Newberg, Oregon during the December 14–30, 2025 atmospheric-river flood.

## Experimental Design

The entire network is assembled in one `hydro.Network.from_hydrography(...)` call directly from USGS GeoServer WFS `wmadata:nhdflowline_network` flowlines, USGS NLDI reach navigation, and USGS WaterData OGC API 15-minute `00060` (discharge) and `00065` (stage) series:

| Role | Stations | Data used |
| --- | --- | --- |
| Upstream inflows (7) | Willamette at Harrisburg (`USGS-14166000`), Long Tom at Monroe (`USGS-14170000`), Marys near Philomath (`USGS-14171000`), Calapooia at Albany (`USGS-14173500`), Santiam at Jefferson (`USGS-14189000`), Luckiamute near Suver (`USGS-14190500`), South Yamhill at McMinnville (`USGS-14194150`) | 15-min UTC `00060` discharge + ADCP `channel-measurements` |
| Downstream tailwater (1) | Willamette at Newberg (`USGS-14197900`, above Willamette Falls) | 15-min UTC `00065` NAVD88 stage + ADCP `channel-measurements` |
| Blind holdouts (3) | **Willamette at Corvallis (`USGS-14171600`)**, **Willamette at Albany (`USGS-14174000`)**, **Willamette at Salem (`USGS-14191000`)** | Withheld from forcing, width fitting, bed conditioning, and roughness estimation; snapped to `COMID` centerlines from WGS84 gauge coordinates |

### Boundary-only hydraulic geometry & DEM bed conditioning

1. **Channel width & roughness (`channel-measurements`)**: Fitting strictly on the 8 boundary gauges' USGS field ADCP transects (`n = 1,590` primary-channel visits) yields Leopold–Maddock bottom-width scaling $W_0 = 2.05 \, Q_{\text{ma}}^{0.683}$ (using NHDPlus `qe_ma` in $\text{m}^3/\text{s}$) and median in-channel Manning roughness $n_{\text{main}} = 0.039$ ($Q_{\text{ma}} \ge 150\text{ m}^3/\text{s}$) and $n_{\text{trib}} = 0.062$ ($Q_{\text{ma}} < 150\text{ m}^3/\text{s}$), paired with trapezoidal floodway flaring (`side_slope = 22` on mainstem/Santiam alluvial floodways, `5` on incised tributaries).
2. **Submerged bed from NHDPlus DEM water-surface elevations**: Because LiDAR/photogrammetric DEMs reflect off the water surface, NHDPlus `maxelevsmo`/`minelevsmo` track low-flow water-surface elevation (`WSE`) rather than thalweg bed. Subtracting Manning equilibrium depth $H_{\text{ma}} = (n \, Q_{\text{ma}} / (W_0 \sqrt{\bar{S}_w}))^{3/5}$ (using 20 km window-smoothed water-surface slope $\bar{S}_w$) recovers shallow gravel-bed depths (`~1.8–2.5 m`) along the upper alluvial corridor while automatically excavating the submerged Newberg Pool (`~8–9 m` deep upstream of Willamette Falls).
3. **Single-dispatch GPU ensemble**: Four corridor roughness multipliers (`1.0×`, `1.2×`, `1.4×`, `1.6×` boundary ADCP $n$, spanning in-channel to sinuous/floodway composite resistance) are packed into a single Apple Silicon Metal launch (`3,380` cells × `1,327,133` second-order MUSCL-SSPRK2 steps in `82.3 s` on M3 Max, relative volume conservation error $4.7 \times 10^{-22}$).

## Reproduce

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# Fetch and cache NHDPlus V2 WFS + NLDI + USGS OGC API inputs (~25 requests),
# warm-start, run the 4-member Metal ensemble, export bundle/parquet, and plot:
uv run python benchmarks/willamette/replay.py --fetch --backend metal

# Inspect or solve the exported Parquet+JSON bundle via the CLI:
uv run python -m hydro inspect bench-results/willamette/bundle --duration 1382400
```

## Blind Holdout Results (`1.4×` boundary ADCP $n$)

| Station | Role | Discharge NSE | Discharge KGE | Discharge RMSE ($\text{m}^3/\text{s}$) | Volume bias | Stage wave RMSE (m) | Stage KGE | NAVD88 datum offset (m) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Corvallis (`USGS-14171600`) | Blind holdout | 0.909 | 0.896 | 98.5 | -9.8% | 0.18 | 0.977 | -0.30 |
| Albany (`USGS-14174000`) | Blind holdout | 0.907 | 0.890 | 112.0 | -10.0% | 0.25 | 0.929 | -0.61 |
| Salem (`USGS-14191000`) | Blind holdout | 0.903 | 0.896 | 210.8 | -10.0% | 0.30 | 0.878 | +0.77 |
| Newberg (`USGS-14197900`) | Stage outlet (Q check) | 0.785 | 0.835 | 362.6 | -15.6% | 0.07 | 0.987 | +0.24 |

The ~10% negative discharge bias across the three mainstem holdouts matches the ~12% ungauged low-elevation Willamette Valley floor drainage area between the seven headwater gauges and Salem (`6,372` vs. `7,280 sq mi`) when no lateral runoff adjustment is applied.

## Zero-ADCP Satellite Resistance Prior (`sword_prior.py`)

`benchmarks/willamette/sword_prior.py` replaces all 1,590 in-situ USGS ADCP channel transects with a zero-ADCP prior built on the `rivercircuits` head-resistance framework:

1. **SWORD v17c co-quantile geometry**: Matches 117 mainstem/Santiam `COMID`s to SWORD v17c (`subnetwork_id = 7000015`), preserving SWOT-measured bank flaring $z_{\text{SWOT}} = (W_{90} - W_{10}) / (2 \Delta\eta_{90-10})$ and reliability flags (`slope_obs_reliable`), with global Moody & Troutman ($W_{\text{bf}} = 2.6 Q_{\text{bf}}^{0.5}$) width priors on sub-50 m tributaries.
2. **Graph-Laplacian resistance regularization + BASED v2**: Smooths $\log(R_\eta / L) = \log(S / Q_{\text{bf}})$ across the 154-COMID graph weighted by SWOT slope reliability, predicts bankfull hydraulic depth $\bar{d}_{\text{bf}}$ via BASED v2 (strictly excluding holdouts from the regional $Q_{\text{bf}}(A_d)$ fit), and maps regularized $R_\eta$ algebraically into $\kappa = g_{\text{bf}} \sqrt{(R_\eta / L) / Q_{\text{bf}}}$.
3. **Compound meander-belt dead storage (`storage_depth`, `storage_slope`)**: Above incipient overbank spill depth $h(Q_{\text{spill}})$ ($Q_{\text{spill}} = \sqrt{Q_{90} Q_{\text{bf}}}$), unconfined alluvial valley reaches ($S_{\text{bed}} > 6 \times 10^{-5}$, $Q_{\text{ma}} \ge 150\text{ m}^3/\text{s}$, automatically suppressed in the impounded Newberg Pool trough) activate off-channel continuity storage scaled to the Williams (1986) empirical meander-belt width $W_{\text{belt}} = 4.3 \, W_{90}^{1.12}$. Separating total continuity area from active momentum conveyance attenuates downstream flood peaks (`2,970` vs. `2,832 m³/s` observed at Salem) and flips simulated flood-wave excess kurtosis from a leptokurtic spike (`+1.04`) to a platykurtic dome (`-0.05` vs. `-0.60` observed).

```sh
uv run python benchmarks/willamette/sword_prior.py --stage-priors --backend metal
```

| Station | Discharge NSE (SWORD vs. ADCP) | Discharge KGE (SWORD vs. ADCP) | Discharge RMSE ($\text{m}^3/\text{s}$, SWORD vs. ADCP) | Absolute NAVD88 Stage NSE (SWORD vs. ADCP) | Stage wave RMSE (m) | NAVD88 offset (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Corvallis (`USGS-14171600`) | 0.907 vs. 0.909 | **0.901** vs. 0.896 | 99.5 vs. 98.5 | **0.903** vs. 0.897 | 0.32 | -0.12 |
| Albany (`USGS-14174000`) | 0.901 vs. 0.907 | **0.894** vs. 0.890 | 115.3 vs. 112.0 | **0.787** vs. 0.721 | 0.28 | +0.50 |
| Salem (`USGS-14191000`) | **0.929** vs. 0.903 | **0.922** vs. 0.896 | **180.6** vs. 210.8 | **0.938** vs. 0.524 | **0.28** | -0.10 |
| Newberg (`USGS-14197900`, Q check) | **0.852** vs. 0.785 | **0.849** vs. 0.835 | **300.6** vs. 362.6 | — (forced) | — | — |
