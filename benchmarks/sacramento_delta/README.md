# Northern Sacramento River Delta — Distributary Partitioning & Tidal Flow Reversals (Zero-ADCP SWORD + `rivercircuits` + `BASED`)

Blind unsteady 1D Saint-Venant validation across a **64-COMID (`48` core distributary `COMID`s + `16` open-water dead-end tidal shunt slough `COMID`s, `53` coalesced reaches via `min_reach_length_m=200.0`, `173.3 km` channel length in `EPSG:32610`, `12` three-way junctions, `4` reflecting wall boundaries, `2` closed island loops, and `3` tidal stage boundaries)** multi-loop distributary network in the Northern Sacramento–San Joaquin Delta (`January 28 – February 13, 2025` UTC) parameterized **without a single local USGS ADCP channel transect**.

## Experimental Design

The 16-day window spans two distinct physical regimes in one continuous run:
1. **Days 1–5 (`Jan 28 – Feb 1`, $Q_{\text{Freeport}} \approx 300\text{–}400\text{ m}^3/\text{s}$)**: Semidiurnal + diurnal mixed Pacific tidal backwater propagation with **bidirectional flow reversals (`Q < 0`)** across the lower branches.
2. **Days 6–16 (`Feb 2 – Feb 13`, $Q_{\text{Freeport}}$ surges $7\times$ to $2,175\text{ m}^3/\text{s}$)**: Northern California atmospheric-river flood pulse transitioning the network into river-dominated four-way distributary partitioning while USBR Delta Cross Channel radial gates (`USGS-11336600`) remain `100%` closed (`Q = 0.0 m³/s` identically across all `1,537` 15-minute intervals; observed four-branch mass closure `-2.8%`).

| Role | Stations | Data used |
| --- | --- | --- |
| Upstream river inflow (1) | Sacramento River at Freeport (`USGS-11447650`) | 15-min UTC `00060` discharge |
| Tidal stage boundaries (3) | Cache Slough at S Liberty Island (`USGS-11455315`, `63160` NAVD88), Sacramento River at Rio Vista (`USGS-11455420`, `00065` NAVD88), Little Potato Slough / Mokelumne at Terminous (`USGS-11336790`, `63160` NAVD88) | 15-min UTC surveyed `NAVD88` water-surface elevation |
| Blind interior distributary holdouts (5) | **Sutter Slough at Courtland (`USGS-11447830`)**, **Steamboat Slough near Walnut Grove (`USGS-11447850`)**, **Sacramento River above DCC (`USGS-11447890`)**, **Georgiana Slough near Sacramento River (`USGS-11447903`)**, **Sacramento River below Georgiana (`USGS-11447905`)** | Completely withheld from forcing, width estimation, bed conditioning, and roughness parameterization |

### Zero-ADCP Satellite & Regional Prior Formulation

1. **Remote-sensing channel widths (`SWORD v17c` + `NHDArea` bank polygons)**: Matches `23` mainstem/slough `COMID`s by multi-point centerline proximity (`<= 140 m`) to SWORD v17c (`width_obs_p10..p90`, `wse_obs_p10..p90`, `slope_obs_adj`, `slope_obs_reliable`), supplemented on sub-80 m sloughs below SWORD's connected cutoff by 19-transect sampling of 1:24,000 USGS `wmadata:nhdarea` water polygons ($W_{90}/W_{\text{poly}}$ ratio learned directly from matched SWORD reaches).
2. **Apex-anchored Savenije–Parker estuarine hydraulic geometry (`lakeflag == 3`) + `BASED v2` bathymetry**: Uses regional HUC-1802 Sacramento Valley `BASED` `qbf_lp3` 2-year flood scaling (`22` upland gauges, strictly excluding all Delta gauges; predicts $Q_{\text{bf,apex}} = 2,161\text{ m}^3/\text{s}$ at Freeport vs. $2,175\text{ m}^3/\text{s}$ observed Feb 2025 peak). When SWORD flags an estuarine/tidal network (`lakeflag == 3`), `BASED v2` is evaluated strictly at the river-dominated delta apex (`Freeport`, $W_{\text{apex}} = 178.1\text{ m} \implies \bar{d}_{\text{apex}} = 7.79\text{ m}$) rather than extrapolating upland XGBoost slope splits to $S < 10^{-4}$ tidal sloughs, and distributary bankfull mean depths scale via Savenije–Parker hydraulic geometry $\bar{d}_{\text{bf}} = \bar{d}_{\text{apex}} (W_{\text{eff}} / W_{\text{apex}})^{f / b_w}$ ($f = 0.38, b_w = 0.85 \implies \gamma_d \approx 0.45$, $Q_{\text{bf}} \propto W_{90}^{1.18}$), anchored to longitudinal SWORD `wse_obs_p90` ($\eta_{\text{bed}} = \eta_{\text{SWORD,bf}} - d_{\text{bf,trap}}$).
3. **Dead-end tidal shunt sloughs + compound SWOT intertidal bench storage**: Retains `16` open-water (`ArtificialPath`) tree-rooted dead-end tidal shunt sloughs (`45.7 km`: Prospect Slough / Yolo Toe Drain, Shag Slough / Liberty Island, and Lower Elk Slough, terminated by `4` reflecting `"wall"` ports without perturbing steady `rivercircuits` equilibrium) and routes SWOT-observed intertidal width expansion beyond the `3.5H:1V` riprap levee slope ($\max(0, z_{\text{SWOT}} - z_{\text{levee}})$ above $0.60 \, d_{\text{bf}}$) into off-channel continuity dead storage (`storage_depth`, `storage_slope`).
4. **`rivercircuits` head-resistance regularization + Metal ensemble**: Smooths quantile-matched SWOT + BASED $\log \kappa$ across the graph (`median n = 0.0243`), solves `net.warm_start()` across the multi-outlet looped + dead-end shunt graph (`2.2 s`), and dispatches the 4 prior resistance multipliers (`0.85×, 1.00×, 1.25×, 1.55×`, baseline `1.25×`) on Apple Silicon Metal (`520` cells × `303,312` second-order MUSCL-SSPRK2 steps in `22.2 s` on M3 Max, relative mass conservation error $7.4 \times 10^{-22}$).

## Reproduce

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# Fetch NHDPlus V2 WFS + 15-min USGS OGC inputs, stage SWORD v17c + BASED priors,
# warm-start the multi-loop network, run the 4-member Metal ensemble, and render plots:
uv run python benchmarks/sacramento_delta/sword_prior.py --fetch --stage-priors --backend metal

# Inspect the exported Parquet+JSON bundle via the CLI:
uv run python -m hydro inspect bench-results/sacramento_delta/bundle --duration 1382400
```

## Blind Distributary Holdout Results

### 1. Four-Branch Flow Partitioning (`%` of `Sutter + Steamboat + Georgiana + Lower Sacramento`)

| Branch | USGS 15-min Observed | Steady `rivercircuits` Prior | Unsteady `hydro` (`0.85×`–`1.55×` range) |
| --- | ---: | ---: | ---: |
| Sutter Slough (`USGS-11447830`) | 21.8% | 30.9% | 26.9%–29.1% (`28.3%` at `1.25×`) |
| Steamboat Slough (`USGS-11447850`) | 21.8% | 27.4% | 26.7%–27.3% (`27.2%` at `1.25×`) |
| Georgiana Slough (`USGS-11447903`) | 17.4% | 8.8% | 11.4%–13.4% (`11.9%` at `1.25×`) |
| Lower Sacramento (`USGS-11447905`) | 39.0% | 32.9% | 32.2%–33.0% (`32.6%` at `1.25×`) |

Uniform corridor roughness scaling (`0.85×` to `1.55×`) shifts interior stage by `> 0.6 m` (`Stage NSE: 0.57 -> 0.98`) while changing four-branch flow fractions by `< 2.2` percentage points — directly confirming `rivercircuits` §8 ($q_i / q_j = R_j / R_i$) in full unsteady tidal Saint-Venant flow. The `~5.5–6.5` percentage-point preference of the zero-ADCP prior toward the shorter `Sutter`/`Steamboat` chutes reflects USACE navigation dredging along the longer `Sacramento` mainstem and engineered entrance sills at the chute off-takes that are invisible to surface water masks.

### 2. 15-Minute Hydrograph & Stage Metrics (`1.25×` baseline; `0.85×` discharge in parentheses)

| Station | Role | Discharge NSE (`1.25×` / `0.85×`) | Discharge KGE (`1.25×` / `0.85×`) | Min $Q$ obs / sim ($\text{m}^3/\text{s}$) | NAVD88 Stage NSE (`1.25×`) | Stage Wave RMSE (m, `1.25×`) | NAVD88 bias (m, `1.25×`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sutter Slough (`USGS-11447830`) | Blind 1st split | 0.391 (`0.598`) | 0.464 (`0.573`) | +76.5 / +61.4 | **0.984** | 0.11 | -0.08 |
| Steamboat Slough (`USGS-11447850`) | Blind 2nd split | **0.652** (`0.665`) | 0.631 (`0.640`) | -4.6 / +38.4 (`-16.0` at `0.85×`) | **0.980** | 0.12 | +0.06 |
| Sacramento ab DCC (`USGS-11447890`) | Blind mainstem | **0.823** (`0.885`) | 0.752 (`0.813`) | +98.5 / +73.8 | **0.958** | 0.16 | -0.08 |
| Georgiana Slough (`USGS-11447903`) | Blind south split | 0.441 (`0.637`) | 0.568 (`0.652`) | +56.1 / -63.4 | **0.948** | 0.16 | -0.08 |
| Sacramento bl Georgiana (`USGS-11447905`) | Blind lower mainstem | **0.894** (`0.887`) | **0.819** (`0.864`) | **-45.0 / -46.0** | **0.947** | 0.17 | -0.08 |
| Sacramento at Rio Vista (`USGS-11455420`) | Stage outlet (tidal prism Q check) | **0.886** (**`0.978`**) | 0.681 (**`0.926`**) | **-3,285 / -2,069** (`-2,605` at `0.85×`) | — (forced) | — | — |

## Stage-Only Batched Metal Ensemble Kalman Inversion (`stage_eki.py`)

`benchmarks/sacramento_delta/stage_eki.py` tests whether **water-surface elevation (`WSE`) observations alone** — with **zero** ADCP or rating-curve discharge data — can invert submerged macro-edge conductances across the `14` topological macro-edges (`28` parameters, `48` ensemble members per single-dispatch Metal launch, `~31.5 s`/step on M3 Max):

1. **Orthogonal scene-mean + spatial head-drop decomposition**: Separates common-mode pass/scene WSE $\bar{\eta}(t)$ (absorbing `~10 cm` SWOT cross-track roll bias) from inter-gauge differential head drops $\eta_g(t) - \bar{\eta}(t)$ (`~3.5 cm` relative precision) that drive distributary flow partitioning.
2. **Morozov discrepancy stopping**: Stopping when interior WSE RMSE crosses the `9.8 cm` structural/boundary floor (`Iteration 3`, `WSE RMSE: 15.2 -> 9.0 cm`) reduces **blind** 4-branch discharge MAE from **`6.16` to `2.43` percentage points** (`4.48 pp` from just `5` noisy SWOT overpass snapshots).

```sh
uv run python benchmarks/sacramento_delta/stage_eki.py --backend metal
```

| Blind Discharge Station (`100%` withheld $Q$) | Zero-ADCP Prior $Q$ NSE | SWOT 5-Pass WSE EKI (`25` noisy pts) $Q$ NSE | Stage-Only Morozov EKI $Q$ NSE (`KGE`, `RMSE`) | Four-Branch Split (`Obs` / `Prior` / `Stage EKI`) |
| --- | ---: | ---: | ---: | ---: |
| Sutter Slough (`USGS-11447830`) | +0.238 | +0.485 | **+0.967** (`0.858`, `26.6 m³/s`) | 21.8% / 29.2% / **22.6%** |
| Steamboat Slough (`USGS-11447850`) | +0.718 | **+0.875** | **+0.801** (`0.722`, `68.3 m³/s`) | 21.8% / 26.6% / **25.8%** |
| Sacramento ab DCC (`USGS-11447890`) | +0.810 | +0.912 | **+0.981** (`0.939`, `50.2 m³/s`) | — (upstream of south split) |
| Georgiana Slough (`USGS-11447903`) | +0.481 | +0.479 | **+0.988** (`0.975`, `11.9 m³/s`) | 17.4% / 12.2% / **17.3%** |
| Sacramento bl Georgiana (`USGS-11447905`) | +0.872 | **+0.972** | **+0.948** (`0.885`, `60.0 m³/s`) | 39.0% / 32.0% / **34.3%** |
| Rio Vista outlet (`USGS-11455420`) | **+0.874** | +0.855 | **+0.846** (`1,049 m³/s`) | **4-Way MAE: `6.16` → `4.48` → `2.43 pp`** |

## Gauge-Blind Real SWOT `RiverSP` Node Swath EKI (`real_swot_eki.py`)

`benchmarks/sacramento_delta/real_swot_eki.py` tests completely **interior-gauge-blind** inversion (`0%` of interior `WSE` gauges and `0%` of interior `Q` gauges used) by assimilating **only** real Collection-D SWOT `L2_HR_RiverSP_Node` satellite swaths (`DOI: 10.5067/SWOT-RIVERSP-D`, staged via River run `sacramento-riversp-20261204-01`, SLURM job `8789`, `duckdb v1.4.2 68d7555f68`, output SHA-256 `f7020a28...16749`; raw-to-Parquet granule manifest `NOT FOUND` per River archive provenance rules) across the 17-day `2025-01-28` to `2025-02-14` UTC window (`Cycles 27–28, Passes 580, 011, 274, 289`):

1. **Cookbook `p_width >= 80 m` layover floor + `10–60 km` cross-track band + zero-ADCP levee-polder guard**: Filters `4,652` event Node rows (`CRID` deduplicated on `(node_id, cycle, pass)`) to `2,450` cookbook-screened rows (eliminating `+55 cm` levee/canopy layover on `48–54 m` Sutter Slough and `> 60 km` outer-swath roll curl), then rejects winter-flooded `-2` to `-4 m` subsided Staten/Tyler Island peat polders via `wmadata:nhdarea` channel-polygon containment (`<= 20 m`, `0.50 <= width / p_width <= 1.65`) and topology-locked `reach_id -> COMID` snapping (`60` `2.5 km` super-observations across `23` spatial bins, within-bin median `MAD = 3.3–7.6 cm`).
2. **Planar KaRIn `(bias, xtrk_roll_slope)` orthogonal projection + indirect `< 80 m` branch identifiability**: Projecting out `span{1, xtrk}` per pass removes pass-wide datum offsets and cross-track KaRIn roll ramps without interior gauges. Measuring the flatter dredged mainstem `Sacramento` flood profile (`Freeport → Walnut Grove → Rio Vista`) constrains sub-80 m `Sutter` (`48 m`) and `Georgiana` (`57 m`) by bifurcation mass/head conservation despite zero SWOT nodes inside either narrow chute.

```sh
uv run python benchmarks/sacramento_delta/real_swot_eki.py --backend metal
```

| Withheld Interior Station (`0%` $Q$ & `0%` $WSE$ used) | Zero-ADCP Prior $Q$ NSE | Real SWOT 2-Pass (`Feb 3`) $Q$ NSE | Real SWOT 4-Pass (`Feb 3+13`) $Q$ NSE (`RMSE`) | Blind `NAVD88` Stage NSE (`Prior` → `4-Pass`) | Four-Branch Split (`Obs` / `Prior` / `4-Pass SWOT`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sutter Slough (`USGS-11447830`, `< 80 m`) | +0.240 | +0.308 | **+0.901** (`45.8 m³/s`) | 0.992 → 0.968 | 21.8% / 29.0% / **23.8%** |
| Steamboat Slough (`USGS-11447850`) | +0.680 | **+0.733** | +0.572 (`99.4 m³/s`) | 0.978 → 0.976 (`Wave RMSE 8.5 cm`) | 21.8% / 26.8% / **27.7%** |
| Sacramento ab DCC (`USGS-11447890`) | +0.800 | +0.835 | **+0.933** (`92.9 m³/s`) | 0.964 → **0.984** (`bias +0.2 cm`) | — (upstream of south split) |
| Georgiana Slough (`USGS-11447903`, `< 80 m`) | +0.453 | +0.442 | **+0.659** (`62.0 m³/s`) | 0.948 → **0.980** (`bias +0.2 cm`) | 17.4% / 12.1% / **13.1%** |
| Sacramento bl Georgiana (`USGS-11447905`) | +0.867 | +0.905 | **+0.969** (`45.9 m³/s`) | 0.947 → **0.979** (`bias +0.3 cm`) | 39.0% / 32.0% / **35.4%** |
| Rio Vista outlet (`USGS-11455420`) | **+0.873** | +0.864 | **+0.855** (`1,017 m³/s`) | **5-Gauge Blind WSE: `15.6` → `13.9 cm`** | **4-Way MAE: `6.15` → `5.70` → `3.96 pp`** |
