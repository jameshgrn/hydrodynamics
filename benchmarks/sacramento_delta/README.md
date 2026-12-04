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

1. **Remote-sensing channel widths (`SWORD v17c` + `NHDArea` bank polygons)**: Matches `23` mainstem/slough `COMID`s by multi-point centerline proximity (`<= 140 m`) to SWORD v17c (`width_obs_p10..p90`, `wse_obs_p10..p90`, `slope_obs_adj`, `slope_obs_reliable`), supplemented on sub-80 m sloughs below SWORD's connected cutoff by 19-transect sampling of 1:24,000 USGS `wmadata:nhdarea` water polygons (`W_{90}/W_{\text{poly}}$ ratio learned directly from matched SWORD reaches).
2. **Savenije (`lakeflag == 3`) tidal width scaling + monotone `BASED v2` bathymetry**: Uses regional HUC-1802 Sacramento Valley `BASED` `qbf_lp3` 2-year flood scaling (`22` upland gauges, strictly excluding all Delta gauges; predicts $Q_{\text{bf,apex}} = 2,161\text{ m}^3/\text{s}$ at Freeport vs. $2,175\text{ m}^3/\text{s}$ observed Feb 2025 peak), Savenije estuarine hydraulic-geometry width scaling ($Q_{\text{bf}} \propto W_{90}^{1.18}$ triggered when SWORD `lakeflag == 3`), Pool-Adjacent-Violators monotone projection ($\partial \bar{d}_{\text{bf}}/\partial W_{90} \ge 0$) on `BASED v2` depths, and longitudinal SWORD `wse_obs_p90` bed anchoring ($\eta_{\text{bed}} = \eta_{\text{SWORD,bf}} - d_{\text{bf,trap}}$).
3. **Dead-end tidal shunt sloughs + compound SWOT intertidal bench storage**: Retains `16` open-water (`ArtificialPath`) tree-rooted dead-end tidal shunt sloughs (`45.7 km`: Prospect Slough / Yolo Toe Drain, Shag Slough / Liberty Island, and Lower Elk Slough, terminated by `4` reflecting `"wall"` ports without perturbing steady `rivercircuits` equilibrium) and routes SWOT-observed intertidal width expansion beyond the `3.5H:1V` riprap levee slope ($\max(0, z_{\text{SWOT}} - z_{\text{levee}})$ above $0.60 \, d_{\text{bf}}$) into off-channel continuity dead storage (`storage_depth`, `storage_slope`).
4. **`rivercircuits` head-resistance regularization + Metal ensemble**: Smooths quantile-matched SWOT + BASED $\log \kappa$ across the graph (`median n = 0.0256`), solves `net.warm_start()` across the multi-outlet looped + dead-end shunt graph (`1.8 s`), and dispatches the exact same 4 prior resistance multipliers (`0.85×, 1.00×, 1.25×, 1.55×`, baseline `1.25×`) on Apple Silicon Metal (`520` cells × `272,702` second-order MUSCL-SSPRK2 steps in `20.7 s` on M3 Max, relative mass conservation error $6.0 \times 10^{-22}$).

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
| Sutter Slough (`USGS-11447830`) | 21.8% | 32.3% | 29.6%–30.7% (`30.4%` at `1.25×`) |
| Steamboat Slough (`USGS-11447850`) | 21.8% | 29.8% | 27.7%–28.7% (`28.5%` at `1.25×`) |
| Georgiana Slough (`USGS-11447903`) | 17.4% | 8.5% | 12.2%–14.6% (`12.9%` at `1.25×`) |
| Lower Sacramento (`USGS-11447905`) | 39.0% | 29.4% | 28.1%–28.4% (`28.3%` at `1.25×`) |

Uniform corridor roughness scaling (`0.85×` to `1.55×`) shifts interior stage by `> 0.7 m` (`Stage NSE: 0.29 -> 0.99`) while changing four-branch flow fractions by `< 1.2` percentage points — directly confirming `rivercircuits` §8 ($q_i / q_j = R_j / R_i$) in full unsteady tidal Saint-Venant flow. The `~7–10` percentage-point preference of the zero-ADCP prior toward the shorter `Sutter`/`Steamboat` chutes reflects USACE navigation dredging along the longer `Sacramento` mainstem and engineered entrance sills at the chute off-takes that are invisible to surface water masks.

### 2. 15-Minute Hydrograph & Stage Metrics (`1.25×` baseline; `1.55×` stage in parentheses)

| Station | Role | Discharge NSE | Discharge KGE | Min $Q$ obs / sim ($\text{m}^3/\text{s}$) | NAVD88 Stage NSE (`1.25×` / `1.55×`) | Stage Wave RMSE (m, `1.25×` / `1.55×`) | NAVD88 bias (m, `1.25×` / `1.55×`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sutter Slough (`USGS-11447830`) | Blind 1st split | 0.064 (`0.199` at `0.85×`) | 0.372 | +76.5 / +68.0 | 0.896 (`0.991`) | 0.18 (`0.08`) | -0.31 (`+0.07`) |
| Steamboat Slough (`USGS-11447850`) | Blind 2nd split | 0.465 | 0.531 | -4.6 / +4.9 (`-32.0` at `1.00×`) | 0.918 (`0.979`) | 0.21 (`0.06`) | -0.16 (`+0.12`) |
| Sacramento ab DCC (`USGS-11447890`) | Blind mainstem | 0.691 (`0.753` at `0.85×`) | 0.676 | +98.5 / +85.1 | 0.799 (`0.979`) | 0.27 (`0.12`) | -0.29 (`-0.05`) |
| Georgiana Slough (`USGS-11447903`) | Blind south split | **0.573** (`0.699` at `0.85×`) | 0.626 | +56.1 / -85.6 | 0.777 (`0.965`) | 0.27 (`0.13`) | -0.27 (`-0.06`) |
| Sacramento bl Georgiana (`USGS-11447905`) | Blind lower mainstem | 0.684 | 0.698 | **-45.0 / -74.6** (`-39.2` at `1.55×`) | 0.777 (`0.963`) | 0.27 (`0.14`) | -0.26 (`-0.06`) |
| Sacramento at Rio Vista (`USGS-11455420`) | Stage outlet (tidal prism Q check) | **0.767** (`0.911` at `0.85×`) | 0.510 (`0.713`) | **-3,285 / -1,822** (`-2,313` at `0.85×`) | — (forced) | — | — |

## Stage-Only Batched Metal Ensemble Kalman Inversion (`stage_eki.py`)

`benchmarks/sacramento_delta/stage_eki.py` tests whether **water-surface elevation (`WSE`) observations alone** — with **zero** ADCP or rating-curve discharge data — can invert submerged macro-edge conductances across the `14` topological macro-edges (`28` parameters, `48` ensemble members per single-dispatch Metal launch, `~32 s`/step on M3 Max):

1. **Orthogonal scene-mean + spatial head-drop decomposition**: Separates common-mode pass/scene WSE $\bar{\eta}(t)$ (absorbing `~10 cm` SWOT cross-track roll bias) from inter-gauge differential head drops $\eta_g(t) - \bar{\eta}(t)$ (`~3.5 cm` relative precision) that drive distributary flow partitioning.
2. **Morozov discrepancy stopping vs. Kirchhoff nullspace**: Stopping when interior WSE RMSE crosses the `9.8 cm` structural/boundary floor (`Iteration 2`, `WSE RMSE = 8.6 cm`) cuts **blind** 4-branch discharge MAE nearly in half (`7.78 -> 4.36` percentage points), whereas over-iterating (`Iteration 3`) stalls in WSE (`8.6 cm`) and rebounds to `6.60 pp` along the unobservable parallel-branch Kirchhoff nullspace below Walnut Grove (`Georgiana` vs. `Lower Sacramento`).

```sh
uv run python benchmarks/sacramento_delta/stage_eki.py --backend metal
```

| Blind Discharge Station (`100%` withheld $Q$) | Zero-ADCP Prior $Q$ NSE | SWOT 5-Pass WSE EKI (`25` noisy pts) $Q$ NSE | Stage-Only Morozov EKI $Q$ NSE (`KGE`, `RMSE`) | Four-Branch Split (`Obs` / `Prior` / `Stage EKI`) |
| --- | ---: | ---: | ---: | ---: |
| Sutter Slough (`USGS-11447830`) | -0.113 | +0.212 | **+0.670** (`0.618`, `84.0 m³/s`) | 21.8% / 31.2% / **26.6%** |
| Steamboat Slough (`USGS-11447850`) | +0.553 | +0.620 | **+0.979** (`0.920`, `22.0 m³/s`) | 21.8% / 27.9% / **22.5%** |
| Sacramento ab DCC (`USGS-11447890`) | +0.679 | +0.767 | **+0.972** (`0.922`, `60.1 m³/s`) | — (upstream of south split) |
| Georgiana Slough (`USGS-11447903`) | +0.606 | **+0.809** | **+0.748** (`0.709`, `53.6 m³/s`) | 17.4% / 13.1% / **20.6%** |
| Sacramento bl Georgiana (`USGS-11447905`) | +0.655 | +0.716 | **+0.801** (`0.748`, `117.6 m³/s`) | 39.0% / 27.8% / **30.3%** |
| Rio Vista outlet (`USGS-11455420`) | +0.749 | +0.729 | **+0.742** (`1,359 m³/s`) | **4-Way MAE: `7.78` → `6.74` → `4.36 pp`** |
