> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# disamar-gpu (`swath_v2`)

Standalone C++/CUDA + `libhdf5` radiative transfer and Optimal Estimation (OE) retrieval engine for Sentinel-5P TROPOMI O2-A (760 nm), O2-B (687 nm), Band-3 UV (354–388 nm), Band-4 (477 nm O₄), and Band-7 (2.3 μm SWIR) Aerosol Layer Height (ALH).

Streams compressed Level-1B NetCDF4/HDF5 granules directly from local SSD **or zero-disk from Copernicus S3 (`s3://eodata/Sentinel-5P/...`)** via a custom `H5FDregister` + `libcurl` + OpenSSL SigV4 Virtual File Driver (`0.00 GB` disk, `42%` less network traffic, bitwise-identical), performs line-by-line adding-doubling multiple scattering (exact `2,720`-wl or `4,594 px/s` OSS correlated-*k*) and analytic adjoint Rodgers OE on GPU (FP32 + Dekker–Knuth double-float accumulation, `0` FP64 RT instructions, `~350–550 MB` VRAM), and writes CF-1.8 NetCDF4 Level-2 products with 1-σ uncertainties, averaging kernels, DFS, 4×4 covariances, two-layer vertical profiles, and quality flags.

## Benchmarks & Validation Summary (Sentinel-5P Orbit 39588, `2025-06-03`, RTX 2070)

| Mode | Sample (`Orbit 39588`) | GPU Time | Wall Time (incl. HDF5) | Quantitative Metrics |
|---|---|---|---|---|
| **O2-A Baseline** (`--stokes 1`, 448-row ESA Band-6 ISRF) | `140,367` clear-sky px | `70.9 s` (`1,980 px/s`) | `73.1 s` | `med χ²/dof = 26.8` (vs `54.8` static ISRF), `med \|ΔALH\| = 0.412 km`, `r = 0.861` vs KNMI L2 |
| **O2-A + Microphysics** (`--fit-ssa 1 --fit-dz 1`) | `140,367` clear-sky px | `117.1 s` (`1,199 px/s`) | `119.1 s` | 8-state OE; MPLNET lidars: GSFC `+0.13 km` (KNMI `-0.75 km`), App. State `-0.36 km` (KNMI `-0.72 km`); AERONET smoke `r = 0.893` |
| **Joint O2-A + O2-B** (`--l1b-b5`, `7.30 GB` real BD5+BD6) | `140,367` clear-sky px | `145.9 s` (`962 px/s`) | `153.6 s` | `med χ²/dof: 30.3 → 28.7`; all-orbit `r: 0.865 → 0.891`; veg (`A_760 ≥ 0.25`) `σ_ALH: 104.4 → 54.9 m` (`A_687 = 0.058`); ocean bias `-0.31 → -0.03 km` |
| **Bi-Layer AAC: `O2-A` alone** (`--bilayer 1`) | `115,527` cloudy px (`3,628` UV-gated `AAI ≥ 1.5`) | `151.9 s` (`760 px/s`) | `154.3 s` | Thick-cloud `z_cld` vs ESA `L2__CLOUD`: `r = 0.839` (`CRB 0.877`, `med \|Δ\| = 0.47 km`); clean-cloud FP `44.5%` (`70.6%` S. Ocean overcast) |
| **Bi-Layer AAC: `O2-A + O2-B`** (`--bilayer 1 --l1b-b5`) | `115,527` cloudy px (`7.30 GB`) | `363.8 s` (`318 px/s`) | `367.4 s` | Clean-cloud FP `31.5%` (`64.7%` S. Ocean overcast — O2-B alone does not resolve cirrus); tightest NA smoke-edge continuity (`r = 0.625`, `bias = -0.02 km`) |
| **Bi-Layer AAC: `O2-A + O2-B + UV-in-OE`** (`--uv-bin`) | `115,527` cloudy px (`11.1 GB` BD6+BD5+BD3) | `370.7 s` (`312 px/s`) | `374.3 s` | Clean-cloud FP `12.6%` (`12.7%` S. Ocean overcast, `med AOD = 0.036`); `z_cld` vs ESA `L2__CLOUD`: **`r = 0.936` (`CRB 0.959`, `med \|Δ\| = 0.38 km`)** |
| **Bi-Layer AAC: `C4-IPA` (`--fit-cf 1 --fit-uv-ssa 1`)** | `115,527` cloudy px (`11.1 GB`) | `757.1 s` (`153 px/s`) | `760.9 s` | `med χ²/dof: 731 → 253` (`2.9×`); absorbing clean-cloud FP **`0.7%`** global / **`0.4%`** S. Ocean (`SSA_388 = 0.980` vs `0.889` smoke); partly-cloudy NA smoke-edge `r: 0.22 → 0.48`, bias `+0.44 → -0.11 km` |
| **Bi-Layer AAC: `C4-IPA + --cloud-ctx 1`** (`14×400 m` `small_pixel_radiance`) | Stratified Orbit 39588 (`10,861` cloudy px, `2,910` matched) | `50.0 s` (`217 px/s`) | `54.9 s` (`2.19 s` C++ `small_pixel`) | Native `Δt=0` `BD6+BD3` `14×400 m` sub-pixel imager breaks `cf` vs `COD` degeneracy: all-cloud `cf MAE 0.162 → 0.142` (`r: 0.685 → 0.712`), partly cloudy `cf 0.766 → 0.658` (`MAE 0.271 → 0.226`, `-17%`, `z_cld 1.476 → 1.447 km`), overcast `z_cld 0.891 → 0.873 km` (`r: 0.867 → 0.875`), clean-cloud FP `3.70% → 3.41%` |
| **Joint O2-A + O2-B + SIF** (`--fit-sif 2`) | `140,367` clear-sky px (`7.30 GB`) | `216.4 s` (`649 px/s`) | `219.6 s` | `med χ²/dof: 28.6 → 15.6`; ocean-referenced `ΔSIF_687` flips `+1.58 → +0.29 mW` (NH) and `+0.89 → +1.53 mW` (SH) between June 3 and Jan 20 |
| **Mie vs. HG Phase Test** (`--phase mie_smoke\|mie_dust`) | `140,367` clear-sky px (`3.68 GB`) | `90.3 / 97.2 s` | `92.5 / 99.5 s` | `HG` (`χ² = 30.3, r = 0.865`) ≈ `Mie smoke` (`χ² = 31.9, r = 0.867`; NA smoke `r: 0.895 → 0.899`); spherical `Mie dust` glory degrades (`χ² = 47.7, r = 0.837`) |
| **Unseen Winter Orbit 37687** (`2025-01-20`, `--qa-min 0.3`) | `32,680` clear-sky px (`d_AU = 0.984`) | `21.4 / 40.8 s` | `28.0 / 47.8 s` | `O2-A` vs KNMI `r = 0.890`; NH winter land (`25–55°N`) `O2-A → O2-A+O2-B`: `r = 0.393 → 0.739`, `χ²: 137 → 81` |
| **Zero-L2 Fast Single-Command** (Orbit 40181, `O2-A + --phase auto + --l1b-b3`, `AAI ≥ 0.5`) | `157,912` px (`7.1 GB` BD6+BD3, zero Python, zero L2) | `77.3 s` (`2,042 px/s`) | `~86 s` warm (`6.1 s` C++ UV) | Blind Sahara Core (`N=13,596`): **`r = 0.880`**, **`med \|Δ\| = 0.458 km`**, `bias = +0.069 km`; Dark Ocean **`med \|Δ\| = 0.371 km`** (`MAE 0.584 km`, `-33%`); `+77,314` new px |
| **Zero-L2 3-Band Clear-Sky OE** (Orbit 40181, `--clear-uv 1 --phase auto --l1b-b3`, `AAI ≥ 0.2`) | `196,010` px (`10.5 GB` BD6+BD5+BD3, zero Python, zero L2) | `291.8 s` (`672 px/s`) | `314.3 s` (`6.1 s` C++ UV) | Blind Sahara Core: **`r = 0.888`**, **`med \|Δ\| = 0.451 km`** (matches L2-prior `0.454 km`!), **`bias = -0.025 km`**; Dark Ocean **`med \|Δ\| = 0.395 km` (`-35%`)**; AERONET Tenerife AOD `0.83 → 0.51` (truth `0.47`); Angola smoke `MAE 0.576 km` (`-0.14 km`); live `SSA_388 = 0.904`, `A_uv = 0.076`; `+100,765` new px |
| **Zero-L2 Fast Cross-Orbit Check** (Orbit 39588, `O2-A + --phase auto + --l1b-b3`, `AAI ≥ 0.5`) | `137,230` px (`7.2 GB` BD6+BD3, zero Python, zero L2) | `66.8 s` (`2,056 px/s`) | `~75 s` warm (`132.6 s` cold) | Independent NA wildfire smoke orbit (`56.8% mie_smoke`): plumes `AOD ≥ 0.4` (`N=37,616`): **`r = 0.80–0.84`**, `med \|Δ\| = 0.79–0.83 km`, `AOD [0.8, 1.5)` `bias = +0.036 km`; `+89,931` new px |
| **Zero-L2 Fast + Full-Spectrum Raw-L1B** (`--full-spec 1`, Orbit 39588 & 40181) | `137,230` (`39588`) / `157,912` (`40181`) px (`0.00 s` extra I/O, `0` FP64 ops) | `67.3 s` / `76.9 s` (`2,038–2,053 px/s`) | `84.2 s` (`40181`) | Unused `725–734 nm` `H₂O` + `755→779 nm` O₂-free continuum + `665–715 nm` Red-Edge `NDVI` + `393.4 nm Ca II K` & `360 nm O4`: **Orbit 39588** all `med \|Δ\| 1.026 → 0.951 km (-7.4%)`, Veg/Forest **`0.811 → 0.721 km (-11.1%, r: 0.762 → 0.783)`**, NA Smoke **`1.178 → 1.059 km (-10.1%)`**, Thick Smoke `0.886 → 0.819 km (-7.6%, bias +0.204 → +0.122 km)`; **Orbit 40181** Thick Plumes `0.394 → 0.388 km (-1.5%)`, 3-Band Sahara Core **`0.721 → 0.701 km (-2.8%)`**, `0%` Dark Ocean regression |
| **Zero-L2 + Same-Orbit Band-4 `477 nm O₄` + Band-7 `2.3 μm` SWIR** (`--l1b-b4 --l1b-b7 --ir-sir`) | `137,230` (`39588`) / `157,912` (`40181`) px (`0` FP64 ops) | `66.9 s` / `78.4 s` (`2,013–2,053 px/s`) | `91.8 s` (`39588`, `BD4 6.6 s` + `BD7 3.1 s`) | `477 nm O₂–O₂` `P²` height (`r = -0.43` Ocean / `-0.60` Land) + ocean `2.3 μm` SWIR coarse-dust vs smoke (`2.6×` ocean / `4.0×` desert-vs-forest): **Orbit 39588** ALL **`1.026 → 0.827 km (-19.4%)`**, Veg/Forest **`0.811 → 0.625 km (-22.9%, r: 0.762 → 0.801)`**, NA Smoke **`1.178 → 0.861 km (-26.9%)`**, Thick Smoke **`0.886 → 0.661 km (-25.4%)`**; **Orbit 40181** Dark Ocean `0.389 → 0.387 km`, Sahara Core `0.739 → 0.732 km`, Angola Smoke `0.481 → 0.480 km` |
| **Zero-L2 + 13-Day GPU Dynamic Directional Surface Map** (`--build-surf-map` / `--surf-map`, Adaptive Live-Override) | `13` daily `RA_BD6` orbits (`112.7 s` GPU build, `254K` E–W BRDF cells) → blind Orbit `40181` (`157,912` Fast / `196,010` 5-Band) | `76.8 s` Fast / `289.8 s` 5-Band (`2,056` / `676 px/s`) | `87.5 s` / `309.3 s` | Zero KNMI DLER! Matches KNMI 5-year Sahara median **`0.4184` vs `0.4189`**. Adaptive live-override prior cuts **Fast** `Veg/Land` `-5.8%` (`0.676 → 0.636 km`), Sahara Core `-5.0%` (`0.739 → 0.702 km`), Angola Smoke `-2.5%` (`r: 0.475 → 0.539`); **5-Band Full Stack (`UV+BD4+O2B+O2A+SWIR+SurfMap`)** cuts Sahara Core **`0.721 → 0.662 km (-8.1%, bias +0.028 km)`**, Veg/Land **`0.563 → 0.531 km (-5.7%)`**, ALL `0.649 → 0.638 km` |
| **Full Clear-Sky Swath + Native White-Cirrus QA Gate** (`--aai-min -999`, `PQF_CIRRUS_SUSPECT`, Zero L2) | `40181`: `509K` 5-Band / `494K` Fast (`2.5–2.6×` KNMI)<br>`39588`: `329K` 5-Band / `290K` Fast (`1.9–2.2×` KNMI) | `40181`: `828 s` / **`267 s`** (`2,185 px/s`)<br>`39588`: `711 s` / **`215 s`** (`2,065 px/s`) | `40181`: `965 s` / **`314 s`**<br>`39588`: `747 s` / **`371 s`** | Native pure-L1B UV+ALH white-cirrus flag (`0` FP64 ops, `0.00 s` overhead) removes thin high cirrus without touching `L2__CLOUD`: **`40181`** `3.5%` cloudy (cleaner than KNMI `3.7%`!), dark-red (`≥4.5 km`) real-dust purity **`79%–83%`** vs KNMI **`27%`**, `med \|Δ\| = 0.622 km` (5-Band) / `0.660 km` (Fast `3.1×` faster); **`39588`** `11.3–11.5%` cloudy (KNMI `11.2%`), dark-red real-smoke purity **`86%`** (5-Band) / `71%` (Fast) vs KNMI `62%`, `med \|Δ\| = 0.675 km` (5-Band, Plumes `r = 0.720`) / **`0.596 km`** (Fast, `bias = -0.006 km`) |
| **Modern Selective 5-Band + Spatial MRF + 3D Cloud-Adj + Two-Layer + NDSI Snow** (`--selective-5band 1 --spatial-mrf 1 --cloud-3d-adj 1 --twolayer 1`) | Blind `39589` (Alberta): `381K` px<br>`40181` (Sahara/Greenland): `583K` px | `39589`: **`316.2 s`** (`1,206 px/s`, `1.77×` vs `560.5 s`)<br>`40181`: **`578.0 s`** (`1,008 px/s`, `1.43×` vs `828.2 s`) | `39589`: `373 s`<br>`40181`: `680 s` | Tran–Hartmann `(296/T)^1.85` `O₂–O₂` CIA + intra-layer pseudo-spherical Chapman + native `2.3 μm` SWIR `NDSI` snow mask (`2,002` Greenland / `867` Arctic px) + adaptive 5-Band routing (`43.6%`/`53.0%` upgraded) + 2D bilateral MRF + pure-L1B bright-cloud adjacency + 2-peak vertical profile `(z_low, z_high)`: **`39589`** ALL **`0.611 → 0.506 km (-17.2%)`**, Plumes **`0.684 → 0.562 km (-17.8%, r 0.856 → 0.879)`**, Dark-Red smoke purity `52.3% → 59.5%`; **`40181`** ALL **`0.622 → 0.564 km (-9.3%)`**, Plumes **`0.761 → 0.644 km (-15.4%)`**, Sahara **`0.770 → 0.664 km (-13.8%)`**, Cloudy **`3.4%`** (cleaner than KNMI `3.7%`) |
| **OSS Correlated-*k* 4-Stream Ultra-Fast** (`--mode warp4_oss --tile 512`, `N_oss = 768` + pre-composed native ESA ISRF) | Blind `39589`: `381,327` full-swath clear-sky px | **`83.0 s`** (`4,594 px/s`, **`2.47×`** faster than `warp6`)<br>Sel-5B: **`186.9 s`** (`2,040 px/s`, **`3.0×`** faster than 5-Band) | `184.1 s` Fast<br>`244.1 s` Sel-5B | RT-independent multi-altitude transmission OSS (`Refl RMS = 1.49×10⁻⁵`, `0.020%`, `21.6×` faster ISRF kernel, `0` FP64 ops): `med χ²/dof = 35.3` (vs `35.7` `warp6`), cloudy `5.2%` (vs `6.7%`), dark-red smoke purity `27.0%` (vs `23.6%`), Alberta `0.661 km` (vs `0.693 km`); honest trade-off: full-orbit Plume `med \|Δ\| = 0.866 km, r = 0.747` (vs flagship `warp6` Selective-5B `0.562 km, r = 0.879`) |
| **Native C++ Zero-Disk S3 HDF5 VFD Streamer** (`s3://eodata/Sentinel-5P/...`, `H5FDregister` + `libcurl` + OpenSSL SigV4) | Live Orbit `39589` (`3.53 GB` `RA_BD6` + `91 MB` `AER_LH` directly from Copernicus CDSE S3) | `0.00 GB` disk usage (`255` coalesced `8 MB` GETs, `13.5 MB/s`) | **`42.2%` less network traffic** (`2.04 / 3.53 GB` streamed; `0.9%` for indexing) | **`BITWISE_IDENTICAL = True` (`max_abs_diff = 0.000e+00`)** across `aerosol_mid_height`, `aerosol_optical_thickness`, `qa_value`, and `chi_square` vs local SSD file; process-wide `256 MB` shared LRU RAM cache prevents duplicate metadata fetches across bands |
| **6-Regime GPU Synthetic Identifiability Sweep** (`--osse-sweep 4000`) | `24,000` 3-layer atm × 4 OE configs (`96,000` retrievals) | `313.1 s` (`307 retr/s`) | `313.1 s` | Maps detection TP, clean/cirrus FP, `(AOD, Δz)` identifiability phase space, and 3-layer cirrus bias across all 6 regimes and 4 configurations |
| **Polarized 3-Stokes** (`--stokes 3`, `[I, Q, U]`) | `2,000` stratified px | `25.6 s` (`78.1 px/s`) | `27.8 s` | Coulson–Dave–Sekera (1960) Rayleigh benchmark within `5×10⁻⁵` (`0.02%`); `med \|ΔALH\| = 0.403 km` |

---

## Requirements & Build

- NVIDIA GPU + CUDA Toolkit (`nvcc`, `cublas`)
- `libhdf5` + `libhdf5_hl` development headers/libraries (`conda install hdf5` or `sudo apt install libhdf5-dev`)
- Optional (auto-detected by `build.sh`): `libcurl` + OpenSSL (`libssl-dev`) for **native zero-disk `s3://` HDF5 streaming** directly from Copernicus Data Space Ecosystem (`~/.cdse_s3.env` or `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`)
- **Zero Python required at runtime:** the entire Sentinel-5P L1B Band-6 / Band-5 / Band-4 / Band-3 / Band-7 HDF5 reader (local or `s3://`), `14 × 400 m small_pixel_radiance` sub-pixel cloud context, full-spectrum physics, radiative transfer, Optimal Estimation, spatial MRF, 2-layer vertical decomposition, and CF-1.8 NetCDF4 writer run 100% in native C++/CUDA. *(Optional plotting scripts are only for offline PNG figures.)*

```bash
./build.sh
# Override GPU architecture or HDF5 root if needed:
# CUDA_ARCH=sm_120 HDF5_ROOT=/usr/lib/x86_64-linux-gnu/hdf5/serial ./build.sh

# Verify 3-Stokes vector RT against Coulson–Dave–Sekera (1960):
./bin/disamar-swath-gpu --test-vector
```

---

## Quick Start: Recommended Commands (Zero Python, Zero L2 Required)

### A. Flagship Accuracy — Modern Selective 5-Band Full-Orbit (`316 s` GPU, `1,206 px/s`)
Runs Fast O₂-A across all clear-sky pixels and automatically upgrades elevated/bright/high-χ² pixels (`~43–53%`) to full 5-Band Joint OE (`UV + O2-B + O2-A + BD4 O₄ + SWIR`), plus Tran–Hartmann CIA, intra-layer Chapman, `2.3 μm` NDSI snow mask, 2D bilateral spatial MRF, 3D cloud-adjacency correction, and 2-layer vertical decomposition:
```bash
./bin/disamar-swath-gpu \
  --l1b    /path/to/S5P_OFFL_L1B_RA_BD6_*.nc \
  --l1b-b5 /path/to/S5P_OFFL_L1B_RA_BD5_*.nc \
  --l1b-b3 /path/to/S5P_OFFL_L1B_RA_BD3_*.nc \
  --l1b-b4 /path/to/S5P_OFFL_L1B_RA_BD4_*.nc \
  --l1b-b7 /path/to/S5P_OFFL_L1B_RA_BD7_*.nc \
  --ir-uvn /path/to/S5P_OFFL_L1B_IR_UVN_*.nc \
  --ir-sir /path/to/S5P_OFFL_L1B_IR_SIR_*.nc \
  --met data/orbit39589_met_20250603T20Z.metbin \
  --mode warp6 --tile 256 --phase auto --clear-uv 1 --selective-5band 1 \
  --full-spec 1 --spatial-mrf 1 --cloud-3d-adj 1 --twolayer 1 \
  --nc-out out/orbit_sel5b_modern.nc
```
*(Add `--aai-min 0.0` to focus on absorbing aerosol plumes only like KNMI L2, cutting runtime by `~2.7×`.)*

### B. Ultra-Fast Full-Orbit — OSS 4-Stream (`83 s` GPU / `4,594 px/s` for 381k px; `~30 s` for 140k plumes)
Auto-loads `cache/o2a_oss_bundle.bin` (`N_oss = 768`) + `cache/o2a_oss_lift.bin` and composes the orbit's exact native ESA CKD ISRF in `< 25 ms`:
```bash
./bin/disamar-swath-gpu \
  --l1b    /path/to/S5P_OFFL_L1B_RA_BD6_*.nc \
  --l1b-b3 /path/to/S5P_OFFL_L1B_RA_BD3_*.nc \
  --l1b-b4 /path/to/S5P_OFFL_L1B_RA_BD4_*.nc \
  --l1b-b7 /path/to/S5P_OFFL_L1B_RA_BD7_*.nc \
  --ir-uvn /path/to/S5P_OFFL_L1B_IR_UVN_*.nc \
  --ir-sir /path/to/S5P_OFFL_L1B_IR_SIR_*.nc \
  --met data/orbit39589_met_20250603T20Z.metbin \
  --mode warp4_oss --tile 512 --phase auto \
  --full-spec 1 --spatial-mrf 1 --cloud-3d-adj 1 --twolayer 1 \
  --nc-out out/orbit_fast_warp4oss.nc
```
*(Want `warp4_oss` with full 5-Band Selective OE in `187 s`? Add `--l1b-b5 ... --clear-uv 1 --selective-5band 1`. Want exact `2,720`-wl 4-stream at `2,800 px/s`? Add `--lut cache/o2a_static_bundle.bin`.)*

### C. Zero-Disk Live Copernicus S3 Streaming (`0.00 GB` Disk, `42%` Less Traffic, Bitwise-Identical)
Any `--l1b*`, `--ir-*`, or `--l2` argument accepts `s3://eodata/Sentinel-5P/...` URLs directly (requires `libcurl` + `libssl-dev` auto-detected by `./build.sh`):
```bash
# Put your free Copernicus Data Space Ecosystem S3 keys in ~/.cdse_s3.env (or export them):
#   export AWS_ACCESS_KEY_ID="..."
#   export AWS_SECRET_ACCESS_KEY="..."
#   export AWS_DEFAULT_REGION="default"
# Optional: tune coalesced HTTP Range page size in MB (default 8 MB x 32 shared RAM slots = 256 MB max):
#   export DISAMAR_S3_PAGE_MB=8

./bin/disamar-swath-gpu --mode warp4_oss --tile 512 \
  --l1b s3://eodata/Sentinel-5P/TROPOMI/L1B_RA_BD6/2025/06/03/S5P_OFFL_L1B_RA_BD6_20250603T191914_20250603T210045_39589_03_020101_20250603T224603.nc \
  --l2  s3://eodata/Sentinel-5P/TROPOMI/L2__AER_LH/2025/06/03/S5P_OFFL_L2__AER_LH_20250603T191914_20250603T210045_39589_03_020800_20250605T115521.nc \
  --met data/orbit39589_met_20250603T20Z.metbin \
  --nc-out out/orbit39589_s3_stream.nc
```

### D. Interactive Three.js 3D Atmospheric Layer Explorer
Export toggleable 3D layers (`5-Band`, `Fast`, `KNMI L2`, `Real 3D ESA Clouds at CTH`, `Rejected Cirrus`, `3D DEM`) and explore full orbits or stitched multi-orbit continental mosaics in the browser:
```bash
python3 viz/export_3d_layers.py
python3 -m http.server 8765 --directory viz
# Open http://localhost:8765/orbit_3d_viewer.html
```

---

## Sentinel-5P Input Data

Sentinel-5P TROPOMI granules are available from the [Copernicus Data Space Ecosystem](https://browser.dataspace.copernicus.eu/):

1. Search **Sentinel-5P → TROPOMI** for a target date (e.g. `2025-06-03`, Orbit `39588`).
2. Download **Level-1B `RA_BD6`** (`S5P_OFFL_L1B_RA_BD6_*.nc`, ~3.6 GB).
3. Optional companion files for the same orbit:
   - **Level-1B `RA_BD5`** (`S5P_OFFL_L1B_RA_BD5_*.nc`, ~3.6 GB) for joint O2-A + O2-B retrieval (`--l1b-b5`).
   - **Level-1B `RA_BD3`** (`S5P_OFFL_L1B_RA_BD3_*.nc`, ~3.8 GB) and same-day **Level-1B `IR_UVN`** (`S5P_OFFL_L1B_IR_UVN_*.nc`, ~12 MB) — read **directly in 8-thread native C++ (`--l1b-b3 --ir-uvn`, `~5–7 s`)** for UV-in-OE, native Chandrasekhar UV-AAI screening, `Ca II K` Raman / `O₂–O₂` `360 nm` probes, and `14 × 400 m` `small_pixel_radiance` (zero Python!).
   - **Level-2 `AER_LH`** (`S5P_OFFL_L2__AER_LH_*.nc`, ~100 MB) for paired KNMI L2 comparison (omit `--l2` for standalone pure-L1B mode).
   - **Level-2 `CLOUD`** and **Level-2 `AER_AI`** for external cloud masking and bi-layer AAC UV gating/validation.
   - *(Note: the 6-regime synthetic identifiability sweep `--osse-sweep` requires no Sentinel-5P downloads and runs directly from the bundled static tables in `cache/`.)*
4. Optional synoptic ECMWF/IFS temperature and pressure grid:
   ```bash
   python3 fetch_met.py --date 2025-06-03 --hour 18 --out data/orbit_met.metbin
   ```

Storing `.nc` files on local SSD/ext4 rather than a mounted network/Windows filesystem avoids I/O stalls during chunk decompression.

---

## Reproducible Runs & Validation Figures

### 1. Full-Orbit O2-A Retrieval (`140,367` pixels)

```bash
mkdir -p out
./bin/disamar-swath-gpu \
  --l1b /path/to/S5P_OFFL_L1B_RA_BD6_*.nc \
  --l2  /path/to/S5P_OFFL_L2__AER_LH_*.nc \
  --met data/orbit_met.metbin \
  --out out/orbit_o2a.orbitout \
  --nc-out out/orbit_o2a.nc \
  --mode warp6 --stokes 1 --tile 256 --write-spectra 0

python3 plot_orbit.py out/orbit_o2a.orbitout \
  --png out/orbit_swath_2d.png \
  --geo-png out/orbit_geo_map.png
```

![Sentinel-5P Orbit 39588 Full-Orbit O2-A Retrieval](assets/orbit39588_geo_map.png)

### 2. Joint Microphysics (`SSA` + `Δz`) and Ground-Truth Lidar / AERONET Validation

```bash
./bin/disamar-swath-gpu \
  --l1b /path/to/S5P_OFFL_L1B_RA_BD6_*.nc \
  --l2  /path/to/S5P_OFFL_L2__AER_LH_*.nc \
  --met data/orbit_met.metbin \
  --fit-ssa 1 --fit-dz 1 --tile 256 --write-spectra 0 \
  --out out/orbit_micro.orbitout \
  --nc-out out/orbit_micro.nc

python3 validate_lidar.py out/orbit_micro.orbitout \
  --aeronet /path/to/aeronet_20250603.csv \
  --mpl-dir /path/to/mplnet_nc_dir \
  --out-png out/lidar_aeronet_validation.png

# Optional: query ESA MAAP STAC anonymously for co-located EarthCARE ATLID overpasses
python3 validate_earthcare.py --discover \
  --date-start 2025-06-03T18:55:00Z --date-end 2025-06-03T21:05:00Z \
  --bbox=-105,20,-50,65
```

![Ground-Truth Validation against NASA MPLNET Lidars and AERONET](assets/lidar_aeronet_validation.png)

### 3. Joint Two-Band O2-A (Band 6) + O2-B (Band 5) Retrieval (`140,367` pixels)

```bash
./bin/disamar-swath-gpu \
  --l1b    /path/to/S5P_OFFL_L1B_RA_BD6_*.nc \
  --l1b-b5 /path/to/S5P_OFFL_L1B_RA_BD5_*.nc \
  --l2     /path/to/S5P_OFFL_L2__AER_LH_*.nc \
  --met    data/orbit_met.metbin \
  --out    out/orbit_dualband.orbitout \
  --nc-out out/orbit_dualband.nc \
  --mode warp6 --stokes 1 --tile 256 --write-spectra 0

python3 plot_dualband.py \
  out/orbit_o2a.nc \
  out/orbit_dualband.nc \
  out/tier26_dualband_o2ab.png
```

![Full-Orbit Joint O2-A + O2-B Retrieval](assets/tier26_dualband_o2ab.png)

### 4. Bi-Layer Aerosol-Above-Cloud (`--bilayer 1`) Validation & Clean-Cloud Null Test

```bash
./bin/disamar-swath-gpu \
  --l1b /path/to/S5P_OFFL_L1B_RA_BD6_*.nc \
  --l2  /path/to/S5P_OFFL_L2__AER_LH_*.nc \
  --met data/orbit_met.metbin \
  --bilayer 1 --tile 128 --write-spectra 0 \
  --nc-out out/orbit_bilayer.nc

python3 validate_bilayer_aac.py \
  out/orbit_o2a.nc \
  out/orbit_bilayer.nc \
  /path/to/S5P_OFFL_L2__CLOUD_*.nc \
  /path/to/S5P_OFFL_L2__AER_AI_*.nc \
  out/bilayer_aac_validation.png
```

![Bi-Layer Aerosol-Above-Cloud Validation and Clean-Cloud Null Test](assets/bilayer_aac_validation.png)

### 5. Four-Configuration Bi-Layer AAC Comparison on Real Orbit 39588 (`115,527` Pixel-Matched Cloudy Pixels)

Compares `O2-A` alone (C1), `O2-A + UV AAI` post-gating (C2), coupled `O2-A + O2-B` (C3), and direct `O2-A + O2-B + UV (354–388 nm)` inside Optimal Estimation (C4, using real `L1B_RA_BD3` + `L1B_IR_UVN`):

```bash
# Config 3: O2-A + O2-B bi-layer (100% native C++/CUDA)
./bin/disamar-swath-gpu --l1b /path/to/RA_BD6.nc --l1b-b5 /path/to/RA_BD5.nc --l2 /path/to/AER_LH.nc \
  --met data/orbit_met.metbin --bilayer 1 --tile 128 --max-pixels 160000 --write-spectra 0 \
  --nc-out out/orbit_bl_c3_o2ab.nc

# Config 4: O2-A + O2-B + UV directly inside OE (100% native C++ BD3 + optional 14x400m --cloud-ctx 1)
./bin/disamar-swath-gpu --l1b /path/to/RA_BD6.nc --l1b-b5 /path/to/RA_BD5.nc \
  --l1b-b3 /path/to/RA_BD3.nc --ir-uvn /path/to/IR_UVN.nc \
  --l2 /path/to/AER_LH.nc --met data/orbit_met.metbin --bilayer 1 --fit-cf 1 --fit-uv-ssa 1 --cloud-ctx 1 \
  --tile 128 --max-pixels 160000 --write-spectra 0 --nc-out out/orbit_bl_c4_o2ab_uv.nc

python3 validate_4config_real.py \
  out/orbit_o2a.nc out/orbit_bilayer.nc out/orbit_bl_c3_o2ab.nc out/orbit_bl_c4_o2ab_uv.nc \
  /path/to/S5P_OFFL_L2__CLOUD_*.nc /path/to/S5P_OFFL_L2__AER_AI_*.nc \
  out/orbit39588_4config_aac.png
```

![Real Orbit 39588 Four-Configuration Bi-Layer AAC Comparison](assets/orbit39588_4config_aac.png)

### 6. Six-Regime GPU Synthetic Identifiability Sweep (`96,000` Full 3-Layer OE Retrievals in `313 s`)

Generates `24,000` 3-layer atmospheres (`4,000` per regime across single water cloud, water cloud + cirrus, smoke, mineral dust, nonabsorbing aerosol, and 3-layer cloud + cirrus + smoke) using species-specific phase functions (`g_cld = 0.85`, `g_cir = 0.78`, `g_dust = 0.74`, `g_smoke = 0.70`) and TROPOMI SNR noise, then evaluates all retrieval configurations on the exact same noisy spectra:

```bash
mkdir -p out/osse_identifiability
./bin/disamar-swath-gpu --osse-sweep 4000 --tile 128 --osse-out out/osse_identifiability/osse_sweep_24k.bin
python3 plot_osse_identifiability.py out/osse_identifiability/osse_sweep_24k.bin out/osse_6regime_identifiability.png
```

![Six-Regime GPU Synthetic Identifiability Sweep](assets/osse_6regime_identifiability.png)

### 7. Follow-Up Physics & Generalization Experiments (SIF, IPA `cf`, Mie vs. HG, Winter Orbit)

```bash
# Exp 1: Joint O2-A + O2-B + Chlorophyll Fluorescence (SIF_687 + SIF_760 + quadratic red-edge A2_B)
./bin/disamar-swath-gpu --l1b /path/to/RA_BD6.nc --l1b-b5 /path/to/RA_BD5.nc --l2 /path/to/AER_LH.nc \
  --met data/orbit_met.metbin --fit-sif 2 --tile 256 --write-spectra 0 \
  --nc-out out/exp1_sif/orbit39588_o2ab_sif2_a2b.nc

# Exp 2: Sub-pixel cloud fraction IPA + free SSA_388 on 115,527 cloudy pixels
./bin/disamar-swath-gpu --l1b /path/to/RA_BD6.nc --l1b-b5 /path/to/RA_BD5.nc --uv-bin cache/orbit39588_uv5.bin \
  --l2 /path/to/AER_LH.nc --met data/orbit_met.metbin --bilayer 1 --fit-cf 1 --fit-uv-ssa 1 \
  --tile 128 --max-pixels 160000 --write-spectra 0 --nc-out out/exp2_ipacf/orbit39588_bl_c4_ipacf_ssa.nc

# Exp 3: Exact Bohren-Huffman Mie phase function A/B test (--phase hg | mie_smoke | mie_dust)
./bin/disamar-swath-gpu --l1b /path/to/RA_BD6.nc --l2 /path/to/AER_LH.nc --met data/orbit_met.metbin \
  --phase mie_smoke --tile 256 --write-spectra 0 --nc-out out/exp3_mie/orbit39588_mie_smoke.nc

# Exp 4: Independent winter orbit (e.g. Orbit 37687, 2025-01-20, same longitude track)
./bin/disamar-swath-gpu --l1b /path/to/RA_BD6_37687.nc --l1b-b5 /path/to/RA_BD5_37687.nc \
  --l2 /path/to/AER_LH_37687.nc --met data/orbit37687_met_20250120T18Z.metbin --qa-min 0.3 \
  --fit-sif 2 --tile 256 --write-spectra 0 --nc-out out/exp4_winter/orbit37687_o2ab_sif.nc

python3 plot_4experiments.py assets/limitations_4experiments.png
```

![Four Follow-Up Physics and Generalization Experiments](assets/limitations_4experiments.png)

### 8. Standalone Pure-L1B Mode (100% Zero-L2, Zero Python, Zero DLER) — Unseen Orbit 40181

Omit `--l2` completely to run end-to-end in a **single C++/CUDA command** from raw Level-1B photons alone, combining:
- **Native 8-thread C++ `libhdf5` Band-3 UV Extractor (`--l1b-b3` + `--ir-uvn`):** extracts all `1,432,862` sunlit UV pixels (`354–388 nm`) plus `393.4 nm Ca II K` Raman & `360 nm O₂–O₂` (`O4`) probes directly in C++ in **`5.4 s`** (zero Python!),
- **Zero-I/O Full-Spectrum Raw-L1B Priors (`--full-spec 1`):** taps unused channels inside the already-decompressed `RA_BD6` (`725–734 nm` `H₂O` moisture-shielding starting basin + `752–784 nm` O₂-free continuum slope), `RA_BD5` (`665–715 nm` Red-Edge `NDVI` & `A1_B`), and `RA_BD3` (`393.4 nm Ca II K` + `360 nm O4`) at **`0.00 s` extra HDF5 I/O** and **`0` FP64 GPU ops** — cutting Veg/Forest error `-11.1%` and North American Smoke `-10.1%` on Orbit `39588` and Sahara Core `-2.8%` on Orbit `40181` 3-Band with zero ocean regression,
- **Same-Orbit Band-4 (`477 nm O₄` `P²`) & Band-7 (`2.3 μm` SWIR + `CO`) (`--l1b-b4`, `--l1b-b7`, `--ir-sir`):** native 8-thread `libhdf5` chunk readers (`~6.6 s` + `~3.1 s`) tap `477 nm O₂–O₂` `P²` pressure-shielding (`r = -0.43` Ocean / `-0.60` Bright Land) to break `2 km` low-troposphere traps on lofted `4–6 km` wildfire plumes (cutting Orbit `39588` NA Smoke **`-26.9%`**, Thick Smoke **`-25.4%`**, Veg/Forest **`-22.9%`**, `r: 0.762 → 0.801`), plus ocean `2.3 μm` SWIR coarse-dust vs transparent fine-smoke discrimination,
- **Own 14-Day GPU Dynamic Directional Surface Albedo Map + Adaptive Live-Override (`--build-surf-map` / `--surf-map`):** builds a `0.125°` East–West signed-BRDF clear-sky surface map directly from multi-day raw `RA_BD6` L1B orbits on GPU (`~8.6 s/orbit`, `0` FP64 ops, zero KNMI DLER; matches KNMI 5-year Sahara median `0.4184` vs `0.4189`), and applies an **adaptive live-override prior** (tight `σ_A = 0.018–0.028` when live photons agree or an absorbing plume brightens above ground, automatically relaxing `σ_A → 0.058` when live photons detect fresh burn scars, floods, or snow) — cutting blind Orbit `40181` 5-Band Sahara Core **`-8.1%`** (`0.721 → 0.662 km`, `bias +0.028 km`) and `Veg/Land` **`-5.7%`** (`0.563 → 0.531 km`),
- **Native 12-stream Chandrasekhar Rayleigh UV-AAI & `LER_388` gate** (`r = 0.9730` vs KNMI `L2__AER_AI`) + **`0.25°` NOAA ETOPO1 DEM** (`--dem`),
- **Per-Pixel Optical Auto Species Phase & Ångström (`--phase auto`):** separates coarse mineral dust (`spheroid_dust`, `α = 0.30`, `AAE = 2.2`) from fine biomass smoke (`mie_smoke`, `α = 1.50`, `AAE = 1.4`) per pixel from live L1B spectra (zero lat/lon hardcoding), and
- **DEM-Aware Ocean Albedo + First-Order Atmospheric-Corrected Land Prior:** uses the `0.25°` ETOPO1 DEM (`z = 0`) to lock open-ocean 758/687 nm albedo to its physical Lambertian prior (`0.026 ± 0.018` / `0.030 ± 0.020`, preventing bright ocean albedo from swallowing dust plumes — cutting Dark Ocean error by `33–35%` to `med |Δ| = 0.37–0.40 km`) and applies first-order atmospheric correction over land/desert (`A_s` up to `0.58`), paired with species-aware UV `SSA_388` priors (`0.905` dust vs `0.880` smoke) and `3%` scalar UV polarization floor,
- **Clear-Sky Joint 3-Band `UV (354–388 nm) + O2-B (687 nm) + O2-A (760 nm)` OE (`--clear-uv 1`):** solves live single-orbit `A_uv_388`, `SSA_388`, and `Δα` simultaneously with height & AOD (`11`-state OE, `DFS = 7.1–7.9`, zero 5-year `DLER` climatology!).

```bash
# 1. Fast Single-Command Zero-L2 (O2-A + Auto Species + DEM + Native C++ Band-3 UV-AAI >= 0.5):
#    157,912 px in 77.3 s GPU (~86 s warm wall, 7.1 GB HDF5, 2,042 px/s)
#    Blind Sahara Dust Core (N=13,596): r = 0.880, med |ΔALH| = 0.458 km, bias = +0.069 km
#    Dark Ocean (N=13,033): med |ΔALH| = 0.371 km (MAE 0.584 km, bias +0.017 km)
./bin/disamar-swath-gpu \
  --l1b /path/to/S5P_OFFL_L1B_RA_BD6_40181.nc \
  --l1b-b3 /path/to/S5P_OFFL_L1B_RA_BD3_40181.nc --ir-uvn /path/to/S5P_RPRO_L1B_IR_UVN_40183.nc \
  --met data/orbit40181_met_full.metbin --dem cache/global_dem_025deg.bin \
  --phase auto --aai-min 0.5 --uv-ler-max 0.34 \
  --nc-out out/orbit40181_zero_l2_fast_v2.nc --mode warp6 --stokes 1 --tile 256 --write-spectra 0

# 2. Full 3-Band Single-Command Zero-L2 (UV 354-388nm + O2-B + O2-A + Auto Species + Live SSA_388):
#    196,010 px in 291.8 s GPU / 314.3 s wall (incl. 6.1 s C++ BD3 UV + 10.5 GB HDF5!)
#    Sahara Core: r = 0.888, med |Δ| = 0.451 km, bias = -0.025 km | AERONET Tenerife AOD: 0.83 -> 0.51 (truth ~0.47)
#    Dark Ocean: med |Δ| = 0.395 km (-35%) | Angola Smoke: MAE 0.576 km | +100,765 NEW clear-sky px over KNMI!
./bin/disamar-swath-gpu \
  --l1b /path/to/S5P_OFFL_L1B_RA_BD6_40181.nc --l1b-b5 /path/to/S5P_OFFL_L1B_RA_BD5_40181.nc \
  --l1b-b3 /path/to/S5P_OFFL_L1B_RA_BD3_40181.nc --ir-uvn /path/to/S5P_RPRO_L1B_IR_UVN_40183.nc \
  --met data/orbit40181_met_full.metbin --dem cache/global_dem_025deg.bin \
  --phase auto --clear-uv 1 --aai-min 0.2 --uv-ler-max 0.34 \
  --nc-out out/orbit40181_zero_l2_3band_v2.nc --mode warp6 --stokes 1 --tile 256 --write-spectra 0

# 3. Zero-L2 Bi-Layer Aerosol-Above-Cloud (Native UV-AAI >= 1.2 over clouds): 8,004 px in 25.1 s GPU
#    Unlocks +4,635 Angola/SE-Atlantic smoke-above-cloud pixels (1.94 km) where KNMI outputs 0 pixels!
./bin/disamar-swath-gpu \
  --l1b /path/to/S5P_OFFL_L1B_RA_BD6_40181.nc --l1b-b5 /path/to/S5P_OFFL_L1B_RA_BD5_40181.nc \
  --l1b-b3 /path/to/S5P_OFFL_L1B_RA_BD3_40181.nc --ir-uvn /path/to/S5P_RPRO_L1B_IR_UVN_40183.nc \
  --met data/orbit40181_met_full.metbin --dem cache/global_dem_025deg.bin \
  --bilayer 1 --aai-min 1.2 \
  --nc-out out/orbit40181_zero_l2_aac.nc --mode warp6 --stokes 1 --tile 128 --write-spectra 0
# 4. Build Own 14-Day GPU Dynamic Directional Surface Map (~8.6 s/orbit) + Full Clear-Sky Swath (Zero AAI Filter, Zero L2):
#    Orbit 40181: 775,134 px (4.0x KNMI, 97.5% overlap) in 396.5 s GPU | Thick Plumes: med |Δ| = 0.331 km, r = 0.879
#    Orbit 39588: 630,683 px (4.3x KNMI, 98.1% overlap) in 323.9 s GPU | All Land: med |Δ| = 0.491 km, bias -0.010 km, r = 0.792
./bin/disamar-swath-gpu --build-surf-map /path/to/preceding_14d_bd6_dir \
  --ir-uvn /path/to/S5P_RPRO_L1B_IR_UVN_40183.nc --surf-map-out cache/surf14_40181_v2.surfmap

./bin/disamar-swath-gpu \
  --l1b /path/to/S5P_OFFL_L1B_RA_BD6_40181.nc --l1b-b3 /path/to/S5P_OFFL_L1B_RA_BD3_40181.nc \
  --l1b-b4 /path/to/S5P_OFFL_L1B_RA_BD4_40181.nc --l1b-b7 /path/to/S5P_OFFL_L1B_RA_BD7_40181.nc \
  --ir-uvn /path/to/S5P_RPRO_L1B_IR_UVN_40183.nc --ir-sir /path/to/S5P_RPRO_L1B_IR_SIR_40183.nc \
  --met data/orbit40181_met_full.metbin --dem cache/global_dem_025deg.bin \
  --phase auto --full-spec 1 --surf-map cache/surf14_40181_v2.surfmap --aai-min -999 --uv-ler-max 0.34 \
  --nc-out out/orbit40181_zero_l2_fullswath.nc --mode warp6 --stokes 1 --tile 256 --write-spectra 0

# 5. Flagship Modern Selective 5-Band + Spatial MRF + 3D Cloud-Adj + Two-Layer (Orbit 39589: 316.2 s GPU, ALL 0.506 km):
./bin/disamar-swath-gpu \
  --l1b /path/to/RA_BD6.nc --l1b-b5 /path/to/RA_BD5.nc --l1b-b3 /path/to/RA_BD3.nc \
  --l1b-b4 /path/to/RA_BD4.nc --l1b-b7 /path/to/RA_BD7.nc \
  --ir-uvn /path/to/IR_UVN.nc --ir-sir /path/to/IR_SIR.nc --met data/orbit39589_met_20250603T20Z.metbin \
  --mode warp6 --tile 256 --phase auto --selective-5band 1 --clear-uv 1 --full-spec 1 \
  --spatial-mrf 1 --cloud-3d-adj 1 --twolayer 1 --nc-out out/orbit39589_sel5b_modern.nc

# 6. Ultra-Fast OSS 4-Stream (83.0 s GPU / 4,594 px/s for 381k px) & Zero-Disk Live S3 Streaming (0.00 GB disk!):
./bin/disamar-swath-gpu --mode warp4_oss --tile 512 \
  --l1b s3://eodata/Sentinel-5P/TROPOMI/L1B_RA_BD6/2025/06/03/S5P_OFFL_L1B_RA_BD6_..._39589_...nc \
  --l2  s3://eodata/Sentinel-5P/TROPOMI/L2__AER_LH/2025/06/03/S5P_OFFL_L2__AER_LH_..._39589_...nc \
  --met data/orbit39589_met_20250603T20Z.metbin --nc-out out/orbit39589_s3_stream.nc
```

![Full Pole-to-Pole Orbit 40181 (Sahara Dust): KNMI vs 5-Band Cirrus-Cleaned Without & With ESA Cloud Underlay](assets/orbit40181_full_orbit_4panel.png)

![Full Pole-to-Pole Orbit 40181 (Sahara Dust): KNMI vs Fast O2-A + FullSpec + BD4 + SWIR + SurfMap (3.1x Faster)](assets/orbit40181_fast_bd4swir_surf_4panel.png)

![Full Pole-to-Pole Orbit 39588 (Canadian Wildfires): KNMI vs 5-Band Cirrus-Cleaned Without & With ESA Cloud Underlay](assets/orbit39588_full_orbit_4panel.png)

![Full Pole-to-Pole Orbit 39588 (Canadian Wildfires): KNMI vs Fast O2-A + FullSpec + BD4 + SWIR (3.3x Faster)](assets/orbit39588_fast_bd4swir_4panel.png)

![100% Zero-L2 Standalone Pipeline vs KNMI L2 on Unseen Orbit 40181](assets/orbit40181_zero_l2_comparison.png)

---

## Known Limitations & Scope

- **Bi-layer AAC degeneracy and IPA `cf + SSA` trade-offs:** Both the real Orbit 39588 study (`115,527` cloudy pixels) and the `96,000`-retrieval synthetic sweep confirm that `O2-A` alone (`44.5%` real clean-cloud FP, `82.5%` synthetic cirrus FP) and `O2-A + O2-B` (`31.5%` real clean-cloud FP, `73.3%` synthetic cirrus FP) cannot separate multi-layer/cirrus clouds from elevated aerosol. Coupling UV (`354–388 nm`) directly into OE with Independent Pixel Approximation sub-pixel cloud fraction (`--fit-cf 1`) and free `SSA_388` (`--fit-uv-ssa 1`) cuts spectral `med χ²/dof` nearly 3× (`731 → 253`), suppresses clean-cloud absorbing false positives to `0.7%` globally / `0.4%` Southern Ocean overcast (`SSA_388 = 0.980` vs `0.889` on Canadian smoke), removes the North American smoke-edge height bias (`+0.44 → -0.11 km`), and lifts partly cloudy (`0.3 ≤ cf ≤ 0.8`) smoke-edge correlation from `r = 0.22` to `0.48`. Adding TROPOMI's native `14 × 400 m` `small_pixel_radiance` sub-pixel imager (`--cloud-ctx 1`, `Δt = 0.000 s`, `2.2 s` C++ HDF5, `0%` GPU overhead) further breaks `cf` vs `COD` degeneracy (`-17%` partly-cloudy `cf` MAE, `-18%` broken-cloud `cf` MAE, improved `z_cld`, and `3.70% → 3.41%` clean-cloud FP), though nonabsorbing elevated aerosol remains fundamentally degenerate with thin cirrus (`SSA_388 ≈ 0.98–0.99`).
- **O2-B chlorophyll fluorescence (`SIF`) and spectroscopy baseline:** Jointly fitting `SIF_687 + SIF_760 + A2_B` (`--fit-sif 2`) slashes dual-band `med χ²/dof` nearly in half (`28.6 → 15.6`) and captures a clean hemispheric seasonal flip on the same longitude track between June 3 (Orbit 39588) and January 20 (Orbit 37687) once referenced to the zero-SIF ocean baseline (`NH 25–55°N`: `+1.58 → +0.29 mW`; `SH -45..-10°N`: `+0.89 → +1.53 mW`). However, raw unreferenced `SIF` exhibits a `-2.7` to `-3.3 mW` negative offset even over dark oceans, indicating a `~2%` systematic O2-core depth residual (consistent with unmodeled O2 line-mixing / CIA or ISRF-wing effects) that prevents raw O2-band SIF from removing vegetation ALH shifts without a Fraunhofer-line or ocean-baselined spectroscopy calibration.
- **Aerosol microphysics & spaceborne lidar validation:** Testing exact Bohren–Huffman Mie phase functions (`--phase mie_smoke | mie_dust`) on all `140,367` Orbit 39588 pixels confirms Sanders et al. (2015): smooth Henyey–Greenstein (`g = 0.70`, `χ² = 30.3, r = 0.865`) matches fine-mode Mie smoke globally (`χ² = 31.9, r = 0.867`; smoke `r: 0.895 → 0.899`), whereas spherical coarse-dust Mie degrades strongly (`χ² = 47.7`, GSFC `-2.85 km`) due to its unphysical spherical glory (`P(180°) = 1.14`). Quantitative multi-orbit validation now spans June 3 summer Orbit 39588 (`140,367` clear / `115,527` cloudy px) and January 20 winter Orbit 37687 (`32,680` px, `r = 0.890` vs KNMI) plus 3 NASA MPLNET lidars and 43 AERONET stations. Direct EarthCARE ATLID laser-curtain validation over Orbit 39588's Canadian smoke plume (exact co-located granule `ECA_EXBA_ATL_EBD_2A_20250603T203830Z_..._05771D` discovered via ESA MAAP STAC) awaits EO Sign-In `.h5` access.

---

## Key Flags

| Flag | Default | Description |
|---|---|---|
| `--mode` | `warp6` | `warp6` (6-stream ΔM12), `warp4_oss` (4-stream + OSS `4,594 px/s`), `warp6_oss` (6-stream + OSS), `balanced8` (8-stream ΔM16), `gold10` (10-stream exact) |
| `--selective-5band` | `0` | `1` = adaptive 2-pass router: Fast O2-A across full clear-sky swath, upgrading elevated/bright/high-`χ²` pixels (`~43–53%`) to full 5-Band Joint OE (`1.5–1.8×` speedup) |
| `--spatial-mrf` | `0` | `1` = 2D bilateral edge-preserving Bayesian MAP spatial coupling on GPU (`< 15 ms`, `0` FP64 ops) |
| `--cloud-3d-adj` | `0` | `1` = pure-L1B `uv_ler388 > 0.30` 2D bright-cloud solid-angle adjacency correction (`PQF_CLOUD_ADJ_3D`, `< 5 ms`) |
| `--twolayer` | `0` | `1` = 2-peak vertical aerosol profile decomposition `(z_low, tau_low, z_high, tau_high)` using O2-A `P¹` + BD4 `477 nm O₄` `P²` + UV AAI moments |
| `--l1b*` / `--ir-*` / `--l2` | *(none)* | Accepts both local paths AND remote `s3://eodata/Sentinel-5P/...` URLs (zero-disk streaming via custom `H5FDregister` + `libcurl` + OpenSSL SigV4 VFD; `DISAMAR_S3_PAGE_MB` sets coalesced page size, default `8` MB) |
| `--stokes` | `1` | `1` = scalar RT, `3` = polarized `[I, Q, U]` vector RT (de Haan / Hovenier Wigner-$d$) |
| `--l2` | *(none)* | Omit for pure-L1B standalone mode (native O2-A continuum + band-depth cloud and sunglint screening) |
| `--cloud` | *(none)* | Optional S5P `L2__CLOUD` NetCDF for external cloud fraction screening in pure-L1B mode |
| `--met` | *(AFGL)* | Optional synoptic `.metbin` from `fetch_met.py`; defaults to built-in AFGL seasonal `(lat, doy)` climatology (`--use-met 0` for static US76) |
| `--dem` | `cache/global_dem_025deg.bin` | Optional `0.25°` global terrain elevation DEM (NOAA ETOPO1) for hypsometric `P_surf` adjustment in pure-L1B mode |
| `--aai-min` / `--uv-ler-max` | `-999` / `0.34` | Native 12-stream Chandrasekhar Rayleigh UV-AAI & `LER_388` cloud/plume gate in pure-L1B mode (`--uv-bin`, zero L2 dependency!) |
| `--nc-out` | *(none)* | Write CF-1.8 NetCDF4 L2 file with 1-σ OE precisions, AKs, DFS, 4×4 covariance, `qa_value`, and quality flags |
| `--fit-ssa` / `--fit-dz` | `0` / `0` | Jointly retrieve per-pixel aerosol single-scattering albedo (`SSA`) and geometric thickness (`Δz`) |
| `--bilayer` | `0` | `1` = bi-layer aerosol-above-cloud retrieval on cloudy pixels (`z_aer, AOD, z_cld, COD`); requires UV `AAI` gating for AAC interpretation |
| `--l1b-b5` | *(none)* | Path to same-orbit `S5P_OFFL_L1B_RA_BD5_*.nc` for coupled O2-A (760 nm) + O2-B (687 nm) retrieval |
| `--l1b-b3` / `--ir-uvn` | *(none)* | Native 8-thread C++ Band-3 UV extractor (`354–388 nm`, `~5.4 s` warm, zero Python!); optional `--uv-cache-out <file.bin>` |
| `--clear-uv` | `0` | `1` = couple Band-3 UV (`354–388 nm`) directly into Clear-Sky `O2-A + O2-B` OE (`11`-state live `A_uv_388`, `SSA_388`, `Δα`, zero DLER) |
| `--cloud-ctx` | `0` | `1` = native C++ `libhdf5` `14×400 m` `small_pixel_radiance` (`BD6+BD3`) + same-orbit (`Δt=0`) 3D cloud context (`~2.2 s`); anchors `C4-IPA` `--fit-cf 1` sub-pixel cloud fraction |
| `--full-spec` | `0` | `1` = zero-I/O raw-L1B full-spectrum priors (`BD6 725–734 nm` `H₂O` + `755→779 nm` O₂-free slope, `BD5 665–715 nm` Red-Edge `NDVI` + `A1_B`, `BD3 393.4 nm Ca II K` + `360 nm O4`; `0.00 s` extra HDF5 I/O, `0` FP64 GPU ops) |
| `--l1b-b4` / `--l1b-b7` / `--ir-sir` | *(none)* | Same-orbit native 8-thread `libhdf5` Band-4 (`477 nm O₄` `P²` elevated-plume height + blue iron-oxide slope) and Band-7 (`2.3 μm` SWIR coarse-dust/cirrus breaker + `CO` tracer) |
| `--build-surf-map` / `--surf-map-out` | *(none)* | Build a `0.125°` GPU Dynamic Directional Surface Albedo Map (`E–W` signed BRDF, `SURF14B`, `0` FP64 ops) directly from a folder of multi-day raw `RA_BD6` orbits (`~8.6 s/orbit`) |
| `--surf-map` | *(none)* | Load a `SURF14B` dynamic surface map with Adaptive Live-Override per-pixel `σ_A` (tight when live agrees or absorbing plume brightens over map; relaxes on fresh snow/burn-scar/flood) |
| `--uv-bin` / `--fit-uv-ssa` / `--fit-cf` | *(none)* / `0` / `0` | Cached 5-channel Band-3 UV binary (`UV5B`) for direct UV-in-OE (`--fit-uv-ssa 1` for free `SSA_388`, `--fit-cf 1` for IPA sub-pixel cloud fraction) and pure-L1B native UV-AAI screening |
| `--fit-sif` | `0` | `1` = retrieve `SIF_687` + `A2_B` in dual-band O2-B; `2` = retrieve `SIF_687` + `SIF_760` + `A2_B` jointly |
| `--phase` | `hg` | Aerosol phase function: `hg` (`g = 0.70`), `mie_smoke` (`g = 0.625`), `mie_dust` (`g = 0.718`), `spheroid_dust` (`g = 0.652`), or `auto` (per-pixel optical classification of `spheroid_dust` `α=0.30` vs `mie_smoke` `α=1.50`) |
| `--osse-sweep` / `--osse-out` | `0` / *(auto)* | Run 6-regime 3-layer GPU synthetic identifiability sweep (`N` atmospheres per regime × 6 regimes × 4 GPU OE configs) |
| `--use-row-isrf` | `1` | `1` = 448-row ESA CKD ISRF on native optical-smile detector wavelengths (`cache/band6_isrf_448.bin`, `cache/band5_isrf_448.bin`) |
| `--tile` | `256` | Pixels per GPU tile (`64` for `--stokes 3`, `128` for `--bilayer 1`) |
| `--max-pixels` | `0` | `0` = full orbit; set e.g. `2000` for a quick test |

---

## License & Attributions

Code is licensed under the [MIT License](LICENSE). Bundled calibration/auxiliary tables and validation data attributions (including Copernicus Sentinel-5P *"Contains modified Copernicus Sentinel data [2025]"*, KNMI DISAMAR provenance, HITRAN, Open-Meteo/ECMWF CC BY 4.0, and Natural Earth Public Domain) are detailed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
