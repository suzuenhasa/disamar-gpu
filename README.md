> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# disamar-gpu

Standalone C++/CUDA + `libhdf5` multi-band radiative transfer and Optimal Estimation (OE) Aerosol Layer Height (ALH) retrieval engine for Sentinel-5P TROPOMI (`O2-A 760 nm`, `O2-B 687 nm`, `Band-3 UV 354–388 nm`, `Band-4 477 nm O₄`, and `Band-7 2.3 μm SWIR`).

Runs 100% in native C++/CUDA directly from raw Level-1B granules — either from local SSD **or streamed zero-disk directly from Copernicus S3 (`s3://eodata/Sentinel-5P/...`)** via a custom `H5FDregister` + `libcurl` + OpenSSL SigV4 Virtual File Driver (`0.00 GB` raw disk usage, `42%` less network traffic, bitwise-identical output). Performs line-by-line adding-doubling multiple scattering (exact `2,720`-wavelength or `4,594 px/s` Optimal Spectral Sampling correlated-*k*) with analytic adjoint Rodgers OE on GPU (FP32 + Dekker–Knuth double-float accumulation, `0` FP64 RT instructions, `~350–550 MB` VRAM), writing CF-1.8 NetCDF4 Level-2 products (`~44–67 MB`/orbit) with 1-σ uncertainties, averaging kernels, DFS, 4×4 covariances, two-layer vertical profiles, and native cloud/cirrus/snow quality flags.

---

## Current Benchmarks & Validation (RTX 2070, 8 GB)

All full-swath timings below retrieve **every clear-sky pixel pole-to-pole** (`2.5–2.6×` more coverage than operational KNMI L2, with zero external L2 or 5-year climatology dependency).

| Mode | Full-Orbit Swath | GPU Time | Throughput | Quantitative Accuracy & Quality |
|---|---|---|---|---|
| **Flagship Selective 5-Band** (`warp6 --selective-5band 1` + Full Modern Stack) | **Orbit 39589** (blind Alberta wildfires): `381,327` px<br>**Orbit 40181** (Sahara/Greenland): `582,650` px | `316.2 s`<br>`578.0 s` | `1,206 px/s`<br>`1,008 px/s` | **`39589`**: ALL **`med \|Δ\| = 0.506 km`**, Plumes **`0.562 km (r = 0.879)`**, Alberta `0.623 km`, Cloudy `6.3%`<br>**`40181`**: ALL **`0.564 km`**, Plumes **`0.644 km`**, Sahara **`0.664 km`**, Cloudy **`3.4%`** (cleaner than KNMI `3.7%`), `2,002` Greenland NDSI snow px |
| **Ultra-Fast OSS 4-Stream** (`warp4_oss --tile 512`, `N_oss = 768`) | **Orbit 39589** (`381,327` full clear-sky px)<br>*(or `~140k` plume-only with `--aai-min 0.0`)* | **`83.0 s`**<br>*(~`30 s` plumes)* | **`4,594 px/s`** (`2.47×` vs `warp6`) | `med χ²/dof = 35.3` (vs `35.7` `warp6`), ALL `0.612 km`, Alberta `0.661 km`, Cloudy **`5.2%`**, Dark-Red smoke purity `27.0%`; RT-independent OSS `Refl RMS = 1.49×10⁻⁵` (`0.020%`), `21.6×` faster ISRF kernel |
| **Fast Selective 5-Band OSS** (`warp4_oss --selective-5band 1`) | **Orbit 39589** (`381,327` full clear-sky px) | **`186.9 s`** | **`2,040 px/s`** (`3.0×` vs full 5B) | ALL `0.573 km`, Plumes `0.684 km (r = 0.799)`, Cloudy **`5.3%`**, `43.2%` pixels upgraded to 5-Band Joint OE |
| **Fast 4-Band Exact** (`warp6`, `O2-A + FullSpec + BD4 + SWIR [+ 14-day GPU SurfMap]`) | **Orbit 39589** (`381k` px)<br>**Orbit 39588** (`444k` px)<br>**Orbit 40181** (`583k` px) | `204.9 s`<br>`215.0 s`<br>`267.0 s` | `1,861 px/s`<br>`2,065 px/s`<br>`2,185 px/s` | **`39589`**: ALL `0.594 km`, Plumes `0.642 km (r = 0.857)`<br>**`39588`**: ALL **`0.596 km`** (`bias -0.006 km`), Cloudy `11.5%`<br>**`40181`**: ALL `0.660 km`, Sahara `0.702 km`, Cloudy `3.5%` |
| **Zero-Disk Copernicus S3 Streamer** (`s3://eodata/Sentinel-5P/...`) | Live **Orbit 39589** (`3.53 GB` `RA_BD6` + `91 MB` `AER_LH` directly from CDSE S3) | `0.00 GB` raw disk | `13.5 MB/s` (`255` coalesced `8 MB` GETs) | **`BITWISE_IDENTICAL = True` (`max_abs_diff = 0.000e+00`)** vs local SSD; **`42.2%` less network traffic** (`2.04 / 3.53 GB` streamed; `0.9%` to index); only `~44–67 MB` L2 output written to disk |
| **Independent Lidar & AERONET Validation** | **Orbit 39588** (3 NASA MPLNET lidars, 43 AERONET sites) & **Orbit 40181** (Tenerife) | — | — | MPLNET GSFC **`+0.13 km`** (KNMI `-0.75 km`), App. State **`-0.36 km`** (KNMI `-0.72 km`); AERONET smoke **`r = 0.893`**; Tenerife Saharan dust AOD **`0.51`** (truth `0.47`) |
| **Bi-Layer Aerosol-Above-Cloud** (`--bilayer 1 --fit-cf 1 --fit-uv-ssa 1 --cloud-ctx 1`) | **Orbit 39588** (`115,527` cloudy px, `14×400 m` `small_pixel_radiance`) | `757 s` (`C4-IPA`) | `153–217 px/s` | Absorbing clean-cloud FP **`0.7%`** global / **`0.4%`** Southern Ocean (`SSA_388 = 0.980` vs `0.889` smoke); `z_cld` vs ESA `L2__CLOUD` **`r = 0.936`**; `-17%` partly-cloudy `cf` MAE |
| **Polarized 3-Stokes Vector RT** (`--stokes 3`, `[I, Q, U]`) | Coulson–Dave–Sekera (1960) benchmark & stratified Orbit 39588 | `25.6 s` (`2k` px) | `78.1 px/s` | Matches Coulson–Dave–Sekera Rayleigh benchmark within **`5×10⁻⁵` (`0.02%`)**; `med \|ΔALH\| = 0.403 km` |

---

## Full-Orbit Validation Figures

![Sentinel-5P Orbit 39589 (Blind Alberta Wildfires): KNMI vs Selective 5-Band Modern vs Ultra-Fast OSS warp4_oss + NDSI Snow & 3D Cloud-Adj](assets/orbit39589_modern_oss_4panel.png)

![Sentinel-5P Orbit 40181 (Sahara Dust + Greenland): KNMI vs Selective 5-Band Modern + Agreement Map + Greenland NDSI Snow](assets/orbit40181_modern_sel5b_4panel.png)

![Full Pole-to-Pole Orbit 39588 (Canadian Wildfires): KNMI vs 5-Band Cirrus-Cleaned Without & With ESA Cloud Underlay](assets/orbit39588_full_orbit_4panel.png)

![Full Pole-to-Pole Orbit 40181 (Sahara Dust): KNMI vs Fast Mode + 14-Day GPU Dynamic Surface Map](assets/orbit40181_fast_bd4swir_surf_4panel.png)

![Ground-Truth Validation against NASA MPLNET Lidars and AERONET](assets/lidar_aeronet_validation.png)

---

## Physics & Architecture Highlights

- **Exact Multi-Band Native C++ HDF5 Pipeline (Zero Python at Runtime):** Reads compressed Band-6 (`O2-A`), Band-5 (`O2-B`), Band-4 (`477 nm O₄` + blue slope), Band-3 (`354–388 nm` UV + `393 nm Ca II` + `360 nm O₄`), and Band-7 (`2.3 μm` SWIR + `CO`) via 8-thread `H5Dread_chunk` + `zlib`, directly from local disk or zero-disk `s3://`.
- **Native Optical-Smile Calibration & OSS Acceleration:** Convolves exact 448-row ESA CKD ISRFs directly at each detector row's native optical-smile wavelength grid (zero radiance interpolation). In `warp4_oss` / `warp6_oss` modes, pre-composes the orbit's native ESA ISRF onto `N_oss = 768` correlated-*k* wavelengths in `< 25 ms` on CPU (`21.6×` faster ISRF kernel on GPU).
- **Modern Atmospheric Physics (`0` FP64 RT Ops):**
  - Tran–Hartmann `(296/T)^1.85` temperature-dependent `O₂–O₂` CIA + full intra-layer pseudo-spherical Chapman attenuation.
  - Per-pixel optical auto species (`--phase auto`: non-spherical `spheroid_dust` `α = 0.30` vs `mie_smoke` `α = 1.50`).
  - Native 12-stream Chandrasekhar Rayleigh UV-AAI & `LER_388` cloud gate, native white-cirrus QA gate (`PQF_CIRRUS_SUSPECT`), and native `2.3 μm` SWIR `NDSI` snow/sea-ice mask (`PQF_SNOW_ICE`).
  - Zero-I/O full-spectrum priors (`--full-spec 1`: `725–734 nm H₂O`, `752–784 nm` O₂-free slope, `665–715 nm NDVI`, `393 nm Ca II K`).
  - Adaptive Selective 5-Band router (`--selective-5band 1`), GPU 2D bilateral spatial MRF (`--spatial-mrf 1`), pure-L1B bright-cloud 3D adjacency correction (`--cloud-3d-adj 1`), and 2-peak vertical profile decomposition (`--twolayer 1`: `z_low, tau_low, z_high, tau_high`).
  - Own 14-day GPU dynamic directional surface albedo map (`--build-surf-map` / `--surf-map`, `0.125°` E–W BRDF with Adaptive Live-Override).

---

## Requirements & Build

- NVIDIA GPU + CUDA Toolkit (`nvcc`, `cublas`)
- `libhdf5` + `libhdf5_hl` (`conda install hdf5` or `sudo apt install libhdf5-dev`)
- Optional (auto-detected by `build.sh`): `libcurl` + OpenSSL (`libssl-dev`) for **zero-disk `s3://` streaming** from Copernicus Data Space Ecosystem (`~/.cdse_s3.env` or `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY`).

```bash
./build.sh
# Override GPU architecture or HDF5 root if needed:
# CUDA_ARCH=sm_86 HDF5_ROOT=/usr/lib/x86_64-linux-gnu/hdf5/serial ./build.sh

# Verify 3-Stokes polarized RT against Coulson–Dave–Sekera (1960):
./bin/disamar-swath-gpu --test-vector
```

---

## Commands

### 1. Flagship Selective 5-Band (Best Accuracy — Full Modern Stack)
Retrieves every clear-sky pixel with O₂-A and automatically upgrades elevated/bright/high-χ² pixels (`~43–53%`) to full 5-Band Joint OE (`UV + O2-B + O2-A + BD4 O₄ + SWIR`), plus spatial MRF, 3D cloud-adjacency, NDSI snow mask, and 2-layer vertical profiles:
```bash
./bin/disamar-swath-gpu \
  --l1b    /path/to/S5P_OFFL_L1B_RA_BD6_*.nc \
  --l1b-b5 /path/to/S5P_OFFL_L1B_RA_BD5_*.nc \
  --l1b-b3 /path/to/S5P_OFFL_L1B_RA_BD3_*.nc \
  --l1b-b4 /path/to/S5P_OFFL_L1B_RA_BD4_*.nc \
  --l1b-b7 /path/to/S5P_OFFL_L1B_RA_BD7_*.nc \
  --ir-uvn /path/to/S5P_OFFL_L1B_IR_UVN_*.nc \
  --ir-sir /path/to/S5P_OFFL_L1B_IR_SIR_*.nc \
  --met data/orbit_met.metbin \
  --mode warp6 --tile 256 --phase auto --clear-uv 1 --selective-5band 1 \
  --full-spec 1 --spatial-mrf 1 --cloud-3d-adj 1 --twolayer 1 \
  --nc-out out/orbit_sel5b_modern.nc
```
*(Optional: add `--aai-min 0.0` to focus on absorbing aerosol plumes only like KNMI L2 for `~2.7×` faster runs, or `--surf-map cache/surf14.surfmap` to include a 14-day GPU dynamic surface map.)*

### 2. Ultra-Fast OSS 4-Stream (`83 s` GPU / `4,594 px/s` Full Swath, `~30 s` Plumes)
```bash
./bin/disamar-swath-gpu \
  --l1b    /path/to/S5P_OFFL_L1B_RA_BD6_*.nc \
  --l1b-b3 /path/to/S5P_OFFL_L1B_RA_BD3_*.nc \
  --l1b-b4 /path/to/S5P_OFFL_L1B_RA_BD4_*.nc \
  --l1b-b7 /path/to/S5P_OFFL_L1B_RA_BD7_*.nc \
  --ir-uvn /path/to/S5P_OFFL_L1B_IR_UVN_*.nc \
  --ir-sir /path/to/S5P_OFFL_L1B_IR_SIR_*.nc \
  --met data/orbit_met.metbin \
  --mode warp4_oss --tile 512 --phase auto \
  --full-spec 1 --spatial-mrf 1 --cloud-3d-adj 1 --twolayer 1 \
  --nc-out out/orbit_fast_warp4oss.nc
```
*(Add `--l1b-b5 ... --clear-uv 1 --selective-5band 1` for `187 s` Fast Selective 5-Band OSS, or `--lut cache/o2a_static_bundle.bin` for exact `2,720`-wl 4-stream at `2,800 px/s`.)*

### 3. Zero-Disk Live Copernicus S3 Streaming (`0.00 GB` Raw Disk, Only `~50 MB` Output Saved)
Pass `s3://eodata/Sentinel-5P/...` URLs to any `--l1b*`, `--ir-*`, or `--l2` flag directly:
```bash
# Configure Copernicus Data Space Ecosystem S3 credentials once in ~/.cdse_s3.env:
#   export AWS_ACCESS_KEY_ID="..."
#   export AWS_SECRET_ACCESS_KEY="..."
#   export AWS_DEFAULT_REGION="default"
# Optional: tune coalesced HTTP Range page size (default 8 MB x 32 shared RAM slots = 256 MB max):
#   export DISAMAR_S3_PAGE_MB=8

./bin/disamar-swath-gpu --mode warp4_oss --tile 512 --phase auto \
  --l1b    s3://eodata/Sentinel-5P/TROPOMI/L1B_RA_BD6/2025/06/03/S5P_OFFL_L1B_RA_BD6_20250603T191914_20250603T210045_39589_03_020101_20250603T224603.nc \
  --l1b-b3 s3://eodata/Sentinel-5P/TROPOMI/L1B_RA_BD3/2025/06/03/S5P_OFFL_L1B_RA_BD3_20250603T191914_20250603T210045_39589_03_020101_20250603T224603.nc \
  --ir-uvn s3://eodata/Sentinel-5P/TROPOMI/L1B_IR_UVN/2025/06/03/S5P_OFFL_L1B_IR_UVN_20250603T091014_20250603T105144_39583_03_020101_20250603T123359.nc \
  --met data/orbit39589_met_20250603T20Z.metbin \
  --spatial-mrf 1 --cloud-3d-adj 1 \
  --nc-out out/orbit39589_s3_stream.nc
```
*(Optional synoptic ECMWF met grid `~200 KB`: `python3 fetch_met.py --date 2025-06-03 --hour 20 --out data/orbit_met.metbin`; omit `--met` to use built-in AFGL seasonal climatology.)*

### 4. Dynamic 14-Day GPU Directional Surface Albedo Map (`~8.6 s/orbit`)
```bash
./bin/disamar-swath-gpu --build-surf-map /path/to/preceding_14d_bd6_dir \
  --ir-uvn /path/to/S5P_OFFL_L1B_IR_UVN_*.nc \
  --surf-map-out cache/surf14.surfmap
```

### 5. Bi-Layer Aerosol-Above-Cloud (`C4-IPA + 14×400 m small_pixel_radiance`)
```bash
./bin/disamar-swath-gpu \
  --l1b /path/to/RA_BD6.nc --l1b-b5 /path/to/RA_BD5.nc \
  --l1b-b3 /path/to/RA_BD3.nc --ir-uvn /path/to/IR_UVN.nc \
  --met data/orbit_met.metbin --bilayer 1 --fit-cf 1 --fit-uv-ssa 1 --cloud-ctx 1 \
  --aai-min 1.2 --tile 128 --nc-out out/orbit_aac.nc
```

### 6. Interactive Three.js 3D Atmospheric Layer Explorer
Explore full orbits or stitched multi-orbit continental mosaics with toggleable 3D layers (`5-Band`, `Fast`, `KNMI L2`, `Real 3D ESA Clouds at CTH`, `Rejected Cirrus`, `3D DEM`):
```bash
python3 viz/export_3d_layers.py
python3 -m http.server 8765 --directory viz
# Open http://localhost:8765/orbit_3d_viewer.html
```

---

## Key Flags

| Flag | Default | Description |
|---|---|---|
| `--l1b` / `--l1b-b5` / `--l1b-b3` / `--l1b-b4` / `--l1b-b7` | *(none)* | Sentinel-5P L1B Band 6/5/3/4/7 `.nc` paths **or `s3://eodata/Sentinel-5P/...` URLs** |
| `--ir-uvn` / `--ir-sir` | *(none)* | Same-day UVN & SWIR solar irradiance `.nc` paths or `s3://` URLs |
| `--l2` / `--cloud` | *(none)* | Optional KNMI `L2__AER_LH` / `L2__CLOUD` for paired validation (omit for standalone L1B) |
| `--mode` | `warp6` | `warp6` (6-stream ΔM12), `warp4_oss` (4-stream + OSS `4,594 px/s`), `warp6_oss` (6-stream + OSS), `balanced8` (8-stream), `gold10` (10-stream) |
| `--selective-5band` | `0` | `1` = adaptive 2-pass router upgrading elevated/bright/high-`χ²` pixels to full 5-Band Joint OE |
| `--clear-uv` | `0` | `1` = couple Band-3 UV (`354–388 nm`) directly into Clear-Sky `O2-A + O2-B` OE (`11`-state live `A_uv`, `SSA_388`, `Δα`) |
| `--phase` | `hg` | `auto` (per-pixel optical `spheroid_dust` vs `mie_smoke`), `hg`, `mie_smoke`, `mie_dust`, `spheroid_dust` |
| `--full-spec` | `0` | `1` = zero-I/O raw-L1B full-spectrum priors (`H₂O`, O₂-free slope, Red-Edge `NDVI`, `Ca II K`, `360 nm O₄`) |
| `--spatial-mrf` / `--cloud-3d-adj` | `0` / `0` | GPU 2D bilateral Bayesian spatial coupling (`< 15 ms`) & pure-L1B bright-cloud adjacency correction (`< 5 ms`) |
| `--twolayer` | `0` | `1` = 2-peak vertical aerosol profile decomposition (`z_low, tau_low, z_high, tau_high`) |
| `--surf-map` / `--build-surf-map` | *(none)* | Load or build a `0.125°` GPU dynamic directional surface albedo map (`SURF14B`, Adaptive Live-Override) |
| `--aai-min` / `--uv-ler-max` | `-999` / `0.34` | Native 12-stream Chandrasekhar UV-AAI & `LER_388` gate (`-999` = full clear-sky swath; `0.0` = plumes only) |
| `--met` / `--dem` | AFGL / `global_dem_025deg.bin` | Optional ECMWF `.metbin` (`fetch_met.py`) and `0.25°` ETOPO1 DEM |
| `--bilayer` / `--cloud-ctx` / `--fit-cf` / `--fit-uv-ssa` | `0` | Bi-layer Aerosol-Above-Cloud `C4-IPA` mode with `14×400 m` `small_pixel_radiance` sub-pixel context |
| `--stokes` / `--fit-sif` / `--fit-ssa` / `--fit-dz` | `1` / `0` / `0` / `0` | Polarized 3-Stokes `[I,Q,U]` RT, O2-A/O2-B solar-induced fluorescence (`SIF`), free `SSA` and layer thickness `Δz` |
| `--tile` / `--max-pixels` / `--nc-out` | `256` / `0` / *(none)* | Pixels per GPU tile (`512` for `warp4_oss`), pixel cap (`0` = full orbit), and CF-1.8 NetCDF4 output path |

---

## Current Known Limitations & Scope

- **Non-absorbing aerosol vs. thin cirrus above clouds:** Coupling UV (`354–388 nm`) + `C4-IPA` (`--fit-cf 1 --fit-uv-ssa 1`) + `14×400 m` `small_pixel_radiance` (`--cloud-ctx 1`) cuts absorbing clean-cloud false positives to `0.7%` globally / `0.4%` Southern Ocean, but purely non-absorbing elevated aerosol (`SSA_388 ≈ 0.98–0.99`) above clouds remains fundamentally degenerate with thin cirrus.
- **Ultra-fast OSS (`warp4_oss`) plume precision trade-off:** `warp4_oss` runs `2.47×` faster (`83 s` GPU / `4,594 px/s`) with lower `χ²` (`35.3`) and cleaner cloud leakage (`5.2%`), but trades some high-AAI plume correlation (`r = 0.747`, `0.866 km`) relative to flagship `warp6 --selective-5band 1` (`r = 0.879`, `0.562 km`). Use `warp4_oss` for rapid screening/previews and `warp6 --selective-5band 1` for flagship retrievals.
- **Unreferenced O₂-band `SIF` baseline (`--fit-sif 2`):** Captures true hemispheric seasonal vegetation flips once referenced to the zero-SIF ocean baseline, but raw unreferenced O₂-band `SIF` still shows a `-2.7` to `-3.3 mW` offset over dark ocean (consistent with unmodeled O₂ line-mixing / ISRF-wing residuals).
- **Spaceborne lidar validation:** Multi-orbit validation currently spans 4 diverse Sentinel-5P orbits (`39588`, blind `39589`, Sahara/Greenland `40181`, winter `37687`), 3 NASA MPLNET ground lidars, and 43 AERONET stations. Direct spaceborne EarthCARE ATLID laser-curtain validation (`ECA_EXBA_ATL_EBD_2A_20250603T203830Z_..._05771D`) awaits ESA EO Sign-In `.h5` access.

---

## License & Attributions

Code is licensed under the [MIT License](LICENSE). Bundled calibration/auxiliary tables and validation data attributions (including Copernicus Sentinel-5P *"Contains modified Copernicus Sentinel data [2025]"*, KNMI DISAMAR provenance, HITRAN, Open-Meteo/ECMWF CC BY 4.0, and Natural Earth Public Domain) are detailed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
