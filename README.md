# disamar-gpu (`swath_v2`)

Standalone C++/CUDA + `libhdf5` radiative transfer and Optimal Estimation (OE) retrieval engine for Sentinel-5P TROPOMI O2-A (760 nm) and O2-B (687 nm) Aerosol Layer Height (ALH).

Reads compressed Level-1B NetCDF4/HDF5 granules directly using multi-threaded chunk decompression (`H5Dread_chunk` + `zlib`), performs line-by-line adding-doubling multiple scattering and analytic adjoint Rodgers OE on GPU (FP32 with Dekker–Knuth double-float accumulation, `0` FP64 instructions, `~550 MB` VRAM), and writes CF-1.8 NetCDF4 Level-2 products with 1-σ posterior uncertainties, averaging kernels, DFS, 4×4 covariances, and quality flags.

## Benchmarks & Validation Summary (Sentinel-5P Orbit 39588, `2025-06-03`, RTX 2070)

| Mode | Sample (`Orbit 39588`) | GPU Time | Wall Time (incl. HDF5) | Quantitative Metrics |
|---|---|---|---|---|
| **O2-A Baseline** (`--stokes 1`, 448-row ESA Band-6 ISRF) | `140,367` clear-sky px | `70.9 s` (`1,980 px/s`) | `73.1 s` | `med χ²/dof = 26.8` (vs `54.8` static ISRF), `med \|ΔALH\| = 0.412 km`, `r = 0.861` vs KNMI L2 |
| **O2-A + Microphysics** (`--fit-ssa 1 --fit-dz 1`) | `140,367` clear-sky px | `117.1 s` (`1,199 px/s`) | `119.1 s` | 8-state OE; MPLNET lidars: GSFC `+0.13 km` (KNMI `-0.75 km`), App. State `-0.36 km` (KNMI `-0.72 km`); AERONET smoke `r = 0.893` |
| **Joint O2-A + O2-B** (`--l1b-b5`, `7.30 GB` real BD5+BD6) | `140,367` clear-sky px | `145.9 s` (`962 px/s`) | `153.6 s` | `med χ²/dof: 30.3 → 28.7`; all-orbit `r: 0.865 → 0.891`; veg (`A_760 ≥ 0.25`) `σ_ALH: 104.4 → 54.9 m` (`A_687 = 0.058`); ocean bias `-0.31 → -0.03 km` |
| **Bi-Layer Aerosol-Above-Cloud** (`--bilayer 1`, experimental) | `115,527` cloudy px processed; **`3,628` UV-gated AAC** (`AAI ≥ 1.5, χ² < 200`) | `151.9 s` (`760 px/s`) | `154.3 s` | Thick-cloud `z_cld` vs ESA `L2__CLOUD`: `r = 0.824` (CAL CTH, `med \|Δ\| = 0.46 km`), `r = 0.863` (CRB); NA edge continuity `r = 0.781` (`med \|Δ\| = 0.85 km`). **Requires UV `AAI` gating** (see Limitations). |
| **Polarized 3-Stokes** (`--stokes 3`, `[I, Q, U]`) | `2,000` stratified px | `25.6 s` (`78.1 px/s`) | `27.8 s` | Coulson–Dave–Sekera (1960) Rayleigh benchmark within `5×10⁻⁵` (`0.02%`); `med \|ΔALH\| = 0.403 km` |

---

## Requirements & Build

- NVIDIA GPU + CUDA Toolkit (`nvcc`, `cublas`)
- `libhdf5` + `libhdf5_hl` development headers/libraries (`conda install hdf5` or `sudo apt install libhdf5-dev`)
- Python 3 + `numpy`, `scipy`, `matplotlib` (optional — offline meteorology fetch, plotting, and validation only; Python is not invoked during retrieval)

```bash
./build.sh
# Override GPU architecture or HDF5 root if needed:
# CUDA_ARCH=sm_120 HDF5_ROOT=/usr/lib/x86_64-linux-gnu/hdf5/serial ./build.sh

# Verify 3-Stokes vector RT against Coulson–Dave–Sekera (1960):
./bin/disamar-swath-gpu --test-vector
```

## Sentinel-5P Input Data

Sentinel-5P TROPOMI granules are available from the [Copernicus Data Space Ecosystem](https://browser.dataspace.copernicus.eu/):

1. Search **Sentinel-5P → TROPOMI** for a target date (e.g. `2025-06-03`, Orbit `39588`).
2. Download **Level-1B `RA_BD6`** (`S5P_OFFL_L1B_RA_BD6_*.nc`, ~3.6 GB).
3. Optional companion files for the same orbit:
   - **Level-1B `RA_BD5`** (`S5P_OFFL_L1B_RA_BD5_*.nc`, ~3.6 GB) for joint O2-A + O2-B retrieval (`--l1b-b5`).
   - **Level-2 `AER_LH`** (`S5P_OFFL_L2__AER_LH_*.nc`, ~100 MB) for paired KNMI L2 comparison (omit `--l2` for standalone pure-L1B mode).
   - **Level-2 `CLOUD`** and **Level-2 `AER_AI`** for external cloud masking and bi-layer AAC UV gating/validation.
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

### 5. Standalone Pure-L1B Mode and 3-Stokes Polarized RT

```bash
# Omit --l2 to screen clouds and sunglint directly from Band-6 L1B radiances
./bin/disamar-swath-gpu \
  --l1b /path/to/S5P_OFFL_L1B_RA_BD6_*.nc \
  --met data/orbit_met.metbin \
  --nc-out out/pure_l1b_vec3.nc \
  --mode warp6 --stokes 3 --tile 64 --write-spectra 0
```

---

## Known Limitations & Scope

- **Bi-layer AAC requires independent UV absorbing-aerosol gating:** Running `--bilayer 1` on `115,527` cloudy pixels produces numerical output everywhere, but an O2-A-only two-layer forward model cannot separate an elevated smoke layer from multi-layer or geometrically thick clouds. On clean clouds (`AAI ≤ 0.0`, `N = 87,206`), `44.5%` return `AOD ≥ 0.5` (`80.4%` over Southern Ocean frontal clouds). Restricting to UV-confirmed absorbing aerosol (`S5P_OFFL_L2__AER_AI ≥ 1.5`, `χ² < 200`) leaves `3,628` valid AAC detections on Orbit 39588 (`2,510` over North America).
- **O2-B chlorophyll fluorescence (SIF) over peak-summer vegetation:** In the joint O2-A + O2-B retrieval, dark-ocean (`-0.025 km`) and moderate-albedo (`-0.025 km`) biases are near zero, whereas dense June vegetation (`A_760 ≥ 0.25`) shows a `+0.3–0.4 km` upward ALH shift relative to O2-A-only (e.g. GSFC `+0.57 km` vs `+0.15 km` O2-A-only), consistent with unmodeled 687 nm solar-induced chlorophyll fluorescence filling in the O2-B core.
- **Aerosol microphysics & single-orbit validation:** The default aerosol model uses a single-mode Henyey–Greenstein phase function (`g = 0.70`, `SSA = 0.95` unless `--fit-ssa 1` is enabled) and scalar RT (`--stokes 1` default; `--stokes 3` available). Quantitative validation so far covers Orbit 39588 (`2025-06-03`) against KNMI L2, ESA `L2__CLOUD`, ESA `L2__AER_AI`, 3 NASA MPLNET lidars, and 43 AERONET stations; direct spaceborne lidar curtain validation of cloudy AAC profiles awaits EarthCARE ATLID `.h5` data.

---

## Key Flags

| Flag | Default | Description |
|---|---|---|
| `--mode` | `warp6` | `warp6` (6-stream ΔM12), `balanced8` (8-stream ΔM16), `gold10` (10-stream exact) |
| `--stokes` | `1` | `1` = scalar RT, `3` = polarized `[I, Q, U]` vector RT (de Haan / Hovenier Wigner-$d$) |
| `--l2` | *(none)* | Omit for pure-L1B standalone mode (native O2-A continuum + band-depth cloud and sunglint screening) |
| `--cloud` | *(none)* | Optional S5P `L2__CLOUD` NetCDF for external cloud fraction screening in pure-L1B mode |
| `--met` | *(AFGL)* | Optional synoptic `.metbin` from `fetch_met.py`; defaults to built-in AFGL seasonal `(lat, doy)` climatology (`--use-met 0` for static US76) |
| `--nc-out` | *(none)* | Write CF-1.8 NetCDF4 L2 file with 1-σ OE precisions, AKs, DFS, 4×4 covariance, `qa_value`, and quality flags |
| `--fit-ssa` / `--fit-dz` | `0` / `0` | Jointly retrieve per-pixel aerosol single-scattering albedo (`SSA`) and geometric thickness (`Δz`) |
| `--bilayer` | `0` | `1` = bi-layer aerosol-above-cloud retrieval on cloudy pixels (`z_aer, AOD, z_cld, COD`); requires UV `AAI` gating for AAC interpretation |
| `--l1b-b5` | *(none)* | Path to same-orbit `S5P_OFFL_L1B_RA_BD5_*.nc` for coupled O2-A (760 nm) + O2-B (687 nm) retrieval |
| `--use-row-isrf` | `1` | `1` = 448-row ESA CKD ISRF on native optical-smile detector wavelengths (`cache/band6_isrf_448.bin`, `cache/band5_isrf_448.bin`) |
| `--tile` | `256` | Pixels per GPU tile (`64` for `--stokes 3`, `128` for `--bilayer 1`) |
| `--max-pixels` | `0` | `0` = full orbit; set e.g. `2000` for a quick test |
