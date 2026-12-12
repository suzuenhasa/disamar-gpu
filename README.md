# DISAMAR-GPU (`swath_v2`)

Single-binary C++/CUDA + `libhdf5` O2-A band radiative transfer and Aerosol Layer Height (ALH) optimal estimation engine for full-orbit Sentinel-5P TROPOMI granules.

Retrieves an entire **140,367-pixel Sentinel-5P orbit** (3.5 GB compressed NetCDF4/HDF5) directly into a **CF-1.8 NetCDF4 L2 product** (with formal 1-σ Rodgers OE precisions, averaging kernels, DFS, 4×4 posterior covariances, and `qa_value`) using **8-thread parallel HDF5 chunk decompression**, **exact 448-row ESA Band-6/Band-5 CKD ISRF on native optical-smile detector grids**, **per-pixel meteorology**, **joint aerosol microphysics (`SSA`, `Δz`)**, **deterministic Bi-Layer Aerosol-Above-Cloud (AAC) recovery**, **joint two-band O2-A + O2-B retrieval**, and optional **true 3-Stokes `[I, Q, U]` polarized vector RT** (`0` FP64 instructions, `~550 MB` VRAM).

| Mode / Capability | Orbit 39588 Dataset | RTX 2070 Speed | Physics / Validation Highlights |
|---|---|---|---|
| **Baseline (`--stokes 1`, 448-row ESA ISRF)** | Full Orbit (`140,367` px) | **`70.9 s` GPU (`1,980 px/s`)** · `73.1 s` wall | `med χ² = 26.8` (cut in half vs static ISRF), `med \|ΔALH\| = 0.412 km`, `r = 0.861` |
| **Joint Microphysics (`--fit-ssa 1 --fit-dz 1`)** | Full Orbit (`140,367` px) | **`117.1 s` GPU (`1,199 px/s`)** · `119.1 s` wall | 8-state OE (`ALH, AOD, A0, A1, Δλ, SSA, Δz`); GSFC lidar **`+0.13 km`** (NN `-0.75 km`), App. State **`-0.36 km`** (NN `-0.72 km`), AERONET smoke `r = 0.893` |
| **Bi-Layer Aerosol-Above-Cloud (`--bilayer 1`)** | Cloudy pixels discarded by KNMI (`115,527` px) | **`151.9 s` GPU (`760 px/s`)** · `154.3 s` wall | Recovers elevated smoke (`med z_aer = 5.90 km`) separated above low cloud decks (`med z_cld = 2.14 km`, `med DFS = 5.30`) across KNMI's ~70% cloud void |
| **Joint O2-A + O2-B (`--l1b-b5`, Real BD5 + BD6)** | Full Orbit (`140,367` px, `7.30 GB`) | **`145.9 s` GPU (`962 px/s`)** · `153.6 s` wall | Real chlorophyll cliff (`A_760 = 0.343 → A_687 = 0.058`, 5.9× darker); Veg `σ_ALH` **1.9× tighter (`104 → 55 m`, `r = 0.904`)**; Mod-albedo dead-zone **5.4× rescue (`AK: 0.39 → 0.98`)**; `med χ²: 30.3 → 28.7`, ocean bias `12×` smaller |
| **Polarized 3-Stokes (`--stokes 3`, `[I, Q, U]`)** | Stratified (`2,000` px) | **`25.6 s` GPU (`78.1 px/s`)** | Coulson–Dave–Sekera Rayleigh benchmark within `0.00005` (`0.02%`), `med \|ΔALH\| = 0.403 km` |

![Sentinel-5P Orbit 39588 Full-Orbit Retrieval](assets/orbit39588_geo_map.png)

![Tier 2.4 Bi-Layer Aerosol-Above-Cloud Recovery](assets/tier24_bilayer_aac.png)

![Independent Ground-Truth Validation against NASA MPLNET Lidars & AERONET](assets/lidar_aeronet_validation.png)

![Tier 2.6 Joint Two-Band O2-A + O2-B Vegetation Precision Gain](assets/tier26_dualband_o2ab.png)

---

## Requirements

- NVIDIA GPU + CUDA Toolkit (`nvcc`, `cublas`)
- `libhdf5` + `libhdf5_hl` dev headers/libs (`conda install hdf5` or `sudo apt install libhdf5-dev`)
- Python 3 + `numpy`, `matplotlib` (optional — only needed for plotting, meteorology fetch, or lidar validation)

## Build

Auto-detects your local GPU architecture and `libhdf5`:

```bash
./build.sh
```

Override target architecture (e.g. RTX PRO 6000 Blackwell) or HDF5 path if needed:

```bash
CUDA_ARCH=sm_120 HDF5_ROOT=/usr/lib/x86_64-linux-gnu/hdf5/serial ./build.sh
```

Verify the 3-Stokes polarized vector RT kernel against the Coulson–Dave–Sekera (1960) pure Rayleigh benchmark:

```bash
./bin/disamar-swath-gpu --test-vector
```

## Where to Get Sentinel-5P Data

Download from the free [Copernicus Data Space Ecosystem](https://browser.dataspace.copernicus.eu/):

1. Open **Search** → **Sentinel-5P** → **TROPOMI** and pick a date (e.g. `2025-06-03` for North American wildfire smoke + Andes).
2. Download **Level-1 `RA_BD6`** (`S5P_OFFL_L1B_RA_BD6_*.nc`, ~3–4 GB).
3. *(Optional)* Download same-orbit **Level-1 `RA_BD5`** (`S5P_OFFL_L1B_RA_BD5_*.nc`) for joint O2-A + O2-B retrieval (`--l1b-b5`), **Level-2 `AER_LH`** (`S5P_OFFL_L2__AER_LH_*.nc`, ~100 MB) for KNMI L2 comparison, or **Level-2 `CLOUD`** (`S5P_OFFL_L2__CLOUD_*.nc`) for external cloud masking in pure-L1B mode.
4. *(Optional spaceborne lidar validation)* Discover co-located ESA EarthCARE 355 nm HSRL granules anonymously via `python3 validate_earthcare.py --discover --date-start 2025-06-03T18:55:00Z --date-end 2025-06-03T21:05:00Z --bbox=-105,20,-50,65`.

*(Tip: put `.nc` files on a local SSD/ext4 drive rather than a mounted Windows/network filesystem for fast zlib decompression.)*

## Run

### 1. Full-Orbit Retrieval + Native CF-1.8 NetCDF4 L2 Output

```bash
mkdir -p out
./bin/disamar-swath-gpu \
  --l1b /path/to/S5P_OFFL_L1B_RA_BD6_*.nc \
  --l2  /path/to/S5P_OFFL_L2__AER_LH_*.nc \
  --lut cache/o2a_static_bundle.bin \
  --out out/orbit_warp6.orbitout \
  --nc-out out/orbit_l2.nc \
  --mode warp6 --stokes 1 --tile 256 --write-spectra 0
```

### 2. Pure-L1B Standalone Mode (Zero KNMI L2 Dependency) + Synoptic ECMWF Meteorology

```bash
# Optional: fetch synoptic ECMWF/IFS pressure-level P(z), T(z) grid for your orbit
python3 fetch_met.py --date 2025-06-03 --hour 18 --out data/orbit_met.metbin

# Retrieve directly from raw L1B RA_BD6.nc (native O2-A cloud/sunglint screening)
./bin/disamar-swath-gpu \
  --l1b /path/to/S5P_OFFL_L1B_RA_BD6_*.nc \
  --met data/orbit_met.metbin \
  --nc-out out/pure_l1b_l2.nc \
  --mode warp6 --stokes 3 --tile 64 --write-spectra 0
```

### 3. Render Maps & Independent Lidar / AERONET Validation

```bash
python3 plot_orbit.py out/orbit_warp6.orbitout \
  --png out/orbit_swath_2d.png \
  --geo-png out/orbit_geo_map.png

# Validate against NASA MPLNET V3 L1.5 lidars, AERONET V3 direct-sun CSV, or ESA EarthCARE ATLID (.h5)
python3 validate_lidar.py out/orbit_warp6.orbitout \
  --aeronet /path/to/aeronet_20250603.csv \
  --mpl-dir /path/to/mplnet_nc_dir \
  --out-png out/lidar_aeronet_validation.png
```

### Key Flags

| Flag | Default | Description |
|---|---|---|
| `--mode` | `warp6` | `warp6` (6-stream ΔM12), `balanced8` (8-stream ΔM16), `gold10` (10-stream exact) |
| `--stokes` | `1` | `1` = scalar RT, `3` = polarized `[I, Q, U]` vector RT (de Haan / Hovenier Wigner-$d$) |
| `--l2` | *(none)* | Omit for pure-L1B standalone mode (native O2-A continuum + band-depth cloud & sunglint screening) |
| `--cloud` | *(none)* | Optional S5P `L2__CLOUD` NetCDF for external cloud fraction screening in pure-L1B mode |
| `--met` | *(AFGL)* | Optional synoptic `.metbin` from `fetch_met.py`; defaults to built-in AFGL seasonal `(lat, doy)` climatology (`--use-met 0` for static US76) |
| `--nc-out` | *(none)* | Write CF-1.8 NetCDF4 L2 file with 1-σ OE precisions, AKs, DFS, 4×4 covariance, `qa_value`, and quality flags |
| `--fit-ssa` / `--fit-dz` | `0` / `0` | Jointly retrieve per-pixel aerosol single-scattering albedo (`SSA`) and plume geometric thickness (`Δz`) |
| `--bilayer` | `0` | `1` = deterministic Bi-Layer Aerosol-Above-Cloud retrieval on cloudy pixels discarded by KNMI (`z_aer, AOD, z_cld, COD`) |
| `--l1b-b5` | *(none)* | Path to same-orbit `S5P_OFFL_L1B_RA_BD5_*.nc` for coupled O2-A (760 nm) + O2-B (687 nm) retrieval (or `--dualband-sim 1` to benchmark) |
| `--use-row-isrf` | `1` | `1` = exact 448-row ESA CKD ISRF on native optical-smile detector wavelengths (`cache/band6_isrf_448.bin`) |
| `--tile` | `256` | Pixels per GPU tile (use `64` for `--stokes 3`; flat VRAM regardless of orbit size) |
| `--max-pixels` | `0` | `0` = full orbit; set e.g. `2000` for a quick test |
