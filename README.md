# DISAMAR-GPU (`swath_v2`)

Single-binary C++/CUDA + `libhdf5` O2-A / O2-B radiative transfer and Aerosol Layer Height (ALH) optimal estimation engine for full-orbit Sentinel-5P TROPOMI granules.

Retrieves an entire **140,367-pixel Sentinel-5P orbit** directly from compressed Level-1B NetCDF4/HDF5 into a **CF-1.8 NetCDF4 L2 product** (with formal 1-σ Rodgers OE precisions, averaging kernels, DFS, 4×4 posterior covariances, and `qa_value`) using **8-thread parallel HDF5 chunk decompression**, **exact 448-row ESA Band-6 & Band-5 CKD ISRFs on native optical-smile grids**, **per-pixel synoptic meteorology**, **joint aerosol microphysics (`SSA`, `Δz`)**, **deterministic Bi-Layer Aerosol-Above-Cloud (AAC) recovery**, **coupled two-band O2-A + O2-B retrieval**, and optional **3-Stokes `[I, Q, U]` polarized vector RT** (`0` FP64 instructions, `~550 MB` VRAM).

| Mode / Capability | Orbit 39588 Dataset | RTX 2070 Speed | Physics / Validation Highlights |
|---|---|---|---|
| **Baseline (`--stokes 1`, 448-row ESA ISRF)** | Full Orbit (`140,367` px) | **`70.9 s` GPU (`1,980 px/s`)** · `73.1 s` wall | `med χ² = 26.8` (cut in half vs static ISRF), `med \|ΔALH\| = 0.412 km`, `r = 0.861` |
| **Joint Microphysics (`--fit-ssa 1 --fit-dz 1`)** | Full Orbit (`140,367` px) | **`117.1 s` GPU (`1,199 px/s`)** · `119.1 s` wall | 8-state OE (`ALH, AOD, A0, A1, Δλ, SSA, Δz`); GSFC lidar **`+0.13 km`** (NN `-0.75 km`), App. State **`-0.36 km`** (NN `-0.72 km`), AERONET smoke `r = 0.893` |
| **Bi-Layer Aerosol-Above-Cloud (`--bilayer 1`)** | Cloudy pixels discarded by KNMI (`115,527` px) | **`151.9 s` GPU (`760 px/s`)** · `154.3 s` wall | Recovers elevated smoke (`med z_aer = 5.90 km`) separated above low cloud decks (`med z_cld = 2.14 km`, `med DFS = 5.30`) across KNMI's ~70% cloud void |
| **Joint O2-A + O2-B (`--l1b-b5`, Real BD5 + BD6)** | Full Orbit (`140,367` px, `7.30 GB`) | **`145.9 s` GPU (`962 px/s`)** · `153.6 s` wall | Real chlorophyll cliff (`A_760 = 0.343 → A_687 = 0.058`, 5.9× darker); Veg `σ_ALH` **1.9× tighter (`104 → 55 m`, `r = 0.904`)**; Mod-albedo dead-zone **5.4× rescue (`AK: 0.39 → 0.98`)**; `med χ²: 30.3 → 28.7`, ocean bias `12×` smaller |
| **Polarized 3-Stokes (`--stokes 3`, `[I, Q, U]`)** | Stratified (`2,000` px) | **`25.6 s` GPU (`78.1 px/s`)** | Coulson–Dave–Sekera Rayleigh benchmark within `0.00005` (`0.02%`), `med \|ΔALH\| = 0.403 km` |

---

## Requirements & Build

- NVIDIA GPU + CUDA Toolkit (`nvcc`, `cublas`)
- `libhdf5` + `libhdf5_hl` dev headers/libs (`conda install hdf5` or `sudo apt install libhdf5-dev`)
- Python 3 + `numpy`, `matplotlib` (optional — offline plotting, meteorology fetch, and lidar validation only; **zero Python runs during retrieval**)

```bash
./build.sh
# Optional override (e.g. RTX PRO 6000 Blackwell):
# CUDA_ARCH=sm_120 HDF5_ROOT=/usr/lib/x86_64-linux-gnu/hdf5/serial ./build.sh

# Verify 3-Stokes polarized vector RT against Coulson–Dave–Sekera (1960):
./bin/disamar-swath-gpu --test-vector
```

## Where to Get Sentinel-5P Data

Download from the free [Copernicus Data Space Ecosystem](https://browser.dataspace.copernicus.eu/):

1. Open **Search** → **Sentinel-5P** → **TROPOMI** and pick a date (e.g. `2025-06-03`, Orbit `39588` for North American wildfire smoke + Bolivian Andes).
2. Download **Level-1 `RA_BD6`** (`S5P_OFFL_L1B_RA_BD6_*.nc`, ~3.6 GB).
3. *(Optional)* Download same-orbit **Level-1 `RA_BD5`** (`S5P_OFFL_L1B_RA_BD5_*.nc`, ~3.6 GB) for coupled O2-A + O2-B retrieval (`--l1b-b5`), **Level-2 `AER_LH`** (`S5P_OFFL_L2__AER_LH_*.nc`, ~100 MB) for KNMI L2 comparison, or **Level-2 `CLOUD`** (`S5P_OFFL_L2__CLOUD_*.nc`) for external cloud masking in pure-L1B mode.
4. *(Optional)* Fetch synoptic ECMWF/IFS temperature & pressure profiles for your orbit:
   ```bash
   python3 fetch_met.py --date 2025-06-03 --hour 18 --out data/orbit_met.metbin
   ```

*(Tip: store `.nc` files on a local SSD/ext4 drive rather than a mounted Windows/network filesystem for fast parallel zlib decompression.)*

---

## Results & Exact Commands to Reproduce

### 1. Full-Orbit O2-A Retrieval (140,367 Pixels in 73.1 s Wall)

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

![Sentinel-5P Orbit 39588 Full-Orbit Retrieval](assets/orbit39588_geo_map.png)

### 2. Deterministic Bi-Layer Aerosol-Above-Cloud (115,527 Cloudy Pixels Recovered)

```bash
./bin/disamar-swath-gpu \
  --l1b /path/to/S5P_OFFL_L1B_RA_BD6_*.nc \
  --l2  /path/to/S5P_OFFL_L2__AER_LH_*.nc \
  --met data/orbit_met.metbin \
  --bilayer 1 --tile 128 --write-spectra 0 \
  --nc-out out/orbit_bilayer.nc

python3 plot_bilayer_aac.py \
  out/orbit_o2a.nc \
  out/orbit_bilayer.nc \
  out/tier24_bilayer_aac.png
```

![Tier 2.4 Bi-Layer Aerosol-Above-Cloud Recovery](assets/tier24_bilayer_aac.png)

### 3. Joint Microphysics (`SSA` + `Δz`) & Independent NASA MPLNET Lidar / AERONET Validation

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

# Optional: discover co-located ESA EarthCARE 355 nm HSRL spaceborne lidar overpasses anonymously
python3 validate_earthcare.py --discover \
  --date-start 2025-06-03T18:55:00Z --date-end 2025-06-03T21:05:00Z \
  --bbox=-105,20,-50,65
```

![Independent Ground-Truth Validation against NASA MPLNET Lidars & AERONET](assets/lidar_aeronet_validation.png)

### 4. Real Full-Orbit Joint Two-Band O2-A (Band 6) + O2-B (Band 5) Retrieval (7.30 GB L1B in 153.6 s Wall)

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

![Tier 2.6 Joint Two-Band O2-A + O2-B Vegetation Precision Gain](assets/tier26_dualband_o2ab.png)

### 5. Pure-L1B Standalone Mode (Zero KNMI L2 Dependency) & 3-Stokes Polarized RT

```bash
# Omit --l2 to screen clouds & sunglint directly from raw Band-6 L1B radiances
./bin/disamar-swath-gpu \
  --l1b /path/to/S5P_OFFL_L1B_RA_BD6_*.nc \
  --met data/orbit_met.metbin \
  --nc-out out/pure_l1b_vec3.nc \
  --mode warp6 --stokes 3 --tile 64 --write-spectra 0
```

---

## Key Flags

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
| `--l1b-b5` | *(none)* | Path to same-orbit `S5P_OFFL_L1B_RA_BD5_*.nc` for coupled O2-A (760 nm) + O2-B (687 nm) retrieval |
| `--use-row-isrf` | `1` | `1` = exact 448-row ESA CKD ISRF on native optical-smile detector wavelengths (`cache/band6_isrf_448.bin`, `cache/band5_isrf_448.bin`) |
| `--tile` | `256` | Pixels per GPU tile (use `64` for `--stokes 3`, `128` for `--bilayer 1`; flat VRAM regardless of orbit size) |
| `--max-pixels` | `0` | `0` = full orbit; set e.g. `2000` for a quick test |
