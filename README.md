# DISAMAR-GPU (`swath_v2`)

Single-binary C++/CUDA + `libhdf5` O2-A band radiative transfer and Aerosol Layer Height (ALH) optimal estimation engine for full-orbit Sentinel-5P TROPOMI granules.

Retrieves an entire **140,367-pixel Sentinel-5P orbit** (3.5 GB compressed NetCDF4/HDF5) directly into a **CF-1.8 NetCDF4 L2 product** (with formal 1-σ Rodgers OE precisions, averaging kernels, DFS, 4×4 posterior covariances, and `qa_value`) using **per-pixel meteorology**, **zero KNMI L2 dependency in pure-L1B mode**, and optional **true 3-Stokes `[I, Q, U]` polarized vector RT** (`0` FP64 instructions, `~550 MB` VRAM).

| Mode | Orbit / Subset | GPU Speed (RTX 2070) | vs KNMI L2 ALH | vs NASA Lidars / AERONET |
|---|---|---|---|---|
| Scalar (`--stokes 1`, `warp6`) | Full Orbit 39588 (`140,367` px) | `111.0 s` (`0.79 ms/px`, `1,265 px/s`) | `med \|Δ\| = 0.406 km`, `bias = -0.025 km`, `r = 0.863` | GSFC lidar `+0.16 km` (NN `-0.75 km`); AERONET smoke `med \|ΔAOD\| = 0.020`, `r = 0.892` |
| Polarized (`--stokes 3`, `[I, Q, U]`) | Orbit 39588 stratified (`2,000` px) | `25.6 s` (`12.8 ms/px`, `78.1 px/s`) | `med \|Δ\| = 0.403 km`, `bias = -0.025 km`, `r = 0.855` | Coulson–Dave–Sekera Rayleigh benchmark within `0.00005` (`0.02%`) |

![Sentinel-5P Orbit 39588 Full-Orbit Retrieval](assets/orbit39588_geo_map.png)

![Independent Ground-Truth Validation against NASA MPLNET Lidars & AERONET](assets/lidar_aeronet_validation.png)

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
3. *(Optional)* Download same-orbit **Level-2 `AER_LH`** (`S5P_OFFL_L2__AER_LH_*.nc`, ~100 MB) for KNMI L2 comparison, or **Level-2 `CLOUD`** (`S5P_OFFL_L2__CLOUD_*.nc`) for external cloud masking in pure-L1B mode.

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
| `--tile` | `256` | Pixels per GPU tile (use `64` for `--stokes 3`; flat VRAM regardless of orbit size) |
| `--max-pixels` | `0` | `0` = full orbit; set e.g. `2000` for a quick test |
