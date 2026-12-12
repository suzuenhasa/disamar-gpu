# DISAMAR-GPU (`swath_v2`)

Single-binary C++/CUDA + `libhdf5` O2-A band radiative transfer and Aerosol Layer Height (ALH) optimal estimation engine for full-orbit Sentinel-5P TROPOMI granules.

Retrieves an entire **140,367-pixel Sentinel-5P orbit** (3.5 GB compressed NetCDF4/HDF5) in **56.1 s GPU / 76.9 s wall-clock** on an RTX 2070 (`~550 MB` VRAM, `0` FP64 instructions in RT kernels, `med |ΔALH| = 0.41 km`, `bias = -0.02 km`, `r = 0.862` vs operational KNMI L2).

![Sentinel-5P Orbit 39588 Full-Orbit Retrieval](assets/orbit39588_geo_map.png)

---

## Requirements

- NVIDIA GPU + CUDA Toolkit (`nvcc`, `cublas`)
- `libhdf5` dev headers/libs (`conda install hdf5` or `sudo apt install libhdf5-dev`)
- Python 3 + `numpy`, `matplotlib` (optional — only needed to plot `.orbitout` into PNGs)

## Build

Auto-detects your local GPU architecture and `libhdf5`:

```bash
./build.sh
```

Override target architecture (e.g. RTX PRO 6000 Blackwell) or HDF5 path if needed:

```bash
CUDA_ARCH=sm_120 HDF5_ROOT=/usr/lib/x86_64-linux-gnu/hdf5/serial ./build.sh
```

## Where to Get Sentinel-5P Data

Download a matching **same-orbit** pair from the free [Copernicus Data Space Ecosystem](https://browser.dataspace.copernicus.eu/) (create a free account):

1. Open **Search** → **Sentinel-5P** → **TROPOMI**.
2. Pick a date window (e.g., `2025-06-03` for North American wildfire smoke + Andes, or any day of interest).
3. Download **two files with the same 5-digit orbit number** (e.g., `..._39588_...`):
   - **Level-1 `RA_BD6`** — Band 6 NIR O2-A calibrated radiances (`S5P_OFFL_L1B_RA_BD6_*.nc`, ~3–4 GB)
   - **Level-2 `AER_LH`** — Operational Aerosol Layer Height (`S5P_OFFL_L2__AER_LH_*.nc`, ~100 MB; supplies geolocation, terrain height, viewing geometry, `qa_value` cloud mask, and KNMI L2 reference for validation)

*(Tip: put `.nc` files on a local SSD/ext4 drive rather than a mounted Windows/network filesystem for fast zlib decompression.)*

## Run Full-Orbit Retrieval

### Native C++/CUDA binary (zero Python at runtime)

```bash
mkdir -p out
./bin/disamar-swath-gpu \
  --l1b /path/to/S5P_OFFL_L1B_RA_BD6_*.nc \
  --l2  /path/to/S5P_OFFL_L2__AER_LH_*.nc \
  --lut cache/o2a_static_bundle.bin \
  --out out/orbit_warp6.orbitout \
  --mode warp6 --tile 256 --write-spectra 0
```

### Render Maps & Accuracy Plots

```bash
python3 plot_orbit.py out/orbit_warp6.orbitout \
  --png out/orbit_swath_2d.png \
  --geo-png out/orbit_geo_map.png
```

### Modes & Useful Flags

| Flag | Default | Description |
|---|---|---|
| `--mode` | `warp6` | `warp6` (6-stream ΔM12, fastest), `balanced8` (8-stream ΔM16), `gold10` (10-stream exact) |
| `--tile` | `256` | Pixels per GPU tile (256–512 recommended; flat ~550 MB VRAM) |
| `--qa-min` | `0.5` | Minimum TROPOMI `qa_value` clear-sky/aerosol filter |
| `--max-pixels` | `0` | `0` = entire orbit; set e.g. `1000` for a quick smoke test |
| `--task` | `retrieve` | `retrieve` (full 6-state Rodgers OE) or `forward` (forward spectrum only) |
| `--write-spectra` | `0` | `1` to save measured + fitted O2-A spectra in `.orbitout` (larger output file) |
