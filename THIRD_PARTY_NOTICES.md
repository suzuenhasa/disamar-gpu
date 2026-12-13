# Third-Party Notices & Data Attributions

The source code in this repository (`disamar-gpu` / `swath_v2`) is licensed under the [MIT License](LICENSE). Bundled lookup tables, calibration assets, meteorology grids, and referenced validation datasets are governed by their respective upstream licenses and attribution terms listed below.

---

## 1. Scientific & Algorithmic Provenance

- **KNMI DISAMAR** (Royal Netherlands Meteorological Institute, MIT License, <https://gitlab.com/KNMI-OSS/disamar>):
  This project is an independent clean-room C++/CUDA implementation inspired by KNMI's DISAMAR radiative transfer and Optimal Estimation framework and published atmospheric physics literature (de Haan et al., 1987; Rodgers, 2000; Sanders & de Haan, 2013; Sanders et al., 2015; Nanda et al., 2019, 2020; Wiscombe, 1977; Nakajima & Tanaka, 1988; Bohren & Huffman, 1983). No KNMI Fortran source code is copied or redistributed in this repository.

---

## 2. Bundled Calibration & Auxiliary Data (`cache/` and `data/`)

- **ESA / Copernicus Sentinel-5P TROPOMI Calibration & Data** (`cache/band5_isrf_448.bin`, `cache/band6_isrf_448.bin`, and validation figures in `assets/`):
  *Contains modified Copernicus Sentinel data [2025].*
  Derived from Sentinel-5P TROPOMI Auxiliary ISRF Calibration Key Data (`S5P_OPER_AUX_ISRF`) and Sentinel-5P Level-1B / Level-2 products distributed via the Copernicus Data Space Ecosystem under the Copernicus Sentinel Data Terms and Conditions (free, full, and open access).

- **HITRAN Molecular Spectroscopic Database** (`cache/o2a_static_bundle.bin`, `cache/o2b_static_bundle.bin`, `cache/o2a_legendre_lut_16x6.npz`):
  Precomputed O2-A (760 nm) and O2-B (687 nm) absorption cross-section Legendre lookup tables derived from HITRAN molecular line parameters (Gordon et al., *JQSRT* 277, 2022, <https://hitran.org/>), combined with Rayleigh scattering cross-sections from Bodhaine et al. (*J. Atmos. Oceanic Technol.* 16, 1999).

- **Open-Meteo / ECMWF IFS Synoptic Meteorology** (`data/orbit39588_met_20250603T18Z.metbin`, `data/orbit37687_met_20250120T18Z.metbin`):
  Temperature and pressure profiles fetched via [Open-Meteo](https://open-meteo.com/) from ECMWF IFS open meteorological data, licensed under **CC BY 4.0** (<https://creativecommons.org/licenses/by/4.0/>).

- **Natural Earth Coastlines & Borders** (`cache/ne_50m_land.geojson`, `cache/ne_50m_borders.geojson`):
  Made with [Natural Earth](https://www.naturalearthdata.com/) — free vector map data in the **Public Domain**.

---

## 3. External Dependencies & Validation Datasets (Not Bundled)

- **HDF5 (`libhdf5` / `libhdf5_hl`)**: Dynamically linked at build/run time; licensed under the HDF5 BSD-style license (<https://www.hdfgroup.org/licenses/>).
- **NASA MPLNET & AERONET**: Co-located ground lidar and sun-photometer observations used for validation plots (`assets/lidar_aeronet_validation.png`) are public open datasets provided by NASA GSFC MPLNET (<https://mplnet.gsfc.nasa.gov/>) and AERONET (<https://aeronet.gsfc.nasa.gov/>); raw ground-station files are not redistributed in this repository.
- **ESA EarthCARE MAAP STAC**: Overpass discovery metadata queried via ESA's public MAAP STAC catalog (<https://catalog.maap.eo.esa.int/>); no EarthCARE `.h5` data are redistributed in this repository.
