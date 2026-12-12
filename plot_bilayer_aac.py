#!/usr/bin/env python3
"""Render Tier 2.4 Aerosol-Above-Cloud (Bi-Layer) coverage & vertical separation figure."""
import ctypes
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def _load_libhdf5():
    for name in ("/home/suzunik/anaconda3/lib/libhdf5.so", "libhdf5.so", "libhdf5.so.310", "libhdf5.so.103"):
        try:
            lib = ctypes.CDLL(name)
            lib.H5Fopen.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_int64]
            lib.H5Fopen.restype = ctypes.c_int64
            lib.H5Fclose.argtypes = [ctypes.c_int64]
            lib.H5Dopen2.argtypes = [ctypes.c_int64, ctypes.c_char_p, ctypes.c_int64]
            lib.H5Dopen2.restype = ctypes.c_int64
            lib.H5Dclose.argtypes = [ctypes.c_int64]
            lib.H5Dget_space.argtypes = [ctypes.c_int64]
            lib.H5Dget_space.restype = ctypes.c_int64
            lib.H5Sget_simple_extent_ndims.argtypes = [ctypes.c_int64]
            lib.H5Sget_simple_extent_ndims.restype = ctypes.c_int
            lib.H5Sget_simple_extent_dims.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
            lib.H5Sclose.argtypes = [ctypes.c_int64]
            lib.H5Dread.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
            lib.H5Dread.restype = ctypes.c_int
            return lib
        except OSError:
            continue
    raise RuntimeError("Could not load libhdf5")


def _read_f32(lib, fid, path):
    H5T_NATIVE_FLOAT = ctypes.c_int64.in_dll(lib, "H5T_NATIVE_FLOAT_g").value
    did = lib.H5Dopen2(fid, path.encode(), 0)
    sp = lib.H5Dget_space(did)
    nd = lib.H5Sget_simple_extent_ndims(sp)
    dims = (ctypes.c_uint64 * nd)()
    lib.H5Sget_simple_extent_dims(sp, dims, None)
    shape = tuple(int(dims[i]) for i in range(nd))
    arr = np.empty(shape, dtype=np.float32)
    lib.H5Dread(did, H5T_NATIVE_FLOAT, 0, 0, 0, arr.ctypes.data)
    lib.H5Sclose(sp)
    lib.H5Dclose(did)
    return arr


def load_nc(path, is_bilayer=False):
    lib = _load_libhdf5()
    fid = lib.H5Fopen(path.encode(), 0, 0)
    d = {
        "lat": _read_f32(lib, fid, "/PRODUCT/latitude")[0],
        "lon": _read_f32(lib, fid, "/PRODUCT/longitude")[0],
        "alh": _read_f32(lib, fid, "/PRODUCT/aerosol_mid_height")[0] / 1000.0,
        "aod": _read_f32(lib, fid, "/PRODUCT/aerosol_optical_thickness")[0],
        "chi2": _read_f32(lib, fid, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/chi_square")[0],
        "dfs": _read_f32(lib, fid, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/degrees_of_freedom")[0],
    }
    if is_bilayer:
        d["cldh"] = _read_f32(lib, fid, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/cloud_mid_height")[0] / 1000.0
        d["cod"] = _read_f32(lib, fid, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/cloud_optical_thickness")[0]
    else:
        d["op_alh"] = _read_f32(lib, fid, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/reference_knmi_alh")[0] / 1000.0
    lib.H5Fclose(fid)
    return d


def main():
    clear_nc = sys.argv[1]
    bl_nc = sys.argv[2]
    out_png = sys.argv[3]

    clr = load_nc(clear_nc, is_bilayer=False)
    bl = load_nc(bl_nc, is_bilayer=True)

    mc = np.isfinite(clr["alh"]) & (clr["alh"] < 1e20)
    mb = np.isfinite(bl["alh"]) & (bl["alh"] < 1e20) & np.isfinite(bl["cldh"]) & (bl["cldh"] < 1e20)
    # High-confidence Aerosol-Above-Cloud detections (AOD >= 0.35, reasonable fit)
    m_aac = mb & (bl["aod"] >= 0.35) & (bl["chi2"] < 400.0)

    # Focus region: North America + North Atlantic Canadian Wildfire Smoke Plume
    na_c = mc & (clr["lat"] >= 22) & (clr["lat"] <= 64) & (clr["lon"] >= -105) & (clr["lon"] <= -45)
    na_b = m_aac & (bl["lat"] >= 22) & (bl["lat"] <= 64) & (bl["lon"] >= -105) & (bl["lon"] <= -45)
    na_all_b = mb & (bl["lat"] >= 22) & (bl["lat"] <= 64) & (bl["lon"] >= -105) & (bl["lon"] <= -45)

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18, 10.5), dpi=150, facecolor="#0d1117")
    gs = gridspec.GridSpec(2, 3, height_ratios=[1.25, 1.0], hspace=0.30, wspace=0.22,
                           left=0.05, right=0.97, top=0.89, bottom=0.07)

    fig.suptitle(
        "TIER 2.4: BI-LAYER AEROSOL-ABOVE-CLOUD DETERMINISTIC RETRIEVAL (S5P ORBIT 39588 · 2025-06-03)",
        fontsize=14.5, fontweight="bold", color="#f0f6fc", y=0.965
    )
    fig.text(
        0.5, 0.928,
        f"Recovering Elevated Canadian Wildfire Smoke Above Low Clouds Discarded by Operational KNMI AER_LH  |  "
        f"Clear: {mc.sum():,} px  +  Cloudy Bi-Layer Recovered: {mb.sum():,} px ({m_aac.sum():,} strong AAC AOD≥0.35)",
        ha="center", fontsize=10.5, color="#8b949e"
    )

    # Panel 1: KNMI Clear-Sky Only (giant cloud holes!)
    ax1 = fig.add_subplot(gs[0, 0], facecolor="#161b22")
    sc1 = ax1.scatter(clr["lon"][na_c], clr["lat"][na_c], c=clr["op_alh"][na_c],
                      s=1.2, cmap="turbo", vmin=0.0, vmax=6.5, rasterized=True)
    ax1.set_xlim(-102, -48); ax1.set_ylim(24, 62)
    ax1.set_title(f"Operational KNMI AER_LH (Clear-Sky Only)\nN={na_c.sum():,} px — Giant Cloud Data Holes", fontsize=10.5, color="#f0f6fc")
    ax1.set_xlabel("Longitude (°E)"); ax1.set_ylabel("Latitude (°N)")
    ax1.grid(alpha=0.18)
    cb1 = fig.colorbar(sc1, ax=ax1, fraction=0.046, pad=0.03)
    cb1.set_label("ALH AMSL (km)", fontsize=8.5)

    # Panel 2: Combined Clear + Bi-Layer Aerosol-Above-Cloud (holes filled!)
    ax2 = fig.add_subplot(gs[0, 1], facecolor="#161b22")
    ax2.scatter(clr["lon"][na_c], clr["lat"][na_c], c=clr["alh"][na_c],
                s=1.2, cmap="turbo", vmin=0.0, vmax=6.5, rasterized=True)
    sc2 = ax2.scatter(bl["lon"][na_b], bl["lat"][na_b], c=bl["alh"][na_b],
                      s=2.2, cmap="turbo", vmin=0.0, vmax=6.5, rasterized=True)
    ax2.set_xlim(-102, -48); ax2.set_ylim(24, 62)
    ax2.set_title(f"DISAMAR-GPU Clear + Bi-Layer AAC\n+{na_b.sum():,} Elevated Smoke-Above-Cloud Pixels Recovered", fontsize=10.5, color="#58a6ff")
    ax2.set_xlabel("Longitude (°E)"); ax2.set_ylabel("Latitude (°N)")
    ax2.grid(alpha=0.18)
    cb2 = fig.colorbar(sc2, ax=ax2, fraction=0.046, pad=0.03)
    cb2.set_label("Aerosol Height AMSL (km)", fontsize=8.5)

    # Panel 3: Underlying Retrieved Cloud-Deck Height (z_cld)
    ax3 = fig.add_subplot(gs[0, 2], facecolor="#161b22")
    sc3 = ax3.scatter(bl["lon"][na_all_b], bl["lat"][na_all_b], c=bl["cldh"][na_all_b],
                      s=2.0, cmap="viridis", vmin=0.0, vmax=5.5, rasterized=True)
    ax3.set_xlim(-102, -48); ax3.set_ylim(24, 62)
    ax3.set_title(f"Co-Retrieved Underlying Cloud Deck Height\nMed z_cld={np.median(bl['cldh'][na_all_b]):.2f} km · Med COD={np.median(bl['cod'][na_all_b]):.1f}", fontsize=10.5, color="#f0f6fc")
    ax3.set_xlabel("Longitude (°E)"); ax3.set_ylabel("Latitude (°N)")
    ax3.grid(alpha=0.18)
    cb3 = fig.colorbar(sc3, ax=ax3, fraction=0.046, pad=0.03)
    cb3.set_label("Cloud Mid-Height AMSL (km)", fontsize=8.5)

    # Panel 4 (bottom left + center): Meridional Vertical Curtain (Lat 25..62N) showing Smoke Layer ABOVE Cloud Deck!
    ax4 = fig.add_subplot(gs[1, 0:2], facecolor="#161b22")
    lat_bins = np.linspace(26, 61, 36)
    bc, za_med, za_p25, za_p75, zc_med, zc_p25, zc_p75 = [], [], [], [], [], [], []
    for i in range(len(lat_bins) - 1):
        sel = na_b & (bl["lat"] >= lat_bins[i]) & (bl["lat"] < lat_bins[i+1])
        if sel.sum() >= 15:
            bc.append(0.5 * (lat_bins[i] + lat_bins[i+1]))
            za_med.append(np.median(bl["alh"][sel]))
            za_p25.append(np.percentile(bl["alh"][sel], 25))
            za_p75.append(np.percentile(bl["alh"][sel], 75))
            zc_med.append(np.median(bl["cldh"][sel]))
            zc_p25.append(np.percentile(bl["cldh"][sel], 25))
            zc_p75.append(np.percentile(bl["cldh"][sel], 75))
    bc = np.array(bc)
    ax4.fill_between(bc, zc_p25, zc_p75, color="#58a6ff", alpha=0.28, label="Underlying Cloud Deck (IQR)")
    ax4.plot(bc, zc_med, color="#58a6ff", lw=2.4, label="Cloud Deck Median Height (z_cld)")
    ax4.fill_between(bc, za_p25, za_p75, color="#ff7b72", alpha=0.30, label="Elevated Wildfire Smoke Plume (IQR)")
    ax4.plot(bc, za_med, color="#ff7b72", lw=2.6, label="Elevated Aerosol Median Height (z_aer)")
    ax4.set_xlim(26, 61); ax4.set_ylim(0, 9.0)
    ax4.set_xlabel("Latitude along Orbit 39588 Swath (°N)")
    ax4.set_ylabel("Altitude AMSL (km)")
    ax4.set_title("Meridional Two-Layer Vertical Structure: Elevated Smoke Layer Separated Above Low Cloud Deck", fontsize=10.5, color="#f0f6fc")
    ax4.legend(loc="upper left", framealpha=0.85, fontsize=9)
    ax4.grid(alpha=0.20)

    # Panel 5 (bottom right): Vertical Separation (z_aer - z_cld) & COD distribution
    ax5 = fig.add_subplot(gs[1, 2], facecolor="#161b22")
    sep = bl["alh"][m_aac] - bl["cldh"][m_aac]
    ax5.hist(sep, bins=np.linspace(0.5, 8.0, 40), color="#ffa657", alpha=0.82, edgecolor="#0d1117", lw=0.5)
    ax5.axvline(np.median(sep), color="#ffffff", ls="--", lw=1.8, label=f"Median Δz = {np.median(sep):.2f} km")
    ax5.set_xlabel("Aerosol–Cloud Vertical Separation (z_aer − z_cld, km)")
    ax5.set_ylabel("Cloudy AAC Pixels")
    ax5.set_title(f"Global Orbit 39588 Bi-Layer Diagnostics\nMed DFS = {np.median(bl['dfs'][m_aac]):.2f} · Med χ² = {np.median(bl['chi2'][m_aac]):.1f}", fontsize=10.5, color="#f0f6fc")
    ax5.legend(loc="upper right", framealpha=0.85, fontsize=9.5)
    ax5.grid(alpha=0.20)

    plt.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
    print(f"[plot_bilayer_aac] Saved: {out_png}")


if __name__ == "__main__":
    main()
