#!/usr/bin/env python3
"""Head-to-head validation of all 4 Bi-Layer AAC retrieval configurations on real
Sentinel-5P Orbit 39588 cloudy pixels (115,527 pixel-matched pixels):
  Config 1: O2-A alone (Band 6)
  Config 2: O2-A + UV AAI gating (post-retrieval filter AAI >= 1.5)
  Config 3: O2-A + O2-B (Band 6 + Band 5)
  Config 4: O2-A + O2-B + UV directly inside Optimal Estimation (Band 6 + Band 5 + Band 3)
"""
import ctypes
import sys
import numpy as np
from scipy.ndimage import uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def _load_h5():
    for cand in ("/home/suzunik/anaconda3/lib/libhdf5.so", "libhdf5.so", "libhdf5.so.310", "libhdf5.so.103"):
        try:
            lib = ctypes.CDLL(cand)
            lib.H5open()
            lib.H5Fopen.restype = ctypes.c_int64
            lib.H5Fopen.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_int64]
            lib.H5Dopen2.restype = ctypes.c_int64
            lib.H5Dopen2.argtypes = [ctypes.c_int64, ctypes.c_char_p, ctypes.c_int64]
            lib.H5Dget_space.restype = ctypes.c_int64
            lib.H5Dget_space.argtypes = [ctypes.c_int64]
            lib.H5Sget_simple_extent_ndims.restype = ctypes.c_int
            lib.H5Sget_simple_extent_ndims.argtypes = [ctypes.c_int64]
            lib.H5Sget_simple_extent_dims.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
            lib.H5Dread.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
            lib.H5Sclose.argtypes = [ctypes.c_int64]
            lib.H5Dclose.argtypes = [ctypes.c_int64]
            lib.H5Fclose.argtypes = [ctypes.c_int64]
            return lib, ctypes.c_int64.in_dll(lib, "H5T_NATIVE_FLOAT_g").value
        except OSError:
            continue
    raise RuntimeError("Could not load libhdf5.so")


def rd_f32(lib, F32, fid, path):
    d = lib.H5Dopen2(fid, path.encode(), 0)
    s = lib.H5Dget_space(d)
    nd = lib.H5Sget_simple_extent_ndims(s)
    dims = (ctypes.c_uint64 * nd)()
    lib.H5Sget_simple_extent_dims(s, dims, None)
    arr = np.empty(tuple(int(dims[i]) for i in range(nd)), dtype=np.float32)
    lib.H5Dread(d, F32, 0, 0, 0, arr.ctypes.data)
    lib.H5Sclose(s)
    lib.H5Dclose(d)
    return arr


def load_bl(lib, F32, path):
    fid = lib.H5Fopen(path.encode(), 0, 0)
    d = {
        "lat": rd_f32(lib, F32, fid, "/PRODUCT/latitude")[0],
        "lon": rd_f32(lib, F32, fid, "/PRODUCT/longitude")[0],
        "za":  rd_f32(lib, F32, fid, "/PRODUCT/aerosol_mid_height")[0] / 1000.0,
        "aod": rd_f32(lib, F32, fid, "/PRODUCT/aerosol_optical_thickness")[0],
        "sig": rd_f32(lib, F32, fid, "/PRODUCT/aerosol_mid_height_precision")[0],
        "zc":  rd_f32(lib, F32, fid, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/cloud_mid_height")[0] / 1000.0,
        "cod": rd_f32(lib, F32, fid, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/cloud_optical_thickness")[0],
        "chi": rd_f32(lib, F32, fid, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/chi_square")[0],
        "dfs": rd_f32(lib, F32, fid, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/degrees_of_freedom")[0],
        "ak":  rd_f32(lib, F32, fid, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/averaging_kernel_alh")[0],
        "ssa": rd_f32(lib, F32, fid, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/aerosol_single_scattering_albedo")[0],
    }
    lib.H5Fclose(fid)
    return d


def main():
    if len(sys.argv) < 8:
        print("Usage: validate_4config_real.py <clear_o2a.nc> <c1_o2a.nc> <c3_o2ab.nc> <c4_uv.nc> <L2__CLOUD.nc> <L2__AER_AI.nc> <out.png>")
        sys.exit(1)

    clr_p, c1_p, c3_p, c4_p, cld_p, aai_p, out_png = sys.argv[1:8]
    lib, F32 = _load_h5()

    f0 = lib.H5Fopen(clr_p.encode(), 0, 0)
    clr_za  = rd_f32(lib, F32, f0, "/PRODUCT/aerosol_mid_height")[0] / 1000.0
    clr_aod = rd_f32(lib, F32, f0, "/PRODUCT/aerosol_optical_thickness")[0]
    lib.H5Fclose(f0)

    c1 = load_bl(lib, F32, c1_p)
    c3 = load_bl(lib, F32, c3_p)
    c4 = load_bl(lib, F32, c4_p)

    # Collocate 450-col L2__CLOUD & L2__AER_AI to 448-col Band-6 NIR (offset = 2)
    fc = lib.H5Fopen(cld_p.encode(), 0, 0)
    c_cth = rd_f32(lib, F32, fc, "/PRODUCT/cloud_top_height")[0, :, 2:450] / 1000.0
    c_crb = rd_f32(lib, F32, fc, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/cloud_height_crb")[0, :, 2:450] / 1000.0
    c_cf  = rd_f32(lib, F32, fc, "/PRODUCT/cloud_fraction")[0, :, 2:450]
    lib.H5Fclose(fc)

    fa = lib.H5Fopen(aai_p.encode(), 0, 0)
    aai = rd_f32(lib, F32, fa, "/PRODUCT/aerosol_index_354_388")[0, :, 2:450]
    lib.H5Fclose(fa)

    # Exact pixel-matched common valid mask across all 4 configs!
    m_all = (
        np.isfinite(c1["za"]) & (c1["za"] < 1e20) &
        np.isfinite(c3["za"]) & (c3["za"] < 1e20) &
        np.isfinite(c4["za"]) & (c4["za"] < 1e20) &
        np.isfinite(aai) & (np.abs(aai) < 50)
    )
    lat, lon = c1["lat"], c1["lon"]
    mc_clean = m_all & (aai <= 0.0)
    mc_so    = m_all & (lat < -30) & (aai <= 0.0)
    mc_so_ov = mc_so & np.isfinite(c_cf) & (c_cf >= 0.8)
    mc_smoke = m_all & (aai >= 2.5)
    mc_thick = m_all & np.isfinite(c_cth) & (c_cth < 1e20) & (c_cth >= 0) & (c_cf >= 0.8)

    # Clear-sky <-> cloud-edge neighborhood (5x5 pixels ~ 25 km)
    clr_ok = np.isfinite(clr_za) & (clr_za < 1e20) & (clr_aod >= 0.35)
    cnt = uniform_filter(clr_ok.astype(np.float64), size=5, mode="constant") * 25.0
    adj_clr = np.where(cnt >= 3, uniform_filter(np.where(clr_ok, clr_za, 0.0), size=5, mode="constant") * 25.0 / np.maximum(cnt, 1), np.nan)
    na = (lat >= 25) & (lat <= 65) & (lon >= -120) & (lon <= -50)
    m_edge_smoke = m_all & na & (aai >= 1.5) & np.isfinite(adj_clr)

    print(f"=== REAL ORBIT 39588 4-CONFIG HEAD-TO-HEAD (Pixel-matched N={m_all.sum():,}) ===")
    print(f"Clean (AAI<=0): {mc_clean.sum():,} | S.Ocean clean: {mc_so.sum():,} (overcast {mc_so_ov.sum():,}) | Heavy smoke (AAI>=2.5): {mc_smoke.sum():,} | NA smoke edges: {m_edge_smoke.sum():,}")

    configs = [
        ("C1: O2-A alone",         c1, False),
        ("C2: O2-A + AAI>=1.5",    c1, True),
        ("C3: O2-A + O2-B",        c3, False),
        ("C4: O2-A+O2-B+UV-in-OE", c4, False),
    ]

    stats = []
    for name, d, gate_aai in configs:
        det_clean = (d["aod"][mc_clean] >= 0.5) & (~gate_aai)
        det_so    = (d["aod"][mc_so] >= 0.5) & (~gate_aai)
        det_so_ov = (d["aod"][mc_so_ov] >= 0.5) & (~gate_aai)
        det_smoke = (d["aod"][mc_smoke] >= 0.5) # AAI>=2.5 always passes AAI>=1.5!
        fp_clean  = det_clean.mean() * 100.0
        fp_so     = det_so.mean() * 100.0
        fp_so_ov  = det_so_ov.mean() * 100.0
        tp_smoke  = det_smoke.mean() * 100.0
        med_aod_c = np.median(d["aod"][mc_clean]) if not gate_aai else 0.0
        med_aod_s = np.median(d["aod"][mc_smoke])
        mt = mc_thick & (d["chi"] < 400)
        r_cth = np.corrcoef(d["zc"][mt], c_cth[mt])[0, 1]
        mad_cth = np.median(np.abs(d["zc"][mt] - c_cth[mt]))
        crb_ok = mt & np.isfinite(c_crb) & (c_crb < 1e20) & (c_crb >= 0)
        r_crb = np.corrcoef(d["zc"][crb_ok], c_crb[crb_ok])[0, 1]
        me = m_edge_smoke & (d["zc"] < 3.5)
        r_ed = np.corrcoef(d["za"][me], adj_clr[me])[0, 1]
        mad_ed = np.median(np.abs(d["za"][me] - adj_clr[me]))
        bias_ed = np.median(d["za"][me] - adj_clr[me])
        stats.append(dict(
            name=name, fp_clean=fp_clean, fp_so=fp_so, fp_so_ov=fp_so_ov, tp_smoke=tp_smoke,
            med_aod_c=med_aod_c, med_aod_s=med_aod_s, r_cth=r_cth, r_crb=r_crb, mad_cth=mad_cth,
            r_ed=r_ed, mad_ed=mad_ed, bias_ed=bias_ed, n_thick=mt.sum(), n_edge=me.sum()
        ))
        print(f"  {name:<24} | Clean FP={fp_clean:5.1f}% (med AOD={med_aod_c:.3f}) | S.Ocean FP={fp_so:5.1f}% (ov {fp_so_ov:5.1f}%) | Smoke TP={tp_smoke:5.1f}% (med AOD={med_aod_s:.2f}) | z_cld CTH r={r_cth:.3f} (CRB {r_crb:.3f}, med|d|={mad_cth:.2f} km) | NA edge r={r_ed:.3f} (med|d|={mad_ed:.2f}, bias={bias_ed:+.2f})")

    # Render clean 4-panel figure
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(16.5, 11.0), dpi=150, facecolor="#0d1117")
    gs = gridspec.GridSpec(2, 2, wspace=0.25, hspace=0.33, left=0.065, right=0.965, top=0.88, bottom=0.08)
    fig.suptitle(
        f"Real Sentinel-5P Orbit 39588: 4-Configuration Bi-Layer AAC Comparison ({m_all.sum():,} Pixel-Matched Cloudy Pixels)",
        fontsize=13.2, fontweight="bold", color="#f0f6fc", y=0.96
    )
    fig.text(
        0.5, 0.918,
        "11.1 GB Real TROPOMI L1B (Band 6 O2-A + Band 5 O2-B + Band 3 UV 354–388 nm)  |  Validated vs ESA L2__CLOUD, UV L2__AER_AI & Plume Edges",
        ha="center", fontsize=10.0, color="#8b949e"
    )

    # Panel A: Clean-Cloud False-Positive Collapse (All Clean vs S. Ocean Overcast vs Smoke Detection)
    ax1 = fig.add_subplot(gs[0, 0], facecolor="#161b22")
    x = np.arange(4)
    w = 0.26
    ax1.bar(x - w, [s["fp_clean"] for s in stats], w, color="#f78166", label="All clean clouds FP (AAI≤0)")
    ax1.bar(x,     [s["fp_so_ov"] for s in stats], w, color="#ff7b72", alpha=0.85, label="S. Ocean overcast FP (lat<-30, cf≥0.8)")
    ax1.bar(x + w, [s["tp_smoke"] for s in stats], w, color="#3fb950", label="Heavy smoke detection (AAI≥2.5)")
    for i, s in enumerate(stats):
        ax1.text(i - w, s["fp_clean"] + 1.5, f"{s['fp_clean']:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#f78166")
        ax1.text(i,     s["fp_so_ov"] + 1.5, f"{s['fp_so_ov']:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#ff7b72")
        ax1.text(i + w, s["tp_smoke"] + 1.5, f"{s['tp_smoke']:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#3fb950")
    ax1.set_xticks(x)
    ax1.set_xticklabels(["C1\nO2-A alone", "C2\nO2-A + AAI", "C3\nO2-A + O2-B", "C4\nO2-A+B+UV\n(in OE)"], fontsize=8.8)
    ax1.set_ylim(0, 102)
    ax1.set_ylabel("Pixels with Retrieved AOD ≥ 0.5 (%)")
    ax1.set_title("A. Clean-Cloud False Positives vs Smoke-Above-Cloud Sensitivity", fontsize=11)
    ax1.legend(loc="upper right", fontsize=8.0, framealpha=0.9)
    ax1.grid(axis="y", alpha=0.2)

    # Panel B: Retrieved AOD Distributions on Clean Clouds vs Smoke (C1 vs C3 vs C4)
    ax2 = fig.add_subplot(gs[0, 1], facecolor="#161b22")
    bins = np.linspace(0, 2.2, 45)
    ax2.hist(np.clip(c1["aod"][mc_clean], 0, 2.2), bins=bins, density=True, histtype="step", lw=2.0, color="#f78166",
             label=f"C1 O2-A clean clouds (med={np.median(c1['aod'][mc_clean]):.3f})")
    ax2.hist(np.clip(c3["aod"][mc_clean], 0, 2.2), bins=bins, density=True, histtype="step", lw=2.0, color="#d29922",
             label=f"C3 O2-A+B clean clouds (med={np.median(c3['aod'][mc_clean]):.3f})")
    ax2.hist(np.clip(c4["aod"][mc_clean], 0, 2.2), bins=bins, density=True, alpha=0.45, color="#58a6ff",
             label=f"C4 UV-in-OE clean clouds (med={np.median(c4['aod'][mc_clean]):.3f})")
    ax2.hist(np.clip(c4["aod"][mc_smoke], 0, 2.2), bins=bins, density=True, histtype="step", lw=2.4, color="#3fb950",
             label=f"C4 UV-in-OE heavy smoke (med={np.median(c4['aod'][mc_smoke]):.2f})")
    ax2.axvline(0.5, color="#8b949e", ls="--", lw=1.2)
    ax2.set_xlim(0, 2.2)
    ax2.set_xlabel("Retrieved Above-Cloud AOD (760 nm)")
    ax2.set_ylabel("Normalized Density")
    ax2.set_title("B. Physical Suppression of Clean-Cloud AOD by UV-in-OE", fontsize=11)
    ax2.legend(loc="upper right", fontsize=8.2, framealpha=0.9)
    ax2.grid(alpha=0.2)

    # Panel C: Lower-Layer Cloud Height vs ESA L2__CLOUD (Config 4 vs Config 1)
    ax3 = fig.add_subplot(gs[1, 0], facecolor="#161b22")
    mt4 = mc_thick & (c4["chi"] < 400)
    ax3.hexbin(np.clip(c_cth[mt4], 0, 10.5), np.clip(c4["zc"][mt4], 0, 10.5), gridsize=55, bins="log", cmap="viridis", mincnt=3)
    ax3.plot([0, 10.5], [0, 10.5], "--", color="#8b949e", lw=1.2)
    ax3.text(
        0.04, 0.67,
        f"Thick clouds vs ESA ROCINN CTH (cf≥0.8)\n"
        f"• C1 (O2-A):      r={stats[0]['r_cth']:.3f}, med|Δ|={stats[0]['mad_cth']:.2f} km\n"
        f"• C3 (O2-A+O2-B): r={stats[2]['r_cth']:.3f}, med|Δ|={stats[2]['mad_cth']:.2f} km\n"
        f"• C4 (UV-in-OE):  r={stats[3]['r_cth']:.3f}, med|Δ|={stats[3]['mad_cth']:.2f} km\n"
        f"  (CRB r={stats[3]['r_crb']:.3f}, N={stats[3]['n_thick']:,})",
        transform=ax3.transAxes, fontsize=8.4, color="#e6edf3",
        bbox=dict(boxstyle="round,pad=0.4", fc="#0d1117", ec="#30363d", alpha=0.92)
    )
    ax3.set_xlim(0, 10.5); ax3.set_ylim(0, 10.5)
    ax3.set_xlabel("ESA L2__CLOUD ROCINN Cloud Top Height (km)")
    ax3.set_ylabel("Config 4 (UV-in-OE) Retrieved Cloud Height z_cld (km)")
    ax3.set_title("C. Cloud Height Tightening Once UV Prevents AOD/COD Aliasing", fontsize=11)
    ax3.grid(alpha=0.2)

    # Panel D: North America Smoke Plume Clear-to-Cloudy Continuity (C1 vs C3 vs C4)
    ax4 = fig.add_subplot(gs[1, 1], facecolor="#161b22")
    me4 = m_edge_smoke & (c4["zc"] < 3.5)
    me1 = m_edge_smoke & (c1["zc"] < 3.5)
    ax4.plot([0, 9], [0, 9], "--", color="#8b949e", lw=1.2)
    ax4.scatter(adj_clr[me1], c1["za"][me1], s=10, color="#f78166", alpha=0.25,
                label=f"C1 O2-A (r={stats[0]['r_ed']:.3f}, med|Δ|={stats[0]['mad_ed']:.2f} km)", rasterized=True)
    ax4.scatter(adj_clr[me4], c4["za"][me4], s=12, color="#3fb950", alpha=0.45,
                label=f"C4 UV-in-OE (r={stats[3]['r_ed']:.3f}, med|Δ|={stats[3]['mad_ed']:.2f} km)", rasterized=True)
    ax4.set_xlim(0, 9); ax4.set_ylim(0, 9)
    ax4.set_xlabel("Adjacent Clear-Sky GPU ALH (5×5 neighborhood, km AMSL)")
    ax4.set_ylabel("Cloudy Bi-Layer Retrieved z_aer (km AMSL)")
    ax4.set_title(f"D. North America Smoke Plume Edge Continuity (AAI≥1.5, N={me4.sum():,})", fontsize=11)
    ax4.legend(loc="upper left", fontsize=8.4, framealpha=0.9, markerscale=1.8)
    ax4.grid(alpha=0.2)

    plt.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
    print(f"[validate_4config_real] Saved -> {out_png}")


if __name__ == "__main__":
    main()
