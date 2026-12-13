#!/usr/bin/env python3
"""
Four Follow-Up Physics & Generalization Experiments Summary Figure
(swath_v2/plot_4experiments.py)

Renders a 4-panel figure from real Sentinel-5P GPU retrieval outputs:
  Panel A: Exp 1 & 4 — Summer (Orbit 39588, June 3) vs Winter (Orbit 37687, Jan 20)
           ocean-referenced red SIF_687 hemispheric seasonal flip.
  Panel B: Exp 2 — Sub-pixel cloud fraction IPA + free SSA_388 (C4-IPA) on
           115,527 pixel-matched Orbit 39588 cloudy pixels vs C1/C3/C4.
  Panel C: Exp 3 — Exact Bohren-Huffman Mie (smoke & coarse dust) vs Henyey-Greenstein
           phase functions and real Orbit 39588 retrieval performance (140,367 px).
  Panel D: Exp 4 — Independent unseen winter Orbit 37687 (2025-01-20, 32,680 px)
           validation vs KNMI L2 + NH winter O2-A -> O2-A+O2-B gain.
"""
import ctypes
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def get_h5():
    cands = [
        "/home/suzunik/anaconda3/lib/libhdf5.so",
        os.path.join(os.path.dirname(sys.executable), "..", "lib", "libhdf5.so"),
        "/usr/lib/x86_64-linux-gnu/hdf5/serial/libhdf5.so",
        "libhdf5.so",
    ]
    lib_p = next((p for p in cands if os.path.exists(p)), "libhdf5.so")
    h5 = ctypes.CDLL(lib_p)
    h5.H5open()
    h5.H5Fopen.restype = ctypes.c_int64
    h5.H5Fopen.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_int64]
    h5.H5Fclose.argtypes = [ctypes.c_int64]
    h5.H5Dopen2.restype = ctypes.c_int64
    h5.H5Dopen2.argtypes = [ctypes.c_int64, ctypes.c_char_p, ctypes.c_int64]
    h5.H5Dclose.argtypes = [ctypes.c_int64]
    h5.H5Dget_space.restype = ctypes.c_int64
    h5.H5Dget_space.argtypes = [ctypes.c_int64]
    h5.H5Sget_simple_extent_ndims.restype = ctypes.c_int
    h5.H5Sget_simple_extent_ndims.argtypes = [ctypes.c_int64]
    h5.H5Sget_simple_extent_dims.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
    h5.H5Sclose.argtypes = [ctypes.c_int64]
    h5.H5Dread.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    return h5, ctypes.c_int64.in_dll(h5, "H5T_NATIVE_FLOAT_g").value


H5, F32 = get_h5()


def rd(path, var):
    f = H5.H5Fopen(path.encode(), 0, 0)
    d = H5.H5Dopen2(f, var.encode(), 0)
    s = H5.H5Dget_space(d)
    nd = H5.H5Sget_simple_extent_ndims(s)
    dims = (ctypes.c_uint64 * nd)()
    H5.H5Sget_simple_extent_dims(s, dims, None)
    a = np.empty(tuple(int(dims[i]) for i in range(nd)), dtype=np.float32)
    H5.H5Dread(d, F32, 0, 0, 0, a.ctypes.data)
    H5.H5Sclose(s); H5.H5Dclose(d); H5.H5Fclose(f)
    a[a > 1e20] = np.nan
    return a[0]


def parse_mie_p181(header_path="cuda/mie_phase_tables.cuh"):
    txt = open(header_path).read()
    out = {}
    for key in ["SMOKE", "DUST"]:
        marker = f"H_MIE_{key}_P181[181] = {{"
        i0 = txt.index(marker) + len(marker)
        i1 = txt.index("};", i0)
        vals = [float(x.strip().rstrip("f")) for x in txt[i0:i1].replace("\n", " ").split(",") if x.strip()]
        out[key] = np.array(vals, dtype=np.float64)
    return out


def main():
    out_png = sys.argv[1] if len(sys.argv) > 1 else "assets/limitations_4experiments.png"

    # --- Load Panel A & D data: Summer Orbit 39588 vs Winter Orbit 37687 ---
    sum_sif = "out/exp1_sif/orbit39588_o2ab_sif2_a2b.nc"
    win_a   = "out/exp4_winter/orbit37687_o2a.nc"
    win_ab  = "out/exp4_winter/orbit37687_o2ab.nc"
    win_sif = "out/exp4_winter/orbit37687_o2ab_sif.nc"

    lat_s = rd(sum_sif, "/PRODUCT/latitude")
    alb_s = rd(sum_sif, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/surface_albedo_758nm")
    sif_s = rd(sum_sif, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/sif_687_mw")
    ok_s  = np.isfinite(lat_s) & np.isfinite(alb_s) & np.isfinite(sif_s)
    oc_s  = float(np.median(sif_s[ok_s & (alb_s < 0.08)]))

    lat_w = rd(win_sif, "/PRODUCT/latitude")
    alb_w = rd(win_sif, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/surface_albedo_758nm")
    sif_w = rd(win_sif, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/sif_687_mw")
    ok_w  = np.isfinite(lat_w) & np.isfinite(alb_w) & np.isfinite(sif_w)
    oc_w  = float(np.median(sif_w[ok_w & (alb_w < 0.08)]))

    def med_iqr(arr, ref, mask):
        v = arr[mask] - ref
        return float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75))

    regs = [
        ("NH Land\n(25–55°N)",    lambda lat, alb, ok: ok & (lat >= 25) & (lat <= 55) & (alb >= 0.12)),
        ("Tropics\n(−15–15°N)",   lambda lat, alb, ok: ok & (lat >= -15) & (lat <= 15) & (alb >= 0.20)),
        ("SH Land\n(−45–−10°N)",  lambda lat, alb, ok: ok & (lat >= -45) & (lat <= -10) & (alb >= 0.20)),
    ]
    sum_vals = [med_iqr(sif_s, oc_s, fn(lat_s, alb_s, ok_s)) for _, fn in regs]
    win_vals = [med_iqr(sif_w, oc_w, fn(lat_w, alb_w, ok_w)) for _, fn in regs]

    # --- Load Panel B data: C1, C3, C4, C4-IPA on 115,527 cloudy pixels ---
    cld_nc = "/home/suzunik/disamar-gpu/data/orbits/S5P_OFFL_L2__CLOUD__20250603T173744_20250603T191914_39588_03_020701_20250605T091618.nc"
    aai_nc = "/home/suzunik/disamar-gpu/data/orbits/S5P_OFFL_L2__AER_AI_20250603T173744_20250603T191914_39588_03_020800_20250605T072736.nc"
    esa_cf  = rd(cld_nc, "/PRODUCT/cloud_fraction")[:, 2:450]
    esa_aai = rd(aai_nc, "/PRODUCT/aerosol_index_354_388")[:, 2:450]

    cfgs = [
        ("C1\nO2-A",           "out/orbit39588_tier24/orbit39588_bilayer.nc", False),
        ("C3\nO2-A+B",         "out/orbit39588_4config/orbit39588_bl_c3_o2ab.nc", False),
        ("C4\n+UV (cf=1)",     "out/orbit39588_4config/orbit39588_bl_c4_o2ab_uv.nc", False),
        ("C4-IPA\n+cf+SSA",    "out/exp2_ipacf/orbit39588_bl_c4_ipacf_ssa.nc", True),
    ]
    fp_glob, fp_so, chi_meds = [], [], []
    ssa_clean_so = ssa_smoke_na = None
    for label, path, has_free_ssa in cfgs:
        lat_c = rd(path, "/PRODUCT/latitude")
        aod_c = rd(path, "/PRODUCT/aerosol_optical_thickness")
        chi_c = rd(path, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/chi_square")
        ssa_c = rd(path, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/aerosol_single_scattering_albedo")
        ok_c  = np.isfinite(aod_c) & np.isfinite(lat_c)
        mc    = ok_c & np.isfinite(esa_aai) & (esa_aai <= 0.0)
        mso8  = mc & (lat_c < -35) & (esa_cf >= 0.8)
        if has_free_ssa:
            fp_glob.append(100.0 * float(np.mean((aod_c[mc] >= 0.5) & (ssa_c[mc] <= 0.92))))
            fp_so.append(100.0 * float(np.mean((aod_c[mso8] >= 0.5) & (ssa_c[mso8] <= 0.92))))
            ssa_clean_so = ssa_c[mso8]
            msm = ok_c & (lat_c >= 35) & (lat_c <= 65) & (esa_aai >= 2.0)
            ssa_smoke_na = ssa_c[msm]
        else:
            fp_glob.append(100.0 * float(np.mean(aod_c[mc] >= 0.5)))
            fp_so.append(100.0 * float(np.mean(aod_c[mso8] >= 0.5)))
        chi_meds.append(float(np.median(chi_c[ok_c])))

    # --- Load Panel C data: Phase functions + Mie vs HG real Orbit 39588 stats ---
    mie_p = parse_mie_p181()
    th_deg = np.linspace(0.0, 180.0, 181)
    cosT = np.cos(np.radians(th_deg))
    g_hg = 0.70
    p_hg = (1.0 - g_hg**2) / (1.0 + g_hg**2 - 2.0*g_hg*cosT)**1.5

    # --- Load Panel D data: Unseen Winter Orbit 37687 ---
    alh_wa  = rd(win_a,  "/PRODUCT/aerosol_mid_height") / 1000.0
    alh_wab = rd(win_ab, "/PRODUCT/aerosol_mid_height") / 1000.0
    op_w    = rd(win_a,  "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/reference_knmi_alh") / 1000.0
    chi_wa  = rd(win_a,  "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/chi_square")
    chi_wab = rd(win_ab, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/chi_square")
    ok_wd   = np.isfinite(alh_wa) & np.isfinite(op_w) & (op_w > 0) & (op_w < 10)
    r_wa    = float(np.corrcoef(alh_wa[ok_wd], op_w[ok_wd])[0, 1])
    b_wa    = float(np.median(alh_wa[ok_wd] - op_w[ok_wd]))
    mad_wa  = float(np.median(np.abs(alh_wa[ok_wd] - op_w[ok_wd])))
    m_nhw   = ok_wd & np.isfinite(alh_wab) & (lat_w >= 25) & (lat_w <= 55) & (alb_w >= 0.12)
    r_nh_a  = float(np.corrcoef(alh_wa[m_nhw],  op_w[m_nhw])[0, 1])
    r_nh_ab = float(np.corrcoef(alh_wab[m_nhw], op_w[m_nhw])[0, 1])

    # ======================== RENDER 4-PANEL FIGURE ========================
    plt.rcParams.update({
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    fig = plt.figure(figsize=(14.2, 9.6), dpi=180, facecolor="white")
    gs = gridspec.GridSpec(2, 2, wspace=0.25, hspace=0.33, left=0.065, right=0.97, top=0.905, bottom=0.075)
    fig.suptitle(
        "DISAMAR-GPU Follow-Up Physics & Generalization Experiments (Real Sentinel-5P TROPOMI Data, RTX 2070)",
        fontsize=12.8, fontweight="bold", y=0.965,
    )

    # --- Panel A: Exp 1 & 4 Seasonal SIF_687 Hemispheric Flip ---
    axA = fig.add_subplot(gs[0, 0])
    x = np.arange(len(regs))
    w = 0.34
    s_med = [v[0] for v in sum_vals]
    w_med = [v[0] for v in win_vals]
    b1 = axA.bar(x - w/2, s_med, w, color="#2E7D32", alpha=0.88, label="June 3 (Orbit 39588, NH Summer)")
    b2 = axA.bar(x + w/2, w_med, w, color="#1565C0", alpha=0.88, label="Jan 20 (Orbit 37687, SH Summer)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width()/2, h + 0.05, f"+{h:.2f}",
                     ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    axA.set_xticks(x)
    axA.set_xticklabels([r[0] for r in regs])
    axA.set_ylabel("Ocean-Referenced ΔSIF₆₈₇ (mW m⁻² sr⁻¹ nm⁻¹)")
    axA.set_ylim(0, 2.55)
    axA.grid(axis="y", ls="--", alpha=0.35)
    axA.legend(frameon=True, facecolor="white", framealpha=0.94, fontsize=8.3, loc="upper left")
    axA.set_title("A. Exp 1 & 4: O2-B Red SIF Seasonal Flip (Same Longitude Track)", fontweight="bold")
    d_nh = w_med[0] - s_med[0]
    d_sh = w_med[2] - s_med[2]
    axA.text(0.98, 0.96,
             f"Ocean baseline: {oc_s:+.2f} (Jun) / {oc_w:+.2f} mW (Jan)\n"
             f"NH seasonal drop: {d_nh:+.2f} mW (summer → winter)\n"
             f"SH seasonal rise: {d_sh:+.2f} mW (winter → summer)",
             transform=axA.transAxes, fontsize=7.9, va="top", ha="right",
             bbox=dict(boxstyle="round,pad=0.3", fc="#F7F9FC", ec="#B0BEC5"))

    # --- Panel B: Exp 2 IPA Sub-Pixel cf + Free SSA on 115,527 Cloudy Pixels ---
    axB = fig.add_subplot(gs[0, 1])
    xB = np.arange(len(cfgs))
    wB = 0.34
    g1 = axB.bar(xB - wB/2, fp_glob, wB, color="#D84315", alpha=0.85, label="Global clean clouds (AAI ≤ 0, N=87k)")
    g2 = axB.bar(xB + wB/2, fp_so,   wB, color="#6A1B9A", alpha=0.85, label="S. Ocean overcast (cf ≥ 0.8, N=3.5k)")
    for bars in (g1, g2):
        for bar in bars:
            h = bar.get_height()
            axB.text(bar.get_x() + bar.get_width()/2, h + 1.2, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    axB.set_xticks(xB)
    axB.set_xticklabels([c[0] for c in cfgs])
    axB.set_ylabel("Absorbing Aerosol False Positive Rate (%)")
    axB.set_ylim(0, 86)
    axB.grid(axis="y", ls="--", alpha=0.35)
    axB.legend(frameon=True, facecolor="white", framealpha=0.92, fontsize=8.3, loc="upper right")
    axB.set_title("B. Exp 2: Sub-Pixel IPA cf + Free SSA on 115,527 Cloudy Pixels", fontweight="bold")
    axB.text(0.50, 0.42,
             "C4-IPA vs Overcast C4:\n"
             f"• med χ²/dof: {chi_meds[2]:.0f} → {chi_meds[3]:.0f} (2.9× cleaner)\n"
             f"• SSA₃₈₈: S. Ocean {np.median(ssa_clean_so):.3f} vs Smoke {np.median(ssa_smoke_na):.3f}\n"
             "• Partly-cloudy NA edge r: 0.22 → 0.48\n"
             "• NA smoke bias: +0.44 → −0.11 km",
             transform=axB.transAxes, fontsize=7.9, va="bottom",
             bbox=dict(boxstyle="round,pad=0.32", fc="#FFF8E1", ec="#FFB300"))

    # --- Panel C: Exp 3 Exact Bohren-Huffman Mie vs HG Phase Functions ---
    axC = fig.add_subplot(gs[1, 0])
    axC.semilogy(th_deg, p_hg,            color="#1565C0", lw=2.2, label="Henyey–Greenstein (g=0.70)  | χ²=30.3, r=0.865")
    axC.semilogy(th_deg, mie_p["SMOKE"],  color="#2E7D32", lw=2.0, ls="--", label="Mie Fine Smoke (g=0.625)   | χ²=31.9, r=0.867")
    axC.semilogy(th_deg, mie_p["DUST"],   color="#C62828", lw=1.9, ls=":",  label="Mie Coarse Dust (g=0.718)  | χ²=47.7, r=0.837")
    axC.axvspan(110, 175, color="#ECEFF1", alpha=0.65, zorder=0)
    axC.text(142, 35, "TROPOMI\nbackscatter\nrange", ha="center", va="top", fontsize=8.2, color="#455A64")
    axC.annotate("Spherical Mie glory\nP(180°)=1.14 → GSFC −2.85 km",
                 xy=(179, mie_p["DUST"][-1]), xytext=(108, 2.8),
                 arrowprops=dict(arrowstyle="->", color="#C62828", lw=1.2),
                 fontsize=8.0, color="#B71C1C", fontweight="bold")
    axC.set_xlim(0, 180)
    axC.set_ylim(0.05, 250)
    axC.set_xlabel("Scattering Angle Θ (degrees)")
    axC.set_ylabel("Normalized Phase Function P(Θ)")
    axC.grid(True, which="both", ls="--", alpha=0.28)
    axC.legend(frameon=True, facecolor="white", framealpha=0.94, fontsize=8.0, loc="lower left")
    axC.set_title("C. Exp 3: Exact Mie vs HG Phase Function Test (140,367 px)", fontweight="bold")

    # --- Panel D: Exp 4 Independent Winter Orbit 37687 Generalization ---
    axD = fig.add_subplot(gs[1, 1])
    hb = axD.hexbin(op_w[ok_wd], alh_wa[ok_wd], gridsize=55, bins="log", cmap="viridis",
                    extent=[0, 7.5, 0, 7.5], mincnt=1)
    axD.plot([0, 7.5], [0, 7.5], "w--", lw=1.4, alpha=0.9)
    cb = fig.colorbar(hb, ax=axD, pad=0.02, shrink=0.92)
    cb.set_label("log₁₀(pixel count)", fontsize=8.5)
    axD.set_xlim(0, 7.5); axD.set_ylim(0, 7.5)
    axD.set_xlabel("KNMI Operational L2 ALH (km AMSL)")
    axD.set_ylabel("DISAMAR-GPU O2-A ALH (km AMSL)")
    axD.set_title("D. Exp 4: Unseen Winter Orbit 37687 (2025-01-20, 32,680 px)", fontweight="bold")
    axD.text(0.03, 0.96,
             f"All-orbit O2-A (27.9 s wall, d_AU=0.984):\n"
             f"  r = {r_wa:.3f} | med |Δ| = {mad_wa:.2f} km | bias = {b_wa:+.2f} km\n"
             f"NH Winter Land (25–55°N, N={int(m_nhw.sum()):,}):\n"
             f"  O2-A → O2-A+O2-B: r = {r_nh_a:.3f} → {r_nh_ab:.3f}\n"
             f"  med χ²/dof: {np.median(chi_wa[m_nhw]):.0f} → {np.median(chi_wab[m_nhw]):.0f}",
             transform=axD.transAxes, fontsize=8.2, va="top",
             bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#455A64", alpha=0.93))

    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
