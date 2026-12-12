#!/usr/bin/env python3
"""Analyze and render the 6-regime GPU Synthetic Identifiability Sweep (OSSE)
across all 4 retrieval configurations (C1: O2-A, C2: O2-A+AAI, C3: O2-A+O2-B,
C4: O2-A+O2-B+UV-in-OE, plus C4-free-SSA)."""
import struct
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

REGIME_NAMES = [
    "0. Single water cloud",
    "1. Water cloud + cirrus",
    "2. Water cloud + smoke",
    "3. Water cloud + dust",
    "4. Water cloud + nonabs. aer.",
    "5. Cloud + cirrus + smoke",
]
REGIME_SHORT = [
    "Water\ncloud",
    "Cloud +\ncirrus",
    "Cloud +\nsmoke",
    "Cloud +\ndust",
    "Cloud +\nnonabs.",
    "Cloud+cir.\n+smoke",
]


def main():
    if len(sys.argv) < 3:
        print("Usage: plot_osse_identifiability.py <osse_sweep.bin> <out.png>")
        sys.exit(1)
    bin_p, out_png = sys.argv[1], sys.argv[2]

    with open(bin_p, "rb") as f:
        magic, ver, n_tot, n_floats = struct.unpack("<4I", f.read(16))
        assert magic == 0x4553534F, f"Bad magic {hex(magic)}"
        data = np.frombuffer(f.read(n_tot * n_floats * 4), dtype=np.float32).reshape(n_tot, n_floats)

    # Unpack 14 truth fields
    reg     = data[:, 0].astype(np.int32)
    sza     = data[:, 1]
    z_cld   = data[:, 4]
    cod     = data[:, 5]
    z_aer   = data[:, 6]
    aod_t   = data[:, 7]
    ssa_388 = data[:, 9]
    z_cir   = data[:, 11]
    tau_cir = data[:, 12]
    aai     = data[:, 13]

    # 4 GPU configs stored at offsets 14 + cid*9:
    # cid 0 = C1 (O2-A), cid 1 = C3 (O2-A+O2-B), cid 2 = C4 (O2-A+O2-B+UV fixed SSA), cid 3 = C4f (UV free SSA)
    def get_cfg(cid):
        b = 14 + cid * 9
        return {
            "za":  data[:, b + 0],
            "aod": data[:, b + 1],
            "zc":  data[:, b + 2],
            "cod": data[:, b + 3],
            "ssa": data[:, b + 4],
            "chi": data[:, b + 5],
            "sig": data[:, b + 6],
            "ak":  data[:, b + 7],
            "dfs": data[:, b + 8],
        }

    c1, c3, c4, c4f = get_cfg(0), get_cfg(1), get_cfg(2), get_cfg(3)

    # Detection rule: elevated aerosol detected if retrieved AOD >= 0.35 (and for C2, AAI >= 1.5!)
    DET_AOD = 0.35
    AAI_THR = 1.5

    cfgs = [
        ("C1: O2-A",           c1["aod"] >= DET_AOD,                      c1),
        ("C2: O2-A + AAI",     (c1["aod"] >= DET_AOD) & (aai >= AAI_THR), c1),
        ("C3: O2-A + O2-B",    c3["aod"] >= DET_AOD,                      c3),
        ("C4: O2-A+B+UV(OE)",  c4["aod"] >= DET_AOD,                      c4),
        ("C4f: UV-OE freeSSA", (c4f["aod"] >= DET_AOD) & (c4f["ssa"] < 0.94), c4f),
    ]

    print(f"=== 6-REGIME GPU SYNTHETIC IDENTIFIABILITY SWEEP (N={n_tot:,} atmospheres = {n_tot*4:,} GPU retrievals) ===")
    det_mat = np.zeros((6, len(cfgs)))
    za_err_mat = np.full((6, len(cfgs)), np.nan)
    zc_err_mat = np.zeros((6, len(cfgs)))

    hdr = f"{'Regime':<30} | {'med AAI':>7} | " + " | ".join(f"{nm:>18}" for nm, _, _ in cfgs)
    print(hdr)
    print("-" * len(hdr))
    for r in range(6):
        m = (reg == r)
        row_s = f"{REGIME_NAMES[r]:<30} | {np.median(aai[m]):+7.2f} | "
        cells = []
        for ci, (nm, det, d) in enumerate(cfgs):
            rate = det[m].mean() * 100.0
            det_mat[r, ci] = rate
            zc_err_mat[r, ci] = np.median(np.abs(d["zc"][m] - z_cld[m]))
            if r >= 2:
                md = m & det
                if md.sum() >= 20:
                    za_err_mat[r, ci] = np.median(np.abs(d["za"][md] - z_aer[md]))
                    cells.append(f"{rate:5.1f}% ({za_err_mat[r,ci]:.2f} km)")
                else:
                    cells.append(f"{rate:5.1f}% (  --  )")
            else:
                cells.append(f"FP={rate:5.1f}% (zc {zc_err_mat[r,ci]:.2f})")
        print(row_s + " | ".join(f"{c:>18}" for c in cells))

    # Print free-SSA discrimination summary!
    print("\n=== Config 4-free Retrieved SSA_388 by Regime ===")
    for r in range(6):
        m = (reg == r)
        print(f"  {REGIME_NAMES[r]:<30}: med AOD={np.median(c4f['aod'][m]):.2f} | med SSA_388={np.median(c4f['ssa'][m]):.3f} (true {np.median(ssa_388[m]):.3f}) | med z_cld err={np.median(np.abs(c4f['zc'][m]-z_cld[m])):.2f} km")

    # Render publication-grade 2x2 Identifiability Figure
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(17.6, 11.4), dpi=150, facecolor="#0d1117")
    gs = gridspec.GridSpec(2, 2, wspace=0.25, hspace=0.35, left=0.145, right=0.965, top=0.88, bottom=0.08)
    fig.suptitle(
        f"6-Regime GPU Synthetic Identifiability Sweep: {n_tot:,} 3-Layer Atmospheres ({n_tot*4:,} Full Deterministic OE Retrievals)",
        fontsize=13.2, fontweight="bold", color="#f0f6fc", y=0.96
    )
    fig.text(
        0.5, 0.918,
        "Full 3-Layer Adding-Doubling Truth (Cloud g=0.85, Cirrus g=0.78, Dust g=0.74, Smoke g=0.70, TROPOMI Noise)  |  Evaluated Across 4 Retrieval Configs",
        ha="center", fontsize=10.0, color="#8b949e"
    )

    # Panel A: Detection / False-Positive Matrix across 6 Regimes x 4 Core Configs (+ C4f)
    ax1 = fig.add_subplot(gs[0, 0], facecolor="#161b22")
    # Color-code by "correctness": for regimes 0-1 lower is better (100 - FP), for regimes 2-5 higher is better (TP)
    score_mat = det_mat.copy()
    score_mat[0:2, :] = 100.0 - score_mat[0:2, :]
    im = ax1.imshow(score_mat, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax1.set_xticks(range(len(cfgs)))
    ax1.set_xticklabels(["C1\nO2-A", "C2\nO2-A+AAI", "C3\nO2-A+B", "C4\nUV-in-OE\n(fixed)", "C4f\nUV-in-OE\n(free SSA)"], fontsize=8.4)
    ax1.set_yticks(range(6))
    ax1.set_yticklabels(REGIME_NAMES, fontsize=8.6)
    for r in range(6):
        for ci in range(len(cfgs)):
            val = det_mat[r, ci]
            sc = score_mat[r, ci]
            tc = "#0d1117" if (32 < sc < 78) else "#ffffff"
            if r < 2:
                txt = f"FP {val:.0f}%"
            else:
                ze = za_err_mat[r, ci]
                txt = f"TP {val:.0f}%\n({ze:.2f}km)" if np.isfinite(ze) else f"TP {val:.0f}%"
            ax1.text(ci, r, txt, ha="center", va="center", fontsize=7.8, fontweight="bold", color=tc)
    ax1.axhline(1.5, color="#ffffff", lw=2.0, ls="--")
    ax1.set_title("A. Detection Rate (TP) & Clean/Cirrus False-Positive Rate (FP)", fontsize=10.8)
    cb1 = plt.colorbar(im, ax=ax1, pad=0.02, fraction=0.045)
    cb1.set_label("Classification Accuracy (100−FP or TP, %)", fontsize=8.5)

    # Panel B: 2D Identifiability Phase Map for Smoke-Above-Cloud (Regime 2: AOD vs Vertical Separation z_aer - z_cld) in Config 3 (best height accuracy)!
    ax2 = fig.add_subplot(gs[0, 1], facecolor="#161b22")
    m2 = (reg == 2)
    sep2 = z_aer[m2] - z_cld[m2]
    aod2 = aod_t[m2]
    err3 = np.abs(c3["za"][m2] - z_aer[m2])
    aod_bins = np.linspace(0.2, 2.5, 11)
    sep_bins = np.linspace(1.2, 6.8, 11)
    grid_err = np.full((len(sep_bins)-1, len(aod_bins)-1), np.nan)
    for iy in range(len(sep_bins)-1):
        for ix in range(len(aod_bins)-1):
            s = (aod2 >= aod_bins[ix]) & (aod2 < aod_bins[ix+1]) & (sep2 >= sep_bins[iy]) & (sep2 < sep_bins[iy+1])
            if s.sum() >= 5:
                grid_err[iy, ix] = np.median(err3[s])
    im2 = ax2.imshow(grid_err, origin="lower", aspect="auto", cmap="magma_r", vmin=0.0, vmax=2.8,
                     extent=[aod_bins[0], aod_bins[-1], sep_bins[0], sep_bins[-1]])
    cb2 = plt.colorbar(im2, ax=ax2, pad=0.02, fraction=0.045)
    cb2.set_label("Median |z_aer,ret − z_aer,true| (km)", fontsize=8.8)
    ax2.set_xlabel("True Smoke AOD (760 nm)")
    ax2.set_ylabel("True Vertical Separation (z_aer − z_cld, km)")
    ax2.set_title("B. Identifiability Phase Map: Smoke-Above-Cloud (Config 3: O2-A + O2-B)", fontsize=10.8)
    ax2.grid(alpha=0.2)

    # Panel C: Regime 5 (3-Layer Cloud + Cirrus + Smoke) Height Bias vs Cirrus Optical Depth!
    ax3 = fig.add_subplot(gs[1, 0], facecolor="#161b22")
    m5 = (reg == 5)
    tbins = np.linspace(0.3, 2.0, 9)
    tc_c, b1, b3, b4 = [], [], [], []
    for i in range(len(tbins)-1):
        s = m5 & (tau_cir >= tbins[i]) & (tau_cir < tbins[i+1])
        if s.sum() >= 20:
            tc_c.append(0.5*(tbins[i]+tbins[i+1]))
            b1.append(np.median(c1["za"][s] - z_aer[s]))
            b3.append(np.median(c3["za"][s] - z_aer[s]))
            b4.append(np.median(c4["za"][s] - z_aer[s]))
    ax3.axhline(0, color="#8b949e", ls="--", lw=1.2)
    ax3.plot(tc_c, b1, "o-", color="#f78166", lw=2.2, label="C1: O2-A alone")
    ax3.plot(tc_c, b3, "s-", color="#d29922", lw=2.2, label="C3: O2-A + O2-B")
    ax3.plot(tc_c, b4, "^-", color="#3fb950", lw=2.5, label="C4: O2-A + O2-B + UV-in-OE")
    ax3.set_xlabel("True Upper Cirrus Optical Depth τ_cir (z_cir = 8.5–11.5 km)")
    ax3.set_ylabel("Median Smoke Height Bias (z_aer,ret − z_aer,true, km)")
    ax3.set_title("C. 3-Layer Ambiguity (Cloud + Cirrus + Smoke): Cirrus-Induced Bias", fontsize=10.8)
    ax3.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax3.grid(alpha=0.2)

    # Panel D: Cloud Height Error (|z_cld,ret - z_cld,true|) Across All 6 Regimes & 4 Configs
    ax4 = fig.add_subplot(gs[1, 1], facecolor="#161b22")
    x = np.arange(6)
    bw = 0.25
    ax4.bar(x - bw, zc_err_mat[:, 0], bw, color="#f78166", label="C1: O2-A alone")
    ax4.bar(x,      zc_err_mat[:, 2], bw, color="#d29922", label="C3: O2-A + O2-B")
    ax4.bar(x + bw, zc_err_mat[:, 3], bw, color="#3fb950", label="C4: O2-A + O2-B + UV-in-OE")
    ax4.set_xticks(x); ax4.set_xticklabels(REGIME_SHORT, fontsize=8.4)
    ax4.set_ylabel("Median Cloud Height Error |z_cld,ret − z_cld,true| (km)")
    ax4.set_title("D. Lower Cloud-Deck Height Accuracy Across All 6 Regimes", fontsize=10.8)
    ax4.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax4.grid(axis="y", alpha=0.2)

    plt.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
    print(f"[plot_osse_identifiability] Saved -> {out_png}")


if __name__ == "__main__":
    main()
