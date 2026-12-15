#!/usr/bin/env python3
"""
Full-Orbit 2D Swath Renderer & Validation Reporter for DISAMAR-GPU (.orbitout "SORB" v1)
(swath_v2/plot_orbit.py)

Reads binary .orbitout produced directly by native C++/CUDA+libhdf5 disamar-swath-gpu
and renders:
  - Continuous 2D [scanline x ground_pixel] or geographic lon/lat swath maps
    (Operational KNMI L2 ALH, DISAMAR-GPU ALH AMSL, Residual GPU-KNMI, AOD)
  - 2D density/scatter 1:1 plot vs Operational KNMI L2 ALH
  - Real O2-A spectral fits (if --write-spectra 1) or residual distribution
"""
import argparse
import json
import os
import struct
import numpy as np

SORB_MAGIC = 0x42524F53  # "SORB"
_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")


def _load_geojson_rings(path: str):
    """Return list of (N, 2) float arrays of polygon exterior rings from a GeoJSON file."""
    if not os.path.exists(path):
        return []
    with open(path, "r") as f:
        gj = json.load(f)
    rings = []
    for feat in gj.get("features", []):
        geom = feat.get("geometry") or {}
        gtype = geom.get("type", "")
        coords = geom.get("coordinates", [])
        if gtype == "Polygon":
            if coords:
                rings.append(np.asarray(coords[0], dtype=np.float32))
        elif gtype == "MultiPolygon":
            for poly in coords:
                if poly:
                    rings.append(np.asarray(poly[0], dtype=np.float32))
    return rings


def _load_geojson_lines(path: str):
    """Return list of (N, 2) float arrays of polylines from a GeoJSON file."""
    if not os.path.exists(path):
        return []
    with open(path, "r") as f:
        gj = json.load(f)
    lines = []
    for feat in gj.get("features", []):
        geom = feat.get("geometry") or {}
        gtype = geom.get("type", "")
        coords = geom.get("coordinates", [])
        if gtype == "LineString":
            if coords:
                lines.append(np.asarray(coords, dtype=np.float32))
        elif gtype == "MultiLineString":
            for seg in coords:
                if seg:
                    lines.append(np.asarray(seg, dtype=np.float32))
    return lines


def _load_world_basemap():
    """Load cached Natural Earth 50m (or 110m fallback) land polygons and country borders."""
    for res in ("50m", "110m"):
        land_p = os.path.join(_CACHE_DIR, f"ne_{res}_land.geojson")
        bord_p = os.path.join(_CACHE_DIR, f"ne_{res}_borders.geojson")
        if os.path.exists(land_p):
            return _load_geojson_rings(land_p), _load_geojson_lines(bord_p)
    return [], []


def _draw_basemap(ax, land_rings, border_lines, land_fc="#162133", coast_ec="#4a6182", border_ec="#2c3e59", lw_coast=0.65, lw_border=0.45):
    from matplotlib.collections import PolyCollection, LineCollection
    ax.set_facecolor("#070d17")
    if land_rings:
        pc = PolyCollection(land_rings, facecolors=land_fc, edgecolors=coast_ec, linewidths=lw_coast, zorder=1)
        ax.add_collection(pc)
    if border_lines:
        lc = LineCollection(border_lines, colors=border_ec, linewidths=lw_border, zorder=2)
        ax.add_collection(lc)


def read_orbit_output(path: str) -> dict:
    with open(path, "rb") as f:
        hdr = struct.unpack("<8I4f", f.read(48))
        magic, ver, P, N_nom, n_scan, n_gpx, has_spec, mode_id, gpu_s, wall_s, tput, dau2 = hdr
        assert magic == SORB_MAGIC and ver == 1, f"Bad .orbitout header: {hex(magic)} v{ver}"
        wl_nom = np.fromfile(f, dtype=np.float32, count=N_nom)
        rec_w = 15 + (2 * N_nom if has_spec else 0)
        raw = np.fromfile(f, dtype=np.float32, count=P * rec_w).reshape(P, rec_w)
    cols = raw[:, :15]
    y_meas = raw[:, 15:15 + N_nom] if has_spec else None
    f_fit  = raw[:, 15 + N_nom:15 + 2 * N_nom] if has_spec else None
    return dict(
        P=P, N_nom=N_nom, n_scan=n_scan, n_gpx=n_gpx, has_spec=bool(has_spec), mode_id=mode_id,
        gpu_sec=gpu_s, wall_sec=wall_s, tput_gpu=tput, dau2=dau2, wl_nom=wl_nom,
        scanline=cols[:, 0].astype(np.int32), gpx=cols[:, 1].astype(np.int32),
        lat=cols[:, 2], lon=cols[:, 3], z_surf_km=cols[:, 4],
        op_alh_km=cols[:, 5], gpu_alh_amsl_km=cols[:, 6], gpu_alh_agl_km=cols[:, 7],
        gpu_aod=cols[:, 8], gpu_A0=cols[:, 9], gpu_A1=cols[:, 10],
        gpu_c_rrs=cols[:, 11], gpu_dl_nm=cols[:, 12], chi2_dof=cols[:, 13], n_iter=cols[:, 14],
        y_meas=y_meas, f_fit=f_fit,
    )


def render_orbit_png(out: dict, png_path: str, source_note: str = ""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    mode_names = {0: "WARP6", 1: "BALANCED8", 2: "GOLD10"}
    mname = mode_names.get(out["mode_id"], f"MODE{out['mode_id']}")
    P = out["P"]
    op, gp = out["op_alh_km"], out["gpu_alh_amsl_km"]
    err = gp - op
    med_err = float(np.median(np.abs(err)))
    bias = float(np.median(err))
    corr = float(np.corrcoef(op, gp)[0, 1]) if P > 1 else 1.0
    dense_orbit = (P >= 5000 and out["n_scan"] >= 50 and out["n_gpx"] >= 50)

    plt.rcParams.update({
        "text.color": "#e6edf3", "axes.labelcolor": "#e6edf3",
        "xtick.color": "#c9d1d9", "ytick.color": "#c9d1d9",
        "axes.edgecolor": "#263244", "axes.facecolor": "#121926",
        "grid.color": "#222e40", "grid.alpha": 0.7,
    })

    if dense_orbit:
        # Un-squished wide-ribbon 2D sensor-grid layout:
        # TROPOMI's sunlit swath is ~3,300 scanlines (~18,000 km along-track) x 448 ground pixels (~2,600 km wide),
        # roughly a 7:1 ribbon! Stacking the 3 swath ribbons horizontally preserves true ~1:1 physical proportions.
        ns, ng = out["n_scan"], out["n_gpx"]
        sc, gx = out["scanline"], out["gpx"]
        ok = (sc >= 0) & (sc < ns) & (gx >= 0) & (gx < ng)
        sc_min = max(0, int(sc[ok].min()) - 40)
        sc_max = min(ns, int(sc[ok].max()) + 40)
        ns_win = sc_max - sc_min

        img_op  = np.full((ns_win, ng), np.nan, dtype=np.float32)
        img_gp  = np.full((ns_win, ng), np.nan, dtype=np.float32)
        img_aod = np.full((ns_win, ng), np.nan, dtype=np.float32)
        img_op[sc[ok] - sc_min, gx[ok]]  = op[ok]
        img_gp[sc[ok] - sc_min, gx[ok]]  = gp[ok]
        img_aod[sc[ok] - sc_min, gx[ok]] = out["gpu_aod"][ok]

        fig = plt.figure(figsize=(18, 12.8), dpi=150, facecolor="#0b0f17")
        gs = gridspec.GridSpec(4, 3, height_ratios=[0.74, 0.74, 0.74, 1.35],
                               wspace=0.28, hspace=0.52, left=0.055, right=0.965, top=0.865, bottom=0.06)

        fig.suptitle(
            f"DISAMAR-GPU Native HDF5 Full-Orbit 2D Sensor Swath ({mname}) — {P:,} Pixels in {out['wall_sec']:.1f}s Wall / {out['gpu_sec']:.1f}s GPU ({out['tput_gpu']:,.0f} px/s)",
            fontsize=14, fontweight="bold", color="#ffffff", y=0.968,
        )
        fig.text(
            0.5, 0.935,
            source_note or f"Un-squished Along-Track × Across-Track Sensor Grid (Scanlines {sc_min}..{sc_max} × {ng} Ground Pixels) · Med |ΔALH|={med_err:.3f} km · Bias={bias:+.3f} km · r={corr:.4f}",
            ha="center", fontsize=10, color="#8b9bb4",
        )

        cmap_alh = plt.cm.turbo.copy(); cmap_alh.set_bad("#0c1320")
        cmap_aod = plt.cm.magma.copy(); cmap_aod.set_bad("#0c1320")
        extent = [sc_min, sc_max, 0, ng]

        # Build clean non-NaN latitude tick labels directly from valid pixels near each tick scanline
        lat_ok = out["lat"][ok]
        sc_ok = sc[ok]
        tick_sc = np.linspace(sc_min + 80, sc_max - 80, 9).astype(int)
        tick_lbl = []
        for s_t in tick_sc:
            m_s = np.abs(sc_ok - s_t) <= 60
            if np.any(m_s):
                v = float(np.median(lat_ok[m_s]))
                tick_lbl.append(f"{abs(v):.0f}°{'N' if v >= 0 else 'S'}")
            else:
                tick_lbl.append("")

        def _add_lat_top_axis(ax):
            ax_top = ax.twiny()
            ax_top.set_xlim(sc_min, sc_max)
            ax_top.set_xticks(tick_sc)
            ax_top.set_xticklabels(tick_lbl, fontsize=8.8, color="#94a3b8")
            ax_top.tick_params(axis="x", length=3, color="#334155")
            ax_top.spines["top"].set_color("#263244")

        ax1 = fig.add_subplot(gs[0, :])
        im1 = ax1.imshow(img_op.T, origin="lower", aspect="auto", extent=extent, cmap=cmap_alh, vmin=0, vmax=6, interpolation="nearest")
        ax1.set_xlim(sc_min, sc_max)
        ax1.set_title("Operational KNMI TROPOMI L2 ALH — Un-squished 2D Sensor Swath (~18,000 km Along-Track × 2,600 km Wide)", fontsize=11, fontweight="bold", pad=22)
        ax1.set_ylabel("Ground Pixel\n(Across-Track)")
        _add_lat_top_axis(ax1)
        plt.colorbar(im1, ax=ax1, pad=0.012, fraction=0.018).set_label("ALH AMSL (km)")

        ax2 = fig.add_subplot(gs[1, :])
        im2 = ax2.imshow(img_gp.T, origin="lower", aspect="auto", extent=extent, cmap=cmap_alh, vmin=0, vmax=6, interpolation="nearest")
        ax2.set_xlim(sc_min, sc_max)
        ax2.set_title(f"DISAMAR-GPU Retrieved ALH (AMSL) — Un-squished 2D Sensor Swath  (Med |ΔALH|={med_err:.2f} km · Bias={bias:+.2f} km · r={corr:.3f})", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Ground Pixel\n(Across-Track)")
        plt.colorbar(im2, ax=ax2, pad=0.012, fraction=0.018).set_label("ALH AMSL (km)")

        ax3 = fig.add_subplot(gs[2, :])
        im3 = ax3.imshow(img_aod.T, origin="lower", aspect="auto", extent=extent, cmap=cmap_aod, vmin=0, vmax=3.5, interpolation="nearest")
        ax3.set_xlim(sc_min, sc_max)
        ax3.set_title("DISAMAR-GPU Retrieved 760 nm Aerosol Optical Depth (AOD) — Un-squished 2D Sensor Swath", fontsize=11, fontweight="bold")
        ax3.set_xlabel("Scanline Index (Along-Track · South Pole → North Pole)"); ax3.set_ylabel("Ground Pixel\n(Across-Track)")
        plt.colorbar(im3, ax=ax3, pad=0.012, fraction=0.018).set_label("AOD")

        ax4 = fig.add_subplot(gs[3, 0:2])
        ax5 = fig.add_subplot(gs[3, 2])
    else:
        fig = plt.figure(figsize=(18, 10.8), dpi=150, facecolor="#0b0f17")
        gs = gridspec.GridSpec(2, 3, width_ratios=[1.1, 1.1, 1.15], height_ratios=[1.15, 1.0],
                               wspace=0.26, hspace=0.34, left=0.05, right=0.97, top=0.86, bottom=0.07)
        fig.suptitle(
            f"DISAMAR-GPU Native HDF5 Full-Orbit Retrieval ({mname}) — {P:,} Pixels in {out['wall_sec']:.2f}s Wall / {out['gpu_sec']:.2f}s GPU ({out['tput_gpu']:,.0f} px/s)",
            fontsize=14, fontweight="bold", color="#ffffff", y=0.96,
        )
        fig.text(
            0.5, 0.92,
            source_note or f"Grid {out['n_scan']}×{out['n_gpx']} · d_AU²={out['dau2']:.4f} · Med |ΔALH|={med_err:.3f} km · Bias={bias:+.3f} km · r={corr:.4f}",
            ha="center", fontsize=10, color="#8b9bb4",
        )
        ms = 42 if P <= 500 else 8
        lat, lon = out["lat"], out["lon"]
        ax1 = fig.add_subplot(gs[0, 0])
        s1 = ax1.scatter(lon, lat, c=np.clip(op, 0, 6), cmap="turbo", s=ms, vmin=0, vmax=6)
        ax1.set_title("Operational KNMI L2 ALH", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Longitude (°E)"); ax1.set_ylabel("Latitude (°N)"); ax1.grid(True, linestyle="--")
        plt.colorbar(s1, ax=ax1, pad=0.02, fraction=0.046).set_label("ALH AMSL (km)")

        ax2 = fig.add_subplot(gs[0, 1])
        s2 = ax2.scatter(lon, lat, c=np.clip(gp, 0, 6), cmap="turbo", s=ms, vmin=0, vmax=6)
        ax2.set_title(f"DISAMAR-GPU Retrieved ALH (AMSL)\nMed |ΔALH|={med_err:.2f} km, bias={bias:+.2f}, r={corr:.3f}", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Longitude (°E)"); ax2.set_ylabel("Latitude (°N)"); ax2.grid(True, linestyle="--")
        plt.colorbar(s2, ax=ax2, pad=0.02, fraction=0.046).set_label("ALH AMSL (km)")

        ax3 = fig.add_subplot(gs[0, 2])
        s3 = ax3.scatter(lon, lat, c=np.clip(out["gpu_aod"], 0, 4), cmap="magma", s=ms, vmin=0, vmax=4)
        ax3.set_title("DISAMAR-GPU Retrieved 760 nm AOD", fontsize=11, fontweight="bold")
        ax3.set_xlabel("Longitude (°E)"); ax3.set_ylabel("Latitude (°N)"); ax3.grid(True, linestyle="--")
        plt.colorbar(s3, ax=ax3, pad=0.02, fraction=0.046).set_label("AOD")

        ax4 = fig.add_subplot(gs[1, 0:2])
        ax5 = fig.add_subplot(gs[1, 2])

    # Bottom-left: Spectra (if saved) OR Residual histogram
    if out["has_spec"] and out["y_meas"] is not None:
        wl = out["wl_nom"]
        picks = [i for i in [25, 75, 90] if i < P] or [0]
        cols = [("#58a6ff", "#a5d6ff"), ("#3fb950", "#7ee787"), ("#f78166", "#ffa198")]
        for (cf, co), idx in zip(cols, picks):
            yo, yf = out["y_meas"][idx], out["f_fit"][idx]
            rms = 100.0 * np.sqrt(np.mean((yf - yo) ** 2) / np.maximum(1e-12, np.mean(yo ** 2)))
            ax4.plot(wl, yo, "o", ms=2.4, color=co, alpha=0.65)
            ax4.plot(wl, yf, "-", lw=1.7, color=cf,
                     label=f"px_{idx:05d} (lat {out['lat'][idx]:+.1f}°): op={op[idx]:.2f} → GPU={gp[idx]:.2f} km (RMS {rms:.2f}%)")
        ax4.set_title("GPU-Resampled L1B Measured (dots) vs GPU-Retrieved O2-A Spectra (lines)", fontsize=11, fontweight="bold")
        ax4.set_xlabel("Wavelength (nm)"); ax4.set_ylabel("TOA Reflectance π L d² / (E₀ μ₀)")
        ax4.set_xlim(wl[0], wl[-1]); ax4.grid(True, linestyle="--")
        ax4.legend(loc="lower right", frameon=True, facecolor="#0d1117", edgecolor="#263244", fontsize=9)
    else:
        ax4.hist(err, bins=60, range=(-3.0, 3.0), color="#58a6ff", alpha=0.85, edgecolor="#0b0f17")
        ax4.axvline(0.0, color="#3fb950", ls="--", lw=1.5)
        ax4.set_title(f"Full-Orbit ALH Residual Distribution (GPU − KNMI L2) · Med |Δ|={med_err:.3f} km · Bias={bias:+.3f} km", fontsize=11, fontweight="bold")
        ax4.set_xlabel("ΔALH (km)"); ax4.set_ylabel("Pixel Count"); ax4.grid(True, linestyle="--")

    # Bottom-right: 2D hexbin density (for large orbits) or scatter vs KNMI L2
    ax5.plot([0, 6.5], [0, 6.5], "--", color="#58a6ff", lw=1.4, label="1:1 vs KNMI L2")
    ax5.fill_between([0, 6.5], [0, 5.5], [1.0, 7.5], color="#58a6ff", alpha=0.09, label="±1.0 km")
    if P > 2000:
        hb = ax5.hexbin(op, gp, gridsize=45, extent=(0, 6.5, 0, 6.5), cmap="viridis", mincnt=1, bins="log")
        plt.colorbar(hb, ax=ax5, pad=0.02, fraction=0.046).set_label("log10(Count)")
    else:
        sc5 = ax5.scatter(op, gp, c=np.clip(out["gpu_A0"], 0, 0.5), cmap="viridis", s=38, alpha=0.85)
        plt.colorbar(sc5, ax=ax5, pad=0.02, fraction=0.046).set_label("Retrieved Albedo A0")
    ax5.set_xlim(0, 6.5); ax5.set_ylim(0, 6.5)
    ax5.set_title("GPU-Retrieved vs Operational KNMI L2 ALH", fontsize=11, fontweight="bold")
    ax5.set_xlabel("Operational KNMI L2 ALH (km)"); ax5.set_ylabel("GPU-Retrieved ALH AMSL (km)")
    ax5.grid(True, linestyle="--")
    ax5.legend(loc="upper left", frameon=True, facecolor="#0d1117", edgecolor="#263244", fontsize=9)

    plt.savefig(png_path, dpi=150, facecolor=fig.get_facecolor())
    print(f"[plot] saved {png_path}")


def render_geo_orbit_png(out: dict, png_path: str, source_note: str = ""):
    """Render true geographic Lon/Lat full-orbit maps with Natural Earth coastlines & undistorted proportions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.patches import Rectangle

    mode_names = {0: "WARP6", 1: "BALANCED8", 2: "GOLD10"}
    mname = mode_names.get(out["mode_id"], f"MODE{out['mode_id']}")
    P = out["P"]
    op, gp = out["op_alh_km"], out["gpu_alh_amsl_km"]
    err = gp - op
    med_err = float(np.median(np.abs(err)))
    bias = float(np.median(err))
    corr = float(np.corrcoef(op, gp)[0, 1]) if P > 1 else 1.0
    lat, lon = out["lat"], out["lon"]

    land_rings, border_lines = _load_world_basemap()

    # Auto-detect geographic window cleanly around the actual orbit swath (works globally!)
    lon_med = float(np.median(lon))
    is_americas = (-135.0 <= lon_med <= -40.0)
    if is_americas:
        lon_min, lon_max = -135.0, -35.0
        lat_min, lat_max = -58.0, 75.0
    else:
        # Tightly frame actual swath (e.g. Europe / Sahara / Southern Africa for Orbit 40181)
        lon_min = max(-180.0, float(np.percentile(lon, 2)) - 14.0)
        lon_max = min(180.0,  float(np.percentile(lon, 98)) + 14.0)
        lat_min = max(-75.0,  float(np.percentile(lat, 1)) - 6.0)
        lat_max = min(82.0,   float(np.percentile(lat, 99)) + 6.0)
        # Ensure clean aspect ratio (~0.75..1.05 width/height)
        w_span = lon_max - lon_min
        h_span = lat_max - lat_min
        if w_span < 0.72 * h_span:
            pad = 0.5 * (0.72 * h_span - w_span)
            lon_min = max(-180.0, lon_min - pad)
            lon_max = min(180.0,  lon_max + pad)
    am = (lon >= lon_min) & (lon <= lon_max) & (lat >= lat_min) & (lat <= lat_max)
    if np.sum(am) < 0.5 * P:
        am = np.ones(P, dtype=bool)
    ms = 1.1 if np.sum(am) > 30000 else (2.5 if np.sum(am) > 5000 else 10.0)

    fig = plt.figure(figsize=(18, 12.6), dpi=160, facecolor="#0b0f17")
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.0, 1.0, 1.0], height_ratios=[1.55, 0.92],
                           wspace=0.28, hspace=0.26, left=0.05, right=0.97, top=0.895, bottom=0.06)
    plt.rcParams.update({
        "text.color": "#e6edf3", "axes.labelcolor": "#e6edf3",
        "xtick.color": "#c9d1d9", "ytick.color": "#c9d1d9",
        "axes.edgecolor": "#263244", "axes.facecolor": "#070d17",
        "grid.color": "#1e293b", "grid.alpha": 0.6,
    })

    fig.suptitle(
        f"REAL SENTINEL-5P TROPOMI FULL-ORBIT RETRIEVAL ({mname}) — {P:,} Pixels in {out['wall_sec']:.1f}s Wall / {out['gpu_sec']:.1f}s GPU ({out['tput_gpu']:,.0f} px/s)",
        fontsize=14, fontweight="bold", color="#ffffff", y=0.968,
    )
    fig.text(
        0.5, 0.936,
        source_note or f"Clear-Sky Aerosol Retrieval (QA≥0.5) · d_AU²={out['dau2']:.4f} · Med |ΔALH|={med_err:.3f} km · Bias={bias:+.3f} km · r={corr:.4f}",
        ha="center", fontsize=10.5, color="#8b9bb4",
    )

    # Auto-select regional zoom box & landmarks based on actual orbit geography!
    if is_americas:
        z_lon, z_lat = (-116.0, -58.0), (24.0, 62.0)
        z_title = "Zoom: North America Wildfire Smoke (DISAMAR-GPU ALH)"
        landmarks = [("Canadian\nWildfire Smoke", -129, 55), ("Eastern US", -53, 37), ("Andes", -101, -18), ("Patagonia", -95, -45)]
    elif -35.0 <= lon_med <= 45.0:
        z_lon, z_lat = (-22.0, 18.0), (12.0, 38.0)
        zm_tmp = (lon >= z_lon[0]) & (lon <= z_lon[1]) & (lat >= z_lat[0]) & (lat <= z_lat[1])
        core_m = zm_tmp & (out["gpu_aod"] >= 0.8)
        r_core = float(np.corrcoef(op[core_m], gp[core_m])[0, 1]) if np.sum(core_m) > 20 else corr
        z_title = f"Zoom: Sahara Dust Plume (r={r_core:.2f}, AOD≥0.8)"
        landmarks = [("Europe", -28, 52), ("Sahara Dust\nPlume (4–5 km)", -38, 25), ("Angola / Namibia\nBiomass Smoke", -24, -14)]
    else:
        # Generic auto-zoom around highest-AOD cluster
        hi = out["gpu_aod"] >= np.percentile(out["gpu_aod"], 90)
        clon = float(np.median(lon[hi])) if np.any(hi) else lon_med
        clat = float(np.median(lat[hi])) if np.any(hi) else float(np.median(lat))
        z_lon, z_lat = (clon - 22.0, clon + 22.0), (clat - 15.0, clat + 15.0)
        z_title = "Zoom: Peak Aerosol Plume (DISAMAR-GPU ALH)"
        landmarks = []

    def _style_geo_ax(ax, x0, x1, y0, y1, aspect=1.0):
        _draw_basemap(ax, land_rings, border_lines)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect(aspect, adjustable="box")
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.grid(True, ls="--", lw=0.6, zorder=0)

    ax1 = fig.add_subplot(gs[0, 0])
    _style_geo_ax(ax1, lon_min, lon_max, lat_min, lat_max, aspect=1.0)
    s1 = ax1.scatter(lon[am], lat[am], c=np.clip(op[am], 0, 6), cmap="turbo", s=ms, vmin=0, vmax=6, linewidths=0, rasterized=True, zorder=3)
    ax1.set_title("Operational KNMI TROPOMI L2 ALH", fontsize=11.5, fontweight="bold")
    for txt, tx, ty in landmarks:
        if lon_min <= tx <= lon_max and lat_min <= ty <= lat_max:
            ax1.text(tx, ty, txt, fontsize=8.2, color="#cbd5e1", style="italic", zorder=5,
                     bbox=dict(boxstyle="round,pad=0.22", fc="#070d17", ec="#334155", lw=0.6, alpha=0.80))
    plt.colorbar(s1, ax=ax1, pad=0.02, fraction=0.044).set_label("ALH AMSL (km)")

    ax2 = fig.add_subplot(gs[0, 1])
    _style_geo_ax(ax2, lon_min, lon_max, lat_min, lat_max, aspect=1.0)
    s2 = ax2.scatter(lon[am], lat[am], c=np.clip(gp[am], 0, 6), cmap="turbo", s=ms, vmin=0, vmax=6, linewidths=0, rasterized=True, zorder=3)
    ax2.add_patch(Rectangle((z_lon[0], z_lat[0]), z_lon[1] - z_lon[0], z_lat[1] - z_lat[0],
                            fill=False, edgecolor="#e2e8f0", lw=1.2, ls="--", zorder=5))
    ax2.text(z_lon[0] + 1.0, z_lat[1] + 1.5, "Zoom (below)", fontsize=8.2, color="#e2e8f0", fontweight="bold", zorder=5)
    ax2.set_title(f"DISAMAR-GPU Retrieved ALH (AMSL)\nMed |ΔALH|={med_err:.2f} km · Bias={bias:+.2f} · r={corr:.3f}", fontsize=11.5, fontweight="bold")
    plt.colorbar(s2, ax=ax2, pad=0.02, fraction=0.044).set_label("ALH AMSL (km)")

    ax3 = fig.add_subplot(gs[0, 2])
    _style_geo_ax(ax3, lon_min, lon_max, lat_min, lat_max, aspect=1.0)
    s3 = ax3.scatter(lon[am], lat[am], c=np.clip(out["gpu_aod"][am], 0, 3.5), cmap="magma", s=ms, vmin=0, vmax=3.5, linewidths=0, rasterized=True, zorder=3)
    ax3.set_title("DISAMAR-GPU Retrieved 760 nm AOD", fontsize=11.5, fontweight="bold")
    plt.colorbar(s3, ax=ax3, pad=0.02, fraction=0.044).set_label("AOD")

    # Bottom-left: High-Res Zoom into Peak Regional Plume (true cos(mid_lat) aspect!)
    ax4 = fig.add_subplot(gs[1, 0])
    zm = (lon >= z_lon[0]) & (lon <= z_lon[1]) & (lat >= z_lat[0]) & (lat <= z_lat[1])
    mid_lat = 0.5 * (z_lat[0] + z_lat[1])
    _style_geo_ax(ax4, z_lon[0], z_lon[1], z_lat[0], z_lat[1], aspect=1.0 / np.cos(np.deg2rad(mid_lat)))
    s4 = ax4.scatter(lon[zm], lat[zm], c=np.clip(gp[zm], 0, 6), cmap="turbo", s=2.2, vmin=0, vmax=6, linewidths=0, rasterized=True, zorder=3)
    ax4.set_title(z_title, fontsize=10.6, fontweight="bold")
    plt.colorbar(s4, ax=ax4, pad=0.02, fraction=0.044).set_label("ALH AMSL (km)")

    # Bottom-mid: Residual Histogram
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor("#0f1623")
    ax5.hist(err, bins=70, range=(-3.0, 3.0), color="#58a6ff", alpha=0.88, edgecolor="#0b0f17")
    ax5.axvline(0.0, color="#3fb950", ls="--", lw=1.6, label="0 km")
    ax5.axvline(bias, color="#f78166", ls="-", lw=1.6, label=f"Bias {bias:+.3f} km")
    p68 = float(np.percentile(np.abs(err), 68))
    ax5.set_title(f"ALH Error Distribution (68% within ±{p68:.2f} km)", fontsize=11, fontweight="bold")
    ax5.set_xlabel("GPU − KNMI L2 ΔALH (km)"); ax5.set_ylabel("Pixel Count"); ax5.grid(True, ls="--")
    ax5.legend(loc="upper right", frameon=True, facecolor="#0d1117", edgecolor="#263244", fontsize=9)

    # Bottom-right: Log-density 1:1 hexbin scatter
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor("#0f1623")
    ax6.plot([0, 7.0], [0, 7.0], "--", color="#58a6ff", lw=1.5, label="1:1 vs KNMI L2")
    ax6.fill_between([0, 7.0], [0, 6.0], [1.0, 8.0], color="#58a6ff", alpha=0.09, label="±1.0 km")
    hb = ax6.hexbin(op, gp, gridsize=50, extent=(0, 7.0, 0, 7.0), cmap="viridis", mincnt=1, bins="log")
    plt.colorbar(hb, ax=ax6, pad=0.02, fraction=0.046).set_label("log10(Pixels)")
    ax6.set_xlim(0, 7.0); ax6.set_ylim(0, 7.0)
    ax6.set_title(f"1:1 Density Scatter (P={P:,}, r={corr:.3f})", fontsize=11, fontweight="bold")
    ax6.set_xlabel("Operational KNMI L2 ALH (km)"); ax6.set_ylabel("DISAMAR-GPU ALH AMSL (km)")
    ax6.grid(True, ls="--")
    ax6.legend(loc="upper left", frameon=True, facecolor="#0d1117", edgecolor="#263244", fontsize=9)

    plt.savefig(png_path, dpi=160, facecolor=fig.get_facecolor())
    print(f"[plot] saved {png_path}")


def main():
    ap = argparse.ArgumentParser(description="Plot DISAMAR-GPU native .orbitout retrieval results")
    ap.add_argument("orbitout", help="Path to .orbitout file produced by disamar-swath-gpu --l1b ... --l2 ...")
    ap.add_argument("--png", default=None, help="Output 2D swath PNG path")
    ap.add_argument("--geo-png", default=None, help="Optional geographic lon/lat orbit PNG path")
    ap.add_argument("--note", default="", help="Subtitle note")
    args = ap.parse_args()
    out = read_orbit_output(args.orbitout)
    op, gp = out["op_alh_km"], out["gpu_alh_amsl_km"]
    err = gp - op
    corr = float(np.corrcoef(op, gp)[0, 1]) if out["P"] > 1 else 1.0
    print(f"[eval] P={out['P']:,} | med |ΔALH| = {np.median(np.abs(err)):.3f} km | bias = {np.median(err):+.3f} km | "
          f"p68 |Δ| = {np.percentile(np.abs(err), 68):.3f} km | r = {corr:.4f} | med_chi2 = {np.median(out['chi2_dof']):.1f} | avg_iter = {out['n_iter'].mean():.2f}")
    png = args.png or os.path.splitext(args.orbitout)[0] + ".png"
    render_orbit_png(out, png, args.note)
    if args.geo_png:
        render_geo_orbit_png(out, args.geo_png, args.note)


if __name__ == "__main__":
    main()
