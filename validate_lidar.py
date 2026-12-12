#!/usr/bin/env python3
"""
Ground-Truth Lidar & Photometer Validation Suite for DISAMAR-GPU
(swath_v2/validate_lidar.py)

Validates DISAMAR-GPU retrievals (and co-located KNMI L2 ALH) against independent
physical ground-truth measurements:
  1. NASA MPLNET V3 L1.5 Micro-Pulse Lidar (532 nm NRB backscatter & extinction curtains)
  2. NASA AERONET V3 Direct-Sun sun-photometers (760 nm Angstrom-interpolated AOD)
  3. Optional ESA EarthCARE ATLID L2A (ATL_EBD_2A / ATL_AER_2A .h5 spaceborne lidar)

Uses ctypes + libhdf5.so directly (zero h5py/netCDF4 Python dependency!).
"""
import argparse
import csv
import ctypes
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_orbit import read_orbit_output


class H5Reader:
    def __init__(self):
        cands = [
            os.path.join(os.path.dirname(sys.executable), "..", "lib", "libhdf5.so"),
            "/usr/lib/x86_64-linux-gnu/hdf5/serial/libhdf5.so",
            "libhdf5.so",
        ]
        lib_p = next((p for p in cands if os.path.exists(p)), "libhdf5.so")
        h5 = ctypes.CDLL(lib_p)
        h5.H5open()
        h5.H5Fopen.restype = ctypes.c_int64
        h5.H5Fopen.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_int64]
        h5.H5Lexists.restype = ctypes.c_int
        h5.H5Lexists.argtypes = [ctypes.c_int64, ctypes.c_char_p, ctypes.c_int64]
        h5.H5Dopen2.restype = ctypes.c_int64
        h5.H5Dopen2.argtypes = [ctypes.c_int64, ctypes.c_char_p, ctypes.c_int64]
        h5.H5Dget_space.restype = ctypes.c_int64
        h5.H5Dget_space.argtypes = [ctypes.c_int64]
        h5.H5Sget_simple_extent_ndims.restype = ctypes.c_int
        h5.H5Sget_simple_extent_ndims.argtypes = [ctypes.c_int64]
        h5.H5Sget_simple_extent_dims.restype = ctypes.c_int
        h5.H5Sget_simple_extent_dims.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
        h5.H5Dread.restype = ctypes.c_int
        h5.H5Dread.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        h5.H5Sclose.argtypes = [ctypes.c_int64]
        h5.H5Dclose.argtypes = [ctypes.c_int64]
        h5.H5Fclose.argtypes = [ctypes.c_int64]
        self.h5 = h5
        self.H5T_F32 = ctypes.c_int64.in_dll(h5, "H5T_NATIVE_FLOAT_g").value

    def read_f32(self, path: str, dset: str):
        f = self.h5.H5Fopen(path.encode(), 0, 0)
        if f < 0:
            raise FileNotFoundError(path)
        if self.h5.H5Lexists(f, dset.encode(), 0) <= 0:
            self.h5.H5Fclose(f)
            return None
        d = self.h5.H5Dopen2(f, dset.encode(), 0)
        s = self.h5.H5Dget_space(d)
        nd = self.h5.H5Sget_simple_extent_ndims(s)
        dims = (ctypes.c_uint64 * max(1, nd))()
        if nd > 0:
            self.h5.H5Sget_simple_extent_dims(s, dims, None)
        shape = tuple(int(dims[i]) for i in range(nd)) if nd > 0 else (1,)
        arr = np.empty(shape, dtype=np.float32)
        self.h5.H5Dread(d, self.H5T_F32, 0, 0, 0, arr.ctypes.data)
        self.h5.H5Sclose(s)
        self.h5.H5Dclose(d)
        self.h5.H5Fclose(f)
        return arr


def load_mplnet_station(h5r: H5Reader, name: str, nrb_path: str, aer_path: str = None, overpass_min: int = 1100):
    lat = float(h5r.read_f32(nrb_path, "latitude")[0])
    lon = float(h5r.read_f32(nrb_path, "longitude")[0])
    alt = h5r.read_f32(nrb_path, "_nc4_non_coord_altitude")[0]  # km AMSL [400]
    nrb = h5r.read_f32(nrb_path, "nrb")[0]                      # [1440, 400]
    # Overpass +/- 20 min window around 18:20 UTC
    win = nrb[max(0, overpass_min - 20):min(1440, overpass_min + 20)]
    prof = np.nanmedian(np.where(np.isfinite(win) & (win > -1) & (win < 50), win, np.nan), axis=0)
    # Fit molecular Rayleigh trend in clean 7.5..14 km zone
    m_bg = (alt >= 7.5) & (alt <= 14.0) & np.isfinite(prof) & (prof > 1e-4)
    if np.sum(m_bg) >= 5:
        c_fit = np.polyfit(alt[m_bg], np.log(prof[m_bg]), 1)
        ray_bg = np.exp(c_fit[0] * alt + c_fit[1])
    else:
        ray_bg = np.zeros_like(alt)
    excess = np.maximum(0.0, prof - ray_bg)
    m_aer = (alt >= alt[0] + 0.15) & (alt <= 6.5) & np.isfinite(excess)
    z_a, e_a = alt[m_aer], excess[m_aer]
    z_nrb_cent = float(np.sum(z_a * e_a) / np.maximum(1e-12, np.sum(e_a)))
    z_nrb_peak = float(z_a[np.argmax(e_a)]) if len(z_a) else np.nan

    # Also check MPLNET L1.5 AER extinction centroid if available near overpass!
    z_ext_cent = np.nan
    if aer_path and os.path.exists(aer_path):
        ext = h5r.read_f32(aer_path, "extinction")
        if ext is not None:
            ext = ext[0]
            ew = ext[max(0, overpass_min - 40):min(1440, overpass_min + 40)]
            ew = np.where(np.isfinite(ew) & (ew > 0) & (ew < 10), ew, 0.0)
            esum = np.sum(ew, axis=1)
            ok = esum > 1e-4
            if np.any(ok):
                z_ext_cent = float(np.median(np.sum(ew[ok] * alt[None, :], axis=1) / esum[ok]))

    return dict(
        name=name, lat=lat, lon=lon, alt=alt, nrb=nrb, prof=prof, excess=excess,
        z_surf=float(alt[0]), z_nrb_cent=z_nrb_cent, z_nrb_peak=z_nrb_peak,
        z_ext_cent=z_ext_cent, z_lidar=z_ext_cent if np.isfinite(z_ext_cent) else z_nrb_cent,
    )


def load_aeronet_matches(csv_path: str, orbit: dict, radius_deg: float = 0.35):
    olat, olon, oaod = orbit["lat"], orbit["lon"], orbit["gpu_aod"]
    by_site = {}
    with open(csv_path, "r") as f:
        hdr = None
        for line in f:
            if line.startswith("AERONET_Site,"):
                hdr = line.strip().split(",")
                break
        if hdr is None:
            return []
        rdr = csv.DictReader(f, fieldnames=hdr)
        for row in rdr:
            try:
                hh = int(row["Time(hh:mm:ss)"].split(":")[0])
                if not (16 <= hh <= 21):
                    continue
                lat = float(row["Site_Latitude(Degrees)"])
                lon = float(row["Site_Longitude(Degrees)"])
                a675 = float(row["AOD_675nm"])
                a870 = float(row["AOD_870nm"])
                if a675 <= 0 or a870 <= 0:
                    continue
                ang = -np.log(a675 / a870) / np.log(675.0 / 870.0)
                a760 = a675 * (760.0 / 675.0) ** (-ang)
                by_site.setdefault(row["AERONET_Site"], []).append((lat, lon, a760))
            except Exception:
                continue
    matches = []
    for s, vals in by_site.items():
        slat, slon = vals[0][0], vals[0][1]
        a_gt = float(np.median([v[2] for v in vals]))
        d = np.hypot(olat - slat, (olon - slon) * np.cos(np.deg2rad(slat)))
        m = d < radius_deg
        if np.sum(m) >= 5:
            matches.append(dict(
                site=s, lat=slat, lon=slon, aeronet_760=a_gt,
                gpu_aod=float(np.median(oaod[m])), n_px=int(np.sum(m)),
                gpu_alh=float(np.median(orbit["gpu_alh_amsl_km"][m])),
                knmi_alh=float(np.median(orbit["op_alh_km"][m])),
            ))
    return matches


def validate_earthcare_atlid(h5r: H5Reader, ec_path: str, orbit: dict, radius_deg: float = 0.25):
    """Co-locate ESA EarthCARE ATLID ATL_EBD_2A / ATL_AER_2A extinction profiles against DISAMAR-GPU."""
    lat = h5r.read_f32(ec_path, "/ScienceData/latitude")
    lon = h5r.read_f32(ec_path, "/ScienceData/longitude")
    hgt = h5r.read_f32(ec_path, "/ScienceData/height")
    ext = h5r.read_f32(ec_path, "/ScienceData/aerosol_extinction")
    if ext is None:
        ext = h5r.read_f32(ec_path, "/ScienceData/particle_extinction_coefficient_355nm")
    if lat is None or lon is None or hgt is None or ext is None:
        print(f"[EarthCARE] Unrecognized ATLID schema in {ec_path}")
        return []
    # Compute extinction-weighted lidar ALH along EarthCARE track and match to nearest TROPOMI pixels
    olat, olon, ogp, oop = orbit["lat"], orbit["lon"], orbit["gpu_alh_amsl_km"], orbit["op_alh_km"]
    z_km = hgt * 1e-3 if np.nanmax(hgt) > 100.0 else hgt
    pairs = []
    for i in range(len(lat)):
        prof = np.where(np.isfinite(ext[i]) & (ext[i] > 0) & (ext[i] < 10), ext[i], 0.0)
        es = float(np.sum(prof))
        if es < 1e-5:
            continue
        z_row = z_km[i] if z_km.ndim == 2 else z_km
        z_atlid = float(np.sum(prof * z_row) / es)
        d = np.hypot(olat - lat[i], (olon - lon[i]) * np.cos(np.deg2rad(lat[i])))
        m = d < radius_deg
        if np.any(m):
            pairs.append((float(lat[i]), float(lon[i]), z_atlid, float(np.median(ogp[m])), float(np.median(oop[m]))))
    print(f"[EarthCARE ATLID] Matched {len(pairs)} co-located lidar footprints from {ec_path}")
    return pairs


def render_validation_figure(orbit: dict, mpl_list: list, aero_matches: list, out_png: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    plt.rcParams.update({
        "text.color": "#e6edf3", "axes.labelcolor": "#e6edf3",
        "xtick.color": "#c9d1d9", "ytick.color": "#c9d1d9",
        "axes.edgecolor": "#263244", "axes.facecolor": "#0d131f",
        "grid.color": "#1e293b", "grid.alpha": 0.75,
    })

    fig = plt.figure(figsize=(18, 11.2), dpi=160, facecolor="#0b0f17")
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.15, 1.0], height_ratios=[1.05, 1.0],
                           wspace=0.26, hspace=0.34, left=0.055, right=0.965, top=0.88, bottom=0.07)

    fig.suptitle(
        "INDEPENDENT GROUND-TRUTH VALIDATION: NASA MPLNET Laser Lidars & AERONET Photometers (Orbit 39588, 2025-06-03)",
        fontsize=13.8, fontweight="bold", color="#ffffff", y=0.96,
    )
    fig.text(
        0.5, 0.922,
        "DISAMAR-GPU Deterministic Physics vs Operational KNMI Neural Net against Real NASA 532 nm Micro-Pulse Lidars & 43 AERONET Stations",
        ha="center", fontsize=10.2, color="#8b9bb4",
    )

    olat, olon, ogp, oop, oaod = orbit["lat"], orbit["lon"], orbit["gpu_alh_amsl_km"], orbit["op_alh_km"], orbit["gpu_aod"]

    # Top-left & Top-right: 24-hour NASA MPLNET Lidar Backscatter Curtains at GSFC (MD) & Appalachian_State (NC)!
    for idx_s, st in enumerate(mpl_list[:2]):
        ax = fig.add_subplot(gs[0, idx_s])
        alt = st["alt"]
        m_z = (alt >= 0.0) & (alt <= 7.0)
        z_sub = alt[m_z]
        curt = st["nrb"][:, m_z].T
        curt_log = np.log10(np.clip(np.where(np.isfinite(curt), curt, np.nan), 1e-3, 10.0))
        hrs = np.arange(1440) / 60.0
        im = ax.pcolormesh(hrs, z_sub, curt_log, cmap="inferno", vmin=-2.2, vmax=0.7, shading="auto", rasterized=True)
        # Overpass vertical band (18:20 UTC = 18.33 h)
        ax.axvline(18.33, color="#58a6ff", ls="--", lw=1.8, label="S5P Orbit 39588 (18:20 UTC)")
        d = np.hypot(olat - st["lat"], (olon - st["lon"]) * np.cos(np.deg2rad(st["lat"])))
        m_px = d < 0.6
        gp_h = float(np.median(ogp[m_px])) if np.any(m_px) else np.nan
        op_h = float(np.median(oop[m_px])) if np.any(m_px) else np.nan
        ax.scatter([18.33], [st["z_lidar"]], s=140, marker="*", color="#3fb950", edgecolor="#000", zorder=8,
                   label=f"NASA MPLNET Lidar: {st['z_lidar']:.2f} km")
        if np.isfinite(gp_h):
            ax.scatter([18.33], [gp_h], s=95, marker="o", color="#58a6ff", edgecolor="#fff", zorder=9,
                       label=f"DISAMAR-GPU: {gp_h:.2f} km ({gp_h - st['z_lidar']:+.2f})")
        if np.isfinite(op_h):
            ax.scatter([18.33], [op_h], s=85, marker="s", color="#f78166", edgecolor="#fff", zorder=8,
                       label=f"KNMI L2 NN: {op_h:.2f} km ({op_h - st['z_lidar']:+.2f})")
        ax.set_xlim(10, 24)
        ax.set_ylim(0, 6.5)
        ax.set_title(f"NASA MPLNET Lidar: {st['name']} ({st['lat']:+.2f}°N, {st['lon']:+.2f}°E)", fontsize=11.5, fontweight="bold")
        ax.set_xlabel("UTC Hour (2025-06-03)")
        ax.set_ylabel("Altitude AMSL (km)")
        ax.legend(loc="upper left", frameon=True, facecolor="#0b0f17", edgecolor="#263244", fontsize=8.8)
        plt.colorbar(im, ax=ax, pad=0.015, fraction=0.04).set_label("log10(NRB Backscatter)")

    # Bottom-left: Side-by-side Lidar ALH bar comparison across all coincident MPLNET stations!
    ax3 = fig.add_subplot(gs[1, 0])
    names, lid_v, gpu_v, knm_v = [], [], [], []
    for st in mpl_list:
        d = np.hypot(olat - st["lat"], (olon - st["lon"]) * np.cos(np.deg2rad(st["lat"])))
        m_px = d < 0.6
        if not np.any(m_px) or not np.isfinite(st["z_lidar"]) or st["z_lidar"] <= 0.1:
            continue
        names.append(st["name"].replace("_", "\n"))
        lid_v.append(st["z_lidar"])
        gpu_v.append(float(np.median(ogp[m_px])))
        knm_v.append(float(np.median(oop[m_px])))
    x = np.arange(len(names))
    w = 0.25
    b1 = ax3.bar(x - w, lid_v, w, color="#3fb950", label="NASA MPLNET Laser Lidar (Ground Truth)")
    b2 = ax3.bar(x,     gpu_v, w, color="#58a6ff", label="DISAMAR-GPU (Deterministic Physics)")
    b3 = ax3.bar(x + w, knm_v, w, color="#f78166", label="Operational KNMI L2 (Neural Net)")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax3.text(b.get_x() + b.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, color="#e6edf3")
    ax3.set_xticks(x); ax3.set_xticklabels(names, fontsize=9.5)
    ax3.set_ylim(0, max(lid_v + gpu_v + knm_v + [3.0]) * 1.25)
    ax3.set_ylabel("Aerosol Layer Height AMSL (km)")
    ax3.set_title("Aerosol Layer Height vs NASA Laser Lidars (18:20 UTC Overpass)", fontsize=11.2, fontweight="bold")
    ax3.grid(True, axis="y", ls="--")
    ax3.legend(loc="upper right", frameon=True, facecolor="#0b0f17", edgecolor="#263244", fontsize=8.8)

    # Bottom-right: NASA AERONET Direct-Sun 760 nm AOD vs DISAMAR-GPU AOD (43 coincident stations!)
    ax4 = fig.add_subplot(gs[1, 1])
    if aero_matches:
        gt = np.array([m["aeronet_760"] for m in aero_matches])
        gp = np.array([m["gpu_aod"] for m in aero_matches])
        hi = gt >= 0.35
        ax4.plot([0, 1.4], [0, 1.4], "--", color="#58a6ff", lw=1.4, label="1:1 vs NASA AERONET")
        ax4.fill_between([0, 1.4], [0, 1.25], [0.15, 1.55], color="#58a6ff", alpha=0.09, label="±0.15 AOD")
        ax4.scatter(gt[~hi], gp[~hi], s=42, color="#8b9bb4", alpha=0.75, label=f"Background/Low AOD (N={np.sum(~hi)})")
        ax4.scatter(gt[hi], gp[hi], s=75, color="#f78166", edgecolor="#fff", lw=0.7, zorder=6,
                    label=f"Wildfire Smoke Plume AOD≥0.35 (N={np.sum(hi)})")
        # Annotate key smoke sites with clean non-overlapping offsets
        offsets = {"Pickle_Lake": (-58, 8), "Howard_Univ-IRB": (6, -12), "Toronto": (-46, 12), "GSFC": (8, -14)}
        for m in aero_matches:
            if m["site"] in offsets:
                dx, dy = offsets[m["site"]]
                ax4.annotate(m["site"], (m["aeronet_760"], m["gpu_aod"]),
                             xytext=(dx, dy), textcoords="offset points", fontsize=8.4, color="#ffd166",
                             arrowprops=dict(arrowstyle="-", color="#ffd166", lw=0.6, alpha=0.7))
        if np.any(hi):
            med_hi = float(np.median(np.abs(gp[hi] - gt[hi])))
            title_s = f"NASA AERONET 760 nm AOD (N={len(gt)} Sites · Smoke Med |ΔAOD|={med_hi:.3f})"
        else:
            title_s = f"NASA AERONET 760 nm AOD (N={len(gt)} Coincident Sites)"
        ax4.set_title(title_s, fontsize=11.0, fontweight="bold")
        ax4.set_xlim(0, 1.35); ax4.set_ylim(0, 1.35)
        ax4.set_xlabel("NASA AERONET V3 Direct-Sun 760 nm AOD (Ground Truth)")
        ax4.set_ylabel("DISAMAR-GPU Retrieved 760 nm AOD")
        ax4.grid(True, ls="--")
        ax4.legend(loc="upper left", frameon=True, facecolor="#0b0f17", edgecolor="#263244", fontsize=8.6)

    plt.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
    print(f"[validate_lidar] Saved ground-truth validation figure: {out_png}")


def main():
    ap = argparse.ArgumentParser(description="Validate DISAMAR-GPU against NASA MPLNET Lidars, AERONET & EarthCARE ATLID")
    ap.add_argument("orbitout", help="Path to DISAMAR-GPU .orbitout file")
    ap.add_argument("--aeronet", default="data/validation/aeronet_20250603.csv")
    ap.add_argument("--mpl-dir", default="/tmp", help="Directory with mpl_nrb_<SITE>.nc and mpl_<SITE>.nc files")
    ap.add_argument("--earthcare", default=None, help="Optional ESA EarthCARE ATLID ATL_EBD_2A/ATL_AER_2A .h5 file")
    ap.add_argument("--out-png", default="out/tier1_validation/lidar_aeronet_validation.png")
    args = ap.parse_args()

    orbit = read_orbit_output(args.orbitout)
    h5r = H5Reader()

    mpl_list = []
    for name in ["GSFC", "Appalachian_State", "London-CDN", "CARTEL"]:
        nrb_p = os.path.join(args.mpl_dir, f"mpl_nrb_{name}.nc")
        aer_p = os.path.join(args.mpl_dir, f"mpl_{name}.nc")
        if os.path.exists(nrb_p):
            st = load_mplnet_station(h5r, name, nrb_p, aer_p)
            mpl_list.append(st)
            print(f"[MPLNET] {name:18s}: lidar={st['z_lidar']:.2f} km (nrb_cent={st['z_nrb_cent']:.2f}, ext_cent={st['z_ext_cent']:.2f})")

    aero_matches = load_aeronet_matches(args.aeronet, orbit) if os.path.exists(args.aeronet) else []
    if aero_matches:
        gt = np.array([m["aeronet_760"] for m in aero_matches])
        gp = np.array([m["gpu_aod"] for m in aero_matches])
        hi = gt >= 0.35
        print(f"[AERONET] Matched {len(gt)} stations | Smoke (AOD>=0.35, N={np.sum(hi)}): med |dAOD| = {np.median(np.abs(gp[hi]-gt[hi])):.3f}, r = {np.corrcoef(gt[hi], gp[hi])[0,1]:.3f}")

    if args.earthcare and os.path.exists(args.earthcare):
        validate_earthcare_atlid(h5r, args.earthcare, orbit)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_png)), exist_ok=True)
    render_validation_figure(orbit, mpl_list, aero_matches, args.out_png)


if __name__ == "__main__":
    main()
