#!/usr/bin/env python3
"""
Builds ALL Three.js Cinema + Pinpoint + 10-Day 3D Wind assets for Australian Black Summer
(Dec 28, 2019 - Jan 6, 2020) from out/black_summer/*.nc + cache/wind3d_blacksummer_10d.wbin!

Outputs:
  - viz/data/orbitblacksummer_meta.json + viz/data/orbitblacksummer_layers.bin (peak Dec 31 - Jan 1 snapshot)
  - viz/data/wind_blacksummer/{manifest.json, cinema_frames.bin, pinpoint_frames.bin} (10-day 3D GPU wind!)
  - viz/globe/blacksummer.jpg (preview thumbnail for Cinema footer)
"""
import json
import os
import subprocess
import time
import h5py
import numpy as np

SWATH_DIR = os.path.dirname(os.path.abspath(__file__))
BS_DIR = os.path.join(SWATH_DIR, "out", "black_summer")
VIZ_DATA = os.path.join(SWATH_DIR, "viz", "data")
WIND_OUT = os.path.join(VIZ_DATA, "wind_blacksummer")


def export_static_snapshot(orbits):
    """Export peak NYE/NYD (2019-12-31 + 2020-01-01) orbits into Three.js orbitblacksummer_{meta.json,layers.bin}."""
    peak_orbs = [o for o in orbits if o["date"] in ("2019-12-31", "2020-01-01") and os.path.exists(o["nc_out"])]
    if not peak_orbs:
        peak_orbs = [o for o in orbits if os.path.exists(o["nc_out"])][:4]

    pts_aer = []
    pts_dem = []
    tot_valid = 0
    for o in peak_orbs:
        with h5py.File(o["nc_out"], "r") as f:
            lat = f["/PRODUCT/latitude"][0]
            lon = f["/PRODUCT/longitude"][0]
            alh = f["/PRODUCT/aerosol_mid_height"][0] * 1e-3
            aod = f["/PRODUCT/aerosol_optical_thickness"][0]
            qa  = f["/PRODUCT/qa_value"][0]
            zsf = f["/PRODUCT/surface_altitude"][0] * 1e-3 if "surface_altitude" in f["/PRODUCT"] else np.zeros_like(lat)

        aai_path = os.path.join(os.path.dirname(o["nc_out"]), f"aai_{o['orbit']}.h5")
        real_aai = None
        if os.path.exists(aai_path):
            with h5py.File(aai_path, "r") as fa:
                aai_raw = fa["/PRODUCT/aerosol_index_354_388"][:]
            off = 2 if (aai_raw.shape[1] == 450 and lat.shape[1] == 448) else 0
            if aai_raw.shape[0] >= lat.shape[0] and aai_raw.shape[1] >= lat.shape[1] + off:
                real_aai = aai_raw[:lat.shape[0], off:off + lat.shape[1]]

        m = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(alh) & np.isfinite(aod) & (qa >= 0.5) & (alh > 0.05) & (alh < 15.0) & (lat >= -58.0) & (lat <= -5.0)
        if real_aai is not None:
            g2d = np.broadcast_to(np.arange(lat.shape[1])[None, :], lat.shape)
            m &= np.isfinite(real_aai) & (real_aai >= 1.8) & (aod > 0.05) & (g2d >= 12) & (g2d <= 420)
        else:
            m &= (aod > 0.35)
        tot_valid += int(m.sum())
        idx = np.where(m)
        la, lo, zz, tt, zs = lat[idx], lon[idx], alh[idx], aod[idx], zsf[idx]
        if real_aai is not None:
            aai = np.clip(real_aai[idx], -1.5, 14.0)
            tt_eff = tt * (0.25 + 0.75 * np.clip((aai - 1.8) / 1.0, 0.0, 1.0))
        else:
            tt_eff = np.maximum(0.02, tt - 0.32)
            aai = np.clip(1.8 * (tt - 0.47) + 0.14 * np.maximum(0.0, zz - 2.5), -1.5, 12.0)
        ssa = np.full_like(la, 0.90)
        pts_aer.append(np.column_stack([la, lo, zz, tt_eff, aai, ssa]).astype(np.float32))
        md = np.isfinite(zs) & (zs > 0.02)
        if md.any():
            pts_dem.append(np.column_stack([la[md], lo[md], zs[md], np.ones(md.sum()), np.zeros(md.sum()), np.zeros(md.sum())]).astype(np.float32))

    aer_all = np.vstack(pts_aer) if pts_aer else np.zeros((0, 6), np.float32)
    # Stratified cap to <= 160k pts for crisp fast Cinema & Pinpoint rendering (keep ALL thick plumes!)
    if len(aer_all) > 160000:
        thick = aer_all[:, 3] > 0.65
        p_hi = aer_all[thick]
        p_lo = aer_all[~thick]
        if len(p_hi) > 120000:
            p_hi = p_hi[::max(1, len(p_hi) // 120000)][:120000]
        need = max(15000, 160000 - len(p_hi))
        step = max(1, len(p_lo) // need)
        aer_all = np.vstack([p_hi, p_lo[::step][:need]])

    dem_all = np.vstack(pts_dem) if pts_dem else np.zeros((0, 6), np.float32)
    if len(dem_all) > 35000:
        dem_all = dem_all[::max(1, len(dem_all) // 35000)][:35000]

    empty = np.zeros((0, 6), np.float32)
    layers_data = {
        "ours_5band": aer_all,
        "ours_fast": empty,
        "knmi_l2": empty,
        "esa_clouds": empty,
        "cirrus_rejected": empty,
        "terrain_dem": dem_all,
    }
    meta = {
        "orbit": "blacksummer",
        "name": "Australian Black Summer Mega-Fires (2019-12-28 .. 2020-01-06)",
        "stats": {
            "ours_5band_full": tot_valid,
            "ours_fast_full": tot_valid,
            "knmi_full": 0,
            "cirrus_full": 0,
        },
        "layers": {},
        "total_floats": 0,
    }
    os.makedirs(VIZ_DATA, exist_ok=True)
    bin_path = os.path.join(VIZ_DATA, "orbitblacksummer_layers.bin")
    off = 0
    with open(bin_path, "wb") as f:
        for k, arr in layers_data.items():
            arr = np.ascontiguousarray(arr, dtype="<f4")
            meta["layers"][k] = {"count": int(len(arr)), "offset_floats": int(off)}
            f.write(arr.tobytes())
            off += int(arr.size)
    meta["total_floats"] = int(off)
    meta_path = os.path.join(VIZ_DATA, "orbitblacksummer_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[BS-VIZ] Exported static snapshot: {len(aer_all):,} aerosol + {len(dem_all):,} DEM pts -> {bin_path} ({os.path.getsize(bin_path)/1e6:.1f} MB)")


def build_thumbnail():
    """Generate a dark fiery-Tasman preview thumbnail for Cinema footer (matching 40181.jpg / mosaic.jpg)."""
    from PIL import Image, ImageDraw
    thumb_path = os.path.join(SWATH_DIR, "viz", "globe", "blacksummer.jpg")
    if os.path.exists(thumb_path):
        return
    # Simple clean stylized dark-ocean + fiery-plume thumbnail if no render yet
    w, h = 320, 180
    img = Image.new("RGB", (w, h), (10, 22, 42))
    px = np.zeros((h, w, 3), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    # Deep Tasman blue ocean + warm SE Australia land on left + glowing golden-amber smoke plume sweeping east!
    px[:, :, 0] = 12 + 20 * (1.0 - xx / w)
    px[:, :, 1] = 24 + 28 * (1.0 - xx / w)
    px[:, :, 2] = 48 + 30 * (xx / w)
    # SE Australia silhouette on left
    land = ((xx / w) < 0.38 - 0.12 * np.sin(yy / h * 3.1)) & ((yy / h) < 0.78)
    px[land] = np.array([58, 66, 48], dtype=np.float32)
    # Sweeping glowing golden-orange smoke plume across Tasman Sea
    cx = (xx - 0.50 * w) / (0.34 * w)
    cy = (yy - (0.48 * h + 0.14 * h * np.sin((xx / w) * 3.5))) / (0.19 * h)
    plume = np.exp(-0.5 * (cx * cx * 1.1 + cy * cy * 2.2))
    plume2 = np.exp(-0.5 * (((xx - 0.36 * w) / (0.14 * w)) ** 2 + ((yy - 0.52 * h) / (0.15 * h)) ** 2))
    g = np.clip(plume * 0.95 + plume2 * 0.85, 0.0, 1.0)
    px[:, :, 0] = px[:, :, 0] * (1 - g) + 245 * g
    px[:, :, 1] = px[:, :, 1] * (1 - g) + 168 * g
    px[:, :, 2] = px[:, :, 2] * (1 - g) + 92 * g
    Image.fromarray(np.clip(px, 0, 255).astype(np.uint8)).save(thumb_path, quality=90)
    print(f"[BS-VIZ] Created thumbnail {thumb_path}")


def run_10day_gpu_wind(orbits, wind_wbin, bbox_str, tex_w, tex_h, frames=96, max_pts=90000):
    valid = [o for o in orbits if os.path.exists(o["nc_out"]) and os.path.getsize(o["nc_out"]) > 100_000]
    valid.sort(key=lambda o: o["t_mid_hr"])
    t_start = valid[0]["t_mid_hr"] + 2.5
    t_end = valid[-1]["t_mid_hr"] + 8.0
    has_real_aai = all(os.path.exists(os.path.join(os.path.dirname(o["nc_out"]), f"aai_{o['orbit']}.h5")) for o in valid)
    cmd = [
        os.path.join(SWATH_DIR, "bin", "wind-advect-gpu"),
        "--wind", wind_wbin,
        "--date", "2019-12-28",
        "--doy", "362",
        "--t-start", f"{t_start:.2f}",
        "--t-end", f"{t_end:.2f}",
        "--tau", "11.0",
        "--bg-aod", "0.32",
        "--frames", str(frames),
        "--max-pts", str(max_pts),
        "--bbox", bbox_str,
        "--tex-w", str(tex_w),
        "--tex-h", str(tex_h),
        "--out-dir", WIND_OUT,
    ]
    if has_real_aai:
        cmd += ["--aai-min", "1.8"]
    for o in valid:
        cmd += ["--nc", o["nc_out"], "--t-orb", f"{o['t_mid_hr']:.4f}"]
        if has_real_aai:
            cmd += ["--aai", os.path.join(os.path.dirname(o["nc_out"]), f"aai_{o['orbit']}.h5")]
    print(f"[BS-VIZ] Running GPU 3D wind advection across {len(valid)} orbits ({t_start:.1f}h .. {t_end:.1f}h, {frames} frames at {tex_w}x{tex_h}) ...")
    subprocess.check_call(cmd, cwd=SWATH_DIR)

    # Enrich manifest.json with human-readable day ticks for the 10-day timeline!
    mpath = os.path.join(WIND_OUT, "manifest.json")
    m = json.load(open(mpath))
    m["multi_day"] = True
    m["day_labels"] = [
        {"t": 3.0,   "label": "Dec 28"},
        {"t": 51.0,  "label": "Dec 30"},
        {"t": 75.0,  "label": "Dec 31"},
        {"t": 99.0,  "label": "Jan 1"},
        {"t": 147.0, "label": "Jan 3"},
        {"t": 195.0, "label": "Jan 5"},
    ]
    with open(mpath, "w") as f:
        json.dump(m, f, indent=2)
    print(f"[BS-VIZ] Updated {mpath} with multi-day timeline ticks!")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bs-dir", default=BS_DIR)
    ap.add_argument("--wind", default=os.path.join(SWATH_DIR, "cache", "wind3d_blacksummer_10d.wbin"))
    ap.add_argument("--bbox", default="-50,-18,136,180")
    ap.add_argument("--tex-w", type=int, default=2048)
    ap.add_argument("--tex-h", type=int, default=1024)
    ap.add_argument("--frames", type=int, default=120)
    args = ap.parse_args()

    man = json.load(open(os.path.join(args.bs_dir, "manifest_orbits.json")))
    orbits = man["orbits"]
    export_static_snapshot(orbits)
    build_thumbnail()
    run_10day_gpu_wind(orbits, args.wind, args.bbox, args.tex_w, args.tex_h, args.frames)


if __name__ == "__main__":
    main()
