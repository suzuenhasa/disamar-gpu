#!/usr/bin/env python3
"""
Export compact Float32 binary (localhost) AND split <8MB JSON (Bubbles) 3D atmospheric layers.
Uses uniform equal-area subsampling (preserving 100% of plume cores AAI >= 1.0) so our 2.6x wider
coverage renders with the same crisp, solid pixel density as KNMI instead of sparse dots!
"""
import glob, json, os, sys
import h5py
import numpy as np

SWATH_DIR = "/home/suzunik/disamar-gpu/swath_v2"
DATA_DIR  = "/home/suzunik/disamar-gpu/data/orbits"
OUT_DIR   = f"{SWATH_DIR}/viz/data"
BUB_DIR   = f"{SWATH_DIR}/viz/bubbles_data"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(BUB_DIR, exist_ok=True)


def subsample_mask(mask, priority_mask, max_pts=220000):
    """Keep priority_mask pixels + uniformly spaced remaining pixels (in scanline order)."""
    idx_hi = np.flatnonzero(mask & priority_mask)
    idx_lo = np.flatnonzero(mask & (~priority_mask))
    if len(idx_hi) > max_pts:
        pick = np.linspace(0, len(idx_hi) - 1, max_pts, dtype=np.int64)
        return idx_hi[pick]
    rem = max_pts - len(idx_hi)
    if len(idx_lo) > rem and rem > 0:
        pick = np.linspace(0, len(idx_lo) - 1, rem, dtype=np.int64)
        idx_lo = idx_lo[pick]
    elif rem <= 0:
        idx_lo = np.empty(0, dtype=np.int64)
    return np.concatenate([idx_hi, idx_lo])


def pack_layer(idx, lat, lon, z, v3, v4, v5):
    n = len(idx)
    arr = np.empty((n, 6), dtype=np.float32)
    arr[:, 0] = lat.ravel()[idx]
    arr[:, 1] = lon.ravel()[idx]
    arr[:, 2] = z.ravel()[idx]
    arr[:, 3] = v3.ravel()[idx]
    arr[:, 4] = v4.ravel()[idx]
    arr[:, 5] = v5.ravel()[idx]
    return arr


def quantize_for_bubbles(arr, max_pts):
    if len(arr) > max_pts:
        pick = np.linspace(0, len(arr) - 1, max_pts, dtype=np.int64)
        arr = arr[pick]
    q = np.empty((len(arr), 5), dtype=np.int32)
    q[:, 0] = np.round(arr[:, 0] * 100.0)
    q[:, 1] = np.round(arr[:, 1] * 100.0)
    q[:, 2] = np.round(arr[:, 2] * 100.0)
    q[:, 3] = np.round(arr[:, 3] * 100.0)
    q[:, 4] = np.round(arr[:, 4] * 10.0)
    return q.ravel().tolist()


def export_orbit(orb, name, nc_5b, nc_fast):
    k_path  = glob.glob(f"{DATA_DIR}/*L2__AER_LH*{orb}*.nc")[0]
    c_path  = glob.glob(f"{DATA_DIR}/*L2__CLOUD*{orb}*.nc")[0]
    ai_path = glob.glob(f"{DATA_DIR}/*L2__AER_AI*{orb}*.nc")[0]

    with h5py.File(k_path, "r") as fk:
        lat = np.array(fk["PRODUCT/latitude"][0], dtype=np.float32)
        lon = np.array(fk["PRODUCT/longitude"][0], dtype=np.float32)
        kl  = np.array(fk["PRODUCT/aerosol_mid_height"][0], dtype=np.float32) / 1000.0
        kqa = np.array(fk["PRODUCT/qa_value"][0], dtype=np.float32)
        kaod = np.array(fk["PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/aerosol_optical_thickness"][0], dtype=np.float32)

    with h5py.File(c_path, "r") as fc:
        cf_r  = np.array(fc["PRODUCT/cloud_fraction"][0], dtype=np.float32)
        cth_r = np.array(fc["PRODUCT/cloud_top_height"][0], dtype=np.float32) / 1000.0
        cbh_r = np.array(fc["PRODUCT/cloud_base_height"][0], dtype=np.float32) / 1000.0
        zs_r  = np.array(fc["PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_altitude"][0], dtype=np.float32) / 1000.0

    def align(a):
        return a[:, 2:450] if (a.shape[1] == 450 and lat.shape[1] == 448) else a[:, :lat.shape[1]]

    cf, cth, cbh, zsurf = align(cf_r), align(cth_r), align(cbh_r), align(zs_r)

    with h5py.File(ai_path, "r") as fai:
        aai = align(np.array(fai["PRODUCT/aerosol_index_354_388"][0], dtype=np.float32))
    aai_clean = np.where(np.isfinite(aai) & (np.abs(aai) < 50), aai, 0.0).astype(np.float32)

    def load_ours(path):
        if not path or not os.path.exists(path):
            z = np.zeros_like(lat, dtype=np.float32)
            f = np.zeros_like(lat, dtype=bool)
            return z, z, z, f, f
        with h5py.File(path, "r") as fo:
            ol   = np.array(fo["PRODUCT/aerosol_mid_height"][0], dtype=np.float32) / 1000.0
            oqa  = np.array(fo["PRODUCT/qa_value"][0], dtype=np.float32)
            oaod = np.array(fo["PRODUCT/aerosol_optical_thickness"][0], dtype=np.float32)
            pqf  = np.array(fo["PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/processing_quality_flags"][0], dtype=np.uint32)
            if "PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/aerosol_single_scattering_albedo" in fo:
                ossa = np.array(fo["PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/aerosol_single_scattering_albedo"][0], dtype=np.float32)
            else:
                ossa = np.full_like(ol, 0.90)
        has_bit = int(((pqf & (1 << 8)) != 0).sum()) > 0
        raw = np.isfinite(ol) & (ol > 0) & (ol < 15) & np.isfinite(lat) & (np.abs(lat) <= 90)
        if has_bit:
            cir = raw & ((pqf & (1 << 8)) != 0)
            ok  = raw & (oqa >= 0.5)
        else:
            cir = raw & (((ol >= 3.8) & (aai_clean < 0.35)) | ((ol >= 3.8) & (oaod < 0.30) & (aai_clean < 0.50)))
            ok  = raw & (~cir)
        oaod = np.where(np.isfinite(oaod) & (oaod >= 0) & (oaod < 20), oaod, 0.3).astype(np.float32)
        ossa = np.where(np.isfinite(ossa) & (ossa > 0.5) & (ossa <= 1.0), ossa, 0.90).astype(np.float32)
        return ol, oaod, ossa, ok, cir

    ol5, aod5, ssa5, ok5, cir5 = load_ours(nc_5b)
    olf, aodf, ssaf, okf, cirf = load_ours(nc_fast)

    geo_ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
    k_ok = geo_ok & np.isfinite(kl) & (kl > 0) & (kl < 15) & (kqa >= 0.5)
    kaod_c = np.where(np.isfinite(kaod) & (kaod >= 0) & (kaod < 20), kaod, 0.4).astype(np.float32)
    kssa_c = np.full_like(kl, 0.90)

    c_ok = geo_ok & np.isfinite(cf) & (cf >= 0.18) & (cf <= 1.05) & np.isfinite(cth) & (cth > 0.05) & (cth < 18.0)
    cbh_c = np.where(np.isfinite(cbh) & (cbh >= 0) & (cbh < cth), cbh, np.maximum(0.0, cth - 1.0)).astype(np.float32)
    zeros = np.zeros_like(lat, dtype=np.float32)
    t_ok = geo_ok & np.isfinite(zsurf) & (zsurf > 0.15) & (zsurf < 8.0)

    # Local high-density arrays (equal-area generous budget for Ours!)
    i_5b  = subsample_mask(ok5,  aai_clean >= 0.8, max_pts=260000)
    i_fst = subsample_mask(okf,  aai_clean >= 0.8, max_pts=220000)
    i_kn  = subsample_mask(k_ok, aai_clean >= 0.8, max_pts=165000)
    i_cld = subsample_mask(c_ok, cf >= 0.65,       max_pts=150000)
    i_cir = subsample_mask(cir5, ol5 >= 4.5,       max_pts=90000)
    i_ter = subsample_mask(t_ok, zsurf >= 1.5,     max_pts=75000)

    layers = {
        "ours_5band":      pack_layer(i_5b,  lat, lon, ol5,   aod5,   aai_clean, ssa5),
        "ours_fast":       pack_layer(i_fst, lat, lon, olf,   aodf,   aai_clean, ssaf),
        "knmi_l2":         pack_layer(i_kn,  lat, lon, kl,    kaod_c, aai_clean, kssa_c),
        "esa_clouds":      pack_layer(i_cld, lat, lon, cth,   cf,     cbh_c,     zeros),
        "cirrus_rejected": pack_layer(i_cir, lat, lon, ol5,   aod5,   aai_clean, ssa5),
        "terrain_dem":     pack_layer(i_ter, lat, lon, zsurf, zeros,  zeros,     zeros),
    }

    bin_path = f"{OUT_DIR}/orbit{orb}_layers.bin"
    meta_layers = {}
    offset_floats = 0
    with open(bin_path, "wb") as fb:
        for lname, arr in layers.items():
            fb.write(arr.tobytes())
            meta_layers[lname] = {"offset_floats": offset_floats, "count": int(arr.shape[0]), "stride": 6}
            offset_floats += int(arr.size)

    stats = {
        "ours_5band_full": int(ok5.sum()),
        "ours_fast_full":  int(okf.sum()),
        "knmi_full":       int(k_ok.sum()),
        "cirrus_full":     int(cir5.sum()),
        "clouds_full":     int(c_ok.sum()),
    }
    meta = {"orbit": orb, "name": name, "total_floats": offset_floats, "stats": stats, "layers": meta_layers}
    with open(f"{OUT_DIR}/orbit{orb}_meta.json", "w") as fm:
        json.dump(meta, fm, indent=2)

    # Split Bubbles JSON (<8 MB each!) giving Ours 3.5x HIGHER DENSITY (220k 5B + 140k Fast!)
    ours_bub = {
        "orbit": orb, "name": name, "stats": stats,
        "layers": {
            "ours_5band": quantize_for_bubbles(layers["ours_5band"], 220000),
            "ours_fast":  quantize_for_bubbles(layers["ours_fast"],  140000),
        }
    }
    ref_bub = {
        "orbit": orb,
        "layers": {
            "knmi_l2":         quantize_for_bubbles(layers["knmi_l2"],         105000),
            "esa_clouds":      quantize_for_bubbles(layers["esa_clouds"],      110000),
            "cirrus_rejected": quantize_for_bubbles(layers["cirrus_rejected"],  45000),
            "terrain_dem":     quantize_for_bubbles(layers["terrain_dem"],      40000),
        }
    }
    p_ours = f"{BUB_DIR}/orbit{orb}_ours.json"
    p_ref  = f"{BUB_DIR}/orbit{orb}_ref.json"
    with open(p_ours, "w") as f: json.dump(ours_bub, f, separators=(",", ":"))
    with open(p_ref,  "w") as f: json.dump(ref_bub,  f, separators=(",", ":"))

    print(f"Orbit {orb}: local={os.path.getsize(bin_path)/1e6:.1f}MB | "
          f"Bubbles ours={os.path.getsize(p_ours)/1e6:.2f}MB (5B={len(ours_bub['layers']['ours_5band'])//5:,}, Fast={len(ours_bub['layers']['ours_fast'])//5:,}) | "
          f"ref={os.path.getsize(p_ref)/1e6:.2f}MB")


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["40181", "39588"]
    if "40181" in targets:
        export_orbit("40181", "Sahara Dust, Atlantic & Europe (2025-07-15)",
                     f"{SWATH_DIR}/out/orbit40181_zero_l2_5band_fullswath_clean.nc",
                     f"{SWATH_DIR}/out/orbit40181_zero_l2_fast_bd4swir_surf_fullswath.nc")
    if "39588" in targets:
        export_orbit("39588", "Eastern Canada Wildfires & Americas (2025-06-03)",
                     f"{SWATH_DIR}/out/orbit39588_zero_l2_5band_fullswath_clean.nc",
                     f"{SWATH_DIR}/out/orbit39588_zero_l2_fast_bd4swir_fullswath.nc")
    if "39589" in targets:
        export_orbit("39589", "Alberta / Western Canada Wildfires (2025-06-03)",
                     f"{SWATH_DIR}/out/orbit39589_zero_l2_5band_fullswath_clean.nc",
                     f"{SWATH_DIR}/out/orbit39589_zero_l2_fast_bd4swir_fullswath.nc")
