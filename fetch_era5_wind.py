#!/usr/bin/env python3
"""
Fast zero-auth global 4D ECMWF ERA5 3D wind fetcher (u, v, w, z_km)
Streams directly from Google Cloud ARCO-ERA5 (1940-present, 0.25 deg, 37 levels, hourly)
and writes compact binary .wbin for native CUDA bin/wind-advect-gpu!

Usage:
  python3 fetch_era5_wind.py --date 2025-06-03 --h-start 17 --h-end 23 --step-deg 1.0 --out cache/wind3d_20250603_global.wbin
  python3 fetch_era5_wind.py --start 2019-12-28T00 --end 2020-01-07T00 --h-step 3 --bbox -50,-15,135,185 --step-deg 0.5 --out cache/wind3d_blacksummer.wbin
"""
import argparse
import concurrent.futures
import ctypes
import datetime
import os
import struct
import time
import urllib.request
import numpy as np

BASE = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
WBIN_MAGIC = 0x4E494257  # "WBIN"
P_LEVELS = [1000, 925, 850, 750, 700, 600, 500, 400, 300, 200]  # bottom -> top (hPa)

_BLOSC_LIB = None
for _cand in ("/home/suzunik/anaconda3/lib/libblosc.so", "libblosc.so.1", "libblosc.so"):
    try:
        _BLOSC_LIB = ctypes.CDLL(_cand)
        _BLOSC_LIB.blosc_init()
        _BLOSC_LIB.blosc_set_nthreads(4)
        _BLOSC_LIB.blosc_decompress.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
        _BLOSC_LIB.blosc_decompress.restype = ctypes.c_int
        break
    except OSError:
        continue


def blosc_decompress(buf: bytes) -> bytes:
    ver, verlz, flags, typesize, nbytes, blocksize, cbytes = struct.unpack_from("<BBBBIII", buf, 0)
    if _BLOSC_LIB is None:
        raise RuntimeError("libblosc.so not found")
    out = ctypes.create_string_buffer(nbytes)
    rc = _BLOSC_LIB.blosc_decompress(ctypes.c_char_p(buf), out, nbytes)
    if rc < 0:
        raise RuntimeError(f"blosc_decompress failed: rc={rc}, nbytes={nbytes}, cbytes={cbytes}")
    return out.raw


def fetch_chunk(var: str, tidx: int) -> np.ndarray:
    url = f"{BASE}/{var}/{tidx}.0.0.0"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=45) as r:
                raw = r.read()
            dec = blosc_decompress(raw)
            return np.frombuffer(dec, dtype="<f4").reshape(37, 721, 1440)
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(1.0 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="Single UTC date YYYY-MM-DD")
    ap.add_argument("--h-start", type=int, default=17)
    ap.add_argument("--h-end", type=int, default=23)
    ap.add_argument("--start", help="Multi-day ISO start YYYY-MM-DDTHH")
    ap.add_argument("--end", help="Multi-day ISO end YYYY-MM-DDTHH")
    ap.add_argument("--ref-date", help="Reference 0h UTC date YYYY-MM-DD for multi-day hour axis")
    ap.add_argument("--h-step", type=int, default=1)
    ap.add_argument("--step-deg", type=float, default=1.0, help="Spatial stride in degrees (multiple of 0.25)")
    ap.add_argument("--bbox", default=None, help="Optional lat0,lat1,lon0,lon1 (default global)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0_wall = time.time()
    # ARCO-ERA5 time coordinate is hourly starting at 1900-01-01 00:00:00 UTC (time[0] == 0)
    epoch = datetime.datetime(1900, 1, 1, 0, 0)
    if args.start and args.end:
        dt0 = datetime.datetime.strptime(args.start, "%Y-%m-%dT%H")
        dt1 = datetime.datetime.strptime(args.end, "%Y-%m-%dT%H")
        n_hr_span = int((dt1 - dt0).total_seconds() // 3600)
        times_dt = [dt0 + datetime.timedelta(hours=h) for h in range(0, n_hr_span + 1, args.h_step)]
        dt_ref = datetime.datetime.strptime(args.ref_date, "%Y-%m-%d") if args.ref_date else datetime.datetime(dt0.year, dt0.month, dt0.day)
        h0_val = (dt0 - dt_ref).total_seconds() / 3600.0
    else:
        dt_base = datetime.datetime.strptime(args.date, "%Y-%m-%d")
        times_dt = [dt_base + datetime.timedelta(hours=h) for h in range(args.h_start, args.h_end + 1, args.h_step)]
        h0_val = float(args.h_start)

    t_indices = [int((d - epoch).total_seconds() // 3600) for d in times_dt]
    dh_val = float(args.h_step)

    # Fetch exact level array once
    lev = np.frombuffer(blosc_decompress(urllib.request.urlopen(f"{BASE}/level/0", timeout=20).read()), dtype="<i8")
    p_idx = [int(np.where(lev == p)[0][0]) for p in P_LEVELS]
    p_pa = np.array(P_LEVELS, dtype=np.float32) * 100.0  # Pa, decreasing with altitude

    stride = max(1, int(round(args.step_deg / 0.25)))
    ddeg = 0.25 * stride
    # ERA5 lat is 90..-90 (721), lon is 0..359.75 (1440)
    # After flipping lat -> -90..90, rolling lon by 720 -> -180..179.75
    lats_full = np.linspace(-90.0, 90.0, 721)[::stride]
    lons_full = (np.arange(1440) * 0.25 - 180.0)[::stride]

    if args.bbox:
        la0, la1, lo0, lo1 = [float(x) for x in args.bbox.split(",")]
        lat_mask = (lats_full >= la0 - 1e-4) & (lats_full <= la1 + 1e-4)
        lon_mask = (lons_full >= lo0 - 1e-4) & (lons_full <= lo1 + 1e-4)
        ia = np.where(lat_mask)[0]
        io = np.where(lon_mask)[0]
        la_sl = slice(ia[0], ia[-1] + 1)
        lo_sl = slice(io[0], io[-1] + 1)
    else:
        la_sl = slice(None)
        lo_sl = slice(None)

    lats = lats_full[la_sl].astype(np.float32)
    lons = lons_full[lo_sl].astype(np.float32)
    n_h, n_p, n_lat, n_lon = len(t_indices), len(P_LEVELS), len(lats), len(lons)
    print(f"[ERA5] Fetching {n_h} timestamps x {n_p} p-levels x {n_lat}x{n_lon} "
          f"(lat {lats[0]:.1f}..{lats[-1]:.1f}, lon {lons[0]:.1f}..{lons[-1]:.1f}, step={ddeg:.2f} deg)")

    u4 = np.empty((n_h, n_p, n_lat, n_lon), dtype=np.float32)
    v4 = np.empty((n_h, n_p, n_lat, n_lon), dtype=np.float32)
    w4 = np.empty((n_h, n_p, n_lat, n_lon), dtype=np.float32)
    z4 = np.empty((n_h, n_p, n_lat, n_lon), dtype=np.float32)

    def process_one_time(hi):
        tidx = t_indices[hi]
        raw = {}
        for var in ("u_component_of_wind", "v_component_of_wind", "vertical_velocity", "geopotential"):
            arr = fetch_chunk(var, tidx)[p_idx]  # (n_p, 721, 1440)
            arr = arr[:, ::-stride, :]           # lat -90..90
            arr = np.roll(arr, 720, axis=2)[:, :, ::stride]  # lon -180..180
            raw[var] = arr[:, la_sl, lo_sl]

        z_m = raw["geopotential"] / 9.80665
        # Hydrostatic dz/dp [m / Pa] -> w [m/s] = omega [Pa/s] * (dz/dp)
        dz_dp = np.empty_like(z_m)
        dz_dp[0] = (z_m[1] - z_m[0]) / (p_pa[1] - p_pa[0])
        dz_dp[-1] = (z_m[-1] - z_m[-2]) / (p_pa[-1] - p_pa[-2])
        for k in range(1, n_p - 1):
            dz_dp[k] = (z_m[k + 1] - z_m[k - 1]) / (p_pa[k + 1] - p_pa[k - 1])
        w_ms = np.clip(raw["vertical_velocity"] * dz_dp, -5.0, 5.0)
        return hi, raw["u_component_of_wind"], raw["v_component_of_wind"], w_ms, (z_m * 1e-3).astype(np.float32)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one_time, hi) for hi in range(n_h)]
        done = 0
        for f in concurrent.futures.as_completed(futs):
            hi, uu, vv, ww, zz = f.result()
            u4[hi], v4[hi], w4[hi], z4[hi] = uu, vv, ww, zz
            done += 1
            print(f"  [{done}/{n_h}] {times_dt[hi].strftime('%Y-%m-%d %H:%MZ')} "
                  f"|u|med={np.median(np.abs(uu)):.1f} m/s, |w|p95={np.percentile(np.abs(ww), 95):.3f} m/s, "
                  f"z=[{zz[0].mean():.2f}..{zz[-1].mean():.2f}] km", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        hdr = struct.pack(
            "<IIIIIIffffff",
            WBIN_MAGIC, 1, n_h, n_p, n_lat, n_lon,
            float(h0_val), float(dh_val),
            float(lats[0]), float(ddeg),
            float(lons[0]), float(ddeg),
        )
        f.write(hdr)
        f.write(np.ascontiguousarray(u4, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(v4, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(w4, dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(z4, dtype="<f4").tobytes())

    mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"[ERA5] Wrote {args.out} ({mb:.1f} MB) in {time.time() - t0_wall:.1f}s!")


if __name__ == "__main__":
    main()
