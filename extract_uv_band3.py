#!/usr/bin/env python3
"""Extract 5 calibrated sun-normalized UV reflectances (354, 367, 374, 380, 388 nm)
from real Sentinel-5P L1B_RA_BD3 + L1B_IR_UVN using multi-threaded HDF5 chunk
decompression into a compact binary file (UV5B v1, ~35 MB) for GPU UV-in-OE."""
import ctypes
import math
import os
import struct
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np

UV_WL_TARGETS = np.array([354.0, 367.0, 374.0, 380.0, 388.0], dtype=np.float32)
UV_HALF_WIN_NM = 0.45  # +/-0.45 nm microwindow (~4-5 detector pixels per channel)
UV5B_MAGIC = 0x42355655  # "UV5B"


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
            lib.H5Dget_chunk_storage_size.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
            lib.H5Dget_chunk_storage_size.restype = ctypes.c_int
            lib.H5Dread_chunk.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
            lib.H5Dread_chunk.restype = ctypes.c_int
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


def main():
    if len(sys.argv) < 4:
        print("Usage: extract_uv_band3.py <L1B_RA_BD3.nc> <L1B_IR_UVN.nc> <out_uv5.bin> [L1B_RA_BD6.nc]")
        sys.exit(1)

    bd3_p, ir_p, out_p = sys.argv[1:4]
    bd6_p = sys.argv[4] if len(sys.argv) > 4 else None
    t0 = time.time()
    lib, F32 = _load_h5()

    # 1. Read Band-3 on-orbit solar irradiance (450, 497)
    fir = lib.H5Fopen(ir_p.encode(), 0, 0)
    e3 = rd_f32(lib, F32, fir, "/BAND3_IRRADIANCE/STANDARD_MODE/OBSERVATIONS/irradiance")[0, 0]
    we3 = rd_f32(lib, F32, fir, "/BAND3_IRRADIANCE/STANDARD_MODE/INSTRUMENT/calibrated_wavelength")[0]
    lib.H5Fclose(fir)

    # 2. Read Band-3 metadata, wavelengths, SZA, and Earth-Sun distance
    f3 = lib.H5Fopen(bd3_p.encode(), 0, 0)
    w3 = rd_f32(lib, F32, f3, "/BAND3_RADIANCE/STANDARD_MODE/INSTRUMENT/nominal_wavelength")[0]  # [450, 497]
    sza3 = rd_f32(lib, F32, f3, "/BAND3_RADIANCE/STANDARD_MODE/GEODATA/solar_zenith_angle")[0]   # [n_scan, 450]
    lat3 = rd_f32(lib, F32, f3, "/BAND3_RADIANCE/STANDARD_MODE/GEODATA/latitude")[0]
    lon3 = rd_f32(lib, F32, f3, "/BAND3_RADIANCE/STANDARD_MODE/GEODATA/longitude")[0]
    esd = float(rd_f32(lib, F32, f3, "/BAND3_RADIANCE/STANDARD_MODE/GEODATA/earth_sun_distance")[0])
    dau2 = (esd / 1.495978707e11) ** 2 if esd > 1e10 else (esd ** 2 if 0.9 < esd < 1.1 else 1.02899)
    n_scan, n_gpx3 = sza3.shape
    n_spec = w3.shape[1]

    # Auto-detect 450 -> 448 column offset against RA_BD6 (offset = 2 for TROPOMI UVN->NIR)
    col_off = 2
    n_gpx6 = 448
    if bd6_p and os.path.exists(bd6_p):
        f6 = lib.H5Fopen(bd6_p.encode(), 0, 0)
        lat6 = rd_f32(lib, F32, f6, "/BAND6_RADIANCE/STANDARD_MODE/GEODATA/latitude")[0]
        lon6 = rd_f32(lib, F32, f6, "/BAND6_RADIANCE/STANDARD_MODE/GEODATA/longitude")[0]
        lib.H5Fclose(f6)
        n_gpx6 = lat6.shape[1]
        sc_t = min(2200, n_scan - 1)
        ok = np.isfinite(lat6[sc_t]) & (np.abs(lat6[sc_t]) <= 90)
        col_off = min(range(n_gpx3 - n_gpx6 + 1), key=lambda o: np.nanmedian(
            np.hypot(lat6[sc_t, ok] - lat3[sc_t, o:o+n_gpx6][ok], lon6[sc_t, ok] - lon3[sc_t, o:o+n_gpx6][ok])
        ))
    print(f"[UV-BD3] {n_scan}x{n_gpx3} -> {n_gpx6} (col_off={col_off}), dau2={dau2:.5f}", flush=True)

    # Interpolate exact per-row IR_UVN onto RA_BD3 nominal wavelengths & precompute 5 channel masks per row
    e3_on_w3 = np.empty_like(w3, dtype=np.float32)
    for g in range(n_gpx3):
        ok = np.isfinite(we3[g]) & np.isfinite(e3[g]) & (e3[g] > 0) & (e3[g] < 1e10)
        e3_on_w3[g] = np.interp(w3[g], we3[g, ok], e3[g, ok]).astype(np.float32)

    # Precompute channel slices [g, iw] -> list of spectral indices within +/-UV_HALF_WIN_NM
    n_uv = len(UV_WL_TARGETS)
    # Build sparse weight matrix W_uv[g, iw, c] for fast vectorized averaging per scanline
    ch_lo = np.zeros((n_gpx6, n_uv), dtype=np.int32)
    ch_hi = np.zeros((n_gpx6, n_uv), dtype=np.int32)
    for g6 in range(n_gpx6):
        g3 = g6 + col_off
        wg = w3[g3]
        for iw, wt in enumerate(UV_WL_TARGETS):
            idx = np.where((wg >= wt - UV_HALF_WIN_NM) & (wg <= wt + UV_HALF_WIN_NM))[0]
            if len(idx) == 0:
                c = int(np.argmin(np.abs(wg - wt)))
                ch_lo[g6, iw], ch_hi[g6, iw] = c, c + 1
            else:
                ch_lo[g6, iw], ch_hi[g6, iw] = int(idx[0]), int(idx[-1]) + 1

    # Output arrays: [n_scan, n_gpx6, n_uv]
    refl_out = np.full((n_scan, n_gpx6, n_uv), np.nan, dtype=np.float32)
    sig_out  = np.full((n_scan, n_gpx6, n_uv), 1.0, dtype=np.float32)

    d_rad = lib.H5Dopen2(f3, b"/BAND3_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance", 0)
    d_ndb = lib.H5Dopen2(f3, b"/BAND3_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance_noise", 0)
    d_ql  = lib.H5Dopen2(f3, b"/BAND3_RADIANCE/STANDARD_MODE/OBSERVATIONS/quality_level", 0)

    # Read compressed chunks in batches of 64 scanlines and decompress in parallel across 8 threads!
    e3_sub = e3_on_w3[col_off:col_off + n_gpx6]  # [448, 497]
    sza_sub = sza3[:, col_off:col_off + n_gpx6]  # [n_scan, 448]
    raw_bytes_r = n_gpx3 * n_spec * 4
    raw_bytes_n = n_gpx3 * n_spec

    def process_chunk(args):
        sc, zr, zn, zq = args
        try:
            rad = np.frombuffer(zlib.decompress(zr), dtype=np.float32).reshape(n_gpx3, n_spec)[col_off:col_off+n_gpx6]
            ndb = np.frombuffer(zlib.decompress(zn), dtype=np.int8).reshape(n_gpx3, n_spec)[col_off:col_off+n_gpx6]
            ql  = np.frombuffer(zlib.decompress(zq), dtype=np.uint8).reshape(n_gpx3, n_spec)[col_off:col_off+n_gpx6]
        except Exception:
            return
        sz = sza_sub[sc]
        valid_g = np.isfinite(sz) & (sz >= 0.0) & (sz < 80.0)
        if not np.any(valid_g):
            return
        mu0 = np.maximum(0.05, np.cos(np.deg2rad(np.where(valid_g, sz, 0.0)))).astype(np.float32)
        scale = (math.pi * dau2) / mu0  # [448]
        # Normalized reflectance per detector channel: [448, 497]
        ok = (rad > 0.0) & (rad < 1e20) & (ndb > -127) & (ql >= 50) & (e3_sub > 0)
        r_ch = np.where(ok, rad * (scale[:, None] / np.maximum(1e-30, e3_sub)), np.nan)
        snr_ch = np.where(ok, np.maximum(1.0, np.power(10.0, ndb.astype(np.float32) * 0.1)), 1.0)
        s_ch = np.where(ok, r_ch / snr_ch, np.nan)

        out_r = np.full((n_gpx6, n_uv), np.nan, dtype=np.float32)
        out_s = np.full((n_gpx6, n_uv), 1.0, dtype=np.float32)
        # Fast window mean across ~4-5 channels
        for iw in range(n_uv):
            c0 = int(np.median(ch_lo[:, iw]))
            c1 = int(np.median(ch_hi[:, iw]))
            # Use exact per-row slices via gather around row-varying c0
            lo_r = ch_lo[:, iw]
            width = max(1, c1 - c0)
            cols = np.clip(lo_r[:, None] + np.arange(width)[None, :], 0, n_spec - 1)
            rows = np.arange(n_gpx6)[:, None]
            rv = r_ch[rows, cols]
            sv = s_ch[rows, cols]
            cnt = np.sum(np.isfinite(rv), axis=1)
            good = valid_g & (cnt >= 1)
            if np.any(good):
                rm = np.nanmean(rv[good], axis=1)
                sm = np.sqrt(np.nanmean(sv[good] ** 2, axis=1) / np.maximum(1, cnt[good]))
                # Add realistic 1% radiometric floor for UV calibration + Ring
                sm = np.hypot(sm, 0.01 * np.maximum(rm, 0.05))
                out_r[good, iw] = rm
                out_s[good, iw] = sm
        refl_out[sc] = out_r
        sig_out[sc]  = out_s

    off = (ctypes.c_uint64 * 4)(0, 0, 0, 0)
    sz_r = ctypes.c_uint64(0); sz_n = ctypes.c_uint64(0); sz_q = ctypes.c_uint64(0)
    fm = ctypes.c_uint32(0)

    with ThreadPoolExecutor(max_workers=8) as ex:
        batch = []
        for sc in range(n_scan):
            if not np.any(np.isfinite(sza_sub[sc]) & (sza_sub[sc] < 80.0)):
                continue
            off[1] = sc
            if (lib.H5Dget_chunk_storage_size(d_rad, off, ctypes.byref(sz_r)) < 0 or sz_r.value == 0 or
                lib.H5Dget_chunk_storage_size(d_ndb, off, ctypes.byref(sz_n)) < 0 or sz_n.value == 0 or
                lib.H5Dget_chunk_storage_size(d_ql,  off, ctypes.byref(sz_q)) < 0 or sz_q.value == 0):
                continue
            br = ctypes.create_string_buffer(sz_r.value)
            bn = ctypes.create_string_buffer(sz_n.value)
            bq = ctypes.create_string_buffer(sz_q.value)
            if (lib.H5Dread_chunk(d_rad, 0, off, ctypes.byref(fm), br) >= 0 and
                lib.H5Dread_chunk(d_ndb, 0, off, ctypes.byref(fm), bn) >= 0 and
                lib.H5Dread_chunk(d_ql,  0, off, ctypes.byref(fm), bq) >= 0):
                batch.append((sc, br.raw, bn.raw, bq.raw))
            if len(batch) >= 64:
                list(ex.map(process_chunk, batch))
                batch.clear()
        if batch:
            list(ex.map(process_chunk, batch))

    lib.H5Dclose(d_rad); lib.H5Dclose(d_ndb); lib.H5Dclose(d_ql); lib.H5Fclose(f3)

    # Check UV statistics & write compact UV5B v1 binary!
    ok_all = np.isfinite(refl_out[:, :, 0]) & np.isfinite(refl_out[:, :, -1])
    print(f"[UV-BD3] Extracted {ok_all.sum():,} valid sunlit UV pixels in {time.time()-t0:.1f}s")
    for iw, wt in enumerate(UV_WL_TARGETS):
        v = refl_out[:, :, iw][ok_all]
        print(f"  {wt:5.1f} nm: med R = {np.median(v):.4f} (p10={np.percentile(v,10):.3f}, p90={np.percentile(v,90):.3f})")

    os.makedirs(os.path.dirname(os.path.abspath(out_p)), exist_ok=True)
    with open(out_p, "wb") as f:
        f.write(struct.pack("<4I", UV5B_MAGIC, 1, n_scan, n_gpx6))
        f.write(struct.pack("<I", n_uv))
        f.write(UV_WL_TARGETS.tobytes())
        f.write(refl_out.tobytes())
        f.write(sig_out.tobytes())
    print(f"[UV-BD3] Wrote {out_p} ({os.path.getsize(out_p)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
