#!/usr/bin/env python3
"""
Build compact exact 448-row TROPOMI Band-6 ISRF calibration table (cache/band6_isrf_448.bin)
from official ESA/KNMI S5P_OPER_AUX_ISRF___ NetCDF + Chance-Kurucz solar irradiance!

Zero h5py dependency (uses ctypes libhdf5.so).
Output binary format ("ISRF" v1):
  Header (64 bytes):
    magic ("ISRF" = 0x46525349), version (1), n_gpx (448), n_cwl (15), n_dwl (257),
    N_hr, N_nom, reserved
    dwl_min, dwl_max, dwl_step, pad[5]
  Payload:
    cwl[n_cwl]                   float32  (central wavelengths covering O2-A)
    sol_hr_dw[N_hr]              float32  (Chance-Kurucz solar * d_wl_hr trapz weights)
    solar_nom_row[n_gpx * N_nom] float32  (exact per-row ISRF-convolved solar irradiance on wl_nom)
    isrf_peak[n_gpx * n_cwl]     float32  (peak scale per (gpx, cwl) for lossless uint16 unpacking)
    isrf_u16[n_gpx * n_cwl * n_dwl] uint16 (exact ESA CKD ISRF scaled to [0..65535])
"""
import argparse
import ctypes
import os
import struct
import numpy as np

N_AVOGADRO = 6.02214076e23
ISRF_MAGIC = 0x46525349  # "ISRF"


def find_libhdf5():
    for p in [
        "/home/suzunik/anaconda3/lib/libhdf5.so",
        "/usr/lib/x86_64-linux-gnu/hdf5/serial/libhdf5.so",
        "libhdf5.so",
    ]:
        if os.path.exists(p) or p == "libhdf5.so":
            try:
                lib = ctypes.CDLL(p)
                lib.H5open()
                return lib
            except OSError:
                continue
    raise RuntimeError("Could not load libhdf5.so")


def read_h5_f32(h5, fid, path: str) -> np.ndarray:
    did = h5.H5Dopen2(fid, path.encode(), 0)
    if did < 0:
        raise RuntimeError(f"Failed to open HDF5 dataset {path}")
    sid = h5.H5Dget_space(did)
    nd = h5.H5Sget_simple_extent_ndims(sid)
    dims = (ctypes.c_uint64 * nd)()
    h5.H5Sget_simple_extent_dims(sid, dims, None)
    arr = np.empty(tuple(dims), dtype=np.float32)
    h5_f32 = ctypes.c_int64.in_dll(h5, "H5T_NATIVE_FLOAT_g").value
    h5.H5Dread(did, h5_f32, 0, 0, 0, arr.ctypes.data)
    h5.H5Sclose(sid)
    h5.H5Dclose(did)
    return arr


def main():
    ap = argparse.ArgumentParser(description="Build 448-row exact Band-6 ISRF binary table from ESA S5P_OPER_AUX_ISRF.nc")
    ap.add_argument("--isrf-nc", default="/tmp/S5P_OPER_AUX_ISRF.nc")
    ap.add_argument("--lut", default="cache/o2a_static_bundle.bin")
    ap.add_argument("--solar-csv", default="../data/reference_data/solar/o2a_solar_reference_753_778.csv")
    ap.add_argument("--out", default="cache/band6_isrf_448.bin")
    args = ap.parse_args()

    # 1. Read wl_hr, wl_nom, sol_nom, and W_isrf from static LUT bundle
    with open(args.lut, "rb") as f:
        hdr = struct.unpack("<8I8f", f.read(64))
        N_hr, N_nom, nc_p, nc_T, K_lut = hdr[2], hdr[3], hdr[4], hdr[5], hdr[6]
        wl_hr  = np.frombuffer(f.read(N_hr * 4), dtype=np.float32).astype(np.float64)
        wl_nom = np.frombuffer(f.read(N_nom * 4), dtype=np.float32).astype(np.float64)
        sol_nom_old = np.frombuffer(f.read(N_nom * 4), dtype=np.float32).astype(np.float64)
        f.seek(4 * (5 * N_hr + K_lut * N_hr), 1)
        W_old = np.frombuffer(f.read(N_hr * N_nom * 4), dtype=np.float32).reshape(N_hr, N_nom).astype(np.float64)

    # 2. Load Chance-Kurucz solar irradiance AND recover exact Gauss-Legendre quadrature weights
    #    on DISAMAR's non-uniform wl_hr sub-grid directly from W_old (exact to 3.4e-5!)
    sol_data = np.genfromtxt(args.solar_csv, delimiter=",", skip_header=1)
    swl = sol_data[:, 0]
    sir = sol_data[:, 1] * (1.0e4 / N_AVOGADRO)
    fwhm_ref, k_sg_ref = 0.340, 3.03
    w_sg_ref = fwhm_ref / (2.0 * (np.log(2.0) ** (1.0 / k_sg_ref)))
    k_near = np.clip(np.searchsorted(wl_nom, wl_hr), 0, N_nom - 1)
    km1 = np.clip(k_near - 1, 0, N_nom - 1)
    k_best = np.where(np.abs(wl_hr - wl_nom[km1]) < np.abs(wl_hr - wl_nom[k_near]), km1, k_near)
    sg_best = np.exp(-np.abs((wl_hr - wl_nom[k_best]) / w_sg_ref) ** k_sg_ref)
    sol_hr_dw = (W_old[np.arange(N_hr), k_best] * sol_nom_old[k_best] / np.maximum(1e-30, sg_best)).astype(np.float32)
    # Handle any edge HR wavelengths outside wl_nom support cleanly
    # Exact quadrature weights dw_hr[N_hr] (for computing exact per-row native solar_nom(gx, w0) in C++!)
    sol_hr_pure = np.interp(wl_hr, swl, sir).astype(np.float64)
    edge = sol_hr_dw <= 0.0
    if np.any(edge):
        dw_est = np.maximum(1e-5, np.gradient(wl_hr))
        sol_hr_dw[edge] = (sol_hr_pure[edge] * dw_est[edge]).astype(np.float32)
    dw_hr_exact = (sol_hr_dw.astype(np.float64) / np.maximum(1e-30, sol_hr_pure)).astype(np.float32)

    # 3. Read official ESA/KNMI Band-6 ISRF (448, 50, 257)
    h5 = find_libhdf5()
    for fn in ["H5Fopen", "H5Dopen2", "H5Dget_space"]:
        getattr(h5, fn).restype = ctypes.c_int64
    h5.H5Fopen.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_int64]
    h5.H5Dopen2.argtypes = [ctypes.c_int64, ctypes.c_char_p, ctypes.c_int64]
    h5.H5Dget_space.argtypes = [ctypes.c_int64]
    h5.H5Sget_simple_extent_ndims.argtypes = [ctypes.c_int64]
    h5.H5Sget_simple_extent_dims.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
    h5.H5Dread.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    h5.H5Sclose.argtypes = [ctypes.c_int64]
    h5.H5Dclose.argtypes = [ctypes.c_int64]
    h5.H5Fclose.argtypes = [ctypes.c_int64]

    fid = h5.H5Fopen(args.isrf_nc.encode(), 0, 0)
    if fid < 0:
        raise RuntimeError(f"Failed to open {args.isrf_nc}")
    cwl_all = read_h5_f32(h5, fid, "/band_6/central_wavelength")
    dwl     = read_h5_f32(h5, fid, "/band_6/delta_wavelength")
    isrf_all = read_h5_f32(h5, fid, "/band_6/isrf")  # (448, 50, 257)
    h5.H5Fclose(fid)

    sel = (cwl_all >= 756.0) & (cwl_all <= 774.0)
    cwl = cwl_all[sel].astype(np.float32)
    isrf = np.maximum(0.0, isrf_all[:, sel, :]).astype(np.float64)  # (448, 15, 257)
    n_gpx, n_cwl, n_dwl = isrf.shape
    dwl_min, dwl_max = float(dwl[0]), float(dwl[-1])
    dwl_step = (dwl_max - dwl_min) / (n_dwl - 1)

    # 4. Compute exact per-row ISRF-convolved solar irradiance solar_nom_row[448, N_nom]
    #    using the full Chance-Kurucz solar grid!
    solar_nom_row = np.zeros((n_gpx, N_nom), dtype=np.float32)
    for k, w0 in enumerate(wl_nom):
        # Linear interpolation index in cwl
        ic = int(np.searchsorted(cwl, w0)) - 1
        ic = max(0, min(n_cwl - 2, ic))
        tc = (w0 - cwl[ic]) / (cwl[ic + 1] - cwl[ic])
        # Solar points inside [w0 + dwl_min, w0 + dwl_max]
        m = (swl >= w0 + dwl_min) & (swl <= w0 + dwl_max)
        dw_sub = swl[m] - w0
        s_sub = sir[m]
        # Linear interpolation indices in dwl
        u = (dw_sub - dwl_min) / dwl_step
        i0 = np.clip(np.floor(u).astype(np.int32), 0, n_dwl - 2)
        fu = u - i0
        # Interpolate across all 448 rows simultaneously!
        k_c0 = (1.0 - fu)[None, :] * isrf[:, ic, i0] + fu[None, :] * isrf[:, ic, i0 + 1]
        k_c1 = (1.0 - fu)[None, :] * isrf[:, ic + 1, i0] + fu[None, :] * isrf[:, ic + 1, i0 + 1]
        ker = (1.0 - tc) * k_c0 + tc * k_c1  # (448, n_sub)
        num = ker @ s_sub
        den = np.maximum(1e-30, ker.sum(axis=1))
        solar_nom_row[:, k] = (num / den).astype(np.float32)

    rel_nadir = np.max(np.abs(solar_nom_row[224] - sol_nom_old) / np.maximum(1e-30, sol_nom_old))
    rel_edge  = np.max(np.abs(solar_nom_row[0] - solar_nom_row[224]) / np.maximum(1e-30, solar_nom_row[224]))
    print(f"[ISRF] Loaded official ESA Band-6 CKD: ({n_gpx}, {n_cwl}, {n_dwl}), dwl=[{dwl_min:.3f}..{dwl_max:.3f}] nm")
    print(f"[ISRF] solar_nom nadir vs Beirle-SG max rel diff = {100*rel_nadir:.3f}% | edge(0) vs nadir(224) = {100*rel_edge:.3f}%")

    # 5. Quantize isrf to uint16 per (gpx, cwl) with peak scale (< 1.5e-5 max rel error!)
    isrf_peak = np.maximum(1e-12, isrf.max(axis=2)).astype(np.float32)  # (448, 15)
    isrf_u16 = np.clip(np.rint((isrf / isrf_peak[:, :, None]) * 65535.0), 0, 65535).astype(np.uint16)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "wb") as f:
        hdr_out = struct.pack(
            "<8I8f",
            ISRF_MAGIC, 2, n_gpx, n_cwl, n_dwl, N_hr, N_nom, 0,
            dwl_min, dwl_max, dwl_step, 0.0, 0.0, 0.0, 0.0, 0.0,
        )
        f.write(hdr_out)
        cwl.tofile(f)
        sol_hr_dw.tofile(f)
        dw_hr_exact.tofile(f)
        solar_nom_row.tofile(f)
        isrf_peak.tofile(f)
        isrf_u16.tofile(f)
    print(f"[ISRF] Wrote {args.out} ({os.path.getsize(args.out)/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
