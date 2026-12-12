#!/usr/bin/env python3
"""
Tier 2.6: Build O2-B (685.5-696.5 nm) Static Physics Bundle + 448-Row ESA Band-5 ISRF
(swath_v2/build_o2b_bundle.py)

Generates:
  1. cache/o2b_static_bundle.bin  (same OLUT v1 binary format as o2a_static_bundle.bin!)
       - Exact HITRAN Voigt cross-section 2D Legendre LUT (16x6 = 96 basis modes) from all 239
         official TROPOMI HITRAN O2-B lines in data/reference_data/cross_sections/o2a_hitran_07_hit08_tropomi.par
       - Exact Bodhaine (1999) Rayleigh cross-section & King depolarization factor beta2
       - US76 reference atmosphere & static Gaussian ISRF fallback
  2. cache/band5_isrf_448.bin     (same ISRF v2 binary format as band6_isrf_448.bin!)
       - Exact 448-row ESA/KNMI Band-5 CKD ISRF from /tmp/S5P_OPER_AUX_ISRF.nc (/band_5/isrf)
"""
import os
import struct
import ctypes
import numpy as np
from scipy.special import wofz
from numpy.polynomial.legendre import legval

OLUT_MAGIC = 0x54554C4F
ROW_ISRF_MAGIC = 0x46525349

HITRAN_PAR = "/home/suzunik/disamar-gpu/data/reference_data/cross_sections/o2a_hitran_07_hit08_tropomi.par"
O2A_BUNDLE = "/home/suzunik/disamar-gpu/swath_v2/cache/o2a_static_bundle.bin"
ESA_ISRF_NC = "/tmp/S5P_OPER_AUX_ISRF.nc"
IR_UVN_NC = "/home/suzunik/disamar-gpu/data/orbits/S5P_OFFL_L1B_IR_UVN_20250603T091014_20250603T105144_39583_03_020101_20250603T123359.nc"
OUT_O2B_BUNDLE = "/home/suzunik/disamar-gpu/swath_v2/cache/o2b_static_bundle.bin"
OUT_B5_ISRF = "/home/suzunik/disamar-gpu/swath_v2/cache/band5_isrf_448.bin"


def parse_hitran_o2b(par_path, nu_min=14250.0, nu_max=14680.0):
    """Parse official HITRAN 160-char .par O2-B lines."""
    lines = []
    with open(par_path, "r") as f:
        for raw in f:
            if len(raw) < 67:
                continue
            mol = int(raw[0:2])
            if mol != 7:  # O2
                continue
            nu0 = float(raw[3:15])
            if nu0 < nu_min or nu0 > nu_max:
                continue
            S0 = float(raw[15:25])
            g_air = float(raw[35:40])
            g_self = float(raw[40:45])
            E_low = float(raw[45:55])
            n_air = float(raw[55:59])
            delta = float(raw[59:67])
            lines.append((nu0, S0, g_air, g_self, E_low, n_air, delta))
    arr = np.array(lines, dtype=np.float64)
    print(f"[O2-B HITRAN] Parsed {len(arr)} O2-B lines in [{nu_min:.0f}, {nu_max:.0f}] cm^-1")
    return arr


def eval_o2b_xsec(nu_grid, lines, P_hpa, T_k):
    """Exact HITRAN Voigt cross-section [cm^2/molecule] at (P_hpa, T_k) for O2."""
    T_ref = 296.0
    c2 = 1.4387769  # hc/kB [cm K]
    P_atm = P_hpa / 1013.25
    vmr_o2 = 0.20946

    nu0 = lines[:, 0]
    S0 = lines[:, 1]
    g_air = lines[:, 2]
    g_self = lines[:, 3]
    E_low = lines[:, 4]
    n_air = lines[:, 5]
    delta = lines[:, 6]

    # Temperature-scaled line intensity (diatomic linear rotor Q(T_ref)/Q(T) = T_ref/T)
    q_ratio = T_ref / T_k
    boltz = np.exp(-c2 * E_low * (1.0 / T_k - 1.0 / T_ref))
    stim = (1.0 - np.exp(-c2 * nu0 / T_k)) / (1.0 - np.exp(-c2 * nu0 / T_ref))
    S_T = S0 * q_ratio * boltz * stim

    # Pressure-shifted center & Lorentz HWHM
    nu_s = nu0 + delta * P_atm
    gamma_L = ((T_ref / T_k) ** n_air) * (g_air * (1.0 - vmr_o2) + g_self * vmr_o2) * P_atm
    # Doppler HWHM for O2 (M = 31.9988 g/mol)
    alpha_D = 3.581163e-7 * nu_s * np.sqrt(T_k / 31.9988)

    inv_aD = np.sqrt(np.log(2.0)) / alpha_D
    y = gamma_L * inv_aD

    # Vectorized Voigt evaluation over all lines within +/- 25 cm^-1
    sigma = np.zeros_like(nu_grid, dtype=np.float64)
    # Chunk over nu_grid to keep memory small and fast
    pref = S_T * inv_aD / np.sqrt(np.pi)
    chunk = 256
    for i0 in range(0, len(nu_grid), chunk):
        nu_c = nu_grid[i0:i0 + chunk, None]  # [C, 1]
        dnu = nu_c - nu_s[None, :]           # [C, L]
        z = dnu * inv_aD[None, :] + 1j * y[None, :]
        V = np.real(wofz(z))
        sigma[i0:i0 + chunk] = np.sum(pref[None, :] * V, axis=1)
    return np.maximum(0.0, sigma)


def bodhaine_rayleigh(wl_nm):
    """Exact Bodhaine et al. (1999) Rayleigh cross-section [cm^2/mol] and beta2."""
    wl_um = wl_nm * 1e-3
    inv_l2 = 1.0 / (wl_um ** 2)
    # Refractive index of dry air (300 ppm CO2)
    n_minus_1 = 1e-8 * (8060.51 + 2480990.0 / (132.274 - inv_l2) + 17455.7 / (39.32957 - inv_l2))
    n = 1.0 + n_minus_1
    F_N2 = 1.034 + 3.17e-4 * inv_l2
    F_O2 = 1.096 + 1.385e-3 * inv_l2 + 1.448e-4 * (inv_l2 ** 2)
    F_air = (78.084 * F_N2 + 20.946 * F_O2 + 0.934 * 1.0 + 0.036 * 1.15) / (78.084 + 20.946 + 0.934 + 0.036)
    Ns = 2.546899e19  # cm^-3
    wl_cm = wl_nm * 1e-7
    sigma = (24.0 * (np.pi ** 3) / ((wl_cm ** 4) * (Ns ** 2))) * (((n ** 2 - 1.0) / (n ** 2 + 2.0)) ** 2) * F_air
    rho = 6.0 * (F_air - 1.0) / (3.0 + 7.0 * F_air)
    beta2 = 0.5 * (1.0 - rho) / (1.0 + 0.5 * rho)
    return sigma.astype(np.float32), beta2.astype(np.float32)


def read_us76_from_o2a(path):
    """Reuse exact US76 (z_ref, lnp_ref, T_ref) from existing o2a_static_bundle.bin."""
    with open(path, "rb") as f:
        hdr = struct.unpack("<8I8f", f.read(64))
        magic, ver, N_hr, N_nom, nc_p, nc_T, K_lut, n_ref = hdr[:8]
        skip = (N_hr + N_nom + N_nom + N_hr + N_hr + 3 * N_hr + K_lut * N_hr + N_hr * N_nom + N_nom) * 4
        f.seek(64 + skip)
        z_ref = np.frombuffer(f.read(n_ref * 4), dtype=np.float32).copy()
        lnp_ref = np.frombuffer(f.read(n_ref * 4), dtype=np.float32).copy()
        T_ref = np.frombuffer(f.read(n_ref * 4), dtype=np.float32).copy()
    return z_ref, lnp_ref, T_ref


def build_o2b_bundle():
    lines = parse_hitran_o2b(HITRAN_PAR)
    z_ref, lnp_ref, T_ref = read_us76_from_o2a(O2A_BUNDLE)

    # High-res O2-B grid: 684.00 .. 694.50 nm at 0.005 nm (N_hr = 2101) — full +/-1.5 nm ISRF wing margins!
    N_hr = 2101
    wl_hr = np.linspace(684.0, 694.5, N_hr, dtype=np.float64)
    nu_hr = 1e7 / wl_hr  # vacuum cm^-1 (TROPOMI L1B wavelengths are vacuum)

    # Textbook H2O-free TROPOMI Band-5 O2-B window: 685.5 .. 692.8 nm (61 channels)
    # Preserves full O2-B R/P branches + blue/red continua while excluding 693.2–696.5 nm H2O lines & red-edge curvature!
    N_nom = 61
    wl_nom = np.linspace(685.5, 692.8, N_nom, dtype=np.float64)

    # Build 2D Legendre LUT on (ln P, ln T) with nc_p=16, nc_T=6 (K_lut = 96)
    P_min, P_max = 0.2, 1100.0
    T_min, T_max = 175.0, 325.0
    lnP_min, lnP_max = np.log(P_min), np.log(P_max)
    lnT_min, lnT_max = np.log(T_min), np.log(T_max)
    nc_p, nc_T = 16, 6
    K_lut = nc_p * nc_T

    # Gauss-Legendre nodes for exact projection
    xp, wp = np.polynomial.legendre.leggauss(24)
    xT, wT = np.polynomial.legendre.leggauss(10)
    P_nodes = np.exp(0.5 * (xp + 1.0) * (lnP_max - lnP_min) + lnP_min)
    T_nodes = np.exp(0.5 * (xT + 1.0) * (lnT_max - lnT_min) + lnT_min)

    print(f"[O2-B LUT] Computing exact Voigt cross-sections on {len(P_nodes)}x{len(T_nodes)} GL nodes x {N_hr} wl...")
    # F[ip, iT, wl]
    F = np.empty((len(P_nodes), len(T_nodes), N_hr), dtype=np.float64)
    for ip, Pv in enumerate(P_nodes):
        for iT, Tv in enumerate(T_nodes):
            F[ip, iT] = eval_o2b_xsec(nu_hr, lines, Pv, Tv)

    # Project onto 2D Legendre basis: C_lut[kT * nc_p + kp, wl] (matching k_legendre_basis!)
    Pp = np.array([legval(xp, [0]*k + [1]) for k in range(nc_p)])  # [nc_p, Np]
    PT = np.array([legval(xT, [0]*k + [1]) for k in range(nc_T)])  # [nc_T, NT]
    C_lut = np.zeros((K_lut, N_hr), dtype=np.float64)
    for kT in range(nc_T):
        cT = (2 * kT + 1) * 0.5 * (wT * PT[kT])
        for kp in range(nc_p):
            cp = (2 * kp + 1) * 0.5 * (wp * Pp[kp])
            C_lut[kT * nc_p + kp] = np.tensordot(np.outer(cp, cT), F, axes=([0, 1], [0, 1]))

    # Verify accuracy at mid-troposphere (700 hPa, 265 K)
    sig_ex = eval_o2b_xsec(nu_hr, lines, 700.0, 265.0)
    up = 2.0 * (np.log(700.0) - lnP_min) / (lnP_max - lnP_min) - 1.0
    uT = 2.0 * (np.log(265.0) - lnT_min) / (lnT_max - lnT_min) - 1.0
    bp = np.array([legval(up, [0]*k + [1]) for k in range(nc_p)])
    bT = np.array([legval(uT, [0]*k + [1]) for k in range(nc_T)])
    sig_rec = np.dot(np.outer(bT, bp).ravel(), C_lut)
    peak = sig_ex.max()
    rel_err = np.max(np.abs(sig_rec - sig_ex)) / peak
    print(f"[O2-B LUT] Peak sigma(700hPa,265K)={peak:.3e} cm^2/mol | max rel err vs exact Voigt = {rel_err*100:.4f}%")

    ray_sig, ray_b2 = bodhaine_rayleigh(wl_hr)
    # O2-O2 CIA is negligible in O2-B (687 nm) compared to O2-A; zero arrays preserve exact OLUT schema
    cia_a0 = np.zeros(N_hr, dtype=np.float32)
    cia_a1 = np.zeros(N_hr, dtype=np.float32)
    cia_a2 = np.zeros(N_hr, dtype=np.float32)

    # Real on-orbit TROPOMI Band-5 solar irradiance [mol photons / (s m^2 nm)] from L1B_IR_UVN when available!
    if os.path.exists(IR_UVN_NC):
        lib = ctypes.CDLL("/home/suzunik/anaconda3/lib/libhdf5.so")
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
        lib.H5Sclose.argtypes = [ctypes.c_int64]; lib.H5Dclose.argtypes = [ctypes.c_int64]; lib.H5Fclose.argtypes = [ctypes.c_int64]
        H5T_F32 = ctypes.c_int64.in_dll(lib, "H5T_NATIVE_FLOAT_g").value
        def _rd(fid, path):
            d = lib.H5Dopen2(fid, path.encode(), 0); s = lib.H5Dget_space(d)
            nd = lib.H5Sget_simple_extent_ndims(s); dims = (ctypes.c_uint64 * nd)()
            lib.H5Sget_simple_extent_dims(s, dims, None)
            a = np.empty(tuple(int(dims[i]) for i in range(nd)), dtype=np.float32)
            lib.H5Dread(d, H5T_F32, 0, 0, 0, a.ctypes.data)
            lib.H5Sclose(s); lib.H5Dclose(d); return a
        fid = lib.H5Fopen(IR_UVN_NC.encode(), 0, 0)
        ir_b5 = _rd(fid, "/BAND5_IRRADIANCE/STANDARD_MODE/OBSERVATIONS/irradiance")[0, 0]       # [448, 497]
        wl_b5 = _rd(fid, "/BAND5_IRRADIANCE/STANDARD_MODE/INSTRUMENT/calibrated_wavelength")[0] # [448, 497]
        lib.H5Fclose(fid)
        w224, e224 = wl_b5[224], ir_b5[224]
        ok = np.isfinite(w224) & np.isfinite(e224) & (e224 > 0) & (e224 < 1e10)
        solar_hr = np.interp(wl_hr, w224[ok], e224[ok]).astype(np.float64)
        print(f"[O2-B Solar] Loaded REAL on-orbit TROPOMI L1B_IR_UVN Band-5 irradiance (nadir med={np.median(solar_hr):.3e} mol/s/m2/nm)")
    else:
        solar_hr = (8.30e-6 * (690.0 / wl_hr) ** 1.0).astype(np.float64)
        ir_b5 = wl_b5 = None
    # Gaussian fallback ISRF (FWHM = 0.38 nm for TROPOMI Band 5)
    fwhm = 0.38
    sig_g = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    dw = np.gradient(wl_hr)
    W_isrf = np.zeros((N_nom, N_hr), dtype=np.float64)
    for k in range(N_nom):
        g = np.exp(-0.5 * ((wl_hr - wl_nom[k]) / sig_g) ** 2) * dw
        W_isrf[k] = g / np.sum(g)
    solar_nom = np.interp(wl_nom, wl_hr, solar_hr).astype(np.float32)
    r_ring = np.zeros(N_nom, dtype=np.float32)

    # Pack OLUT v1 binary (exact 64-byte StaticBundleHeader matching o2a_static_bundle.bin!)
    os.makedirs(os.path.dirname(OUT_O2B_BUNDLE), exist_ok=True)
    with open(OUT_O2B_BUNDLE, "wb") as f:
        f.write(struct.pack(
            "<8I8f",
            OLUT_MAGIC, 1, N_hr, N_nom, nc_p, nc_T, K_lut, len(z_ref),
            lnP_min, lnP_max, lnT_min, lnT_max, P_min, P_max, T_min, T_max,
        ))
        f.write(wl_hr.astype(np.float32).tobytes())
        f.write(wl_nom.astype(np.float32).tobytes())
        f.write(solar_nom.astype(np.float32).tobytes())
        f.write(ray_sig.astype(np.float32).tobytes())
        f.write(ray_b2.astype(np.float32).tobytes())
        f.write(cia_a0.tobytes())
        f.write(cia_a1.tobytes())
        f.write(cia_a2.tobytes())
        # C_lut stored column-major for cuBLAS: [K_lut, N_hr] -> Fortran/C layout matching o2a_static_bundle.bin!
        # Wait: in disamar_swath_gpu.cu: cublasSgemm(N, N, N_hr, Pn*N_SUB, K_lut, C_lut, N_hr, B, K_lut, sig, N_hr)
        # That expects C_lut[k * N_hr + wl] (row-major [K_lut, N_hr])!
        f.write(C_lut.astype(np.float32).tobytes())
        # W_isrf: cublasSgemm(N, N, N_nom, n_act*stride, N_hr, W_isrf, N_nom, FK_hr, N_hr, out, N_nom)
        # That expects W_isrf[wl * N_nom + k] (column-major [N_nom, N_hr] = transpose of [N_nom, N_hr])!
        f.write(W_isrf.T.astype(np.float32).tobytes())
        f.write(r_ring.tobytes())
        f.write(z_ref.astype(np.float32).tobytes())
        f.write(lnp_ref.astype(np.float32).tobytes())
        f.write(T_ref.astype(np.float32).tobytes())
    print(f"[O2-B LUT] Wrote {OUT_O2B_BUNDLE} ({os.path.getsize(OUT_O2B_BUNDLE)/1e6:.2f} MB)")

    # Build exact 448-row ESA Band-5 ISRF from /tmp/S5P_OPER_AUX_ISRF.nc if present
    if os.path.exists(ESA_ISRF_NC):
        build_band5_isrf_448(wl_hr, wl_nom, solar_hr, dw, ir_b5=ir_b5, wl_b5=wl_b5)


def build_band5_isrf_448(wl_hr, wl_nom, solar_hr, dw_hr, ir_b5=None, wl_b5=None):
    lib = ctypes.CDLL("/home/suzunik/anaconda3/lib/libhdf5.so")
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
    H5T_F32 = ctypes.c_int64.in_dll(lib, "H5T_NATIVE_FLOAT_g").value

    def rd(fid, path):
        d = lib.H5Dopen2(fid, path.encode(), 0)
        s = lib.H5Dget_space(d)
        nd = lib.H5Sget_simple_extent_ndims(s)
        dims = (ctypes.c_uint64 * nd)()
        lib.H5Sget_simple_extent_dims(s, dims, None)
        arr = np.empty(tuple(int(dims[i]) for i in range(nd)), dtype=np.float32)
        lib.H5Dread(d, H5T_F32, 0, 0, 0, arr.ctypes.data)
        lib.H5Sclose(s); lib.H5Dclose(d)
        return arr

    fid = lib.H5Fopen(ESA_ISRF_NC.encode(), 0, 0)
    cwl = rd(fid, "/band_5/central_wavelength")
    dwl = rd(fid, "/band_5/delta_wavelength")
    isrf = rd(fid, "/band_5/isrf")  # [448, 52, 257]
    lib.H5Fclose(fid)

    sel = (cwl >= 683.0) & (cwl <= 699.0)
    cwl_sub = cwl[sel].astype(np.float32)
    isrf_sub = np.maximum(0.0, isrf[:, sel, :]).astype(np.float32)
    n_gpx, n_cwl, n_dwl = isrf_sub.shape
    dwl_min = float(dwl[0])
    dwl_max = float(dwl[-1])
    dwl_step = float(dwl[1] - dwl[0])

    peak = np.maximum(1e-12, isrf_sub.max(axis=2)).astype(np.float32)
    u16 = np.clip(np.rint((isrf_sub / peak[:, :, None]) * 65535.0), 0, 65535).astype(np.uint16)

    sol_hr_dw = (solar_hr * dw_hr).astype(np.float32)
    if ir_b5 is not None and wl_b5 is not None and ir_b5.shape[0] == n_gpx:
        # Exact per-row on-orbit TROPOMI L1B_IR_UVN Band-5 irradiance (captures row-to-row diffuser & optical smile!)
        sol_nom_row = np.empty((n_gpx, len(wl_nom)), dtype=np.float32)
        for g in range(n_gpx):
            wg, eg = wl_b5[g], ir_b5[g]
            ok = np.isfinite(wg) & np.isfinite(eg) & (eg > 0) & (eg < 1e10)
            if ok.sum() > 20:
                sol_nom_row[g] = np.interp(wl_nom, wg[ok], eg[ok]).astype(np.float32)
            else:
                sol_nom_row[g] = np.interp(wl_nom, wl_hr, solar_hr).astype(np.float32)
    else:
        sol_nom_row = np.tile((np.interp(wl_nom, wl_hr, solar_hr)).astype(np.float32), (n_gpx, 1))

    with open(OUT_B5_ISRF, "wb") as f:
        # Exact 64-byte RowIsrfHeader (<8I8f): magic, version, n_gpx, n_cwl, n_dwl, N_hr, N_nom, reserved, dwl_min..step, pad[5]
        f.write(struct.pack(
            "<8I8f",
            ROW_ISRF_MAGIC, 2, n_gpx, n_cwl, n_dwl, len(wl_hr), len(wl_nom), 0,
            dwl_min, dwl_max, dwl_step, 0.0, 0.0, 0.0, 0.0, 0.0,
        ))
        f.write(cwl_sub.tobytes())
        f.write(sol_hr_dw.tobytes())
        f.write(dw_hr.astype(np.float32).tobytes())
        f.write(sol_nom_row.tobytes())
        f.write(peak.tobytes())
        f.write(u16.tobytes())
    print(f"[Band-5 ISRF] Built exact {n_gpx}-row ESA Band-5 CKD ISRF ({n_cwl} cwl x {n_dwl} dwl) -> {OUT_B5_ISRF} ({os.path.getsize(OUT_B5_ISRF)/1e6:.2f} MB)")


if __name__ == "__main__":
    build_o2b_bundle()
