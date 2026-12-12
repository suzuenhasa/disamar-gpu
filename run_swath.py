#!/usr/bin/env python3
"""
DISAMAR-GPU Production End-to-End Swath O2-A ALH Retrieval & Imaging Runner
(scripts/run_swath_gpu.py)

Supports:
  1. Compact real L1B cache (--cache data/tropomi_l1b/orbit39588_sample)
  2. Full TROPOMI L1B RA_BD6.nc + L2 AER_LH.nc NetCDF/HDF5 granules (--l1b ... --l2 ...)
  3. Throughput stress-test tiling (--tile-repeat N, clearly labeled)

Streams packed float32 tiles into bin/disamar-swath-gpu (flat ~350 MB VRAM for
1 to 10,000,000+ pixels), saves CSV + NPZ retrieved products, and renders a
swath ALH + spectral-fit PNG!
"""
import argparse
import csv
import json
import os
import struct
import subprocess
import sys
import time
import numpy as np

SWATH_IN_MAGIC  = 0x54415753  # "SWAT"
SWATH_OUT_MAGIC = 0x54554F53  # "SOUT"
N_LAY = 37
N_SUB = 148
KB_CGS = 1.380649e-16
N_AVOGADRO = 6.02214076e23
FILL = 9.96921e36


def ensure_static_lut(swath_dir: str, data_dir: str) -> dict:
    """Load or build cached 2D Legendre (16x6) O2 LUT + solar-weighted Beirle ISRF."""
    cache_path = os.path.join(swath_dir, "cache", "o2a_legendre_lut_16x6.npz")
    if os.path.exists(cache_path):
        d = np.load(cache_path)
        return {k: d[k] for k in d.files}

    # Fast extract from already-validated orbit39588_l1b_fixture.bin if available
    fix_path = os.path.join(os.path.dirname(swath_dir), "experiment", "swath_legendre_rt", "orbit39588_l1b_fixture.bin")
    if not os.path.exists(fix_path):
        raise FileNotFoundError(
            f"Neither {cache_path} nor {fix_path} exists. Build the O2 LUT cache first."
        )
    with open(fix_path, "rb") as f:
        hdr = np.fromfile(f, dtype=np.int32, count=8)
        P, n_lay, n_sub, N_hr, N_nom, nc_p, nc_T, K_lut = [int(x) for x in hdr]
        bnd = np.fromfile(f, dtype=np.float64, count=4)
        wl_hr   = np.fromfile(f, dtype=np.float64, count=N_hr)
        wl_nom  = np.fromfile(f, dtype=np.float64, count=N_nom)
        ray_sig = np.fromfile(f, dtype=np.float64, count=N_hr)
        ray_b2  = np.fromfile(f, dtype=np.float64, count=N_hr)
        cia_a0  = np.fromfile(f, dtype=np.float64, count=N_hr)
        cia_a1  = np.fromfile(f, dtype=np.float64, count=N_hr)
        cia_a2  = np.fromfile(f, dtype=np.float64, count=N_hr)
        C_lut   = np.fromfile(f, dtype=np.float64, count=K_lut * N_hr)
        W_isrf  = np.fromfile(f, dtype=np.float64, count=N_hr * N_nom)

    sol_csv = os.path.join(data_dir, "reference_data", "solar", "o2a_solar_reference_753_778.csv")
    sol_data = np.genfromtxt(sol_csv, delimiter=",", skip_header=1)
    swl, sir = sol_data[:, 0], sol_data[:, 1] * (1.0e4 / N_AVOGADRO)
    fwhm, k_sg = 0.340, 3.03
    w_sg = fwhm / (2.0 * (np.log(2.0) ** (1.0 / k_sg)))
    half_win = 3.0 * fwhm
    solar_nom = np.zeros(N_nom, dtype=np.float64)
    for k, w0 in enumerate(wl_nom):
        m = np.abs(swl - w0) <= half_win
        ker = np.exp(-np.abs((swl[m] - w0) / w_sg) ** k_sg)
        solar_nom[k] = np.sum(ker * sir[m]) / np.sum(ker)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    np.savez_compressed(
        cache_path,
        meta=np.array([N_hr, N_nom, nc_p, nc_T, K_lut], dtype=np.int32),
        bnd=bnd.astype(np.float64),
        wl_hr=wl_hr.astype(np.float32),
        wl_nom=wl_nom.astype(np.float32),
        solar_nom=solar_nom.astype(np.float64),
        ray_sig=ray_sig.astype(np.float32),
        ray_b2=ray_b2.astype(np.float32),
        cia_a0_s=(cia_a0 * 1e40).astype(np.float32),
        cia_a1_s=(cia_a1 * 1e40).astype(np.float32),
        cia_a2_s=(cia_a2 * 1e40).astype(np.float32),
        C_lut=C_lut.astype(np.float32),
        W_isrf=W_isrf.astype(np.float32),
    )
    print(f"[lut] cached static 2D Legendre O2 LUT -> {cache_path}")
    d = np.load(cache_path)
    return {k: d[k] for k in d.files}


def load_ring_spectrum(data_dir: str, wl_nom: np.ndarray) -> np.ndarray:
    """Load operational DISAMAR 4.1.5 fractional Ring/RRS fill-in spectrum on wl_nom."""
    ring_path = os.path.join(data_dir, "reference_data", "ring", "o2a_ring_reference_disamar.dat")
    if not os.path.exists(ring_path):
        return np.zeros(len(wl_nom), dtype=np.float32)
    arr = np.loadtxt(ring_path, comments="#")
    return np.interp(wl_nom.astype(np.float64), arr[:, 0], arr[:, 3]).astype(np.float32)


def build_atmosphere_grid(data_dir: str, surf_p_hpa: np.ndarray, bnd: np.ndarray):
    """Vectorized 37-layer (148-sublayer) retrieval atmosphere with true terrain elevation (AMSL) & altitude-shifted T(z_surf+z_agl)."""
    prof_csv = os.path.join(data_dir, "reference_data", "climatologies", "vendor_config_o2a_profile.csv")
    prof = np.genfromtxt(prof_csv, delimiter=",", skip_header=1)
    z_ref, p_ref, T_ref = prof[:, 0], prof[:, 1], prof[:, 2]
    if z_ref[0] > z_ref[-1]:
        z_ref, p_ref, T_ref = z_ref[::-1], p_ref[::-1], T_ref[::-1]
    lnp_ref = np.log(p_ref)

    # True hydrostatic surface elevation AMSL (km) from surface pressure
    z_surf = np.interp(-np.log(surf_p_hpa), -lnp_ref, z_ref)

    z_edges = np.concatenate([
        np.linspace(0.0, 8.0, 17),
        np.linspace(8.0, 20.0, 13)[1:],
        np.linspace(20.0, 56.0, 10)[1:],
    ])
    gl_x, gl_w = np.polynomial.legendre.leggauss(4)
    gl_u, gl_wt = 0.5 * (gl_x + 1.0), 0.5 * gl_w

    zq = np.zeros(N_SUB, dtype=np.float64)
    dzq = np.zeros(N_SUB, dtype=np.float64)
    for l in range(N_LAY):
        dz_l = z_edges[l + 1] - z_edges[l]
        for q in range(4):
            zq[l * 4 + q] = z_edges[l] + gl_u[q] * dz_l
            dzq[l * 4 + q] = dz_l * gl_wt[q]

    P = len(surf_p_hpa)
    z_amsl = z_surf[:, None] + zq[None, :]
    p_ref_surf = np.exp(np.interp(z_surf, z_ref, lnp_ref))
    sub_T = np.clip(np.interp(z_amsl, z_ref, T_ref), bnd[2], bnd[3]).astype(np.float32)
    sub_P = np.clip(
        surf_p_hpa[:, None] * np.exp(np.interp(z_amsl, z_ref, lnp_ref)) / p_ref_surf[:, None],
        bnd[0], bnd[1],
    ).astype(np.float32)
    sub_dz = np.broadcast_to(dzq[None, :], (P, N_SUB)).astype(np.float32).copy()
    sub_na = ((sub_P.astype(np.float64) * 1000.0) / (KB_CGS * sub_T.astype(np.float64))).astype(np.float32)
    z_lev = np.broadcast_to(z_edges[None, :], (P, N_LAY + 1)).astype(np.float32).copy()
    return z_surf.astype(np.float32), sub_P, sub_T, sub_dz, sub_na, z_lev


def load_from_cache(cache_dir: str, lut: dict, apply_au_scale: bool = True):
    """Load ALL real TROPOMI orbit-39588 pixels from l1b_cache.npz + manifest.json."""
    c = np.load(os.path.join(cache_dir, "l1b_cache.npz"))
    man = json.load(open(os.path.join(cache_dir, "manifest.json")))
    dau2 = float(man.get("earth_sun_distance_au", 1.0)) ** 2 if apply_au_scale else 1.0
    wl_nom = lut["wl_nom"].astype(np.float64)
    solar_nom = lut["solar_nom"].astype(np.float64)
    N_nom = len(wl_nom)

    pix = man["pixels"]
    P = len(pix)
    lat = np.array([float(p["lat"]) for p in pix], dtype=np.float32)
    lon = np.array([float(p["lon"]) for p in pix], dtype=np.float32)
    sza = np.array([float(p["sza"]) for p in pix], dtype=np.float32)
    vza = np.array([float(p["vza"]) for p in pix], dtype=np.float32)
    raa = np.array([float(p["raa"]) for p in pix], dtype=np.float32)
    surf_p = np.array([float(p["surf_p_hpa"]) for p in pix], dtype=np.float64)
    alb = np.array([float(p["albedo"]) for p in pix], dtype=np.float32)
    aod = np.array([float(p["aod"]) for p in pix], dtype=np.float32)
    op_alh_km = np.array([float(p["op_alh_m"]) / 1000.0 for p in pix], dtype=np.float32)
    scanline = np.array([int(p["scanline"]) for p in pix], dtype=np.int32)
    ground_pixel = np.array([int(p["ground_pixel"]) for p in pix], dtype=np.int32)

    y_meas = np.zeros((P, N_nom), dtype=np.float32)
    se_meas = np.zeros((P, N_nom), dtype=np.float32)
    for i, p in enumerate(pix):
        k = p["k"]
        mu0 = np.cos(np.radians(float(p["sza"])))
        wl_row, rad, ndb, ql = c["wl"][k], c["rad"][k], c["noise_db"][k], c["quality_level"][k]
        ok = (rad < FILL) & (wl_row < FILL) & (ndb > -127) & (ql >= 50) & (rad > 0)
        wlv, radv = wl_row[ok], rad[ok]
        snr = np.power(10.0, ndb[ok] / 10.0)
        sigv = radv / np.maximum(snr, 1.0)
        rad_nom = np.interp(wl_nom, wlv, radv)
        sig_nom = np.interp(wl_nom, wlv, sigv)
        y = (np.pi * rad_nom * dau2) / np.maximum(solar_nom * mu0, 1e-30)
        sy = (np.pi * sig_nom * dau2) / np.maximum(solar_nom * mu0, 1e-30)
        se = sy * sy + (0.002 * np.maximum(y, 0.01)) ** 2
        y_meas[i] = y.astype(np.float32)
        se_meas[i] = se.astype(np.float32)

    return dict(
        lat=lat, lon=lon, sza=sza, vza=vza, raa=raa, surf_p=surf_p,
        alb=alb, aod=aod, op_alh_km=op_alh_km, scanline=scanline,
        ground_pixel=ground_pixel, y_meas=y_meas, se_meas=se_meas,
    )


def load_from_netcdf(l1b_path: str, l2_path: str, lut: dict, max_pixels: int, qa_min: float):
    """Single-pass HDF5/NetCDF4 reader for a real TROPOMI S5P L1B RA_BD6 + L2 AER_LH orbit granule."""
    import h5py
    wl_nom = lut["wl_nom"].astype(np.float64)
    solar_nom = lut["solar_nom"].astype(np.float64)
    N_nom = len(wl_nom)

    t0 = time.time()
    with h5py.File(l2_path, "r") as f2:
        P2 = f2["PRODUCT"]
        G2 = P2["SUPPORT_DATA"]["GEOLOCATIONS"]
        I2 = P2["SUPPORT_DATA"]["INPUT_DATA"]
        D2 = P2["SUPPORT_DATA"]["DETAILED_RESULTS"]
        qa = P2["qa_value"][0]
        alh_m = P2["aerosol_mid_height"][0]
        sza2 = G2["solar_zenith_angle"][0]
        vza2 = G2["viewing_zenith_angle"][0]
        saa2 = G2["solar_azimuth_angle"][0]
        vaa2 = G2["viewing_azimuth_angle"][0]
        lat2 = P2["latitude"][0]
        lon2 = P2["longitude"][0]
        sp2 = I2["surface_pressure"][0] / 100.0  # Pa -> hPa
        alb2 = D2["surface_albedo_fitted"][0] if "surface_albedo_fitted" in D2 else I2["surface_albedo"][0]
        aod2 = D2["aerosol_optical_thickness"][0]

        mask = (qa >= qa_min) & (alh_m < 1e20) & (alh_m > 0) & (sza2 < 78.0) & (vza2 < 70.0) & (aod2 > 0.05) & (aod2 < 10.0)
        ys, xs = np.where(mask)
        if max_pixels > 0 and len(ys) > max_pixels:
            step = max(1, len(ys) // max_pixels)
            ys, xs = ys[::step][:max_pixels], xs[::step][:max_pixels]
        P = len(ys)
        print(f"[nc] selected {P:,} valid pixels (qa>={qa_min}) from L2 in {time.time()-t0:.2f}s")

        lat = lat2[ys, xs].astype(np.float32)
        lon = lon2[ys, xs].astype(np.float32)
        sza = sza2[ys, xs].astype(np.float32)
        vza = vza2[ys, xs].astype(np.float32)
        raa = (np.abs(saa2[ys, xs] - vaa2[ys, xs]) % 360.0)
        raa = np.where(raa > 180.0, 360.0 - raa, raa).astype(np.float32)
        surf_p = np.clip(sp2[ys, xs], 500.0, 1050.0).astype(np.float64)
        alb = np.clip(alb2[ys, xs], 0.01, 0.90).astype(np.float32)
        aod = np.clip(aod2[ys, xs], 0.10, 6.00).astype(np.float32)
        op_alh_km = (alh_m[ys, xs] / 1000.0).astype(np.float32)

    t1 = time.time()
    y_meas = np.zeros((P, N_nom), dtype=np.float32)
    se_meas = np.zeros((P, N_nom), dtype=np.float32)
    with h5py.File(l1b_path, "r") as f1:
        OBS = f1["/BAND6_RADIANCE/STANDARD_MODE/OBSERVATIONS"]
        INS = f1["/BAND6_RADIANCE/STANDARD_MODE/INSTRUMENT"]
        wl_grid = INS["nominal_wavelength"][0]  # [n_gpx, n_spec]
        # Read unique scanlines in chunks for sequential HDF5 speed
        uniq_scans = np.unique(ys)
        scan_to_idx = {}
        for idx, sc in enumerate(ys):
            scan_to_idx.setdefault(int(sc), []).append(idx)
        for sc in uniq_scans:
            rad_row = OBS["radiance"][0, sc]
            ndb_row = OBS["radiance_noise"][0, sc]
            ql_row = OBS["quality_level"][0, sc]
            for idx in scan_to_idx[int(sc)]:
                gx = int(xs[idx])
                mu0 = np.cos(np.radians(float(sza[idx])))
                wl_r, rad, ndb, ql = wl_grid[gx], rad_row[gx], ndb_row[gx], ql_row[gx]
                ok = (rad < FILL) & (wl_r < FILL) & (ndb > -127) & (ql >= 50) & (rad > 0)
                if np.sum(ok) < 20:
                    se_meas[idx] = 1.0
                    continue
                snr = np.power(10.0, ndb[ok] / 10.0)
                sigv = rad[ok] / np.maximum(snr, 1.0)
                rad_nom = np.interp(wl_nom, wl_r[ok], rad[ok])
                sig_nom = np.interp(wl_nom, wl_r[ok], sigv)
                y = (np.pi * rad_nom) / np.maximum(solar_nom * mu0, 1e-30)
                sy = (np.pi * sig_nom) / np.maximum(solar_nom * mu0, 1e-30)
                se = sy * sy + (0.002 * np.maximum(y, 0.01)) ** 2
                y_meas[idx] = y.astype(np.float32)
                se_meas[idx] = se.astype(np.float32)
    print(f"[nc] extracted {P:,} L1B spectra in {time.time()-t1:.2f}s")
    return dict(
        lat=lat, lon=lon, sza=sza, vza=vza, raa=raa, surf_p=surf_p,
        alb=alb, aod=aod, op_alh_km=op_alh_km, scanline=ys.astype(np.int32),
        ground_pixel=xs.astype(np.int32), y_meas=y_meas, se_meas=se_meas,
    )


def pack_swath_input(swath_path: str, lut: dict, r_ring: np.ndarray, data: dict,
                     sub_P, sub_T, sub_dz, sub_na, z_lev, inv_sa, c_rrs_prior: float = 0.0):
    """Write version-2 float32 streaming .swath file (6-state OE with Ring + wavelength shift)."""
    N_hr, N_nom, nc_p, nc_T, K_lut = [int(x) for x in lut["meta"]]
    bnd = lut["bnd"]
    P = len(data["sza"])

    x_prior = np.zeros((P, 6), dtype=np.float32)
    x_prior[:, 0] = 2.0
    x_prior[:, 1] = np.log(np.clip(data["aod"], 0.05, 6.0))
    x_prior[:, 2] = np.clip(data["alb"], 0.005, 0.85)
    x_prior[:, 3] = 0.0
    x_prior[:, 4] = c_rrs_prior
    x_prior[:, 5] = 0.0

    # Blind height initialization (z_init = 2.5 km AGL — NEVER seeded from op_alh!)
    x_init = x_prior.copy()
    x_init[:, 0] = 2.5
    x_init[:, 1] = np.log(np.clip(data["aod"], 0.06, 5.0))

    with open(swath_path, "wb") as f:
        hdr = struct.pack(
            "<10I10f",
            SWATH_IN_MAGIC, 2, P, N_LAY, N_SUB, N_hr, N_nom, nc_p, nc_T, K_lut,
            float(np.log(bnd[0])), float(np.log(bnd[1])), float(np.log(bnd[2])), float(np.log(bnd[3])),
            float(inv_sa[0]), float(inv_sa[1]), float(inv_sa[2]), float(inv_sa[3]),
            float(inv_sa[4]), float(inv_sa[5]),
        )
        f.write(hdr)
        for key in ["wl_hr", "wl_nom", "ray_sig", "ray_b2", "cia_a0_s", "cia_a1_s", "cia_a2_s", "C_lut", "W_isrf"]:
            lut[key].astype(np.float32).tofile(f)
        r_ring.astype(np.float32).tofile(f)

        # Pack contiguous per-pixel float32 matrix [P, pix_floats] in chunks
        chunk = 4096
        for i0 in range(0, P, chunk):
            i1 = min(P, i0 + chunk)
            block = np.concatenate([
                data["sza"][i0:i1, None],
                data["vza"][i0:i1, None],
                data["raa"][i0:i1, None],
                x_init[i0:i1],
                x_prior[i0:i1],
                sub_P[i0:i1],
                sub_T[i0:i1],
                sub_dz[i0:i1],
                sub_na[i0:i1],
                z_lev[i0:i1],
                data["y_meas"][i0:i1],
                data["se_meas"][i0:i1],
            ], axis=1).astype(np.float32)
            block.tofile(f)


def read_swath_output(out_path: str):
    """Read v2 .swathout binary output ([z_mid_agl, aod, A0, A1, c_rrs, dl_nm, chi2_dof, n_iter])."""
    with open(out_path, "rb") as f:
        magic, ver, P, N_nom, has_spec, mode_id, elapsed, tput = struct.unpack("<6I2f", f.read(32))
        assert magic == SWATH_OUT_MAGIC and ver == 2, f"Bad output header: {hex(magic)} v{ver}"
        wl_nom = np.fromfile(f, dtype=np.float32, count=N_nom)
        rec_w = 8 + (N_nom if has_spec else 0)
        raw = np.fromfile(f, dtype=np.float32, count=P * rec_w).reshape(P, rec_w)
    states = raw[:, :8]  # [z_mid_agl, aod, A0, A1, c_rrs, dl_nm, chi2_dof, n_iter]
    spectra = raw[:, 8:] if has_spec else None
    return dict(P=P, N_nom=N_nom, mode_id=mode_id, elapsed=elapsed, tput=tput, wl_nom=wl_nom, states=states, spectra=spectra)


def render_swath_png(png_path: str, data: dict, z_surf: np.ndarray, res: dict, mode: str, subtitle_note: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    P = res["P"]
    op = data["op_alh_km"]
    gp = res["states"][:, 0] + z_surf  # AMSL to match operational KNMI L2!
    aod_r = res["states"][:, 1]
    lat, lon = data["lat"], data["lon"]
    med_err = float(np.median(np.abs(gp - op)))
    bias = float(np.median(gp - op))
    corr = float(np.corrcoef(op, gp)[0, 1]) if P > 1 else 1.0

    fig = plt.figure(figsize=(17, 10.5), dpi=150, facecolor="#0f1117")
    gs = gridspec.GridSpec(2, 3, width_ratios=[1.1, 1.1, 1.15], height_ratios=[1.1, 1.0],
                           wspace=0.28, hspace=0.35, left=0.05, right=0.97, top=0.86, bottom=0.07)
    plt.rcParams.update({
        "text.color": "#e6edf3", "axes.labelcolor": "#e6edf3",
        "xtick.color": "#c9d1d9", "ytick.color": "#c9d1d9",
        "axes.edgecolor": "#30363d", "axes.facecolor": "#161b22",
        "grid.color": "#262c36", "grid.alpha": 0.7,
    })
    fig.suptitle(
        f"DISAMAR-GPU Production Swath Retrieval ({mode.upper()}) — {P:,} Pixels in {res['elapsed']:.2f}s ({res['tput']:,.0f} retrieved px/s)",
        fontsize=14, fontweight="bold", color="#ffffff", y=0.96
    )
    fig.text(0.5, 0.92, subtitle_note, ha="center", fontsize=10, color="#8b949e")

    # Map subsampling for huge swaths
    step = max(1, P // 20000)
    ms = 42 if P <= 500 else (8 if P <= 5000 else 3)

    ax1 = fig.add_subplot(gs[0, 0])
    sc1 = ax1.scatter(lon[::step], lat[::step], c=np.clip(op[::step], 0, 6), cmap="turbo", s=ms, vmin=0, vmax=6)
    ax1.set_title("Operational KNMI TROPOMI L2 ALH", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Longitude (°E)"); ax1.set_ylabel("Latitude (°N)"); ax1.grid(True, linestyle="--")
    plt.colorbar(sc1, ax=ax1, pad=0.02, fraction=0.046).set_label("ALH (km)")

    ax2 = fig.add_subplot(gs[0, 1])
    sc2 = ax2.scatter(lon[::step], lat[::step], c=np.clip(gp[::step], 0, 6), cmap="turbo", s=ms, vmin=0, vmax=6)
    ax2.set_title(f"DISAMAR-GPU Retrieved ALH (AMSL)\n(Med |ΔALH|={med_err:.2f} km, bias={bias:+.2f}, r={corr:.3f})", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Longitude (°E)"); ax2.set_ylabel("Latitude (°N)"); ax2.grid(True, linestyle="--")
    plt.colorbar(sc2, ax=ax2, pad=0.02, fraction=0.046).set_label("ALH AMSL (km)")

    ax3 = fig.add_subplot(gs[0, 2])
    sc3 = ax3.scatter(lon[::step], lat[::step], c=np.clip(aod_r[::step], 0, 4), cmap="magma", s=ms, vmin=0, vmax=4)
    ax3.set_title("DISAMAR-GPU Retrieved AOD (760 nm)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Longitude (°E)"); ax3.set_ylabel("Latitude (°N)"); ax3.grid(True, linestyle="--")
    plt.colorbar(sc3, ax=ax3, pad=0.02, fraction=0.046).set_label("AOD")

    # Bottom-left: Spectra (if saved)
    ax4 = fig.add_subplot(gs[1, 0:2])
    if res["spectra"] is not None:
        wl = res["wl_nom"]
        picks = [i for i in [25, 75, 90] if i < P] or [0]
        cols = [("#58a6ff", "#a5d6ff"), ("#3fb950", "#7ee787"), ("#f78166", "#ffa198")]
        for (cf, co), idx in zip(cols, picks):
            y_o, y_f = data["y_meas"][idx], res["spectra"][idx]
            rms = 100.0 * np.sqrt(np.mean((y_f - y_o) ** 2) / np.maximum(1e-12, np.mean(y_o ** 2)))
            ax4.plot(wl, y_o, "o", ms=2.4, color=co, alpha=0.65)
            ax4.plot(wl, y_f, "-", lw=1.7, color=cf,
                     label=f"px_{idx:05d} (lat {lat[idx]:+.1f}°): op={op[idx]:.2f} → GPU={gp[idx]:.2f} km (RMS {rms:.2f}%)")
        ax4.set_title("Real TROPOMI L1B Measured (dots) vs GPU-Retrieved O2-A Spectra (lines)", fontsize=11, fontweight="bold")
        ax4.set_xlabel("Wavelength (nm)"); ax4.set_ylabel("TOA Reflectance π L / (E₀ μ₀)")
        ax4.set_xlim(wl[0], wl[-1]); ax4.grid(True, linestyle="--")
        ax4.legend(loc="lower right", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=9)
    else:
        ax4.hist(gp - op, bins=40, range=(-3, 3), color="#58a6ff", alpha=0.8)
        ax4.set_title("ALH Residual Distribution (GPU − KNMI L2)", fontsize=11, fontweight="bold")
        ax4.set_xlabel("ΔALH (km)"); ax4.set_ylabel("Pixel Count"); ax4.grid(True, linestyle="--")

    # Bottom-right: Scatter vs KNMI L2
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.plot([0, 6.5], [0, 6.5], "--", color="#58a6ff", lw=1.4, label="1:1 vs KNMI L2")
    ax5.fill_between([0, 6.5], [0, 5.5], [1.0, 7.5], color="#58a6ff", alpha=0.09, label="±1.0 km")
    sc5 = ax5.scatter(op[::step], gp[::step], c=np.clip(data["alb"][::step], 0, 0.5), cmap="viridis", s=ms, alpha=0.85)
    ax5.set_xlim(0, 6.5); ax5.set_ylim(0, 6.5)
    ax5.set_title("GPU-Retrieved vs Operational KNMI L2 ALH", fontsize=11, fontweight="bold")
    ax5.set_xlabel("Operational KNMI L2 ALH (km)"); ax5.set_ylabel("GPU-Retrieved ALH (km)")
    ax5.grid(True, linestyle="--")
    ax5.legend(loc="upper left", frameon=True, facecolor="#0d1117", edgecolor="#30363d", fontsize=9)
    plt.colorbar(sc5, ax=ax5, pad=0.02, fraction=0.046).set_label("Surface Albedo")

    plt.savefig(png_path, dpi=150, facecolor=fig.get_facecolor())
    print(f"[plot] saved {png_path}")


def main():
    ap = argparse.ArgumentParser(description="DISAMAR-GPU v2 Standalone Swath O2-A ALH Retrieval Runner")
    ap.add_argument("--data-dir", default=None, help="Path to reference/L1B data dir (default: ../data)")
    ap.add_argument("--cache", default=None, help="Directory with l1b_cache.npz + manifest.json (default: <data-dir>/tropomi_l1b/orbit39588_sample)")
    ap.add_argument("--l1b", default=None, help="Real S5P L1B RA_BD6.nc granule (overrides --cache)")
    ap.add_argument("--l2", default=None, help="Optional matching S5P L2 AER_LH.nc granule (omit for pure-L1B standalone mode)")
    ap.add_argument("--cloud", default=None, help="Optional S5P L2 CLOUD.nc granule for pure-L1B cloud screening")
    ap.add_argument("--met", default=None, help="Optional synoptic ECMWF/ERA5 .metbin file (from fetch_met.py)")
    ap.add_argument("--nc-out", default=None, help="Optional CF-1.8 NetCDF4 L2 output path (e.g. out/orbit_l2.nc)")
    ap.add_argument("--stokes", type=int, choices=[1, 3], default=1, help="Stokes dimension: 1=scalar, 3=polarized [I,Q,U] vector RT")
    ap.add_argument("--cloud-refl-max", type=float, default=0.44, help="Pure-L1B continuum reflectance cloud threshold")
    ap.add_argument("--no-met", action="store_true", help="Disable per-pixel AFGL/ECMWF meteorology (use static US76)")
    ap.add_argument("--n", type=int, default=0, help="Max pixels to extract from NetCDF (0 = ALL valid pixels)")
    ap.add_argument("--qa-min", type=float, default=0.5, help="Min L2 qa_value when reading NetCDF")
    ap.add_argument("--tile-repeat", type=int, default=1, help="Repeat cached pixels K times for throughput stress-test")
    ap.add_argument("--mode", choices=["warp6", "balanced8", "gold10"], default="warp6")
    ap.add_argument("--task", choices=["retrieve", "forward"], default="retrieve")
    ap.add_argument("--max-iter", type=int, default=6)
    ap.add_argument("--tile", type=int, default=128)
    ap.add_argument("--no-au-scale", action="store_true", help="Disable Earth-Sun distance AU^2 scaling")
    ap.add_argument("--fit-ring", action="store_true", help="Fit per-pixel DISAMAR Ring fill-in scale c_rrs")
    ap.add_argument("--no-shift", action="store_true", help="Disable per-pixel wavelength shift dl_nm fit (enabled by default)")
    ap.add_argument("--no-spectra", action="store_true", help="Skip saving full spectra (faster disk I/O on 100k+ swaths)")
    ap.add_argument("--out-dir", default=None, help="Output directory (default: swath_v2/out/<mode>)")
    args = ap.parse_args()

    swath_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = args.data_dir or os.path.join(os.path.dirname(swath_dir), "data")
    cache_dir = args.cache or os.path.join(data_dir, "tropomi_l1b", "orbit39588_sample")
    out_dir = args.out_dir or os.path.join(swath_dir, "out", f"{args.mode}_{args.task}")
    bin_path = os.path.join(swath_dir, "bin", "disamar-swath-gpu")
    if not os.path.exists(bin_path):
        print("[build] bin/disamar-swath-gpu missing, building via build.sh ...")
        subprocess.check_call(["bash", os.path.join(swath_dir, "build.sh")])

    os.makedirs(out_dir, exist_ok=True)
    if args.l1b:
        # Direct native C++/CUDA+libhdf5 double-buffered streaming path (zero h5py, zero temp .swath!)
        lut_bin = os.path.join(swath_dir, "cache", "o2a_static_bundle.bin")
        orbit_out = os.path.join(out_dir, "orbit_output.orbitout")
        cmd = [
            bin_path, "--l1b", args.l1b, "--lut", lut_bin, "--out", orbit_out,
            "--mode", args.mode, "--stokes", str(args.stokes), "--task", args.task,
            "--max-iter", str(args.max_iter), "--tile", str(args.tile),
            "--qa-min", str(args.qa_min), "--cloud-refl-max", str(args.cloud_refl_max),
            "--max-pixels", str(args.n),
            "--write-spectra", "0" if args.no_spectra else "1",
            "--fit-ring", "1" if args.fit_ring else "0",
            "--fit-shift", "0" if args.no_shift else "1",
            "--au-scale", "0" if args.no_au_scale else "1",
            "--use-met", "0" if args.no_met else "1",
        ]
        if args.l2:
            cmd += ["--l2", args.l2]
        if args.cloud:
            cmd += ["--cloud", args.cloud]
        if args.met:
            cmd += ["--met", args.met]
        if args.nc_out:
            cmd += ["--nc-out", args.nc_out]
        subprocess.check_call(cmd)
        if args.task == "retrieve":
            import plot_orbit
            out = plot_orbit.read_orbit_output(orbit_out)
            op, gp = out["op_alh_km"], out["gpu_alh_amsl_km"]
            valid_op = np.isfinite(op) & (op > -10.0) & (op < 100.0)
            if valid_op.sum() > 1:
                err = gp[valid_op] - op[valid_op]
                corr = float(np.corrcoef(op[valid_op], gp[valid_op])[0, 1])
                print(f"[eval] P={out['P']:,} | med |ALH_gpu - ALH_op| = {np.median(np.abs(err)):.3f} km | bias = {np.median(err):+.3f} km | r = {corr:.4f} | med_chi2 = {np.median(out['chi2_dof']):.1f} | avg_iter = {out['n_iter'].mean():.2f}")
            else:
                print(f"[eval] Pure-L1B P={out['P']:,} | med ALH={np.median(gp):.2f} km | med AOD={np.median(out['gpu_aod']):.2f} | med_chi2={np.median(out['chi2_dof']):.1f}")
            npz_path = os.path.join(out_dir, "alh_orbit_results.npz")
            np.savez_compressed(npz_path, **{k: v for k, v in out.items() if isinstance(v, np.ndarray)})
            if valid_op.sum() > 10:
                png_path = os.path.join(out_dir, f"alh_orbit_{args.mode}.png")
                plot_orbit.render_orbit_png(out, png_path, f"Source: Real S5P NetCDF ({os.path.basename(args.l1b)})")
                print(f"[save] wrote {npz_path} & {png_path}")
            else:
                print(f"[save] wrote {npz_path}")
        return

    lut = ensure_static_lut(swath_dir, data_dir)
    r_ring = load_ring_spectrum(data_dir, lut["wl_nom"])

    t_load0 = time.time()
    data = load_from_cache(cache_dir, lut, apply_au_scale=not args.no_au_scale)
    source_note = f"Source: Real TROPOMI Orbit-39588 L1B Cache ({len(data['sza'])} distinct real pixels)"
    if args.tile_repeat > 1:
        k = args.tile_repeat
        for key in list(data.keys()):
            data[key] = np.concatenate([data[key]] * k, axis=0)
        source_note += f" × {k} tiled throughput stress-test ({len(data['sza']):,} total px)"

    P = len(data["sza"])
    z_surf, sub_P, sub_T, sub_dz, sub_na, z_lev = build_atmosphere_grid(data_dir, data["surf_p"], lut["bnd"])
    inv_sa = [
        1.0 / (4.0**2),
        1.0 / (1.5**2),
        1.0 / (0.015**2),
        1.0 / (0.04**2),
        (1.0 / (0.6**2)) if args.fit_ring else 1.0e12,
        (1.0 / (0.012**2)) if not args.no_shift else 1.0e12,
    ]
    c_rrs_prior = 0.5 if args.fit_ring else 0.0

    swath_in = os.path.join(out_dir, "input.swath")
    swath_out = os.path.join(out_dir, "output.swathout")
    pack_swath_input(swath_in, lut, r_ring, data, sub_P, sub_T, sub_dz, sub_na, z_lev, inv_sa, c_rrs_prior=c_rrs_prior)
    print(f"[pack] wrote {swath_in} ({P:,} px, {os.path.getsize(swath_in)/1e6:.1f} MB) in {time.time()-t_load0:.2f}s")

    cmd = [
        bin_path, "--in", swath_in, "--out", swath_out,
        "--mode", args.mode, "--task", args.task,
        "--max-iter", str(args.max_iter), "--tile", str(args.tile),
        "--write-spectra", "0" if args.no_spectra else "1",
    ]
    subprocess.check_call(cmd)

    res = read_swath_output(swath_out)
    op = data["op_alh_km"]
    gp_agl = res["states"][:, 0]
    gp_amsl = gp_agl + z_surf
    aod_r = res["states"][:, 1]
    alb_r = res["states"][:, 2]
    c_rrs = res["states"][:, 4]
    dl_nm = res["states"][:, 5]
    chi2 = res["states"][:, 6]
    iters = res["states"][:, 7]

    if args.task == "retrieve":
        err = gp_amsl - op
        med_err = float(np.median(np.abs(err)))
        bias = float(np.median(err))
        corr = float(np.corrcoef(op, gp_amsl)[0, 1]) if P > 1 else 1.0
        print(f"[eval] P={P:,} | med |ALH_gpu - ALH_op| = {med_err:.3f} km | bias = {bias:+.3f} km | r = {corr:.4f} | med_chi2 = {np.median(chi2):.1f} | avg_iter = {iters.mean():.2f}")
    else:
        print(f"[eval] P={P:,} | forward-only completed ({res['tput']:,.1f} px/s)")

    npz_path = os.path.join(out_dir, "alh_swath_results.npz")
    np.savez_compressed(
        npz_path, lat=data["lat"], lon=data["lon"], scanline=data["scanline"], ground_pixel=data["ground_pixel"],
        z_surf_km=z_surf, op_alh_km=op, gpu_alh_km=gp_amsl, gpu_alh_agl_km=gp_agl,
        gpu_aod=aod_r, gpu_albedo=alb_r, gpu_c_rrs=c_rrs, gpu_dl_nm=dl_nm, chi2_dof=chi2, n_iter=iters,
        wl_nom=res["wl_nom"],
    )
    if P <= 20000:
        csv_path = os.path.join(out_dir, "alh_swath_results.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["idx", "scanline", "ground_pixel", "lat", "lon", "z_surf_km", "op_alh_km", "gpu_alh_amsl_km", "gpu_alh_agl_km", "gpu_aod", "gpu_alb", "c_rrs", "dl_nm", "chi2_dof", "n_iter"])
            for i in range(P):
                w.writerow([i, int(data["scanline"][i]), int(data["ground_pixel"][i]),
                            f"{data['lat'][i]:.4f}", f"{data['lon'][i]:.4f}", f"{z_surf[i]:.3f}",
                            f"{op[i]:.4f}", f"{gp_amsl[i]:.4f}", f"{gp_agl[i]:.4f}",
                            f"{aod_r[i]:.4f}", f"{alb_r[i]:.4f}", f"{c_rrs[i]:.3f}", f"{dl_nm[i]:+.5f}",
                            f"{chi2[i]:.3f}", int(iters[i])])
        print(f"[save] wrote {csv_path} & {npz_path}")
    else:
        print(f"[save] wrote {npz_path}")

    if args.task == "retrieve":
        png_path = os.path.join(out_dir, f"alh_swath_{args.mode}.png")
        render_swath_png(png_path, data, z_surf, res, args.mode, source_note)


if __name__ == "__main__":
    main()
