#!/usr/bin/env python3
"""
Exact Bohren-Huffman Mie Scattering Phase Function & Legendre Expansion Generator
for DISAMAR-GPU (swath_v2/gen_mie_lut.py).

Computes polydisperse lognormal Mie phase functions P(Theta) and Legendre moments
chi_l = (1/2) * integral_{-1}^{1} P(u) P_l(u) du (normalized so chi_0 = 1, chi_1 = g)
at lambda = 760 nm for:
  1. Fine-mode biomass-burning smoke (AERONET boreal/Canadian wildfire climatology)
  2. Coarse-mode mineral dust (Saharan dust climatology)

Outputs C++ header snippet or binary LUT for cuda/disamar_swath_gpu.cu (--phase mie_smoke | mie_dust).
"""
import numpy as np


def mie_single_size(x: float, m: complex, mu: np.ndarray):
    """Exact Bohren-Huffman (1983) Mie scattering for size parameter x = 2*pi*r/lambda."""
    nmax = int(np.ceil(x + 4.0 * x ** (1.0 / 3.0) + 2.0))
    nmx = int(max(nmax, abs(m * x)) + 16)
    mx = m * x

    # Downward recurrence for logarithmic derivative D_n(mx)
    D = np.zeros(nmx + 1, dtype=np.complex128)
    for n in range(nmx - 1, 0, -1):
        D[n] = (n + 1.0) / mx - 1.0 / (D[n + 1] + (n + 1.0) / mx)

    # Upward recurrence for Riccati-Bessel psi_n(x), chi_n(x), xi_n(x)
    psi_0, psi_1 = np.cos(x), np.sin(x)
    chi_0, chi_1 = -np.sin(x), np.cos(x)
    xi_0 = psi_0 - 1j * chi_0
    xi_1 = psi_1 - 1j * chi_1

    a = np.zeros(nmax + 1, dtype=np.complex128)
    b = np.zeros(nmax + 1, dtype=np.complex128)
    qext = 0.0
    qsca = 0.0

    for n in range(1, nmax + 1):
        psi_n = (2.0 * n - 1.0) / x * psi_1 - psi_0
        chi_n = (2.0 * n - 1.0) / x * chi_1 - chi_0
        xi_n = psi_n - 1j * chi_n

        t1 = D[n] / m + n / x
        t2 = m * D[n] + n / x
        an = (t1 * psi_n - psi_1) / (t1 * xi_n - xi_1)
        bn = (t2 * psi_n - psi_1) / (t2 * xi_n - xi_1)
        a[n] = an
        b[n] = bn

        qext += (2.0 * n + 1.0) * (an.real + bn.real)
        qsca += (2.0 * n + 1.0) * (abs(an) ** 2 + abs(bn) ** 2)

        psi_0, psi_1 = psi_1, psi_n
        chi_0, chi_1 = chi_1, chi_n
        xi_0, xi_1 = xi_1, xi_n

    qext *= 2.0 / (x * x)
    qsca *= 2.0 / (x * x)

    # Scattering amplitudes S1(mu), S2(mu) via Bohren-Huffman pi_n, tau_n recurrence
    S1 = np.zeros_like(mu, dtype=np.complex128)
    S2 = np.zeros_like(mu, dtype=np.complex128)
    pi0 = np.zeros_like(mu, dtype=np.float64)
    pi1 = np.ones_like(mu, dtype=np.float64)
    for n in range(1, nmax + 1):
        tau_n = n * mu * pi1 - (n + 1.0) * pi0
        fac = (2.0 * n + 1.0) / (n * (n + 1.0))
        S1 += fac * (a[n] * pi1 + b[n] * tau_n)
        S2 += fac * (a[n] * tau_n + b[n] * pi1)
        pi_next = ((2.0 * n + 1.0) * mu * pi1 - (n + 1.0) * pi0) / n
        pi0, pi1 = pi1, pi_next

    # Differential scattering cross section * 4*pi / (k^2 * pi r^2 * Qsca) = P(mu)
    i_unpol = 0.5 * (np.abs(S1) ** 2 + np.abs(S2) ** 2)
    return qext, qsca, i_unpol


def compute_lognormal_mie(name: str, r_g_um: float, sigma_g: float, m: complex, wl_um: float = 0.760):
    """Integrate exact Mie scattering over a lognormal number size distribution."""
    # High-order Gauss-Legendre grid for exact Legendre moment projection
    u_gl, w_gl = np.polynomial.legendre.leggauss(256)
    theta_lut = np.linspace(0.0, np.pi, 181)
    u_lut = np.cos(theta_lut)
    u_all = np.concatenate([u_gl, u_lut])

    ln_sg = np.log(sigma_g)
    ln_r = np.linspace(np.log(r_g_um) - 4.2 * ln_sg, np.log(r_g_um) + 4.5 * ln_sg, 140)
    r = np.exp(ln_r)
    dlnr = ln_r[1] - ln_r[0]
    # dN/d(ln r)
    n_dist = np.exp(-0.5 * ((ln_r - np.log(r_g_um)) / ln_sg) ** 2) / (np.sqrt(2.0 * np.pi) * ln_sg)

    cext_tot = 0.0
    csca_tot = 0.0
    p_num = np.zeros_like(u_all, dtype=np.float64)
    k_wave = 2.0 * np.pi / wl_um

    for ri, ni in zip(r, n_dist):
        x = k_wave * ri
        if x < 1e-3:
            continue
        qext, qsca, i_unpol = mie_single_size(x, m, u_all)
        wt = ni * dlnr
        area = np.pi * ri * ri
        cext_tot += wt * area * qext
        csca_tot += wt * area * qsca
        # Phase function contribution: (4*pi / k^2) * i_unpol * ni * dlnr
        p_num += wt * (4.0 * np.pi / (k_wave * k_wave)) * i_unpol

    P_all = p_num / csca_tot
    P_gl = P_all[:len(u_gl)]
    P_lut = P_all[len(u_gl):]
    norm = 0.5 * np.sum(w_gl * P_gl)
    P_gl /= norm
    P_lut /= norm

    # Exact Legendre moments chi_l = (1/2) * integral_{-1}^1 P(u) P_l(u) du (chi_0 = 1, chi_1 = g)
    chi = np.zeros(34, dtype=np.float64)
    P_prev = np.ones_like(u_gl)
    P_cur = u_gl.copy()
    chi[0] = 0.5 * np.sum(w_gl * P_gl * P_prev)
    chi[1] = 0.5 * np.sum(w_gl * P_gl * P_cur)
    for l in range(2, 34):
        P_nxt = ((2 * l - 1) * u_gl * P_cur - (l - 1) * P_prev) / l
        chi[l] = 0.5 * np.sum(w_gl * P_gl * P_nxt)
        P_prev, P_cur = P_cur, P_nxt

    ssa = csca_tot / cext_tot
    r_eff = np.sum(n_dist * r ** 3 * dlnr) / np.sum(n_dist * r ** 2 * dlnr)
    print(f"[{name}] r_g={r_g_um:.3f} um, sigma_g={sigma_g:.2f} -> r_eff={r_eff:.3f} um | "
          f"SSA={ssa:.4f} | g=chi[1]={chi[1]:.4f} | norm={norm:.6f} | "
          f"P(0)={P_lut[0]:.2f}, P(90)={P_lut[90]:.4f}, P(120)={P_lut[120]:.4f}, P(180)={P_lut[180]:.4f}")
    return chi, P_lut, ssa


def main():
    # Note: Bohren-Huffman (1983) uses exp(-i*omega*t), so absorbing aerosols have +i*k (k > 0)!
    # 1. Boreal/Canadian wildfire smoke (AERONET fine-mode aged smoke, Dubovik et al. 2002)
    chi_sm, p_sm, ssa_sm = compute_lognormal_mie("mie_smoke", r_g_um=0.14, sigma_g=1.48, m=1.50 + 0.015j, wl_um=0.760)
    # 2. Saharan mineral dust (AERONET coarse-mode dust, Dubovik et al. 2002)
    chi_du, p_du, ssa_du = compute_lognormal_mie("mie_dust",  r_g_um=0.72, sigma_g=1.80, m=1.53 + 0.002j, wl_um=0.760)

    out_h = "cuda/mie_phase_tables.cuh"
    with open(out_h, "w") as f:
        f.write("#pragma once\n")
        f.write("// Exact Bohren-Huffman Polydisperse Mie Scattering Phase Tables at 760 nm\n")
        f.write("// Generated by gen_mie_lut.py (256-pt Gauss-Legendre projection, 181-pt P(Theta) 0..180 deg)\n\n")
        for label, chi, plut, ssa in [("SMOKE", chi_sm, p_sm, ssa_sm), ("DUST", chi_du, p_du, ssa_du)]:
            f.write(f"// {label}: g={chi[1]:.5f}, SSA_760={ssa:.4f}\n")
            f.write(f"static const float H_MIE_{label}_CHI[34] = {{\n    ")
            f.write(", ".join(f"{v:.7f}f" for v in chi))
            f.write("\n};\n")
            f.write(f"static const float H_MIE_{label}_P181[181] = {{\n")
            for row in range(0, 181, 10):
                chunk = plut[row:row + 10]
                f.write("    " + ", ".join(f"{v:.6f}f" for v in chunk) + ("," if row + 10 < 181 else "") + "\n")
            f.write("};\n\n")
    print(f"Wrote {out_h}")


if __name__ == "__main__":
    main()
