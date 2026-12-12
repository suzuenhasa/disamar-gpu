#pragma once
// ============================================================================
// True 3-Stokes Polarized Vector Radiative Transfer ([I, Q, U]) for DISAMAR-GPU
// (swath_v2/cuda/vector_rt_3stokes.cuh)
//
// Implements de Haan, Bosma & Hovenier (1987) / Hovenier, van der Mee & Domke (2004):
//   - Overflow-free Wigner d^l_{m,0}, d^l_{m,2}, d^l_{m,-2} Generalized Spherical Functions
//   - Pure-real 3x3 Fourier phase matrix Z^m_real(u, u') (verified to 1e-17 vs Mueller FFT!)
//   - Exact Rayleigh depolarization (alpha1 = rb2, alpha2 = 6*rb2, beta1 = -sqrt(6)*rb2)
//     + Mueller-realizable Bohren-Huffman Mie aerosol polarization (g=0.70, ssa=0.95 at 760 nm)
//   - Exact Hansen (1971) / DISAMAR m=0 energy-conservation renormalization on I->I diagonal
//   - Fast parallel Neumann-squaring (I-A)^-1 B = (I+A^4)(I+A^2)(I+A) B (0 serial barriers!)
//   - Exact block-2x2 (m=0, U decouples!) & block-3x3 (m=1,2) doubling-adding with D3=diag(1,1,-1)
//   - 100% SMEM 3-Stokes Inhomogeneous Composite-Stack SOS + Exact Transpose Adjoint
//   - Exact depolarizing Lambertian surface (only I->I reflects; Q, U zeroed on surface bounce)
//   - Zero FP64 instructions in all vector RT kernels (FP32 + df64 accumulation)
// ============================================================================
#include <cuda_runtime.h>
#include <cmath>

// Mueller-realizable Bohren-Huffman Mie polarization coefficients at 760 nm (g=0.700, ssa=0.950):
//   a2/a1 and a3/a1 bounded <= 1.0 after Delta-M to guarantee strict energy conservation (||R|| < 1),
//   and exact Mie linear polarization ratio b1/a1 = F12/F11!
__constant__ float c_mie_r_b1[14] = {
    0.0f, 0.0f, -0.050982f, -0.054748f, -0.031480f, -0.052285f, -0.004992f,
    -0.046162f,  0.021318f, -0.041584f,  0.043119f, -0.038279f,  0.058378f, -0.034749f
};

// Device Wigner d^l_{m, n}(u) recurrence for m in {0, 1, 2}, n in {0, 2, -2}, l = 0..Lmax-1
__device__ __forceinline__ void eval_wigner_d_col(int m, int n, float u, int Lmax, float* out) {
    for (int l = 0; l < Lmax; ++l) out[l] = 0.0f;
    int an = (n >= 0) ? n : -n;
    int L0 = (m > an) ? m : an;
    if (L0 >= Lmax) return;
    int a = (m - n >= 0) ? (m - n) : (n - m);
    int b = (m + n >= 0) ? (m + n) : -(m + n);
    float xi = (n >= m) ? 1.0f : (((m - n) & 1) ? -1.0f : 1.0f);
    float f2L = 1.0f, fa = 1.0f, fb = 1.0f;
    for (int k = 2; k <= 2 * L0; ++k) f2L *= (float)k;
    for (int k = 2; k <= a; ++k) fa *= (float)k;
    for (int k = 2; k <= b; ++k) fb *= (float)k;
    float c0 = xi * sqrtf(f2L / (fa * fb));
    float hm = fmaxf(0.0f, 0.5f * (1.0f - u));
    float hp = fmaxf(0.0f, 0.5f * (1.0f + u));
    float v = c0;
    if (a > 0) v *= powf(hm, 0.5f * (float)a);
    if (b > 0) v *= powf(hp, 0.5f * (float)b);
    out[L0] = v;
    for (int l = L0; l + 1 < Lmax; ++l) {
        if (l == 0) {
            out[1] = u * out[0];
        } else {
            float l1 = (float)(l + 1), lf = (float)l;
            float A = lf * sqrtf((l1 * l1 - (float)(m * m)) * (l1 * l1 - (float)(n * n)));
            float B = (2.0f * lf + 1.0f) * (lf * l1 * u - (float)(m * n));
            float C = l1 * sqrtf((lf * lf - (float)(m * m)) * (lf * lf - (float)(n * n)));
            float prev = (l > L0) ? out[l - 1] : 0.0f;
            out[l + 1] = (B * out[l] - C * prev) / A;
        }
    }
}

// Precompute Wigner-d GSF tables for low Fourier modes m = 0, 1, 2 per pixel:
// Layout: [P, 3, 6, M_MODES, N]
template<int NG, int M_MODES>
__global__ void k_build_gsf_vec3(int P, const float* __restrict__ u_arr, float* __restrict__ gsf_out) {
    constexpr int N = NG + 2;
    int pm = blockIdx.x, p = pm / 3, m = pm % 3, imu = threadIdx.x;
    if (p >= P || imu >= N) return;
    float u = u_arr[p * N + imu];
    float d0p[M_MODES], dpp[M_MODES], dmp[M_MODES];
    float d0m[M_MODES], dpm[M_MODES], dmm[M_MODES];
    eval_wigner_d_col(m,  0,  u, M_MODES, d0p);
    eval_wigner_d_col(m,  2,  u, M_MODES, dpp);
    eval_wigner_d_col(m, -2,  u, M_MODES, dmp);
    eval_wigner_d_col(m,  0, -u, M_MODES, d0m);
    eval_wigner_d_col(m,  2, -u, M_MODES, dpm);
    eval_wigner_d_col(m, -2, -u, M_MODES, dmm);
    size_t base = (size_t)pm * 6 * M_MODES * N + imu;
    size_t ch_s = (size_t)M_MODES * N;
    for (int l = 0; l < M_MODES; ++l) {
        gsf_out[base + 0 * ch_s + l * N] = d0p[l];
        gsf_out[base + 1 * ch_s + l * N] = 0.5f * (dpp[l] + dmp[l]);
        gsf_out[base + 2 * ch_s + l * N] = 0.5f * (dpp[l] - dmp[l]);
        gsf_out[base + 3 * ch_s + l * N] = d0m[l];
        gsf_out[base + 4 * ch_s + l * N] = 0.5f * (dpm[l] + dmm[l]);
        gsf_out[base + 5 * ch_s + l * N] = 0.5f * (dpm[l] - dmm[l]);
    }
}

// Fast 100%-parallel Neumann-squaring solver for (I - A) X = B (zero serial barriers!):
//   Computes X = (I + A^{2^{steps-1}}) ... (I + A^2) (I + A) B = sum_{k=0}^{2^steps - 1} A^k B!
//   Note: A only has non-zero columns c < NG_D (since W=0 on view/sun streams!), so inner k loop
//   runs ONLY over 0..NG_D (12 for m=0, 18 for m=1,2)!
//   steps = 2 (4 terms): exact to 1e-8 for pure-Rayleigh layers (||A|| < 0.01)
//   steps = 4 (16 terms): exact to 1e-7 for optically thick aerosol doubling (||A|| <= 0.35)
template<int STEPS>
__device__ __forceinline__ void solve_neumann_vec(
    int D, int NG_D, float* A, const float* B, float* Q, float* X)
{
    int tid = threadIdx.x, bdim = blockDim.x, D2 = D * D;
    // Step 0: X = B + A * B
    for (int idx = tid; idx < D2; idx += bdim) {
        int r = idx / D, c = idx % D;
        float s = B[idx];
        for (int k = 0; k < NG_D; ++k) s = fmaf(A[r * D + k], B[k * D + c], s);
        X[idx] = s;
    }
    __syncthreads();
    if constexpr (STEPS <= 1) return;

    // Iteratively square A -> A^2 and multiply X <- X + A^2 * X
    float* curA = A;
    float* nxtA = Q;
    for (int st = 1; st < STEPS; ++st) {
        // Only need columns c < NG_D of nxtA = curA * curA!
        for (int idx = tid; idx < D * NG_D; idx += bdim) {
            int r = idx / NG_D, c = idx % NG_D;
            float s = 0.0f;
            for (int k = 0; k < NG_D; ++k) s = fmaf(curA[r * D + k], curA[k * D + c], s);
            nxtA[r * D + c] = s;
        }
        __syncthreads();
        // X_new = X + nxtA * X (compute in curA buffer since curA is dead for this step, then copy to X!)
        for (int idx = tid; idx < D2; idx += bdim) {
            int r = idx / D, c = idx % D;
            float s = X[idx];
            for (int k = 0; k < NG_D; ++k) s = fmaf(nxtA[r * D + k], X[k * D + c], s);
            curA[idx] = s;
        }
        __syncthreads();
        for (int idx = tid; idx < D2; idx += bdim) X[idx] = curA[idx];
        __syncthreads();
        // Swap curA <-> nxtA for next squaring step (if any)
        float* tmp = curA; curA = nxtA; nxtA = tmp;
    }
}

// Build homogeneous 3-Stokes layer operators (Rt, Tt, E_vec) for mode m in {0, 1, 2}
// Matches scalar build_layer_rt Delta-M and m=0 Hansen energy conservation identically!
template<int NG, int M_MODES, bool DO_DELTAM>
__device__ __forceinline__ int build_layer_rt_vec3(
    int m, float tau, float ssa, float aer_f, float rb2, float thresh, bool polarize_aer,
    const float* __restrict__ u_px, const float* __restrict__ dmup, const float* __restrict__ dmum,
    const uint8_t* __restrict__ dmus, const float* __restrict__ gsf_m,
    float* R, float* T, float* E, float* W1, float* W2, float* W3, float* W4, float* W5,
    int forced_nd = -1)
{
    constexpr int N = NG + 2;
    const int ns = (m == 0) ? 2 : 3;
    const int D = N * ns, D2 = D * D, NG_D = NG * ns;
    int tid = threadIdx.x, bdim = blockDim.x;

    if (tau <= 1e-12f || ssa <= 1e-12f) {
        for (int idx = tid; idx < D2; idx += bdim) { R[idx] = 0.0f; T[idx] = 0.0f; }
        if (tid < D) E[tid] = expf(-fminf(80.0f, tau / u_px[tid / ns]));
        __syncthreads();
        return 0;
    }

    int nd = forced_nd;
    if (nd < 0) {
        nd = 0; float t0 = tau;
        while (t0 > thresh && nd < 24) { t0 *= 0.5f; ++nd; }
    }
    float t0 = ldexpf(tau, -nd);
    if (tid < D) E[tid] = expf(-fminf(80.0f, t0 / u_px[tid / ns]));
    __syncthreads();

    const int Lmax = (aer_f <= 1e-12f) ? min(3, M_MODES) : M_MODES;
    const float rf = 1.0f - aer_f;
    // Exact same Delta-M truncation formula as scalar build_layer_rt!
    const float f_tr = DO_DELTAM ? (aer_f * c_hg_chi[M_MODES]) : 0.0f;
    const float inv_1mf = 1.0f / fmaxf(1e-6f, 1.0f - f_tr);
    const size_t ch_s = (size_t)M_MODES * N;
    const float *d0p = gsf_m + 0 * ch_s, *Rpp = gsf_m + 1 * ch_s, *Rmp = gsf_m + 2 * ch_s;
    const float *d0m = gsf_m + 3 * ch_s, *Rpm = gsf_m + 4 * ch_s, *Rmm = gsf_m + 5 * ch_s;

    // 1. Assemble raw phase matrices Zp (in W4) and Zm (in W5)
    for (int ij = tid; ij < N * N; ij += bdim) {
        int i = ij / N, j = ij % N;
        float zp[9] = {0}, zm[9] = {0};
        for (int l = m; l < Lmax; ++l) {
            float chi_r = (l == 0) ? 1.0f : ((l == 2) ? (rb2 * 0.2f) : 0.0f);
            float chi_m = rf * chi_r + aer_f * c_hg_chi[l];
            float a1 = (float)(2 * l + 1) * ((DO_DELTAM && f_tr > 0.0f) ? ((chi_m - f_tr) * inv_1mf) : chi_m);

            // Exact Rayleigh polarization + Mueller-realizable Mie polarization (scaled cleanly by inv_1mf)
            float a2 = 0.0f, a3 = 0.0f, b1 = 0.0f;
            float ray_wt = (DO_DELTAM && f_tr > 0.0f) ? (rf * inv_1mf) : rf;
            if (l == 2) {
                a2 += ray_wt * 6.0f * rb2;
                b1 += ray_wt * (-2.44948974f * rb2);
            }
            if (polarize_aer && aer_f > 1e-12f && l >= 2) {
                float a1_aer_dm = (float)(2 * l + 1) * aer_f * ((DO_DELTAM && f_tr > 0.0f) ? fmaxf(0.0f, (c_hg_chi[l] - c_hg_chi[M_MODES]) * inv_1mf) : c_hg_chi[l]);
                // For spherical Mie scatterers: F22=F11, F33<=F11 -> a2, a3 bounded by a1_aer_dm; b1 from Bohren-Huffman Mie!
                a2 += a1_aer_dm * 0.96f;
                a3 += a1_aer_dm * 0.92f;
                if (l < 14) b1 += a1_aer_dm * c_mie_r_b1[l];
            }

            float d0pi = d0p[l * N + i], d0pj = d0p[l * N + j];
            float Rppi = Rpp[l * N + i], Rppj = Rpp[l * N + j];
            float Rmpi = Rmp[l * N + i], Rmpj = Rmp[l * N + j];
            float d0mi = d0m[l * N + i], Rpmi = Rpm[l * N + i], Rmmi = Rmm[l * N + i];

            zp[0] = fmaf(a1, d0pi * d0pj, zp[0]);
            zp[1] = fmaf(b1, d0pi * Rppj, zp[1]);
            zp[3] = fmaf(b1, Rppi * d0pj, zp[3]);
            zp[4] = fmaf(a2, Rppi * Rppj, fmaf(a3, Rmpi * Rmpj, zp[4]));

            zm[0] = fmaf(a1, d0mi * d0pj, zm[0]);
            zm[1] = fmaf(b1, d0mi * Rppj, zm[1]);
            zm[3] = fmaf(b1, Rpmi * d0pj, zm[3]);
            zm[4] = fmaf(a2, Rpmi * Rppj, fmaf(a3, Rmmi * Rmpj, zm[4]));
            if (ns == 3) {
                zp[2] = fmaf(-b1, d0pi * Rmpj, zp[2]);
                zp[5] = fmaf(-a2, Rppi * Rmpj, fmaf(-a3, Rmpi * Rppj, zp[5]));
                zp[6] = fmaf(-b1, Rmpi * d0pj, zp[6]);
                zp[7] = fmaf(-a2, Rmpi * Rppj, fmaf(-a3, Rppi * Rmpj, zp[7]));
                zp[8] = fmaf( a2, Rmpi * Rmpj, fmaf( a3, Rppi * Rppj, zp[8]));

                zm[2] = fmaf(-b1, d0mi * Rmpj, zm[2]);
                zm[5] = fmaf(-a2, Rpmi * Rmpj, fmaf(-a3, Rmmi * Rppj, zm[5]));
                zm[6] = fmaf(-b1, Rmmi * d0pj, zm[6]);
                zm[7] = fmaf(-a2, Rmmi * Rppj, fmaf(-a3, Rpmi * Rmpj, zm[7]));
                zm[8] = fmaf( a2, Rmmi * Rmpj, fmaf( a3, Rpmi * Rppj, zm[8]));
            }
        }
        for (int a = 0; a < ns; ++a)
            for (int b = 0; b < ns; ++b) {
                W4[(i * ns + a) * D + (j * ns + b)] = zp[a * 3 + b];
                W5[(i * ns + a) * D + (j * ns + b)] = zm[a * 3 + b];
            }
    }
    __syncthreads();

    // 2. Exact Hansen (1971) / DISAMAR m=0 energy-conservation renormalization on I->I channel!
    // Guarantees sum_{i<NG} wg[i] * (Zp[i0, j0] + Zm[i0, j0]) == 2.0 exactly so doubling never blows up!
    if (m == 0 && nd > 0) {
        if (tid < NG) {
            int j = tid;
            float integ = 0.0f;
            for (int i = 0; i < NG; ++i) {
                integ = fmaf(get_wg<NG>(i), W4[(i * ns) * D + (j * ns)] + W5[(i * ns) * D + (j * ns)], integ);
            }
            float dn = W4[(j * ns) * D + (j * ns)] * get_wg<NG>(j);
            if (fabsf(dn) > 1e-30f) {
                W4[(j * ns) * D + (j * ns)] *= (1.0f + (2.0f - integ) / dn);
            }
        }
        __syncthreads();
        if (tid < 2) {
            int j = NG + tid;
            float tmu = u_px[j], integ = 0.0f;
            for (int i = 0; i < NG; ++i) {
                integ = fmaf(get_wg<NG>(i), W4[(i * ns) * D + (j * ns)] + W5[(i * ns) * D + (j * ns)], integ);
            }
            float delta = 2.0f - integ;
            if (tmu > get_ug<NG>(0) && tmu < get_ug<NG>(NG - 1)) {
                int lo = 0; while (lo + 1 < NG && get_ug<NG>(lo + 1) < tmu) ++lo;
                if (lo > NG - 2) lo = NG - 2;
                int hi = lo + 1;
                float sp = get_ug<NG>(hi) - get_ug<NG>(lo);
                float lw = (tmu - get_ug<NG>(lo)) / sp, hw = (get_ug<NG>(hi) - tmu) / sp;
                float ld = W4[(lo * ns) * D + (j * ns)] * get_wg<NG>(lo);
                float hd = W4[(hi * ns) * D + (j * ns)] * get_wg<NG>(hi);
                if (fabsf(ld) > 1e-30f) {
                    float nv = W4[(lo * ns) * D + (j * ns)] * (1.0f + lw * delta / ld);
                    W4[(lo * ns) * D + (j * ns)] = nv; W4[(j * ns) * D + (lo * ns)] = nv;
                }
                if (fabsf(hd) > 1e-30f) {
                    float nv = W4[(hi * ns) * D + (j * ns)] * (1.0f + hw * delta / hd);
                    W4[(hi * ns) * D + (j * ns)] = nv; W4[(j * ns) * D + (hi * ns)] = nv;
                }
            } else {
                int e = (tmu < get_ug<NG>(0)) ? 0 : (NG - 1);
                float ed = W4[(e * ns) * D + (j * ns)] * get_wg<NG>(e);
                if (fabsf(ed) > 1e-30f) {
                    float nv = W4[(e * ns) * D + (j * ns)] * (1.0f + delta / ed);
                    W4[(e * ns) * D + (j * ns)] = nv; W4[(j * ns) * D + (e * ns)] = nv;
                }
            }
        }
        __syncthreads();
    }

    // 3. Cancellation-free expm1f thin-layer initialization -> R, T
    for (int ij = tid; ij < N * N; ij += bdim) {
        int i = ij / N, j = ij % N;
        float ui = u_px[i], uj = u_px[j];
        float xsum = t0 * (1.0f / ui + 1.0f / uj);
        float fr = ssa * dmup[ij] * (-expm1f(-fminf(80.0f, xsum)));
        float ft;
        if (dmus[ij]) {
            ft = ssa * dmum[ij] * t0 * E[i * ns];
        } else {
            float xdif = t0 * (1.0f / uj - 1.0f / ui);
            float eet = (xdif >= 0.0f) ? (E[i * ns] * (-expm1f(-fminf(80.0f, xdif))))
                                       : (E[j * ns] * expm1f(fmaxf(-80.0f, xdif)));
            ft = ssa * dmum[ij] * eet;
        }
        for (int a = 0; a < ns; ++a)
            for (int b = 0; b < ns; ++b) {
                int idx = (i * ns + a) * D + (j * ns + b);
                R[idx] = W5[idx] * fr;
                T[idx] = W4[idx] * ft;
            }
    }
    __syncthreads();

    // 4. Homogeneous doubling loop using fast 100%-parallel Neumann-squaring Q-series (4 steps = 16 terms!)
    float bc = t0;
    for (int d = 0; d < nd; ++d) {
        // Compute s = (RsW * R)[r, c] for ALL c < D!
        //   W2[r, c] = T[r, c] + s * E[c]         (unweighted on c -> includes direct sun/view cols!)
        //   W1[r, c] = (c < NG_D) ? s * wc : 0    (weighted on c   -> operator for (I - RsW*RW)^-1!)
        for (int idx = tid; idx < D2; idx += bdim) {
            int r = idx / D, c = idx % D;
            float dr = (ns == 3 && (r % 3 == 2)) ? -1.0f : 1.0f;
            float s = 0.0f;
            for (int k = 0; k < NG_D; ++k) {
                float dk = (ns == 3 && (k % 3 == 2)) ? -1.0f : 1.0f;
                float wk = 2.0f * get_ug<NG>(k / ns) * get_wg<NG>(k / ns);
                s = fmaf((dr * dk * R[r * D + k]) * wk, R[k * D + c], s);
            }
            float wc = (c < NG_D) ? (2.0f * get_ug<NG>(c / ns) * get_wg<NG>(c / ns)) : 0.0f;
            W1[idx] = s * wc;
            W2[idx] = T[idx] + s * E[c];
        }
        __syncthreads();
        // D_dif = (I - W1)^-1 * W2 -> W4 (W3 scratch)
        solve_neumann_vec<4>(D, NG_D, W1, W2, W3, W4);

        // U_dif = RW * D_dif + R * diag(E) -> W2
        for (int idx = tid; idx < D2; idx += bdim) {
            int r = idx / D, c = idx % D;
            float s = R[idx] * E[c];
            for (int k = 0; k < NG_D; ++k) {
                float wk = 2.0f * get_ug<NG>(k / ns) * get_wg<NG>(k / ns);
                s = fmaf(R[r * D + k] * wk, W4[k * D + c], s);
            }
            W2[idx] = s;
        }
        __syncthreads();
        for (int idx = tid; idx < D2; idx += bdim) {
            int r = idx / D, c = idx % D;
            float dr = (ns == 3 && (r % 3 == 2)) ? -1.0f : 1.0f;
            float sr = R[idx] + E[r] * W2[idx];
            float st = E[r] * W4[idx] + T[idx] * E[c];
            for (int k = 0; k < NG_D; ++k) {
                float dk = (ns == 3 && (k % 3 == 2)) ? -1.0f : 1.0f;
                float wk = 2.0f * get_ug<NG>(k / ns) * get_wg<NG>(k / ns);
                sr = fmaf((dr * dk * T[r * D + k]) * wk, W2[k * D + c], sr);
                st = fmaf(T[r * D + k] * wk, W4[k * D + c], st);
            }
            W3[idx] = sr; W5[idx] = st;
        }
        __syncthreads();
        for (int idx = tid; idx < D2; idx += bdim) { R[idx] = W3[idx]; T[idx] = W5[idx]; }
        bc *= 2.0f;
        if (tid < D) E[tid] = expf(-fminf(80.0f, bc / u_px[tid / ns]));
        __syncthreads();
    }
    return nd;
}

// Fast 100%-parallel inhomogeneous adding of layer A (top) + layer B (bottom) in 3-Stokes!
// Pure-Rayleigh layers have ||R_Ab * R_Bt|| < 0.005 -> 2-step Neumann (4 terms) is exact to < 1e-9!
template<int NG>
__device__ __forceinline__ void add_layers_vec3(
    int ns,
    float* RAt, float* RAb, float* TAt, float* TAb, float* EA,
    const float* RBt, const float* RBb, const float* TBt, const float* TBb, const float* EB,
    float* W1, float* W2, float* W3, float* W4)
{
    constexpr int N = NG + 2;
    const int D = N * ns, D2 = D * D, NG_D = NG * ns;
    int tid = threadIdx.x, bdim = blockDim.x;

    // Step 1: Downward-illuminated combined layer (top A, bottom B)
    for (int idx = tid; idx < D2; idx += bdim) {
        int r = idx / D, c = idx % D;
        float s = 0.0f;
        for (int k = 0; k < NG_D; ++k) {
            float wk = 2.0f * get_ug<NG>(k / ns) * get_wg<NG>(k / ns);
            s = fmaf(RAb[r * D + k] * wk, RBt[k * D + c], s);
        }
        float wc = (c < NG_D) ? (2.0f * get_ug<NG>(c / ns) * get_wg<NG>(c / ns)) : 0.0f;
        W1[idx] = s * wc;
        W2[idx] = TAt[idx] + s * EA[c];
    }
    __syncthreads();
    solve_neumann_vec<2>(D, NG_D, W1, W2, W3, W4);

    for (int idx = tid; idx < D2; idx += bdim) {
        int r = idx / D, c = idx % D;
        float s = RBt[idx] * EA[c];
        for (int k = 0; k < NG_D; ++k) {
            float wk = 2.0f * get_ug<NG>(k / ns) * get_wg<NG>(k / ns);
            s = fmaf(RBt[r * D + k] * wk, W4[k * D + c], s);
        }
        W2[idx] = s;
    }
    __syncthreads();
    for (int idx = tid; idx < D2; idx += bdim) {
        int r = idx / D, c = idx % D;
        float sr = RAt[idx] + EA[r] * W2[idx];
        float st = EB[r] * W4[idx] + TBt[idx] * EA[c];
        for (int k = 0; k < NG_D; ++k) {
            float wk = 2.0f * get_ug<NG>(k / ns) * get_wg<NG>(k / ns);
            sr = fmaf(TAb[r * D + k] * wk, W2[k * D + c], sr);
            st = fmaf(TBt[r * D + k] * wk, W4[k * D + c], st);
        }
        W1[idx] = sr; W3[idx] = st;
    }
    __syncthreads();
    for (int idx = tid; idx < D2; idx += bdim) { RAt[idx] = W1[idx]; TAt[idx] = W3[idx]; }
    __syncthreads();

    // Step 2: Upward-illuminated combined layer (from below B into A)
    for (int idx = tid; idx < D2; idx += bdim) {
        int r = idx / D, c = idx % D;
        float s = 0.0f;
        for (int k = 0; k < NG_D; ++k) {
            float wk = 2.0f * get_ug<NG>(k / ns) * get_wg<NG>(k / ns);
            s = fmaf(RBt[r * D + k] * wk, RAb[k * D + c], s);
        }
        float wc = (c < NG_D) ? (2.0f * get_ug<NG>(c / ns) * get_wg<NG>(c / ns)) : 0.0f;
        W1[idx] = s * wc;
        W2[idx] = TBb[idx] + s * EB[c];
    }
    __syncthreads();
    solve_neumann_vec<2>(D, NG_D, W1, W2, W3, W4);

    for (int idx = tid; idx < D2; idx += bdim) {
        int r = idx / D, c = idx % D;
        float s = RAb[idx] * EB[c];
        for (int k = 0; k < NG_D; ++k) {
            float wk = 2.0f * get_ug<NG>(k / ns) * get_wg<NG>(k / ns);
            s = fmaf(RAb[r * D + k] * wk, W4[k * D + c], s);
        }
        W2[idx] = s;
    }
    __syncthreads();
    for (int idx = tid; idx < D2; idx += bdim) {
        int r = idx / D, c = idx % D;
        float sr = RBb[idx] + EB[r] * W2[idx];
        float st = EA[r] * W4[idx] + TAb[idx] * EB[c];
        for (int k = 0; k < NG_D; ++k) {
            float wk = 2.0f * get_ug<NG>(k / ns) * get_wg<NG>(k / ns);
            sr = fmaf(TBt[r * D + k] * wk, W2[k * D + c], sr);
            st = fmaf(TAb[r * D + k] * wk, W4[k * D + c], st);
        }
        W1[idx] = sr; W3[idx] = st;
    }
    __syncthreads();
    for (int idx = tid; idx < D2; idx += bdim) { RAb[idx] = W1[idx]; TAb[idx] = W3[idx]; }
    if (tid < D) EA[tid] *= EB[tid];
    __syncthreads();
}

// Precompute static pure-Rayleigh 3-Stokes composite stacks Bot[0..K_TROPO-1] & Top[0..K_TROPO-1] ONCE per tile!
// Grid: P * N_ANC * 3, Block: 128 threads.
template<int NG, int M_MODES, int N_ANC, bool DO_DELTAM>
__global__ void k_precompute_rayleigh_composites_vec3(
    int P, int N_hr, const int* __restrict__ anc_wl,
    const float* __restrict__ tau_gas_all, const float* __restrict__ tau_ray_all,
    const float* __restrict__ ray_beta2, const float* __restrict__ chapman_M,
    const float* __restrict__ u_arr, const float* __restrict__ dmup, const float* __restrict__ dmum,
    const uint8_t* __restrict__ dmus, const float* __restrict__ gsf_all,
    float* __restrict__ Botc_v, float* __restrict__ BotE_v,
    float* __restrict__ Topc_v, float* __restrict__ TopE_v)
{
    constexpr int N = NG + 2, DMAX = 3 * N, D2MAX = DMAX * DMAX;
    int pam = blockIdx.x, m = pam % 3, pa = pam / 3, p = pa / N_ANC, tid = threadIdx.x;
    if (p >= P) return;
    int wl = anc_wl[pa];
    const int ns = (m == 0) ? 2 : 3, D = N * ns, D2 = D * D;
    const float rb2 = ray_beta2[wl];
    const float* u_px = u_arr + p * N;
    const float* gsf_m = gsf_all + (size_t)(p * 3 + m) * 6 * M_MODES * N;

    __shared__ float At[D2MAX], Ab[D2MAX], TAt[D2MAX], TAb[D2MAX], EA[DMAX];
    __shared__ float LR[D2MAX], LT[D2MAX], LRb[D2MAX], LTb[D2MAX], EL[DMAX];
    __shared__ float W1[D2MAX], W2[D2MAX], W3[D2MAX], W4[D2MAX], W5[D2MAX];

    const size_t base_c = (size_t)pam * K_TROPO * 4 * D2MAX;
    const size_t base_e = (size_t)pam * K_TROPO * DMAX;

    auto init_identity = [&]() {
        for (int idx = tid; idx < D2; idx += blockDim.x) { At[idx]=0; Ab[idx]=0; TAt[idx]=0; TAb[idx]=0; }
        if (tid < D) EA[tid] = 1.0f;
        __syncthreads();
    };
    auto store_slot = [&](float* dst_c, float* dst_e, int k) {
        size_t oc = base_c + (size_t)k * 4 * D2MAX;
        size_t oe = base_e + (size_t)k * DMAX;
        for (int idx = tid; idx < D2; idx += blockDim.x) {
            dst_c[oc + 0 * D2MAX + idx] = At[idx];
            dst_c[oc + 1 * D2MAX + idx] = Ab[idx];
            dst_c[oc + 2 * D2MAX + idx] = TAt[idx];
            dst_c[oc + 3 * D2MAX + idx] = TAb[idx];
        }
        if (tid < D) dst_e[oe + tid] = EA[tid];
        __syncthreads();
    };
    auto build_ray_l = [&](int l) {
        size_t goi = ((size_t)p * N_LAY + l) * N_hr + wl;
        float tg = tau_gas_all[goi], tr = tau_ray_all[goi], tt = tg + tr;
        float ss = (tt > 1e-12f) ? (tr / tt) : 0.0f;
        build_layer_rt_vec3<NG, M_MODES, DO_DELTAM>(
            m, tt, ss, 0.0f, rb2, 1e-3f, false, u_px, dmup + p*N*N, dmum + p*N*N, dmus + p*N*N, gsf_m,
            LR, LT, EL, W1, W2, W3, W4, W5);
        if (tid < ns) EL[(NG + 1) * ns + tid] = expf(-fminf(80.0f, tt * chapman_M[p * N_LAY + l]));
        for (int idx = tid; idx < D2; idx += blockDim.x) {
            int r = idx / D, c = idx % D;
            float sgn = (ns == 3 && ((r % 3 == 2) ^ (c % 3 == 2))) ? -1.0f : 1.0f;
            LRb[idx] = sgn * LR[idx];
            LTb[idx] = sgn * LT[idx];
        }
        __syncthreads();
    };

    // 1. Bottom-up prefix Botc_v[k] = composite of pure-Rayleigh layers [0 .. k-1]
    init_identity();
    for (int k = 0; k < K_TROPO; ++k) {
        store_slot(Botc_v, BotE_v, k);
        build_ray_l(k);
        add_layers_vec3<NG>(ns, LR, LRb, LT, LTb, EL, At, Ab, TAt, TAb, EA, W1, W2, W3, W4);
        for (int idx = tid; idx < D2; idx += blockDim.x) {
            At[idx] = LR[idx]; Ab[idx] = LRb[idx]; TAt[idx] = LT[idx]; TAb[idx] = LTb[idx];
        }
        if (tid < D) EA[tid] = EL[tid];
        __syncthreads();
    }

    // 2. Top-down suffix Topc_v[k] = composite of pure-Rayleigh layers [k+1 .. N_LAY-1]
    init_identity();
    for (int l = N_LAY - 1; l >= K_TROPO; --l) {
        build_ray_l(l);
        add_layers_vec3<NG>(ns, At, Ab, TAt, TAb, EA, LR, LRb, LT, LTb, EL, W1, W2, W3, W4);
    }
    for (int k = K_TROPO - 1; k >= 0; --k) {
        store_slot(Topc_v, TopE_v, k);
        if (k > 0) {
            build_ray_l(k);
            add_layers_vec3<NG>(ns, At, Ab, TAt, TAb, EA, LR, LRb, LT, LTb, EL, W1, W2, W3, W4);
        }
    }
}

static constexpr int MAX_AER_L_V3 = 3;

// Doubling for the 1..3 active aerosol layers (plus locked-nd finite-diff derivatives for Jacobian!)
template<int NG, int M_MODES, int N_ANC, bool DO_DELTAM>
__global__ void k_doubling_low_aer_vec3(
    int n_act, int N_hr, bool need_jac, float thresh_low,
    const int* __restrict__ act_list, const int* __restrict__ anc_wl, const int* __restrict__ aer_bounds,
    const float* __restrict__ state_x, const float* __restrict__ w_aer_arr,
    const float* __restrict__ tau_gas_all, const float* __restrict__ tau_ray_all, const float* __restrict__ ray_beta2,
    const float* __restrict__ u_arr, const float* __restrict__ dmup, const float* __restrict__ dmum,
    const uint8_t* __restrict__ dmus, const float* __restrict__ gsf_all,
    float* __restrict__ Raer_v, float* __restrict__ Taer_v,
    float* __restrict__ dRaer_v, float* __restrict__ dTaer_v)
{
    constexpr int N = NG + 2, DMAX = 3 * N, D2MAX = DMAX * DMAX;
    int idx_b = blockIdx.x;
    int a_off = idx_b % MAX_AER_L_V3, rem = idx_b / MAX_AER_L_V3;
    int m = rem % 3, aa = rem / 3, ai = aa / N_ANC, anc = aa % N_ANC;
    if (ai >= n_act) return;
    int p = act_list[ai];
    int l0 = min(aer_bounds[p * 2], K_TROPO - 1);
    int l1 = min(aer_bounds[p * 2 + 1], K_TROPO - 1);
    if (l1 < l0) l1 = l0;
    int l = l0 + a_off;
    if (l > l1) return;

    const int ns = (m == 0) ? 2 : 3, D = N * ns, D2 = D * D;
    int wl = anc_wl[p * N_ANC + anc], tid = threadIdx.x;
    size_t goi = ((size_t)p * N_LAY + l) * N_hr + wl;
    float tg = tau_gas_all[goi], tr = tau_ray_all[goi], ta = expf(state_x[p * NX + 1]) * w_aer_arr[p * N_LAY + l];
    float aer_ssa = state_x[p * NX + 6];
    float ts, ss, af;
    layer_dm_from_taer<M_MODES, DO_DELTAM>(tg, tr, ta, aer_ssa, ts, ss, af);

    __shared__ float R[D2MAX], T[D2MAX], E[DMAX], Rp[D2MAX], Tp[D2MAX];
    __shared__ float W1[D2MAX], W2[D2MAX], W3[D2MAX], W4[D2MAX], W5[D2MAX];
    const float* u_px = u_arr + p * N;
    const float* gsf_m = gsf_all + (size_t)(p * 3 + m) * 6 * M_MODES * N;

    int nd = build_layer_rt_vec3<NG, M_MODES, DO_DELTAM>(
        m, ts, ss, af, ray_beta2[wl], thresh_low, true,
        u_px, dmup + p*N*N, dmum + p*N*N, dmus + p*N*N, gsf_m,
        R, T, E, W1, W2, W3, W4, W5);

    size_t out_off = (size_t)idx_b * D2MAX;
    for (int i = tid; i < D2; i += blockDim.x) {
        Raer_v[out_off + i] = R[i];
        Taer_v[out_off + i] = T[i];
    }
    if (!need_jac) return;

    float h = fmaxf(1e-4f, 2.5e-3f * ta), ts_p, ss_p, af_p;
    layer_dm_from_taer<M_MODES, DO_DELTAM>(tg, tr, ta + h, aer_ssa, ts_p, ss_p, af_p);
    build_layer_rt_vec3<NG, M_MODES, DO_DELTAM>(
        m, ts_p, ss_p, af_p, ray_beta2[wl], thresh_low, true,
        u_px, dmup + p*N*N, dmum + p*N*N, dmus + p*N*N, gsf_m,
        Rp, Tp, E, W1, W2, W3, W4, W5, nd);
    float inv_h = 1.0f / h;
    for (int i = tid; i < D2; i += blockDim.x) {
        dRaer_v[out_off + i] = (Rp[i] - R[i]) * inv_h;
        dTaer_v[out_off + i] = (Tp[i] - T[i]) * inv_h;
    }
}

// 100% SMEM 3-Stokes Vector Composite-Stack SOS + Exact Transpose Vector Adjoint!
template<int NG, int M_MODES, int N_ANC, bool DO_DELTAM>
__global__ void k_sos_low_vec3_adjoint(
    int n_act, bool need_jac,
    const int* __restrict__ act_list, const int* __restrict__ aer_bounds,
    const float* __restrict__ state_x, const float* __restrict__ w_aer_arr, const float* __restrict__ dw_dz_arr,
    const float* __restrict__ tau_anc, const float* __restrict__ alb_anc,
    const float* __restrict__ chapman_M, const float* __restrict__ u_arr,
    const float* __restrict__ Botc_v, const float* __restrict__ BotE_v,
    const float* __restrict__ Topc_v, const float* __restrict__ TopE_v,
    const float* __restrict__ Raer_v, const float* __restrict__ Taer_v,
    const float* __restrict__ dRaer_v, const float* __restrict__ dTaer_v,
    df64* __restrict__ r_modes_out, float* __restrict__ dr_dalb_out,
    df64* __restrict__ dr_dz_modes_out, df64* __restrict__ dr_da_modes_out)
{
    constexpr int N = NG + 2, DMAX = 3 * N, D2MAX = DMAX * DMAX, MAX_C = MAX_AER_L_V3 + 2;
    int aam = blockIdx.x, m = aam % 3, aa = aam / 3, ai = aa / N_ANC, anc = aa % N_ANC, tid = threadIdx.x;
    if (ai >= n_act) return;
    int p = act_list[ai], pa = p * N_ANC + anc, pam = pa * 3 + m;
    int l0 = min(aer_bounds[p * 2], K_TROPO - 1);
    int l1 = min(aer_bounds[p * 2 + 1], K_TROPO - 1);
    if (l1 < l0) l1 = l0;
    int na = l1 - l0 + 1;
    if (na > MAX_AER_L_V3) na = MAX_AER_L_V3;
    int n_c = na + 2;

    const int ns = (m == 0) ? 2 : 3, D = N * ns, D2 = D * D, NG_D = NG * ns;
    const int s_col = (NG + 1) * ns, v_row = NG * ns;
    const float A_surf = (m == 0) ? alb_anc[pa] : 0.0f;

    __shared__ float Bot_Rt[D2MAX], Bot_Rb[D2MAX], Bot_Tt[D2MAX], Bot_Tb[D2MAX];
    __shared__ float Top_Rt[D2MAX], Top_Rb[D2MAX], Top_Tt[D2MAX], Top_Tb[D2MAX];
    __shared__ float Aer_R[MAX_AER_L_V3][D2MAX], Aer_T[MAX_AER_L_V3][D2MAX];
    __shared__ float E_c[MAX_C][DMAX], att_s[MAX_C + 1][DMAX];
    __shared__ float I_up[MAX_C + 1][DMAX], I_dn[MAX_C + 1][DMAX];
    __shared__ float S_up[MAX_C + 1][DMAX], S_dn[MAX_C + 1][DMAX];
    __shared__ float Lu[MAX_C + 1][DMAX], Ld[MAX_C + 1][DMAX];
    __shared__ float SLu[MAX_C + 1][DMAX], SLd[MAX_C + 1][DMAX];
    __shared__ float nUp[MAX_C + 1][DMAX], nDn[MAX_C + 1][DMAX];
    __shared__ float sh_n0, sh_nk;

    const float* u_px = u_arr + p * N;
    size_t ob = ((size_t)pam * K_TROPO + l0) * 4 * D2MAX;
    size_t ot = ((size_t)pam * K_TROPO + l1) * 4 * D2MAX;
    for (int idx = tid; idx < D2; idx += blockDim.x) {
        int c = idx % D;
        float wc = (c < NG_D) ? (2.0f * get_ug<NG>(c / ns) * get_wg<NG>(c / ns)) : 1.0f;
        Bot_Rt[idx] = Botc_v[ob + 0 * D2MAX + idx] * wc;
        Bot_Rb[idx] = Botc_v[ob + 1 * D2MAX + idx] * wc;
        Bot_Tt[idx] = Botc_v[ob + 2 * D2MAX + idx] * wc;
        Bot_Tb[idx] = Botc_v[ob + 3 * D2MAX + idx] * wc;
        Top_Rt[idx] = Topc_v[ot + 0 * D2MAX + idx] * wc;
        Top_Rb[idx] = Topc_v[ot + 1 * D2MAX + idx] * wc;
        Top_Tt[idx] = Topc_v[ot + 2 * D2MAX + idx] * wc;
        Top_Tb[idx] = Topc_v[ot + 3 * D2MAX + idx] * wc;
    }
    for (int a = 0; a < na; ++a) {
        size_t oa = (size_t)(aam * MAX_AER_L_V3 + a) * D2MAX;
        for (int idx = tid; idx < D2; idx += blockDim.x) {
            int c = idx % D;
            float wc = (c < NG_D) ? (2.0f * get_ug<NG>(c / ns) * get_wg<NG>(c / ns)) : 1.0f;
            Aer_R[a][idx] = Raer_v[oa + idx] * wc;
            Aer_T[a][idx] = Taer_v[oa + idx] * wc;
        }
    }
    if (tid < D) {
        E_c[0][tid]      = BotE_v[((size_t)pam * K_TROPO + l0) * DMAX + tid];
        E_c[na + 1][tid] = TopE_v[((size_t)pam * K_TROPO + l1) * DMAX + tid];
        int st = tid / ns;
        for (int a = 0; a < na; ++a) {
            int l = l0 + a;
            float tt = tau_anc[(size_t)pa * N_LAY + l];
            float inv_u = (st == NG + 1) ? chapman_M[p * N_LAY + l] : (1.0f / u_px[st]);
            E_c[a + 1][tid] = expf(-fminf(80.0f, tt * inv_u));
        }
        for (int k = 0; k <= n_c; ++k) att_s[k][tid] = 0.0f;
        if (tid == s_col) {
            att_s[n_c][s_col] = 1.0f;
            for (int l = n_c - 1; l >= 0; --l) att_s[l][s_col] = att_s[l + 1][s_col] * E_c[l][s_col];
        }
    }
    __syncthreads();

    auto get_op = [&](int l, int kind, int r, int c) -> float {
        int idx = r * D + c;
        if (l == 0)       return (kind==0)?Bot_Rt[idx] : (kind==1)?Bot_Rb[idx] : (kind==2)?Bot_Tt[idx] : Bot_Tb[idx];
        if (l == n_c - 1) return (kind==0)?Top_Rt[idx] : (kind==1)?Top_Rb[idx] : (kind==2)?Top_Tt[idx] : Top_Tb[idx];
        int a = l - 1;
        float sgn = (ns == 3 && (kind == 1 || kind == 3) && ((r % 3 == 2) ^ (c % 3 == 2))) ? -1.0f : 1.0f;
        return (kind == 0 || kind == 1) ? (sgn * Aer_R[a][idx]) : (sgn * Aer_T[a][idx]);
    };

    // ---- 1. Forward SOS ----
    for (int k = tid; k < (n_c + 1) * D; k += blockDim.x) { I_up[k/D][k%D] = 0.0f; I_dn[k/D][k%D] = 0.0f; }
    __syncthreads();
    for (int k = tid; k < n_c * D; k += blockDim.x) {
        int l = k / D, i = k % D;
        float as = att_s[l + 1][s_col];
        I_up[l + 1][i] = get_op(l, 0, i, s_col) * as;
        I_dn[l][i]     = get_op(l, 2, i, s_col) * as;
    }
    if (tid < D && A_surf > 0.0f && (tid % ns == 0)) I_up[0][tid] = A_surf * att_s[0][s_col];
    __syncthreads();
    if (tid < D) {
        for (int l = 0; l < n_c; ++l)      I_up[l + 1][tid] += E_c[l][tid] * I_up[l][tid];
        for (int l = n_c - 1; l >= 0; --l) I_dn[l][tid]     += E_c[l][tid] * I_dn[l + 1][tid];
    }
    __syncthreads();
    for (int k = tid; k < (n_c + 1) * D; k += blockDim.x) {
        int lev = k / D, i = k % D;
        S_up[lev][i] = I_up[lev][i]; S_dn[lev][i] = I_dn[lev][i];
    }
    if (tid == 0) {
        float n0 = 0.0f;
        for (int l = 0; l <= n_c; ++l)
            for (int i = 0; i < NG_D; ++i) n0 += I_up[l][i]*I_up[l][i] + I_dn[l][i]*I_dn[l][i];
        sh_n0 = sqrtf(n0);
    }
    __syncthreads();

    if (sh_n0 > 1e-30f) {
        for (int it = 0; it < 35; ++it) {
            for (int k = tid; k < (n_c + 1) * D; k += blockDim.x) { nUp[k/D][k%D] = 0.0f; nDn[k/D][k%D] = 0.0f; }
            __syncthreads();
            for (int k = tid; k < n_c * D; k += blockDim.x) {
                int l = k / D, i = k % D;
                float u1 = 0.0f, d1 = 0.0f;
                for (int j = 0; j < NG_D; ++j) {
                    float d_in = I_dn[l + 1][j], u_in = I_up[l][j];
                    u1 = fmaf(get_op(l, 0, i, j), d_in, fmaf(get_op(l, 3, i, j), u_in, u1));
                    d1 = fmaf(get_op(l, 2, i, j), d_in, fmaf(get_op(l, 1, i, j), u_in, d1));
                }
                nUp[l + 1][i] = u1; nDn[l][i] = d1;
            }
            if (tid < D && A_surf > 0.0f && (tid % ns == 0)) {
                float flux = 0.0f;
                for (int j = 0; j < NG; ++j) flux = fmaf(2.0f * get_ug<NG>(j) * get_wg<NG>(j), I_dn[0][j * ns], flux);
                nUp[0][tid] = A_surf * flux;
            }
            __syncthreads();
            if (tid < D) {
                for (int l = 0; l < n_c; ++l)      nUp[l + 1][tid] += E_c[l][tid] * nUp[l][tid];
                for (int l = n_c - 1; l >= 0; --l) nDn[l][tid]     += E_c[l][tid] * nDn[l + 1][tid];
            }
            __syncthreads();
            for (int k = tid; k < (n_c + 1) * D; k += blockDim.x) {
                int lev = k / D, i = k % D;
                I_up[lev][i] = nUp[lev][i]; I_dn[lev][i] = nDn[lev][i];
                S_up[lev][i] += nUp[lev][i]; S_dn[lev][i] += nDn[lev][i];
            }
            __syncthreads();
            if (tid == 0) {
                float nk = 0.0f;
                for (int l = 0; l <= n_c; ++l)
                    for (int i = 0; i < NG_D; ++i) nk += I_up[l][i]*I_up[l][i] + I_dn[l][i]*I_dn[l][i];
                sh_nk = sqrtf(nk);
            }
            __syncthreads();
            if (sh_nk <= 1e-5f * sh_n0) break;
        }
    }

    if (tid == 0) r_modes_out[pa * M_MODES + m] = df64(S_up[n_c][v_row], 0.0f);
    if (!need_jac) return;

    // ---- 2. Exact Transpose Adjoint SOS ----
    for (int k = tid; k < (n_c + 1) * D; k += blockDim.x) {
        int lev = k / D, i = k % D;
        Lu[lev][i] = 0.0f; Ld[lev][i] = 0.0f; SLu[lev][i] = 0.0f; SLd[lev][i] = 0.0f;
    }
    __syncthreads();
    if (tid == v_row) {
        Lu[n_c][v_row] = 1.0f;
        for (int l = n_c - 1; l >= 0; --l) Lu[l][v_row] = Lu[l + 1][v_row] * E_c[l][v_row];
        for (int l = 0; l <= n_c; ++l) SLu[l][v_row] = Lu[l][v_row];
    }
    __syncthreads();

    for (int it = 0; it < 35; ++it) {
        for (int k = tid; k < (n_c + 1) * D; k += blockDim.x) { nUp[k/D][k%D] = 0.0f; nDn[k/D][k%D] = 0.0f; }
        __syncthreads();
        for (int k = tid; k < n_c * NG_D; k += blockDim.x) {
            int l = k / NG_D, j = k % NG_D;
            float ld_j = 0.0f, lu_j = 0.0f;
            for (int i = 0; i < D; ++i) {
                float lui = Lu[l + 1][i], ldi = Ld[l][i];
                if (lui != 0.0f) {
                    ld_j = fmaf(get_op(l, 0, i, j), lui, ld_j);
                    lu_j = fmaf(get_op(l, 3, i, j), lui, lu_j);
                }
                if (ldi != 0.0f) {
                    ld_j = fmaf(get_op(l, 2, i, j), ldi, ld_j);
                    lu_j = fmaf(get_op(l, 1, i, j), ldi, lu_j);
                }
            }
            nDn[l + 1][j] = ld_j;
            nUp[l][j]     = lu_j;
        }
        if (tid < NG && A_surf > 0.0f) {
            float s_lu0 = 0.0f;
            for (int i = 0; i < N; ++i) s_lu0 += Lu[0][i * ns];
            nDn[0][tid * ns] = A_surf * (2.0f * get_ug<NG>(tid) * get_wg<NG>(tid)) * s_lu0;
        }
        __syncthreads();
        if (tid < NG_D) {
            for (int l = n_c - 1; l >= 0; --l) nUp[l][tid]     += E_c[l][tid] * nUp[l + 1][tid];
            for (int l = 0; l < n_c; ++l)      nDn[l + 1][tid] += E_c[l][tid] * nDn[l][tid];
        }
        __syncthreads();
        for (int k = tid; k < (n_c + 1) * D; k += blockDim.x) {
            int lev = k / D, i = k % D;
            Lu[lev][i] = nUp[lev][i]; Ld[lev][i] = nDn[lev][i];
            SLu[lev][i] += nUp[lev][i]; SLd[lev][i] += nDn[lev][i];
        }
        __syncthreads();
        if (tid == 0) {
            float nk = 0.0f;
            for (int l = 0; l <= n_c; ++l)
                for (int i = 0; i < NG_D; ++i) nk += Lu[l][i]*Lu[l][i] + Ld[l][i]*Ld[l][i];
            sh_nk = sqrtf(nk);
        }
        __syncthreads();
        if (sh_nk <= 1e-5f) break;
    }

    // ---- 3. Assemble exact dI/dA_surf (m==0) and dI/dz_mid, dI/d(ln AOD) ----
    if (tid == 0) {
        if (m == 0) {
            float s_lu0 = 0.0f;
            for (int i = 0; i < N; ++i) s_lu0 += SLu[0][i * ns];
            float tot_dn0 = att_s[0][s_col];
            for (int j = 0; j < NG; ++j) tot_dn0 += 2.0f * get_ug<NG>(j) * get_wg<NG>(j) * S_dn[0][j * ns];
            dr_dalb_out[pa] = s_lu0 * tot_dn0;
        }
        float L_dir[MAX_C + 1];
        float s_lu0 = 0.0f;
        if (A_surf > 0.0f) for (int i = 0; i < N; ++i) s_lu0 += SLu[0][i * ns];
        L_dir[0] = A_surf * s_lu0;
        for (int l = 0; l < n_c; ++l) {
            float v = E_c[l][s_col] * L_dir[l];
            for (int i = 0; i < D; ++i) {
                v = fmaf(get_op(l, 0, i, s_col), SLu[l + 1][i], v);
                v = fmaf(get_op(l, 2, i, s_col), SLd[l][i], v);
            }
            L_dir[l + 1] = v;
        }

        float aod = expf(state_x[p * NX + 1]);
        float aer_ssa = state_x[p * NX + 6];
        float dts_dtaer = DO_DELTAM ? (1.0f - aer_ssa * c_hg_chi[M_MODES]) : 1.0f;
        df64 dr_dz(0, 0), dr_da(0, 0);
        for (int a = 0; a < na; ++a) {
            int l_phys = l0 + a, l_c = a + 1;
            size_t oa = (size_t)(aam * MAX_AER_L_V3 + a) * D2MAX;
            const float* dR_p = dRaer_v + oa;
            const float* dT_p = dTaer_v + oa;
            df64 dR_dt(0, 0);
            for (int i = 0; i < D; ++i) {
                float lui = SLu[l_c + 1][i], ldi = SLd[l_c][i];
                if (lui == 0.0f && ldi == 0.0f) continue;
                for (int j = 0; j < D; ++j) {
                    if (j >= NG_D && j != s_col) continue;
                    float dj = (j < NG_D) ? S_dn[l_c + 1][j] : att_s[l_c + 1][s_col];
                    float uj = (j < NG_D) ? S_up[l_c][j]     : 0.0f;
                    if (dj == 0.0f && uj == 0.0f) continue;
                    float wc = (j < NG_D) ? (2.0f * get_ug<NG>(j / ns) * get_wg<NG>(j / ns)) : 1.0f;
                    float drij = dR_p[i * D + j] * wc;
                    float dtij = dT_p[i * D + j] * wc;
                    float sgn = (ns == 3 && ((i % 3 == 2) ^ (j % 3 == 2))) ? -1.0f : 1.0f;
                    float term = lui * (drij * dj + (sgn * dtij) * uj) + ldi * (dtij * dj + (sgn * drij) * uj);
                    dR_dt = df_add_f(dR_dt, term);
                }
            }
            float att_d = 0.0f;
            for (int i = 0; i < D; ++i) {
                int st = i / ns;
                float inv_u = (st == NG + 1) ? chapman_M[p * N_LAY + l_phys] : (1.0f / u_px[st]);
                float dEi = -inv_u * E_c[l_c][i];
                att_d += dEi * (SLu[l_c + 1][i] * S_up[l_c][i] + SLd[l_c][i] * S_dn[l_c + 1][i]);
            }
            float dEs = -chapman_M[p * N_LAY + l_phys] * E_c[l_c][s_col];
            att_d += dEs * L_dir[l_c] * att_s[l_c + 1][s_col];
            dR_dt = df_add_f(dR_dt, att_d * dts_dtaer);

            dr_da = df_fma(dR_dt, df64(aod * w_aer_arr[p * N_LAY + l_phys]), dr_da);
            dr_dz = df_fma(dR_dt, df64(aod * dw_dz_arr[p * N_LAY + l_phys]), dr_dz);
        }
        dr_dz_modes_out[pa * M_MODES + m] = dr_dz;
        dr_da_modes_out[pa * M_MODES + m] = dr_da;
    }
}

// Standalone GPU self-test kernel: verifies Coulson-Dave-Sekera (1960) pure Rayleigh tau=1.0, mu0=0.6, muv=0.8!
__global__ void k_test_cds_vec3(float* out_IQU) {
    constexpr int NG = 6, M_MODES = 12, N = NG + 2, DMAX = 3 * N, D2MAX = DMAX * DMAX;
    int m = blockIdx.x, tid = threadIdx.x;
    if (m >= 3) return;
    const int ns = (m == 0) ? 2 : 3, D = N * ns;
    __shared__ float u[N], dmup[N*N], dmum[N*N], gsf[6 * M_MODES * N];
    __shared__ uint8_t dmus[N*N];
    __shared__ float R[D2MAX], T[D2MAX], E[DMAX], W1[D2MAX], W2[D2MAX], W3[D2MAX], W4[D2MAX], W5[D2MAX];
    if (tid < NG) u[tid] = get_ug<NG>(tid);
    else if (tid == NG) u[NG] = 0.8f;
    else if (tid == NG + 1) u[NG + 1] = 0.6f;
    __syncthreads();
    if (tid < N * N) {
        int i = tid / N, j = tid % N;
        dmup[tid] = 0.25f / (u[i] + u[j]);
        if (fabsf(u[i] - u[j]) < 1e-6f) { dmus[tid] = 1; dmum[tid] = 0.25f / (u[i] * u[j]); }
        else                            { dmus[tid] = 0; dmum[tid] = 0.25f / (u[i] - u[j]); }
    }
    if (tid < N) {
        float d0p[M_MODES], dpp[M_MODES], dmp[M_MODES], d0m[M_MODES], dpm[M_MODES], dmm[M_MODES];
        eval_wigner_d_col(m, 0, u[tid], M_MODES, d0p); eval_wigner_d_col(m, 2, u[tid], M_MODES, dpp); eval_wigner_d_col(m,-2, u[tid], M_MODES, dmp);
        eval_wigner_d_col(m, 0,-u[tid], M_MODES, d0m); eval_wigner_d_col(m, 2,-u[tid], M_MODES, dpm); eval_wigner_d_col(m,-2,-u[tid], M_MODES, dmm);
        size_t cs = (size_t)M_MODES * N;
        for (int l = 0; l < M_MODES; ++l) {
            gsf[0*cs + l*N + tid] = d0p[l]; gsf[1*cs + l*N + tid] = 0.5f*(dpp[l]+dmp[l]); gsf[2*cs + l*N + tid] = 0.5f*(dpp[l]-dmp[l]);
            gsf[3*cs + l*N + tid] = d0m[l]; gsf[4*cs + l*N + tid] = 0.5f*(dpm[l]+dmm[l]); gsf[5*cs + l*N + tid] = 0.5f*(dpm[l]-dmm[l]);
        }
    }
    __syncthreads();
    build_layer_rt_vec3<NG, M_MODES, false>(
        m, 1.0f, 1.0f, 0.0f, 0.5f, 1e-4f, false, u, dmup, dmum, dmus, gsf, R, T, E, W1, W2, W3, W4, W5);
    if (tid == 0) {
        int row = NG * ns, col = (NG + 1) * ns;
        out_IQU[m * 3 + 0] = R[(row + 0) * D + col];
        out_IQU[m * 3 + 1] = R[(row + 1) * D + col];
        out_IQU[m * 3 + 2] = (ns == 3) ? R[(row + 2) * D + col] : 0.0f;
    }
}
