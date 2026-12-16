// ============================================================================
// DISAMAR-GPU Swath-Batched O2-A Radiative Transfer & ALH Retrieval Engine
// (src/swath_engine/disamar_swath_gpu.cu)
//
// Production swath-streaming GPU engine supporting 1 .. 10,000,000+ pixels
// in flat ~350 MB VRAM via fixed-size tile streaming (--tile 128).
//
// Architecture (0 FP64 ops in all RT, LUT, optics, and RBF kernels):
//   - 2D Legendre (ln P, ln T) O2 cross-section LUT via FP32 cuBLAS SGEMM
//   - Pseudo-spherical Chapman solar attenuation (LabosModule.f90:1022-1045)
//   - Hoisted pure-Rayleigh doubling (35 of 37 layers precomputed once/tile)
//   - Exact collapsed static-Rayleigh 2-stream + exact single-scattering base
//   - 16-anchor farthest-point 4D polyharmonic RBF spectral reconstruction
//   - Reciprocal-column adjoint analytic Jacobians + active-pixel compaction
//   - Batched GPU Rodgers Optimal Estimation with Levenberg-Marquardt damping
//
// CLI:
//   disamar-swath-gpu --in <input.swath> --out <output.swathout>
//                     [--mode warp6|balanced8|gold10]
//                     [--task retrieve|forward]
//                     [--max-iter 6] [--tile 128] [--write-spectra 1]
// ============================================================================
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <random>
#include "s5p_hdf5_stream.hpp"
#include "netcdf4_writer.hpp"
#ifdef HAVE_HDF5
#include "s5p_cloud_context.hpp"
#include "s5p_surfmap_gpu.cuh"
#include "s5p_band4_swir.hpp"
#include "warmstart_mlp.cuh"
#include "swath_spatial_mrf.cuh"
#include "twolayer_profile.cuh"
#endif

#define CUDA_CHECK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERROR] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

#define CUBLAS_CHECK(x) do { \
    cublasStatus_t s = (x); \
    if (s != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "[cuBLAS ERROR] %s:%d: status=%d\n", __FILE__, __LINE__, (int)s); \
        exit(1); \
    } \
} while (0)

// ============================================================================
// Double-Float (df64 = hi + lo, Dekker-Knuth EFT via hardware fmaf)
// Zero FP64 hardware instructions!
// ============================================================================
struct df64 {
    float hi, lo;
    df64() = default;
    __host__ __device__ __forceinline__ df64(float h, float l) : hi(h), lo(l) {}
    __host__ __device__ __forceinline__ explicit df64(float h) : hi(h), lo(0.0f) {}
};
__device__ __forceinline__ df64 two_sum(float a, float b) {
    float s = __fadd_rn(a, b), bb = __fsub_rn(s, a);
    return df64(s, __fadd_rn(__fsub_rn(a, __fsub_rn(s, bb)), __fsub_rn(b, bb)));
}
__device__ __forceinline__ df64 quick_two_sum(float a, float b) {
    float s = __fadd_rn(a, b); return df64(s, __fsub_rn(b, __fsub_rn(s, a)));
}
__device__ __forceinline__ df64 two_prod(float a, float b) {
    float p = __fmul_rn(a, b); return df64(p, __fmaf_rn(a, b, -p));
}
__device__ __forceinline__ df64 df_add(df64 a, df64 b) {
    df64 s = two_sum(a.hi, b.hi); return quick_two_sum(s.hi, __fadd_rn(s.lo, __fadd_rn(a.lo, b.lo)));
}
__device__ __forceinline__ df64 df_add_f(df64 a, float b) {
    df64 s = two_sum(a.hi, b); return quick_two_sum(s.hi, __fadd_rn(s.lo, a.lo));
}
__device__ __forceinline__ df64 df_sub(df64 a, df64 b) { return df_add(a, df64(-b.hi, -b.lo)); }
__device__ __forceinline__ df64 df_neg(df64 a) { return df64(-a.hi, -a.lo); }
__device__ __forceinline__ df64 df_mul(df64 a, df64 b) {
    df64 p = two_prod(a.hi, b.hi);
    return quick_two_sum(p.hi, __fmaf_rn(a.hi, b.lo, __fmaf_rn(a.lo, b.hi, p.lo)));
}
__device__ __forceinline__ df64 df_fma(df64 a, df64 b, df64 c) { return df_add(df_mul(a, b), c); }
__device__ __forceinline__ df64 df_div(df64 a, df64 b) {
    float q1 = __fdiv_rn(a.hi, b.hi);
    df64 r = df_sub(a, df_mul(b, df64(q1, 0.0f)));
    float q2 = __fdiv_rn(r.hi, b.hi);
    r = df_sub(r, df_mul(b, df64(q2, 0.0f)));
    float q3 = __fdiv_rn(r.hi, b.hi);
    return df_add_f(quick_two_sum(q1, q2), q3);
}
__device__ __forceinline__ df64 df_expm1_small(df64 x) {
    static constexpr double C2 = 1.0/2.0, C3 = 1.0/6.0, C4 = 1.0/24.0, C5 = 1.0/120.0,
                            C6 = 1.0/720.0, C7 = 1.0/5040.0, C8 = 1.0/40320.0, C9 = 1.0/362880.0;
    const float h[8] = {(float)C2,(float)C3,(float)C4,(float)C5,(float)C6,(float)C7,(float)C8,(float)C9};
    const float l[8] = {(float)(C2-(double)(float)C2),(float)(C3-(double)(float)C3),
                        (float)(C4-(double)(float)C4),(float)(C5-(double)(float)C5),
                        (float)(C6-(double)(float)C6),(float)(C7-(double)(float)C7),
                        (float)(C8-(double)(float)C8),(float)(C9-(double)(float)C9)};
    df64 acc(h[7], l[7]);
    #pragma unroll
    for (int k = 6; k >= 0; --k) acc = df_add(df_mul(acc, x), df64(h[k], l[k]));
    return df_add(x, df_mul(df_mul(x, x), acc));
}
__device__ __forceinline__ df64 df_exp(df64 x) {
    if (x.hi < -86.0f) return df64(0.0f, 0.0f);
    if (x.hi >  86.0f) return df64(1e38f, 0.0f);
    constexpr float INV_LN2 = 1.4426950408889634f;
    constexpr float LN2_HI  = 0.6931471824645996f;
    constexpr float LN2_LO  = -1.904654323148236e-9f;
    float kf = rintf(x.hi * INV_LN2); int k = (int)kf;
    df64 r = df_sub(x, df_mul(df64(kf, 0.0f), df64(LN2_HI, LN2_LO)));
    df64 er = df_add_f(df_expm1_small(r), 1.0f);
    return df64(ldexpf(er.hi, k), ldexpf(er.lo, k));
}

// ============================================================================
// Constants & Gauss-Legendre Quadrature Tables (NG in {6, 8, 10})
// ============================================================================
static constexpr uint32_t SWATH_IN_MAGIC  = 0x54415753u; // "SWAT"
static constexpr uint32_t SWATH_OUT_MAGIC = 0x54554F53u; // "SOUT"
static constexpr int N_LAY     = 37;
static constexpr int N_SUB     = 148;
static constexpr int K_TROPO   = 21; // layers 0..20 (0..13 km AGL) may hold aerosol; 21..36 (13..56 km) always pure Rayleigh
static constexpr int NX        = 8; // [z_mid_agl, ln_aod, A0, A1, c_rrs, dl_nm, aer_ssa, aer_dz_km]
static constexpr int NX_SWATH  = 6; // legacy .swath binary input width
static constexpr int NP_TREND  = 5;
static constexpr int MAX_AER_L = 5; // supports plumes up to 2.0 km thick on 0.5 km layers!
static constexpr float AER_G   = 0.70f;
static constexpr float AER_SSA_DEF = 0.95f;
static constexpr float AER_DZ_DEF  = 0.50f; // 0.50 km (~50 hPa operational TROPOMI box)
static constexpr float R_EARTH = 6371.0f;
static constexpr float DEG2RAD = 0.01745329251994329577f;
static constexpr float THRESH_RAY  = 2.0e-3f;

__constant__ float c_ug4[4]  = {0.0694318442f,0.3300094782f,0.6699905218f,0.9305681558f};
__constant__ float c_wg4[4]  = {0.1739274226f,0.3260725774f,0.3260725774f,0.1739274226f};
__constant__ float c_w4[6]   = {0.1554097919f,0.4639117182f,0.6610076192f,0.5689487163f,1.0f,1.0f};

__constant__ float c_ug6[6]  = {0.0337652429f,0.1693953068f,0.3806904070f,0.6193095930f,0.8306046932f,0.9662347571f};
__constant__ float c_wg6[6]  = {0.0856622462f,0.1803807865f,0.2339569673f,0.2339569673f,0.1803807865f,0.0856622462f};
__constant__ float c_w6[8]   = {0.0760579588f,0.2472070333f,0.4220549090f,0.5383155101f,0.5474031930f,0.4068656772f,1.0f,1.0f};

__constant__ float c_ug8[8]  = {0.0198550718f,0.1016667613f,0.2372337950f,0.4082826788f,0.5917173212f,0.7627662050f,0.8983332387f,0.9801449282f};
__constant__ float c_wg8[8]  = {0.0506142681f,0.1111905172f,0.1568533229f,0.1813418917f,0.1813418917f,0.1568533229f,0.1111905172f,0.0506142681f};
__constant__ float c_w8[10]  = {0.0448319066f,0.1503620948f,0.2728036256f,0.3848084025f,0.4632561675f,0.4891674844f,0.4469589186f,0.3149898989f,1.0f,1.0f};

__constant__ float c_ug10[10] = {0.0130467357f,0.0674683167f,0.1602952159f,0.2833023029f,0.4255628305f,0.5744371695f,0.7166976971f,0.8397047841f,0.9325316833f,0.9869532643f};
__constant__ float c_wg10[10] = {0.0333356722f,0.0747256746f,0.1095431813f,0.1346333597f,0.1477621124f,0.1477621124f,0.1346333597f,0.1095431813f,0.0747256746f,0.0333356722f};
__constant__ float c_w10[12]  = {0.0294931079f,0.1004152924f,0.1873992950f,0.2761953687f,0.3546323809f,0.4120195374f,0.4392981193f,0.4289147546f,0.3733203962f,0.2565180323f,1.0f,1.0f};

__constant__ float c_hg_chi[34];
__constant__ float c_cld_chi[34];
__constant__ int   c_aer_use_lut = 0;
__constant__ float c_aer_phase_lut[181];
__constant__ int   c_aer_auto_phase = 0;       // 1 = per-pixel optical species (0=spheroid_dust, 1=mie_smoke)
__constant__ float c_aer_chi_sp[2][34];        // [0]=spheroid_dust, [1]=mie_smoke
__constant__ float c_aer_p181_sp[2][181];      // [0]=spheroid_dust, [1]=mie_smoke
__device__ const uint8_t* g_px_aer_sp = nullptr;
#include "mie_phase_tables.cuh"

__device__ __forceinline__ int get_px_species(int p) {
    return (c_aer_auto_phase && g_px_aer_sp && p >= 0) ? (int)g_px_aer_sp[p] : -1;
}
__device__ __forceinline__ float get_aer_chi(int l, int sp) {
    return (sp >= 0) ? c_aer_chi_sp[sp][l] : c_hg_chi[l];
}
__device__ __forceinline__ float get_px_angstrom(int sp, float def_alpha) {
    return (sp == 0) ? 0.30f : ((sp == 1) ? 1.50f : def_alpha);
}
__device__ __forceinline__ float get_px_aae(int sp, float def_aae) {
    return (sp == 0) ? 2.20f : ((sp == 1) ? 1.40f : def_aae);
}

__device__ __forceinline__ float eval_aer_phase(float cosT, int sp = -1) {
    if (sp >= 0) {
        float th_deg = acosf(fminf(1.0f, fmaxf(-1.0f, cosT))) * (180.0f / 3.14159265358979323846f);
        int i0 = min(179, max(0, (int)th_deg));
        float f = th_deg - (float)i0;
        return (1.0f - f) * c_aer_p181_sp[sp][i0] + f * c_aer_p181_sp[sp][i0 + 1];
    }
    if (c_aer_use_lut) {
        float th_deg = acosf(fminf(1.0f, fmaxf(-1.0f, cosT))) * (180.0f / 3.14159265358979323846f);
        int i0 = min(179, max(0, (int)th_deg));
        float f = th_deg - (float)i0;
        return (1.0f - f) * c_aer_phase_lut[i0] + f * c_aer_phase_lut[i0 + 1];
    }
    float g = c_hg_chi[1];
    float dhg = 1.0f + g * g - 2.0f * g * cosT;
    return (1.0f - g * g) / (dhg * sqrtf(dhg));
}
__constant__ float c_z_edges[N_LAY + 1];
__constant__ float c_zq[N_SUB];
__constant__ float c_dzq[N_SUB];
__constant__ float c_z_ref[64];
__constant__ float c_lnp_ref[64];
__constant__ float c_T_ref[64];
__constant__ float c_lnp_met[11] = {
    6.90775528f, 6.82979374f, 6.74523635f, 6.55108034f, 6.21460810f,
    5.99146455f, 5.70378247f, 5.52146092f, 5.29831737f, 4.60517019f, 3.91202301f
};

__device__ __forceinline__ float interp_asc(float x, const float* xs, const float* ys, int n) {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (xs[mid] <= x) lo = mid; else hi = mid; }
    float t = (x - xs[lo]) / fmaxf(1e-30f, xs[hi] - xs[lo]);
    return fmaf(t, ys[hi] - ys[lo], ys[lo]);
}

__device__ __forceinline__ float interp_neg_lnp(float neg_lnp, const float* lnp_ref, const float* z_ref, int n) {
    // -lnp_ref[i] is monotonically increasing with i
    if (neg_lnp <= -lnp_ref[0]) return z_ref[0];
    if (neg_lnp >= -lnp_ref[n - 1]) return z_ref[n - 1];
    int lo = 0, hi = n - 1;
    while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (-lnp_ref[mid] <= neg_lnp) lo = mid; else hi = mid; }
    float x0 = -lnp_ref[lo], x1 = -lnp_ref[hi];
    float t = (neg_lnp - x0) / fmaxf(1e-30f, x1 - x0);
    return fmaf(t, z_ref[hi] - z_ref[lo], z_ref[lo]);
}

__device__ __forceinline__ float eval_met_T(
    float lnp, float z_amsl, float z_50, float T_ref_50, int n_ref, const float* __restrict__ T_row)
{
    if (lnp >= c_lnp_met[0]) return T_row[0];
    if (lnp >= c_lnp_met[10]) {
        // c_lnp_met is monotonically decreasing from ln(1000) to ln(50)
        int lo = 0;
        #pragma unroll
        for (int k = 0; k < 10; ++k) {
            if (lnp <= c_lnp_met[k] && lnp >= c_lnp_met[k + 1]) { lo = k; break; }
        }
        float t = (c_lnp_met[lo] - lnp) / fmaxf(1e-6f, c_lnp_met[lo] - c_lnp_met[lo + 1]);
        return fmaf(t, T_row[lo + 1] - T_row[lo], T_row[lo]);
    }
    // Smooth stratospheric blend above 50 hPa into US76 upper atmosphere
    float T_us = interp_asc(z_amsl, c_z_ref, c_T_ref, n_ref);
    float dz_above = fmaxf(0.0f, z_amsl - z_50);
    return T_us + (T_row[10] - T_ref_50) * expf(-dz_above * 0.125f);
}

// Hydrostatic per-pixel atmosphere builder (1 thread per pixel, RK2 hydrostatic integration)
__global__ void k_build_atmosphere(
    int Pn, int n_ref, float P_min, float P_max, float T_min, float T_max, float c_rrs_prior, bool use_per_px_met,
    float aer_ssa_prior, float aer_dz_prior,
    const float* __restrict__ surf_p_hpa, const float* __restrict__ z_surf_in,
    const float* __restrict__ T_met, const float* __restrict__ aod_p, const float* __restrict__ alb_p,
    float* __restrict__ z_surf_out, float* __restrict__ sub_P, float* __restrict__ sub_T,
    float* __restrict__ sub_dz, float* __restrict__ sub_na, float* __restrict__ z_lev,
    float* __restrict__ x_init, float* __restrict__ x_prior)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= Pn) return;

    float sp = surf_p_hpa[p];
    float z_surf = (z_surf_in[p] > -900.0f)
        ? z_surf_in[p]
        : interp_neg_lnp(-logf(fmaxf(1.0f, sp)), c_lnp_ref, c_z_ref, n_ref);
    z_surf_out[p] = z_surf;

    for (int l = 0; l <= N_LAY; ++l) z_lev[p * (N_LAY + 1) + l] = c_z_edges[l];

    if (!use_per_px_met) {
        float p_ref_s = expf(interp_asc(z_surf, c_z_ref, c_lnp_ref, n_ref));
        for (int s = 0; s < N_SUB; ++s) {
            int idx = p * N_SUB + s;
            float z_amsl = z_surf + c_zq[s];
            float T = fminf(T_max, fmaxf(T_min, interp_asc(z_amsl, c_z_ref, c_T_ref, n_ref)));
            float P = fminf(P_max, fmaxf(P_min, sp * expf(interp_asc(z_amsl, c_z_ref, c_lnp_ref, n_ref)) / fmaxf(1e-30f, p_ref_s)));
            sub_P[idx] = P; sub_T[idx] = T; sub_dz[idx] = c_dzq[s];
            sub_na[idx] = 7.24297156e18f * (P / T);
        }
    } else {
        // Exact RK2 hydrostatic integration of d(ln P)/dz = -(g(z)/R_dry) / T(P) upward from (z_surf, sp)
        const float* T_row = T_met + p * 11;
        float z_50 = interp_neg_lnp(-c_lnp_met[10], c_lnp_ref, c_z_ref, n_ref);
        float T_ref_50 = interp_asc(z_50, c_z_ref, c_T_ref, n_ref);
        float z_prev = 0.0f;
        float lnp_cur = logf(fmaxf(1.0f, sp));
        constexpr float G0_OVER_RD = 34.163195f; // g0 / R_dry (K / km)

        for (int s = 0; s < N_SUB; ++s) {
            float z_agl = c_zq[s];
            float dz = z_agl - z_prev;
            float z_mid = z_surf + 0.5f * (z_prev + z_agl);
            float g_fac = 1.0f / ((1.0f + z_mid / R_EARTH) * (1.0f + z_mid / R_EARTH));
            float T0 = eval_met_T(lnp_cur, z_surf + z_prev, z_50, T_ref_50, n_ref, T_row);
            float lnp_half = lnp_cur - 0.5f * (G0_OVER_RD * g_fac) * dz / fmaxf(150.0f, T0);
            float T_mid = eval_met_T(lnp_half, z_mid, z_50, T_ref_50, n_ref, T_row);
            lnp_cur -= (G0_OVER_RD * g_fac) * dz / fmaxf(150.0f, T_mid);
            z_prev = z_agl;

            float T_cur = eval_met_T(lnp_cur, z_surf + z_agl, z_50, T_ref_50, n_ref, T_row);
            float P = fminf(P_max, fmaxf(P_min, expf(lnp_cur)));
            float T = fminf(T_max, fmaxf(T_min, T_cur));
            int idx = p * N_SUB + s;
            sub_P[idx]  = P;
            sub_T[idx]  = T;
            sub_dz[idx] = c_dzq[s];
            sub_na[idx] = 7.24297156e18f * (P / T);
        }
    }

    float aod_c = fminf(6.0f, fmaxf(0.05f, aod_p[p]));
    float aod_i = fminf(5.0f, fmaxf(0.06f, aod_p[p]));
    float alb_c = fminf(0.85f, fmaxf(0.005f, alb_p[p]));
    x_prior[p*NX+0] = 2.0f; x_prior[p*NX+1] = logf(aod_c); x_prior[p*NX+2] = alb_c;
    x_prior[p*NX+3] = 0.0f; x_prior[p*NX+4] = c_rrs_prior; x_prior[p*NX+5] = 0.0f;
    x_prior[p*NX+6] = aer_ssa_prior; x_prior[p*NX+7] = aer_dz_prior;
    x_init[p*NX+0]  = 2.5f; x_init[p*NX+1]  = logf(aod_i); x_init[p*NX+2]  = alb_c;
    x_init[p*NX+3]  = 0.0f; x_init[p*NX+4]  = c_rrs_prior; x_init[p*NX+5]  = 0.0f;
    x_init[p*NX+6]  = aer_ssa_prior; x_init[p*NX+7]  = aer_dz_prior;
}

__global__ void k_resample_l1b_spectra(
    int Pn, int N_nom, int n_ch_win, float dau2, int n_gpx_isrf,
    const int* __restrict__ gpx_idx, const float* __restrict__ sza_deg,
    const float* __restrict__ wl_win_grid,
    const float* __restrict__ raw_rad, const float* __restrict__ raw_ndb, const uint8_t* __restrict__ raw_ql,
    const float* __restrict__ wl_nom, const float* __restrict__ solar_nom,
    const int* __restrict__ nat_c0, const int* __restrict__ nat_n, const float* __restrict__ nat_sol_row,
    float* __restrict__ y_meas_out, float* __restrict__ se_meas_out)
{
    static constexpr int MAX_CH_WIN = 512;
    int p = blockIdx.x;
    if (p >= Pn) return;
    int tid = threadIdx.x;
    int gx = gpx_idx[p];
    float mu0 = fmaxf(1e-4f, cosf(sza_deg[p] * DEG2RAD));
    float scale = 3.14159265358979323846f * dau2 / mu0;

    // Fast unblurred native-detector path (ZERO linear interpolation of TROPOMI L1B radiances!)
    if (nat_sol_row && gx >= 0 && gx < n_gpx_isrf) {
        int c0 = nat_c0[gx], nn = nat_n[gx];
        const float* rad_r = raw_rad + (size_t)p * n_ch_win;
        const float* ndb_r = raw_ndb + (size_t)p * n_ch_win;
        const uint8_t* ql_r = raw_ql + (size_t)p * n_ch_win;
        const float* sol_r = nat_sol_row + (size_t)gx * N_nom;
        for (int k = tid; k < N_nom; k += blockDim.x) {
            if (k >= nn) {
                y_meas_out[(size_t)p * N_nom + k]  = 0.0f;
                se_meas_out[(size_t)p * N_nom + k] = 1e10f;
                continue;
            }
            int c = c0 + k;
            float r = rad_r[c], db = ndb_r[c];
            uint8_t q = ql_r[c];
            if (!(r > 0.0f && r < 1e30f) || db <= -127.0f || q < 50) {
                y_meas_out[(size_t)p * N_nom + k]  = 0.0f;
                se_meas_out[(size_t)p * N_nom + k] = 1e10f;
                continue;
            }
            float snr = fmaxf(1.0f, powf(10.0f, db * 0.1f));
            float inv_sol = 1.0f / fmaxf(1e-30f, sol_r[k]);
            float y  = r * scale * inv_sol;
            float sy = (r / snr) * scale * inv_sol;
            float floor_s = 0.002f * fmaxf(y, 0.01f);
            y_meas_out[(size_t)p * N_nom + k]  = y;
            se_meas_out[(size_t)p * N_nom + k] = sy * sy + floor_s * floor_s;
        }
        return;
    }

    // Legacy static-grid linear interpolation path (when --use-row-isrf 0)
    __shared__ float s_wlv[MAX_CH_WIN], s_radv[MAX_CH_WIN], s_sigv[MAX_CH_WIN];
    __shared__ int sh_nv;
    if (tid == 0) {
        const float* wl_r  = wl_win_grid + (size_t)gx * n_ch_win;
        const float* rad_r = raw_rad + (size_t)p * n_ch_win;
        const float* ndb_r = raw_ndb + (size_t)p * n_ch_win;
        const uint8_t* ql_r = raw_ql + (size_t)p * n_ch_win;
        int nv = 0;
        int lim = min(n_ch_win, MAX_CH_WIN);
        for (int c = 0; c < lim; ++c) {
            float w = wl_r[c], r = rad_r[c], db = ndb_r[c];
            uint8_t q = ql_r[c];
            if (r < 1e30f && w < 1e30f && db > -127.0f && q >= 50 && r > 0.0f) {
                float snr = fmaxf(1.0f, powf(10.0f, db * 0.1f));
                s_wlv[nv]  = w;
                s_radv[nv] = r;
                s_sigv[nv] = r / snr;
                ++nv;
            }
        }
        sh_nv = nv;
    }
    __syncthreads();
    int nv = sh_nv;
    for (int k = tid; k < N_nom; k += blockDim.x) {
        if (nv < 20) {
            y_meas_out[(size_t)p * N_nom + k]  = 0.2f;
            se_meas_out[(size_t)p * N_nom + k] = 1.0f;
            continue;
        }
        float w0 = wl_nom[k];
        float rn = interp_asc(w0, s_wlv, s_radv, nv);
        float sn = interp_asc(w0, s_wlv, s_sigv, nv);
        float inv_sol = 1.0f / fmaxf(1e-30f, solar_nom[k]);
        float y  = rn * scale * inv_sol;
        float sy = sn * scale * inv_sol;
        float floor_s = 0.002f * fmaxf(y, 0.01f);
        y_meas_out[(size_t)p * N_nom + k]  = y;
        se_meas_out[(size_t)p * N_nom + k] = sy * sy + floor_s * floor_s;
    }
}

// Exact per-row 448-gpx TROPOMI Band-6 ISRF convolution directly from official ESA CKD
// at each detector row's EXACT native optical-smile wavelength grid (ZERO radiance interpolation)!
struct RowIsrfHeader {
    uint32_t magic, version, n_gpx, n_cwl, n_dwl, N_hr, N_nom, reserved;
    float dwl_min, dwl_max, dwl_step, pad[5];
};
static constexpr uint32_t ROW_ISRF_MAGIC = 0x46525349u; // "ISRF"

__global__ void k_convolve_isrf_per_row(
    int n_act, int stride, int N_hr, int N_nom,
    int n_gpx, int n_cwl, int n_dwl, float dwl_min, float inv_dwl_step,
    const int* __restrict__ act_list, const int* __restrict__ gpx_idx,
    const float* __restrict__ wl_hr, const float* __restrict__ nat_wl_row,
    const int* __restrict__ nat_n, const float* __restrict__ sol_hr_dw,
    const int* __restrict__ w_lo_row, const int* __restrict__ w_hi_row,
    const int* __restrict__ cwl_ic_row, const float* __restrict__ cwl_tc_row,
    const float* __restrict__ isrf_peak, const uint16_t* __restrict__ isrf_u16,
    const float* __restrict__ FK_hr, float* __restrict__ out_compact)
{
    int ai = blockIdx.x, k = threadIdx.x;
    if (ai >= n_act || k >= N_nom) return;
    int p = act_list[ai];
    int gx = min(n_gpx - 1, max(0, gpx_idx[p]));
    if (k >= nat_n[gx]) {
        for (int s = 0; s < stride; ++s) out_compact[(size_t)(ai * stride + s) * N_nom + k] = 0.0f;
        return;
    }
    int gk = gx * N_nom + k;
    int ic = cwl_ic_row[gk];
    float tc = cwl_tc_row[gk];
    float w0 = nat_wl_row[gk];
    int lo = w_lo_row[gk], hi = w_hi_row[gk];

    float pk0 = isrf_peak[gx * n_cwl + ic] * (1.0f / 65535.0f);
    float pk1 = isrf_peak[gx * n_cwl + ic + 1] * (1.0f / 65535.0f);
    const uint16_t* row0 = isrf_u16 + ((size_t)gx * n_cwl + ic) * n_dwl;
    const uint16_t* row1 = row0 + n_dwl;

    const float* fk0 = FK_hr + (size_t)(ai * stride + 0) * N_hr;
    const float* fk1 = (stride > 1) ? (fk0 + N_hr) : nullptr;
    const float* fk2 = (stride > 2) ? (fk0 + 2 * N_hr) : nullptr;
    const float* fk3 = (stride > 3) ? (fk0 + 3 * N_hr) : nullptr;
    const float* fk4 = (stride > 4) ? (fk0 + 4 * N_hr) : nullptr;
    const float* fk5 = (stride > 5) ? (fk0 + 5 * N_hr) : nullptr;
    const float* fk6 = (stride > 6) ? (fk0 + 6 * N_hr) : nullptr;

    float sw = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f;
    for (int w = lo; w <= hi; ++w) {
        float u = (wl_hr[w] - w0 - dwl_min) * inv_dwl_step;
        if (u < 0.0f || u > (float)(n_dwl - 1)) continue;
        int i0 = min(n_dwl - 2, max(0, (int)u));
        float fu = u - (float)i0;
        float k0 = ((1.0f - fu) * (float)row0[i0] + fu * (float)row0[i0 + 1]) * pk0;
        float k1 = ((1.0f - fu) * (float)row1[i0] + fu * (float)row1[i0 + 1]) * pk1;
        float wt = ((1.0f - tc) * k0 + tc * k1) * sol_hr_dw[w];
        sw += wt;
        a0 = fmaf(wt, fk0[w], a0);
        if (stride > 1) {
            a1 = fmaf(wt, fk1[w], a1);
            a2 = fmaf(wt, fk2[w], a2);
            a3 = fmaf(wt, fk3[w], a3);
            a4 = fmaf(wt, fk4[w], a4);
            if (stride > 5) {
                a5 = fmaf(wt, fk5[w], a5);
                a6 = fmaf(wt, fk6[w], a6);
            }
        }
    }
    float inv_sw = 1.0f / fmaxf(1e-30f, sw);
    out_compact[(size_t)(ai * stride + 0) * N_nom + k] = a0 * inv_sw;
    if (stride > 1) {
        out_compact[(size_t)(ai * stride + 1) * N_nom + k] = a1 * inv_sw;
        out_compact[(size_t)(ai * stride + 2) * N_nom + k] = a2 * inv_sw;
        out_compact[(size_t)(ai * stride + 3) * N_nom + k] = a3 * inv_sw;
        out_compact[(size_t)(ai * stride + 4) * N_nom + k] = a4 * inv_sw;
        if (stride > 5) {
            out_compact[(size_t)(ai * stride + 5) * N_nom + k] = a5 * inv_sw;
            out_compact[(size_t)(ai * stride + 6) * N_nom + k] = a6 * inv_sw;
        }
    }
}

struct OssLiftHeader {
    uint32_t magic, version, N_hr_full, N_oss, K_lift, pad[3];
};
static constexpr uint32_t OSSL_MAGIC = 0x4C53534Fu; // "OSSL"

// Ultra-fast pre-composed per-row OSS ISRF convolution (~60 pure FP32 FMA taps, 0 FP64 ops, 0 uint16 interp!)
__global__ void k_convolve_oss_per_row(
    int n_act, int stride, int N_hr, int N_nom, int n_gpx,
    const int* __restrict__ act_list, const int* __restrict__ gpx_idx,
    const int* __restrict__ nat_n, const int* __restrict__ oss_lo,
    const int* __restrict__ oss_hi, const int* __restrict__ oss_off,
    const float* __restrict__ oss_wt, const float* __restrict__ FK_hr,
    float* __restrict__ out_compact)
{
    int ai = blockIdx.x, k = threadIdx.x;
    if (ai >= n_act || k >= N_nom) return;
    int p = act_list[ai];
    int gx = min(n_gpx - 1, max(0, gpx_idx[p]));
    if (k >= nat_n[gx]) {
        for (int s = 0; s < stride; ++s) out_compact[(size_t)(ai * stride + s) * N_nom + k] = 0.0f;
        return;
    }
    int gk = gx * N_nom + k;
    int lo = oss_lo[gk], hi = oss_hi[gk];
    const float* wt_ptr = oss_wt + oss_off[gk];
    const float* fk0 = FK_hr + (size_t)(ai * stride + 0) * N_hr;
    const float* fk1 = (stride > 1) ? (fk0 + N_hr) : nullptr;
    const float* fk2 = (stride > 2) ? (fk0 + 2 * N_hr) : nullptr;
    const float* fk3 = (stride > 3) ? (fk0 + 3 * N_hr) : nullptr;
    const float* fk4 = (stride > 4) ? (fk0 + 4 * N_hr) : nullptr;
    const float* fk5 = (stride > 5) ? (fk0 + 5 * N_hr) : nullptr;
    const float* fk6 = (stride > 6) ? (fk0 + 6 * N_hr) : nullptr;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f;
    for (int w = lo; w <= hi; ++w) {
        float wt = wt_ptr[w - lo];
        a0 = fmaf(wt, fk0[w], a0);
        if (stride > 1) {
            a1 = fmaf(wt, fk1[w], a1);
            a2 = fmaf(wt, fk2[w], a2);
            a3 = fmaf(wt, fk3[w], a3);
            a4 = fmaf(wt, fk4[w], a4);
            if (stride > 5) {
                a5 = fmaf(wt, fk5[w], a5);
                a6 = fmaf(wt, fk6[w], a6);
            }
        }
    }
    out_compact[(size_t)(ai * stride + 0) * N_nom + k] = a0;
    if (stride > 1) {
        out_compact[(size_t)(ai * stride + 1) * N_nom + k] = a1;
        out_compact[(size_t)(ai * stride + 2) * N_nom + k] = a2;
        out_compact[(size_t)(ai * stride + 3) * N_nom + k] = a3;
        out_compact[(size_t)(ai * stride + 4) * N_nom + k] = a4;
        if (stride > 5) {
            out_compact[(size_t)(ai * stride + 5) * N_nom + k] = a5;
            out_compact[(size_t)(ai * stride + 6) * N_nom + k] = a6;
        }
    }
}

template<int NG> __device__ __forceinline__ float get_ug(int i);
template<> __device__ __forceinline__ float get_ug<4>(int i)  { return c_ug4[i]; }
template<> __device__ __forceinline__ float get_ug<6>(int i)  { return c_ug6[i]; }
template<> __device__ __forceinline__ float get_ug<8>(int i)  { return c_ug8[i]; }
template<> __device__ __forceinline__ float get_ug<10>(int i) { return c_ug10[i]; }
template<int NG> __device__ __forceinline__ float get_wg(int i);
template<> __device__ __forceinline__ float get_wg<4>(int i)  { return c_wg4[i]; }
template<> __device__ __forceinline__ float get_wg<6>(int i)  { return c_wg6[i]; }
template<> __device__ __forceinline__ float get_wg<8>(int i)  { return c_wg8[i]; }
template<> __device__ __forceinline__ float get_wg<10>(int i) { return c_wg10[i]; }
template<int NG> __device__ __forceinline__ float get_w(int i);
template<> __device__ __forceinline__ float get_w<4>(int i)   { return c_w4[i]; }
template<> __device__ __forceinline__ float get_w<6>(int i)   { return c_w6[i]; }
template<> __device__ __forceinline__ float get_w<8>(int i)   { return c_w8[i]; }
template<> __device__ __forceinline__ float get_w<10>(int i)  { return c_w10[i]; }

// ============================================================================
// Device Physics Helpers & Kernels
// ============================================================================
__device__ __forceinline__ void compute_aerosol_box(
    float z_mid, float dz_km, const float* __restrict__ z_lev,
    float w_l[N_LAY], float dw_dz[N_LAY], float dw_ddz[N_LAY], int& l0, int& l1)
{
    float hw = 0.5f * fminf(2.0f, fmaxf(0.25f, dz_km));
    float zb = z_mid - hw, zt = z_mid + hw;
    float sum_ov = 0.0f, dsum_dz = 0.0f, dsum_ddz = 0.0f;
    float ov[N_LAY], dov_dz[N_LAY], dov_ddz[N_LAY];
    l0 = N_LAY; l1 = -1;
    for (int l = 0; l < N_LAY; ++l) {
        float a = z_lev[l], b = z_lev[l+1], lo = fmaxf(a, zb), hi = fminf(b, zt);
        if (hi > lo) {
            float top_in = (zt < b) ? 1.0f : 0.0f;
            float bot_in = (zb > a) ? 1.0f : 0.0f;
            ov[l] = hi - lo;
            dov_dz[l]  = top_in - bot_in;
            dov_ddz[l] = 0.5f * (top_in + bot_in);
            sum_ov += ov[l]; dsum_dz += dov_dz[l]; dsum_ddz += dov_ddz[l];
            if (l < l0) l0 = l; if (l > l1) l1 = l;
        } else { ov[l] = 0.0f; dov_dz[l] = 0.0f; dov_ddz[l] = 0.0f; }
    }
    if (sum_ov <= 1e-12f) { for (int l=0;l<N_LAY;++l){w_l[l]=0;dw_dz[l]=0;dw_ddz[l]=0;} w_l[0]=1; l0=0; l1=0; return; }
    float inv_s = 1.0f / sum_ov;
    for (int l = 0; l < N_LAY; ++l) {
        w_l[l]    = ov[l] * inv_s;
        dw_dz[l]  = (dov_dz[l]  - w_l[l] * dsum_dz)  * inv_s;
        dw_ddz[l] = (dov_ddz[l] - w_l[l] * dsum_ddz) * inv_s;
    }
}

template<int NG>
__global__ void k_precompute_chapman_and_geom(
    int P, const float* __restrict__ sza_deg, const float* __restrict__ vza_deg, const float* __restrict__ z_lev,
    float* __restrict__ u_out, float* __restrict__ dmup, float* __restrict__ dmum, uint8_t* __restrict__ dmus, float* __restrict__ chapman_M_out)
{
    constexpr int N = NG + 2, N2 = N * N;
    int p = blockIdx.x; if (p >= P) return; int tid = threadIdx.x;
    __shared__ float su[N];
    if (tid < NG) su[tid] = get_ug<NG>(tid);
    else if (tid == NG)     su[NG]     = fmaxf(1e-4f, cosf(vza_deg[p] * DEG2RAD));
    else if (tid == NG + 1) su[NG + 1] = fmaxf(1e-4f, cosf(sza_deg[p] * DEG2RAD));
    __syncthreads();
    if (tid < N) u_out[p*N + tid] = su[tid];
    if (tid < N2) {
        int i = tid/N, j = tid%N; float ui = su[i], uj = su[j];
        dmup[p*N2 + tid] = 0.25f / (ui + uj);
        if (fabsf(ui - uj) < 1e-6f) { dmus[p*N2+tid]=1; dmum[p*N2+tid]=0.25f/(ui*uj); }
        else                        { dmus[p*N2+tid]=0; dmum[p*N2+tid]=0.25f/(ui-uj); }
    }
    if (tid < N_LAY) {
        float mu0 = su[NG+1], sin2 = fmaxf(0.0f, 1.0f-mu0*mu0), r0_s2 = R_EARTH*R_EARTH*sin2;
        float zb = z_lev[p*(N_LAY+1)+tid], zt = z_lev[p*(N_LAY+1)+tid+1], dz = zt - zb;
        float xb = R_EARTH + zb, xt = R_EARTH + zt;
        chapman_M_out[p*N_LAY + tid] = (dz > 1e-6f) ? ((sqrtf(fmaxf(1e-6f, xt*xt-r0_s2)) - sqrtf(fmaxf(1e-6f, xb*xb-r0_s2))) / dz) : (1.0f/mu0);
    }
}

template<int NG, int M_MODES>
__global__ void k_build_plm(int P, const float* __restrict__ u_arr, float* __restrict__ pb, float* __restrict__ mb) {
    constexpr int N = NG + 2;
    int pm = blockIdx.x, p = pm/M_MODES, m = pm%M_MODES, imu = threadIdx.x;
    if (p >= P || imu >= N) return;
    float x = u_arr[p*N + imu], w = get_w<NG>(imu), sin2 = fmaxf(0.0f, 1.0f-x*x), qmm = 1.0f;
    for (int k = 1; k <= m; ++k) qmm *= sqrtf((float)(2*k-1)/(float)(2*k)*sin2);
    size_t base = (size_t)pm*M_MODES*N + imu;
    for (int l = 0; l < m; ++l) { pb[base+l*N]=0; mb[base+l*N]=0; }
    float qp = 0.0f, qc = qmm;
    for (int l = m; l < M_MODES; ++l) {
        float val = qc*w, sgn = ((l-m)&1)?-1.0f:1.0f;
        pb[base+l*N] = val; mb[base+l*N] = sgn*val;
        if (l+1 < M_MODES) {
            float a = sqrtf((float)((l+1)*(l+1)-m*m)), b = (l==m)?0.0f:sqrtf((float)(l*l-m*m));
            float qn = ((float)(2*l+1)*x*qc - b*qp)/a; qp = qc; qc = qn;
        }
    }
}

__global__ void k_legendre_basis(
    int n_rows, int nc_T, int nc_p, float lnP_min, float lnP_max, float lnT_min, float lnT_max,
    const float* __restrict__ sub_p, const float* __restrict__ sub_T, float* __restrict__ B_out)
{
    int row = blockIdx.x*blockDim.x + threadIdx.x; if (row >= n_rows) return;
    float sT = fminf(1.0f, fmaxf(-1.0f, 2.0f*(logf(sub_T[row])-lnT_min)/(lnT_max-lnT_min)-1.0f));
    float sp = fminf(1.0f, fmaxf(-1.0f, 2.0f*(logf(sub_p[row])-lnP_min)/(lnP_max-lnP_min)-1.0f));
    float PT[16], PP[24];
    PT[0]=1; if (nc_T>1) PT[1]=sT; for (int k=2;k<nc_T;++k) PT[k]=((2*k-1)*sT*PT[k-1]-(k-1)*PT[k-2])/(float)k;
    PP[0]=1; if (nc_p>1) PP[1]=sp; for (int j=2;j<nc_p;++j) PP[j]=((2*j-1)*sp*PP[j-1]-(j-1)*PP[j-2])/(float)j;
    float* dst = B_out + (size_t)row*(nc_T*nc_p);
    for (int k=0;k<nc_T;++k) for (int j=0;j<nc_p;++j) dst[k*nc_p+j] = PT[k]*PP[j];
}

__device__ __forceinline__ void delta_eddington_2s_ray(
    float tau, float ssa, float mu0,
    float& r_dif, float& t_dif, float& r_dir, float& t_dir, float& e0)
{
    if (tau <= 1e-12f) { r_dif=0; t_dif=1; r_dir=0; t_dir=0; e0=1; return; }
    constexpr float S3 = 1.7320508075688772f;
    float g1 = 0.5f*S3*(2.0f - ssa), g2 = 0.5f*S3*ssa;
    float k2 = fmaxf(0.0f, g1*g1 - g2*g2), k = sqrtf(k2), kt = k*tau;
    e0 = expf(-fminf(80.0f, tau / mu0));
    if (ssa <= 1e-12f) { r_dif=0; t_dif=expf(-fminf(80.0f, S3*tau)); r_dir=0; t_dir=0; return; }
    float ek, ek2, D;
    if (kt < 1e-3f) { float inv = 1.0f/(1.0f + g1*tau); r_dif = g2*tau*inv; t_dif = inv; ek = 1.0f - kt; ek2 = ek*ek; D = 2.0f*k; }
    else { ek = expf(-fminf(80.0f, kt)); ek2 = ek*ek; D = fmaxf(1e-30f, (k+g1)+(k-g1)*ek2); r_dif = g2*(1.0f-ek2)/D; t_dif = 2.0f*k*ek/D; }
    if (tau < 1e-3f) { float half_s = 0.5f*ssa*tau/mu0; r_dir = half_s; t_dir = half_s; return; }
    float me = mu0, d0 = 1.0f - k2*me*me;
    if (fabsf(d0) < 1e-3f) { me = fminf(1.0f, fmaxf(1e-4f, me + ((d0>=0)?2e-3f:-2e-3f))); d0=1.0f-k2*me*me; e0=expf(-fminf(80.0f,tau/me)); }
    if (kt < 1e-3f) { ek = expf(-fminf(80.0f, kt)); ek2 = ek*ek; D = fmaxf(1e-30f, (k+g1)+(k-g1)*ek2); }
    float a12 = 0.5f*(g1 + g2);
    float nr = (1.0f-k*me)*(a12+0.5f*k) - (1.0f+k*me)*(a12-0.5f*k)*ek2 - 2.0f*k*(0.5f-a12*me)*ek*e0;
    float nt = 2.0f*k*(0.5f+a12*me)*ek - e0*((1.0f+k*me)*(a12+0.5f*k) - (1.0f-k*me)*(a12-0.5f*k)*ek2);
    r_dir = fmaxf(0.0f, (ssa/d0)*(nr/D)); t_dir = fmaxf(0.0f, (ssa/d0)*(nt/D));
}

__global__ void k_precompute_static_layer_gas(
    int P, int N_hr,
    const float* __restrict__ sigma_o2, const float* __restrict__ sub_T, const float* __restrict__ sub_dz_km, const float* __restrict__ sub_n_air,
    const float* __restrict__ z_lev, const float* __restrict__ chapman_M,
    const float* __restrict__ ray_sigma, const float* __restrict__ ray_beta2,
    const float* __restrict__ cia_a0, const float* __restrict__ cia_a1, const float* __restrict__ cia_a2,
    const float* __restrict__ wl_hr_nm, const float* __restrict__ sza_deg, const float* __restrict__ vza_deg, const float* __restrict__ raa_deg,
    float* __restrict__ tau_gas_all, float* __restrict__ tau_ray_all, float* __restrict__ strat_2s_out,
    float* __restrict__ feat4_out, float* __restrict__ tau_gcol_out, float wl_ref_nm = 764.0f)
{
    size_t pw = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (pw >= (size_t)P*N_hr) return;
    int p = (int)(pw/N_hr), wl = (int)(pw%N_hr);
    float r_sig = ray_sigma[wl], a0 = cia_a0[wl], a1 = cia_a1[wl], a2 = cia_a2[wl];
    float mu0 = fmaxf(1e-4f, cosf(sza_deg[p]*DEG2RAD)), muv = fmaxf(1e-4f, cosf(vza_deg[p]*DEG2RAD));
    float cosT = -muv*mu0 - sqrtf(fmaxf(0.0f,1.0f-muv*muv))*sqrtf(fmaxf(0.0f,1.0f-mu0*mu0))*cosf(raa_deg[p]*DEG2RAD);
    float P_ray = 1.0f + ray_beta2[wl]*(1.5f*cosT*cosT - 0.5f);
    float inv_m = 1.0f/muv + 1.0f/mu0;
    const float* ch = chapman_M + p*N_LAY;

    float tg0=0, tg1=0, tg2=0;
    float U_rd_top=0, U_rd_bot=0, U_td=1, U_r0=0, U_t0=0, U_e0=1;
    float st_tt[N_LAY - K_TROPO], st_ss[N_LAY - K_TROPO];
    for (int l = 0; l < N_LAY; ++l) {
        float ta = 0, tr = 0;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int ps = p*N_SUB + l*4 + q;
            float na = sub_n_air[ps], dz = sub_dz_km[ps], tc = sub_T[ps]-273.15f, pc = dz*1e5f;
            float so2 = fmaxf(0.0f, sigma_o2[(size_t)ps*N_hr + wl]);
            float no2 = 0.20946f*na, no2s = no2*1e-20f;
            // Tran & Hartmann (2008) temperature-dependent O2-O2 CIA scaling when a1==0 && a2==0
            float scia = (a1 == 0.0f && a2 == 0.0f)
                ? fmaxf(0.0f, a0 * powf(296.0f / fmaxf(170.0f, sub_T[ps]), 1.85f))
                : fmaxf(0.0f, a0 + tc*(a1 + tc*a2));
            ta += (so2*no2 + scia*no2s*no2s)*pc; tr += (r_sig*na)*pc;
        }
        // Coalesced [P, N_LAY, N_hr] layout!
        size_t coi = ((size_t)p * N_LAY + l) * N_hr + wl;
        tau_gas_all[coi] = ta; tau_ray_all[coi] = tr;
        float zm = 0.5f*(z_lev[p*(N_LAY+1)+l] + z_lev[p*(N_LAY+1)+l+1]);
        if (zm < 2.0f) tg0 += ta; else if (zm < 5.0f) tg1 += ta; else tg2 += ta;
        if (l >= K_TROPO) {
            float tt = ta + tr, ssa = (tt>1e-30f)?(tr/tt):0.0f;
            st_tt[l - K_TROPO] = tt; st_ss[l - K_TROPO] = ssa;
            float rd, td, r0, t0, e0;
            delta_eddington_2s_ray(tt, ssa, 1.0f/ch[l], rd, td, r0, t0, e0);
            float q = 1.0f/fmaxf(1e-6f, 1.0f - rd*U_rd_top);
            float nr0 = r0 + td*q*(e0*U_r0 + t0*U_rd_top);
            float nrt = rd + td*td*q*U_rd_top;
            float nrb = U_rd_bot + U_td*U_td*q*rd;
            float ntd = td*q*U_td;
            float nt0 = e0*U_t0 + U_td*q*(t0 + rd*e0*U_r0);
            U_r0=nr0; U_rd_top=nrt; U_rd_bot=nrb; U_td=ntd; U_t0=nt0; U_e0*=e0;
        }
    }
    float r_ss_st = 0.0f, cv_st = 0.0f, cs_st = 0.0f;
    for (int l = N_LAY - 1; l >= K_TROPO; --l) {
        float tt = st_tt[l - K_TROPO], ssa = st_ss[l - K_TROPO];
        float Ml = ch[l], inv_ml = 1.0f / muv + Ml, pref_l = 0.25f / (mu0 * (1.0f + muv * Ml));
        r_ss_st += pref_l * ssa * P_ray * (-expm1f(-tt*inv_ml)) * expf(-fminf(80.0f, cv_st + cs_st));
        cv_st += tt/muv; cs_st += tt*Ml;
    }
    size_t sb = (size_t)p * 9 * N_hr + wl;
    strat_2s_out[sb + 0*N_hr] = U_rd_top; strat_2s_out[sb + 1*N_hr] = U_rd_bot;
    strat_2s_out[sb + 2*N_hr] = U_td;     strat_2s_out[sb + 3*N_hr] = U_r0;
    strat_2s_out[sb + 4*N_hr] = U_t0;     strat_2s_out[sb + 5*N_hr] = U_e0;
    strat_2s_out[sb + 6*N_hr] = r_ss_st;  strat_2s_out[sb + 7*N_hr] = cv_st;
    strat_2s_out[sb + 8*N_hr] = cs_st;

    float* f4 = feat4_out + pw*4;
    f4[0] = expf(-fminf(80.0f, tg2*inv_m)); f4[1] = expf(-fminf(80.0f, tg1*inv_m));
    f4[2] = expf(-fminf(80.0f, tg0*inv_m)); f4[3] = (wl_hr_nm[wl] - wl_ref_nm)/6.0f;
    tau_gcol_out[pw] = tg0 + tg1 + tg2;
}

template<int N_ANC>
__global__ void k_select_anchors_fps(
    int P, int N_hr, const float* __restrict__ feat4, const float* __restrict__ tau_col, int* __restrict__ anc_wl_out)
{
    int p = blockIdx.x; if (p >= P) return; int tid = threadIdx.x;
    const float *f4 = feat4 + (size_t)p*N_hr*4, *tc = tau_col + (size_t)p*N_hr;
    extern __shared__ float min_d2[];
    __shared__ float s_val[256], cur_f[4]; __shared__ int s_idx[256], chosen_wl;
    float best_v = 1e30f; int best_i = 0;
    for (int w = tid; w < N_hr; w += blockDim.x) { if (tc[w] < best_v) { best_v=tc[w]; best_i=w; } min_d2[w]=1e30f; }
    s_val[tid]=best_v; s_idx[tid]=best_i; __syncthreads();
    for (int s=128;s>0;s>>=1) { if (tid<s && s_val[tid+s]<s_val[tid]) { s_val[tid]=s_val[tid+s]; s_idx[tid]=s_idx[tid+s]; } __syncthreads(); }
    if (tid==0) { chosen_wl=s_idx[0]; anc_wl_out[p*N_ANC]=chosen_wl; for (int c=0;c<4;++c) cur_f[c]=f4[chosen_wl*4+c]; }
    __syncthreads();
    for (int k = 1; k < N_ANC; ++k) {
        float c0=cur_f[0], c1=cur_f[1], c2=cur_f[2], c3=cur_f[3], mv=-1; int mi=0;
        for (int w = tid; w < N_hr; w += blockDim.x) {
            float d0=f4[w*4+0]-c0, d1=f4[w*4+1]-c1, d2=f4[w*4+2]-c2, d3=0.25f*(f4[w*4+3]-c3);
            float md = fminf(min_d2[w], d0*d0+d1*d1+d2*d2+d3*d3); min_d2[w]=md;
            if (md > mv) { mv=md; mi=w; }
        }
        s_val[tid]=mv; s_idx[tid]=mi; __syncthreads();
        for (int s=128;s>0;s>>=1) { if (tid<s && s_val[tid+s]>s_val[tid]) { s_val[tid]=s_val[tid+s]; s_idx[tid]=s_idx[tid+s]; } __syncthreads(); }
        if (tid==0) { chosen_wl=s_idx[0]; anc_wl_out[p*N_ANC+k]=chosen_wl; for (int c=0;c<4;++c) cur_f[c]=f4[chosen_wl*4+c]; }
        __syncthreads();
    }
}

template<int NG>
__device__ __forceinline__ void qseries_pivotfree(const float* AB, float* Q) {
    constexpr int N = NG + 2, N2 = N * N, NG2 = NG * NG;
    const int tid = threadIdx.x;
    __shared__ float M[NG2], Inv[NG2], tmp_b[2*NG]; __shared__ bool early_ex;
    if (tid == 0) { float tr=0; for (int i=0;i<NG;++i) tr += AB[i*N+i]; early_ex = fabsf(tr) < 1e-3f; }
    __syncthreads();
    if (early_ex) { if (tid < N2) Q[tid] = AB[tid]; __syncthreads(); return; }
    if (tid < NG2) { int i=tid/NG, j=tid%NG; M[tid]=((i==j)?1.0f:0.0f)-AB[i*N+j]; Inv[tid]=(i==j)?1.0f:0.0f; }
    __syncthreads();
    for (int k = 0; k < NG; ++k) {
        float inv_piv = 1.0f / M[k*NG+k];
        __shared__ float pm[NG], pi[NG], col_k[NG];
        if (tid < NG) { pm[tid]=M[k*NG+tid]*inv_piv; pi[tid]=Inv[k*NG+tid]*inv_piv; col_k[tid]=M[tid*NG+k]; }
        __syncthreads();
        if (tid < NG2) {
            int i=tid/NG, j=tid%NG;
            if (i==k) { M[tid]=pm[j]; Inv[tid]=pi[j]; }
            else { float f=col_k[i]; M[tid]=fmaf(-f,pm[j],M[tid]); Inv[tid]=fmaf(-f,pi[j],Inv[tid]); }
        }
        __syncthreads();
    }
    if (tid < NG2) { int i=tid/NG, j=tid%NG; Q[i*N+j] = Inv[tid] - ((i==j)?1.0f:0.0f); }
    if (tid < NG*2) { int i=tid/2, j=NG+(tid&1); float s=0; for (int k=0;k<NG;++k) s=fmaf(Inv[i*NG+k],AB[k*N+j],s); Q[i*N+j]=s; }
    if (tid < 2*NG) { int ia=tid/NG, j=tid%NG; float s=0; for (int k=0;k<NG;++k) s=fmaf(AB[(NG+ia)*N+k],Inv[k*NG+j],s); tmp_b[tid]=s; Q[(NG+ia)*N+j]=s; }
    __syncthreads();
    if (tid < 4) { int ia=tid/2, ja=tid&1; float s=0; for (int k=0;k<NG;++k) s=fmaf(tmp_b[ia*NG+k],AB[k*N+(NG+ja)],s); Q[(NG+ia)*N+(NG+ja)] = s + AB[(NG+ia)*N+(NG+ja)]; }
    __syncthreads();
}

template<int NG, int M_MODES, bool DO_DELTAM>
__device__ void build_layer_rt(
    int mode, float tau, float ssa, float af_orig, float ray_beta2, float thresh,
    const float* __restrict__ u_px, const float* __restrict__ dmup, const float* __restrict__ dmum, const uint8_t* __restrict__ dmus,
    const float* __restrict__ pb_m, const float* __restrict__ mb_m,
    float* R, float* Tm, float* E, float* D, float* Q, float* AB, float* U, float* Rn, float* Tn,
    int fixed_nd = -1, int* used_nd = nullptr, float cf_orig = 0.0f, int aer_sp = -1)
{
    constexpr int N = NG + 2, N2 = N * N;
    const int tid = threadIdx.x;
    const int max_l = (af_orig > 0.0f || cf_orig > 0.0f) ? (M_MODES - 1) : 2;
    if (mode > max_l || ssa <= 0.0f || tau <= 0.0f) {
        if (tid < N2) { R[tid]=0; Tm[tid]=0; }
        if (tid == 0 && used_nd) *used_nd = 0;
        __syncthreads(); return;
    }
    const float f_tr = DO_DELTAM ? (af_orig * get_aer_chi(M_MODES, aer_sp) + cf_orig * c_cld_chi[M_MODES]) : 0.0f;
    const float inv_1mf = 1.0f / fmaxf(1e-6f, 1.0f - f_tr);
    auto get_beta = [&](int l) -> float {
        float chi_r = (l==0)?1.0f:((l==2)?(ray_beta2*0.2f):0.0f);
        float chi = (1.0f - af_orig - cf_orig)*chi_r + af_orig*get_aer_chi(l, aer_sp) + cf_orig*c_cld_chi[l];
        return (float)(2*l+1) * ((DO_DELTAM && f_tr>0.0f) ? ((chi - f_tr)*inv_1mf) : chi);
    };

    __shared__ uint32_t sh_nd; __shared__ float sh_bs; __shared__ bool sh_qz;
    if (tid == 0) {
        uint32_t nd = 0; float bs = tau;
        if (fixed_nd >= 0) {
            nd = (uint32_t)fixed_nd;
            bs = ldexpf(tau, -fixed_nd);
        } else {
            float mbe = 0.0f;
            for (int l = mode; l <= max_l; ++l) mbe = fmaxf(mbe, fabsf(get_beta(l)) / (float)(2*l+1));
            float aeff = ssa * mbe;
            if (aeff * tau > thresh) { while (aeff * bs >= thresh && nd < 30) { bs *= 0.5f; ++nd; } }
        }
        sh_nd = nd; sh_bs = bs;
        if (used_nd) *used_nd = (int)nd;
    }
    __syncthreads();
    const uint32_t nd = sh_nd; const float bs = sh_bs;

    if (tid < N2) {
        int i = tid/N, j = tid%N; float zp=0, zm=0;
        for (int l = mode; l <= max_l; ++l) {
            float bl = get_beta(l); if (bl == 0.0f) continue;
            zp = fmaf(bl, pb_m[l*N+i]*pb_m[l*N+j], zp);
            zm = fmaf(bl, mb_m[l*N+i]*pb_m[l*N+j], zm);
        }
        Tm[tid] = zp; R[tid] = zm;
    }
    __syncthreads();

    if (mode == 0 && nd > 0) {
        if (tid < N2) { int i=tid/N, j=tid%N; AB[tid] = Tm[tid]/(get_w<NG>(i)*get_w<NG>(j)); }
        __syncthreads();
        if (tid < NG) {
            int j=tid; float cw=get_w<NG>(j); df64 integ(0,0);
            for (int i=0;i<NG;++i) integ = df_fma(df64(get_wg<NG>(i)), df_add(df64(AB[i*N+j]), df_div(df64(R[i*N+j]), df64(get_w<NG>(i)*cw))), integ);
            df64 dn = df_mul(df64(AB[j*N+j]), df64(get_wg<NG>(j)));
            if (fabsf(dn.hi)>1e-30f) AB[j*N+j] = df_mul(df64(AB[j*N+j]), df_add(df64(1,0), df_div(df_sub(df64(2,0), integ), dn))).hi;
        }
        __syncthreads();
        if (tid < 2) {
            int j=NG+tid; float tmu=u_px[j], cw=get_w<NG>(j); df64 integ(0,0);
            for (int i=0;i<NG;++i) integ = df_fma(df64(get_wg<NG>(i)), df_add(df64(AB[i*N+j]), df_div(df64(R[i*N+j]), df64(get_w<NG>(i)*cw))), integ);
            df64 delta = df_sub(df64(2,0), integ);
            if (tmu > get_ug<NG>(0) && tmu < get_ug<NG>(NG-1)) {
                int lo=0; while (lo+1<NG && get_ug<NG>(lo+1)<tmu) ++lo; if (lo>NG-2) lo=NG-2; int hi=lo+1;
                float sp=get_ug<NG>(hi)-get_ug<NG>(lo), lw=(tmu-get_ug<NG>(lo))/sp, hw=(get_ug<NG>(hi)-tmu)/sp;
                df64 ld=df_mul(df64(AB[j*N+lo]),df64(get_wg<NG>(lo))), hd=df_mul(df64(AB[j*N+hi]),df64(get_wg<NG>(hi)));
                if (fabsf(ld.hi)>1e-30f) { float nv=df_mul(df64(AB[j*N+lo]),df_add(df64(1,0),df_div(df_mul(df64(lw),delta),ld))).hi; AB[j*N+lo]=nv; AB[lo*N+j]=nv; }
                if (fabsf(hd.hi)>1e-30f) { float nv=df_mul(df64(AB[j*N+hi]),df_add(df64(1,0),df_div(df_mul(df64(hw),delta),hd))).hi; AB[j*N+hi]=nv; AB[hi*N+j]=nv; }
            } else {
                int e=(tmu<get_ug<NG>(0))?0:(NG-1); df64 ed=df_mul(df64(AB[j*N+e]),df64(get_wg<NG>(e)));
                if (fabsf(ed.hi)>1e-30f) { float nv=df_mul(df64(AB[j*N+e]),df_add(df64(1,0),df_div(delta,ed))).hi; AB[j*N+e]=nv; AB[e*N+j]=nv; }
            }
        }
        __syncthreads();
        if (tid < N2) { int i=tid/N, j=tid%N; Tm[tid]=AB[tid]*get_w<NG>(i)*get_w<NG>(j); }
        __syncthreads();
    }

    if (tid < N) E[tid] = expf(-bs / u_px[tid]);
    __syncthreads();
    if (tid < N2) {
        int i = tid/N, j = tid%N;
        float iui = 1.0f / u_px[i], iuj = 1.0f / u_px[j];
        float ei = E[i], ej = E[j];
        float om = -expm1f(-bs * (iui + iuj));
        R[tid] = ssa * R[tid] * om * dmup[tid];
        float eet;
        if (dmus[tid]) {
            eet = bs * ei;
        } else {
            float diff = bs * (iuj - iui);
            eet = (diff >= 0.0f) ? (ei * (-expm1f(-diff))) : (ej * expm1f(diff));
        }
        Tm[tid] = ssa * Tm[tid] * eet * dmum[tid];
    }
    __syncthreads();

    float bc = bs;
    for (uint32_t it = 0; it < nd; ++it) {
        if (tid == 0) { float tr=0; for (int i=0;i<NG;++i) tr+=R[i*N+i]; sh_qz = fabsf(tr*tr) <= 1e-8f; }
        __syncthreads();
        if (sh_qz) { if (tid < N2) D[tid] = Tm[tid]; __syncthreads(); }
        else {
            if (tid < N2) { int i=tid/N,j=tid%N; float s=0; for(int k=0;k<NG;++k) s=fmaf(R[i*N+k],R[k*N+j],s); AB[tid]=s; }
            __syncthreads(); qseries_pivotfree<NG>(AB, Q);
            if (tid < N2) { int i=tid/N,j=tid%N; float s=0; for(int k=0;k<NG;++k) s=fmaf(Q[i*N+k],Tm[k*N+j],s); D[tid]=Tm[tid]+Q[tid]*E[j]+s; }
            __syncthreads();
        }
        if (tid < N2) { int i=tid/N,j=tid%N; float s=0; for(int k=0;k<NG;++k) s=fmaf(R[i*N+k],D[k*N+j],s); U[tid]=R[tid]*E[j]+s; }
        __syncthreads();
        if (tid < N2) { int i=tid/N,j=tid%N; float sr=0,st=0; for(int k=0;k<NG;++k){sr=fmaf(Tm[i*N+k],U[k*N+j],sr); st=fmaf(Tm[i*N+k],D[k*N+j],st);} Rn[tid]=R[tid]+E[i]*U[tid]+sr; Tn[tid]=Tm[tid]*E[j]+E[i]*D[tid]+st; }
        __syncthreads();
        if (tid < N2) { R[tid]=Rn[tid]; Tm[tid]=Tn[tid]; }
        bc *= 2.0f; if (tid < N) E[tid] = expf(-bc / u_px[tid]);
        __syncthreads();
    }
}

template<int NG>
__device__ void add_ray_inhom(
    const float* RtA, const float* RbA, const float* TdA, const float* TuA, const float* EA,
    const float* RtB, const float* RbB, const float* TdB, const float* TuB, const float* EB,
    float* RtO, float* RbO, float* TdO, float* TuO, float* EO,
    float* M, float* Q, float* D, float* U, float* W1, float* W2)
{
    constexpr int N = NG + 2, N2 = N * N;
    const int tid = threadIdx.x;
    const int i = tid / N, j = tid % N;
    // Downward incidence on top of B: M = RbB * RtA, Q = M + M*M
    if (tid < N2) { float s=0; for(int k=0;k<NG;++k) s=fmaf(RbB[i*N+k], RtA[k*N+j], s); M[tid]=s; }
    __syncthreads();
    if (tid < N2) { float s=0; for(int k=0;k<NG;++k) s=fmaf(M[i*N+k], M[k*N+j], s); Q[tid]=M[tid]+s; }
    __syncthreads();
    if (tid < N2) { float s=0; for(int k=0;k<NG;++k) s=fmaf(Q[i*N+k], TdB[k*N+j], s); D[tid]=TdB[tid]+Q[tid]*EB[j]+s; }
    __syncthreads();
    if (tid < N2) { float s=0; for(int k=0;k<NG;++k) s=fmaf(RtA[i*N+k], D[k*N+j], s); U[tid]=RtA[tid]*EB[j]+s; }
    __syncthreads();
    if (tid < N2) {
        float sr=0, st=0;
        for(int k=0;k<NG;++k) { sr=fmaf(TuB[i*N+k], U[k*N+j], sr); st=fmaf(TdA[i*N+k], D[k*N+j], st); }
        W1[tid] = RtB[tid] + EB[i]*U[tid] + sr;
        W2[tid] = TdA[tid]*EB[j] + EA[i]*D[tid] + st;
    }
    __syncthreads();
    // Upward incidence on bottom of A: M' = RtA * RbB, Q' = M' + M'*M'
    if (tid < N2) { float s=0; for(int k=0;k<NG;++k) s=fmaf(RtA[i*N+k], RbB[k*N+j], s); M[tid]=s; }
    __syncthreads();
    if (tid < N2) { float s=0; for(int k=0;k<NG;++k) s=fmaf(M[i*N+k], M[k*N+j], s); Q[tid]=M[tid]+s; }
    __syncthreads();
    if (tid < N2) { float s=0; for(int k=0;k<NG;++k) s=fmaf(Q[i*N+k], TuA[k*N+j], s); U[tid]=TuA[tid]+Q[tid]*EA[j]+s; }
    __syncthreads();
    if (tid < N2) { float s=0; for(int k=0;k<NG;++k) s=fmaf(RbB[i*N+k], U[k*N+j], s); D[tid]=RbB[tid]*EA[j]+s; }
    __syncthreads();
    if (tid < N2) {
        float sr=0, st=0;
        for(int k=0;k<NG;++k) { sr=fmaf(TdA[i*N+k], D[k*N+j], sr); st=fmaf(TuB[i*N+k], U[k*N+j], st); }
        M[tid] = RbA[tid] + EA[i]*D[tid] + sr;
        Q[tid] = TuB[tid]*EA[j] + EB[i]*U[tid] + st;
    }
    __syncthreads();
    if (tid < N2) { RtO[tid]=W1[tid]; TdO[tid]=W2[tid]; RbO[tid]=M[tid]; TuO[tid]=Q[tid]; }
    if (tid < N)  { EO[tid] = EA[tid] * EB[tid]; }
    __syncthreads();
}

template<int NG, int M_MODES, int N_ANC, bool DO_DELTAM>
__global__ void k_precompute_rayleigh_composites(
    int P, int N_hr, const int* __restrict__ anc_wl,
    const float* __restrict__ tau_gas_all, const float* __restrict__ tau_ray_all, const float* __restrict__ ray_beta2,
    const float* __restrict__ chapman_M,
    const float* __restrict__ u_arr, const float* __restrict__ dmup, const float* __restrict__ dmum, const uint8_t* __restrict__ dmus,
    const float* __restrict__ pb, const float* __restrict__ mb,
    float* __restrict__ Bot_comp, float* __restrict__ Bot_E,
    float* __restrict__ Top_comp, float* __restrict__ Top_E)
{
    // Layout: Bot_comp[(((pa*3+m)*K_TROPO + k)*4 + mat)*N2 + tid], mat in {0:Rt, 1:Rb, 2:Td, 3:Tu}
    //         Bot_E   [((pa*3+m)*K_TROPO + k)*N + i]
    //         Bot[k] = exact inhomogeneous adding of pure-Rayleigh layers 0 .. k-1 (k = 0..K_TROPO-1)
    //         Top[k] = exact inhomogeneous adding of pure-Rayleigh layers k+1 .. N_LAY-1 (k = 0..K_TROPO-1)
    constexpr int N = NG + 2, N2 = N * N;
    const int tid = threadIdx.x, bid = blockIdx.x;
    const int m = bid % 3, pa = bid / 3;
    if (pa >= P * N_ANC) return;
    const int p = pa / N_ANC, wl = anc_wl[pa];
    const float rb2 = ray_beta2[wl];
    const float *u_px = u_arr + p*N, *dp = dmup + p*N2, *dm = dmum + p*N2;
    const uint8_t *ds = dmus + p*N2;
    const float *pb_m = pb + (size_t)(p*M_MODES + m)*M_MODES*N;
    const float *mb_m = mb + (size_t)(p*M_MODES + m)*M_MODES*N;
    const float *ch = chapman_M + p*N_LAY;

    __shared__ float Rt[N2], Rb[N2], Td[N2], Tu[N2], Es[N];
    __shared__ float RL[N2], TL[N2], EL[N];
    __shared__ float M[N2], Q[N2], D[N2], U[N2], W1[N2], W2[N2];

    auto build_single_ray = [&](int l) {
        size_t coi = ((size_t)p * N_LAY + l) * N_hr + wl;
        float tg = tau_gas_all[coi], tr = tau_ray_all[coi], t_tot = tg + tr, ssa = (t_tot>1e-30f)?(tr/t_tot):0.0f;
        build_layer_rt<NG, M_MODES, DO_DELTAM>(m, t_tot, ssa, 0.0f, rb2, THRESH_RAY,
            u_px, dp, dm, ds, pb_m, mb_m, RL, TL, EL, D, Q, M, U, W1, W2);
        if (tid < N) EL[tid] = expf(-fminf(80.0f, t_tot * ((tid==NG+1)?ch[l]:(1.0f/u_px[tid]))));
        __syncthreads();
    };

    const size_t base_c = (size_t)(pa*3 + m) * K_TROPO;
    // Pass 1: Bottom-up Bot[0..K_TROPO-1] (Bot[k] = layers 0..k-1)
    if (tid < N2) { Rt[tid]=0; Rb[tid]=0; Td[tid]=0; Tu[tid]=0; }
    if (tid < N)  { Es[tid]=1.0f; }
    __syncthreads();
    for (int k = 0; k < K_TROPO; ++k) {
        size_t coff = (base_c + k) * 4 * N2;
        if (tid < N2) {
            Bot_comp[coff + 0*N2 + tid] = Rt[tid]; Bot_comp[coff + 1*N2 + tid] = Rb[tid];
            Bot_comp[coff + 2*N2 + tid] = Td[tid]; Bot_comp[coff + 3*N2 + tid] = Tu[tid];
        }
        if (tid < N) Bot_E[(base_c + k)*N + tid] = Es[tid];
        if (k + 1 < K_TROPO) {
            build_single_ray(k);
            add_ray_inhom<NG>(Rt, Rb, Td, Tu, Es, RL, RL, TL, TL, EL, Rt, Rb, Td, Tu, Es, M, Q, D, U, W1, W2);
        }
    }

    // Pass 2: Top-down Top[K_TROPO-1..0] (Top[k] = layers k+1..N_LAY-1)
    if (tid < N2) { Rt[tid]=0; Rb[tid]=0; Td[tid]=0; Tu[tid]=0; }
    if (tid < N)  { Es[tid]=1.0f; }
    __syncthreads();
    for (int l = N_LAY - 1; l >= 1; --l) {
        build_single_ray(l);
        add_ray_inhom<NG>(RL, RL, TL, TL, EL, Rt, Rb, Td, Tu, Es, Rt, Rb, Td, Tu, Es, M, Q, D, U, W1, W2);
        int k = l - 1;
        if (k < K_TROPO) {
            size_t coff = (base_c + k) * 4 * N2;
            if (tid < N2) {
                Top_comp[coff + 0*N2 + tid] = Rt[tid]; Top_comp[coff + 1*N2 + tid] = Rb[tid];
                Top_comp[coff + 2*N2 + tid] = Td[tid]; Top_comp[coff + 3*N2 + tid] = Tu[tid];
            }
            if (tid < N) Top_E[(base_c + k)*N + tid] = Es[tid];
        }
    }
}

__device__ __forceinline__ void delta_eddington_2s(
    float tau, float ssa, float g, float mu0,
    float& r_dif, float& t_dif, float& r_dir, float& t_dir, float& e0)
{
    if (tau <= 1e-12f) { r_dif=0; t_dif=1; r_dir=0; t_dir=0; e0=1; return; }
    float f = g*g, sc = 1.0f - ssa*f, tp = sc*tau;
    float wp = (sc > 1e-30f) ? ((1.0f-f)*ssa/sc) : 0.0f;
    float gp = g / (1.0f + g);
    constexpr float S3 = 1.7320508075688772f;
    float g1 = 0.5f*S3*(2.0f - wp*(1.0f+gp)), g2 = 0.5f*S3*wp*(1.0f-gp);
    float g3 = fminf(1.0f, fmaxf(0.0f, 0.5f*(1.0f - S3*gp*mu0))), g4 = 1.0f - g3;
    float k2 = fmaxf(0.0f, g1*g1 - g2*g2), k = sqrtf(k2), kt = k*tp;
    e0 = expf(-fminf(80.0f, tp / mu0));
    if (wp <= 1e-12f) { r_dif=0; t_dif=expf(-fminf(80.0f, S3*tp)); r_dir=0; t_dir=0; return; }
    if (kt < 1e-3f) { float inv = 1.0f/(1.0f + g1*tp); r_dif = g2*tp*inv; t_dif = inv; }
    else { float ek = expf(-fminf(80.0f, kt)), ek2 = ek*ek, D = (k+g1)+(k-g1)*ek2; r_dif = g2*(1.0f-ek2)/D; t_dif = 2.0f*k*ek/D; }
    if (tp < 1e-3f) { r_dir = wp*g3*tp/mu0; t_dir = wp*g4*tp/mu0; return; }
    float me = mu0, d0 = 1.0f - k2*me*me;
    if (fabsf(d0) < 1e-3f) { me = fminf(1.0f, fmaxf(1e-4f, me + ((d0>=0)?2e-3f:-2e-3f))); d0=1.0f-k2*me*me; e0=expf(-fminf(80.0f,tp/me)); }
    float ek = expf(-fminf(80.0f, kt)), ek2 = ek*ek, D = fmaxf(1e-30f, (k+g1)+(k-g1)*ek2);
    float a1 = g1*g4 + g2*g3, a2 = g1*g3 + g2*g4;
    float nr = (1.0f-k*me)*(a2+k*g3) - (1.0f+k*me)*(a2-k*g3)*ek2 - 2.0f*k*(g3-a2*me)*ek*e0;
    float nt = 2.0f*k*(g4+a1*me)*ek - e0*((1.0f+k*me)*(a1+k*g4) - (1.0f-k*me)*(a1-k*g4)*ek2);
    r_dir = fmaxf(0.0f, (wp/d0)*(nr/D)); t_dir = fmaxf(0.0f, (wp/d0)*(nt/D));
}

__global__ void k_all_wl_base_hyper(
    int n_act, int N_hr, bool need_jac, bool fit_micro,
    const int* __restrict__ act_list, const float* __restrict__ state_x,
    const float* __restrict__ tau_gas_all, const float* __restrict__ tau_ray_all, const float* __restrict__ strat_2s,
    const float* __restrict__ z_lev, const float* __restrict__ chapman_M,
    const float* __restrict__ ray_beta2, const float* __restrict__ wl_hr_nm,
    const float* __restrict__ sza_deg, const float* __restrict__ vza_deg, const float* __restrict__ raa_deg,
    float* __restrict__ r_base_out, float* __restrict__ dr_dz_out, float* __restrict__ dr_da_out, float* __restrict__ dr_dA_out,
    float* __restrict__ dr_dssa_out = nullptr, float* __restrict__ dr_ddz_out = nullptr, float wl_ref_nm = 764.0f)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n_act * N_hr) return;
    int ai = (int)(idx / N_hr), wl = (int)(idx % N_hr), p = act_list[ai];
    size_t pw = (size_t)p * N_hr + wl;

    const float z_mid = state_x[p*NX+0], ln_aod = state_x[p*NX+1], aod = expf(ln_aod);
    const float aer_ssa = state_x[p*NX+6], aer_dz = state_x[p*NX+7];
    const float wl_n = (wl_hr_nm[wl] - wl_ref_nm) / 6.0f;
    const float alb = fminf(0.99f, fmaxf(0.001f, state_x[p*NX+2] + state_x[p*NX+3] * wl_n));

    const int aer_sp = get_px_species(p);
    const float aer_g1 = get_aer_chi(1, aer_sp);
    const float mu0 = fmaxf(1e-4f, cosf(sza_deg[p]*DEG2RAD)), muv = fmaxf(1e-4f, cosf(vza_deg[p]*DEG2RAD));
    const float cosT = -muv*mu0 - sqrtf(fmaxf(0.0f,1.0f-muv*muv))*sqrtf(fmaxf(0.0f,1.0f-mu0*mu0))*cosf(raa_deg[p]*DEG2RAD);
    const float P_ray = 1.0f + ray_beta2[wl]*(1.5f*cosT*cosT - 0.5f);
    const float P_hg = eval_aer_phase(cosT, aer_sp);

    const float *zl = z_lev + p*(N_LAY+1), *ch = chapman_M + p*N_LAY;
    const size_t p_lay_base = (size_t)p * N_LAY * N_hr + wl;
    auto get_tg = [&](int l) { return tau_gas_all[p_lay_base + (size_t)l * N_hr]; };
    auto get_tr = [&](int l) { return tau_ray_all[p_lay_base + (size_t)l * N_hr]; };

    constexpr float hz = 2.0e-3f, ha = 2.0e-3f;
    const float hdz = (aer_dz > 1.99f) ? -2.0e-3f : 2.0e-3f;
    const float hssa = (aer_ssa > 0.99f) ? -2.0e-3f : 2.0e-3f;
    float w0[N_LAY], dw0[N_LAY], dwd0[N_LAY], wz[N_LAY], dwz[N_LAY], dwdz[N_LAY], wdz[N_LAY], dwdz1[N_LAY], dwdz2[N_LAY];
    int l0, l1, lz0, lz1, ldz0, ldz1;
    compute_aerosol_box(z_mid, aer_dz, zl, w0, dw0, dwd0, l0, l1);
    int lu0 = l0, lu1 = l1;
    if (need_jac) {
        compute_aerosol_box(z_mid + hz, aer_dz, zl, wz, dwz, dwdz, lz0, lz1);
        lu0 = min(lu0, lz0); lu1 = max(lu1, lz1);
        if (fit_micro) {
            compute_aerosol_box(z_mid, aer_dz + hdz, zl, wdz, dwdz1, dwdz2, ldz0, ldz1);
            lu0 = min(lu0, ldz0); lu1 = max(lu1, ldz1);
        }
    }

    float R_dif_lo = alb, R_dir_lo = alb, dR_dif_lo = 1.0f, dR_dir_lo = 1.0f;
    for (int l = 0; l < lu0; ++l) {
        float tg = get_tg(l), tr = get_tr(l), tt = tg + tr, ssa = (tt>1e-30f)?(tr/tt):0.0f;
        float rd, td, r0, t0, e0;
        delta_eddington_2s_ray(tt, ssa, 1.0f/ch[l], rd, td, r0, t0, e0);
        float q = 1.0f/fmaxf(1e-6f, 1.0f - rd*R_dif_lo), u = e0*R_dir_lo + t0*R_dif_lo;
        if (need_jac) { float tdq = td*q; dR_dir_lo = tdq*(e0*dR_dir_lo + (t0 + rd*q*u)*dR_dif_lo); dR_dif_lo = tdq*tdq*dR_dif_lo; }
        R_dir_lo = r0 + td*q*u; R_dif_lo = rd + td*td*q*R_dif_lo;
    }
    float r_ss_below = 0.0f;
    {
        float cv = 0.0f, cs = 0.0f;
        for (int l = lu0 - 1; l >= 0; --l) {
            float tg = get_tg(l), tr = get_tr(l), tt = tg + tr, ssa = (tt>1e-30f)?(tr/tt):0.0f;
            float Ml = ch[l], inv_ml = 1.0f / muv + Ml, pref_l = 0.25f / (mu0 * (1.0f + muv * Ml));
            r_ss_below += pref_l * ssa * P_ray * (-expm1f(-tt*inv_ml)) * expf(-fminf(80.0f, cv + cs));
            cv += tt/muv; cs += tt*Ml;
        }
    }

    // Hoisted stratosphere (l = K_TROPO..N_LAY-1) loaded coalesced from strat_2s!
    float U_rd_top = 0.0f, U_rd_bot = 0.0f, U_td = 1.0f, U_r0 = 0.0f, U_t0 = 0.0f, U_e0 = 1.0f;
    float r_ss_above = 0.0f, cum_ab_v = 0.0f, cum_ab_s = 0.0f;
    int l_hi_end = N_LAY;
    if (lu1 < K_TROPO) {
        size_t sb = (size_t)p * 9 * N_hr + wl;
        U_rd_top = strat_2s[sb + 0*N_hr]; U_rd_bot = strat_2s[sb + 1*N_hr];
        U_td     = strat_2s[sb + 2*N_hr]; U_r0     = strat_2s[sb + 3*N_hr];
        U_t0     = strat_2s[sb + 4*N_hr]; U_e0     = strat_2s[sb + 5*N_hr];
        r_ss_above = strat_2s[sb + 6*N_hr]; cum_ab_v = strat_2s[sb + 7*N_hr]; cum_ab_s = strat_2s[sb + 8*N_hr];
        l_hi_end = K_TROPO;
    }
    // Add tropospheric pure-Rayleigh layers l = lu1+1 .. l_hi_end-1 BELOW the stratospheric composite!
    // Wait: top-down loop adds layer l below U (so U is above l, exact same adding order!)
    for (int l = l_hi_end - 1; l > lu1; --l) {
        float tg = get_tg(l), tr = get_tr(l), tt = tg + tr, ssa = (tt>1e-30f)?(tr/tt):0.0f;
        float Ml = ch[l], inv_ml = 1.0f / muv + Ml, pref_l = 0.25f / (mu0 * (1.0f + muv * Ml));
        r_ss_above += pref_l * ssa * P_ray * (-expm1f(-tt*inv_ml)) * expf(-fminf(80.0f, cum_ab_v + cum_ab_s));
        cum_ab_v += tt/muv; cum_ab_s += tt*Ml;
        float rd, td, r0, t0, e0;
        delta_eddington_2s_ray(tt, ssa, 1.0f/ch[l], rd, td, r0, t0, e0);
        // Add layer l (below: rd,td,r0,t0,e0) underneath stack U (above: U_rd_top,U_rd_bot,U_td,U_r0,U_t0,U_e0)
        float q = 1.0f/fmaxf(1e-6f, 1.0f - U_rd_bot*rd);
        float nr0 = U_r0 + U_td*q*(U_e0*r0 + U_t0*rd);
        float nrt = U_rd_top + U_td*U_td*q*rd;
        float nrb = rd + td*td*q*U_rd_bot;
        float ntd = U_td*q*td;
        float nt0 = U_e0*t0 + td*q*(U_t0 + U_rd_bot*U_e0*r0);
        U_r0=nr0; U_rd_top=nrt; U_rd_bot=nrb; U_td=ntd; U_t0=nt0; U_e0*=e0;
    }

    auto eval_active_slab = [&](const float* ww, float aod_v, float ssa_a, bool calc_dA, float& dA_out) -> float {
        float Rd = R_dif_lo, R0 = R_dir_lo, dRd = dR_dif_lo, dR0 = dR_dir_lo;
        float t_sl[MAX_AER_L + 3], s_sl[MAX_AER_L + 3], af_sl[MAX_AER_L + 3];
        for (int l = lu0; l <= lu1; ++l) {
            float ta = get_tg(l), tr = get_tr(l), taer = aod_v * ww[l];
            float tsca = tr + taer*ssa_a, tt = ta + taer*(1.0f-ssa_a) + tsca;
            float ssa = (tt>1e-30f)?(tsca/tt):0.0f, af = (tsca>1e-30f)?(taer*ssa_a/tsca):0.0f;
            int li = l - lu0; t_sl[li]=tt; s_sl[li]=ssa; af_sl[li]=af;
            float rd, td, r0, t0, e0;
            delta_eddington_2s(tt, ssa, af*aer_g1, 1.0f/ch[l], rd, td, r0, t0, e0);
            float q = 1.0f/fmaxf(1e-6f, 1.0f - rd*Rd), u = e0*R0 + t0*Rd;
            if (calc_dA) { float tdq=td*q; dR0=tdq*(e0*dR0+(t0+rd*q*u)*dRd); dRd=tdq*tdq*dRd; }
            R0 = r0 + td*q*u; Rd = rd + td*td*q*Rd;
        }
        float q = 1.0f/fmaxf(1e-6f, 1.0f - U_rd_bot*Rd), u = U_e0*R0 + U_t0*Rd;
        float R_2s_toa = U_r0 + U_td*q*u;
        if (calc_dA) dA_out = U_td*q*(U_e0*dR0 + (U_t0 + U_rd_bot*q*u)*dRd);

        float cv = cum_ab_v, cs = cum_ab_s, r_ss = r_ss_above;
        for (int l = lu1; l >= lu0; --l) {
            int li = l - lu0; float tt=t_sl[li], ssa=s_sl[li], af=af_sl[li];
            float Pex = (1.0f-af)*P_ray + af*P_hg;
            float Ml = ch[l], inv_ml = 1.0f / muv + Ml, pref_l = 0.25f / (mu0 * (1.0f + muv * Ml));
            r_ss += pref_l*ssa*Pex*(-expm1f(-tt*inv_ml))*expf(-fminf(80.0f, cv+cs));
            cv += tt/muv; cs += tt*Ml;
        }
        r_ss += r_ss_below * expf(-fminf(80.0f, cv + cs));
        return r_ss + R_2s_toa;
    };

    float dA = 0.0f;
    float r_base0 = eval_active_slab(w0, aod, aer_ssa, need_jac, dA);
    r_base_out[pw] = r_base0;
    if (need_jac) {
        float dum = 0.0f;
        float rz = eval_active_slab(wz, aod, aer_ssa, false, dum);
        float ra = eval_active_slab(w0, expf(ln_aod + ha), aer_ssa, false, dum);
        dr_dz_out[pw] = (rz - r_base0) / hz;
        dr_da_out[pw] = (ra - r_base0) / ha;
        dr_dA_out[pw] = dA;
        if (fit_micro && dr_dssa_out && dr_ddz_out) {
            float rs  = eval_active_slab(w0,  aod, aer_ssa + hssa, false, dum);
            float rdz = eval_active_slab(wdz, aod, aer_ssa,        false, dum);
            dr_dssa_out[pw] = (rs  - r_base0) / hssa;
            dr_ddz_out[pw]  = (rdz - r_base0) / hdz;
        }
    }
}

template<int M_MODES, int N_ANC, bool DO_DELTAM>
__global__ void k_assemble_anchor_hyper(
    int n_act, int N_hr, bool need_jac, bool fit_micro,
    const int* __restrict__ act_list, const int* __restrict__ anc_wl, const float* __restrict__ state_x,
    const float* __restrict__ tau_gas_all, const float* __restrict__ tau_ray_all,
    const float* __restrict__ z_lev, const float* __restrict__ chapman_M,
    const float* __restrict__ ray_beta2, const float* __restrict__ wl_hr_nm,
    const float* __restrict__ sza_deg, const float* __restrict__ vza_deg, const float* __restrict__ raa_deg,
    float* __restrict__ tau_anc, float* __restrict__ ssa_anc, float* __restrict__ af_anc,
    float* __restrict__ w_aer_out, float* __restrict__ dw_dz_out, float* __restrict__ dw_ddz_out, int* __restrict__ aer_bounds_out,
    float* __restrict__ alb_anc, float* __restrict__ tms_anc, float* __restrict__ dtms_dz_anc, float* __restrict__ dtms_da_anc,
    float* __restrict__ dtms_dssa_anc = nullptr, float* __restrict__ dtms_ddz_anc = nullptr, float wl_ref_nm = 764.0f)
{
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= n_act*N_ANC) return;
    int ai = idx/N_ANC, a = idx%N_ANC, p = act_list[ai], pa = p*N_ANC + a, wl = anc_wl[pa];

    const float z_mid = state_x[p*NX+0], aod = expf(state_x[p*NX+1]);
    const float aer_ssa = state_x[p*NX+6], aer_dz = state_x[p*NX+7];
    const float wl_n = (wl_hr_nm[wl] - wl_ref_nm)/6.0f;
    alb_anc[pa] = fminf(0.99f, fmaxf(0.001f, state_x[p*NX+2] + state_x[p*NX+3]*wl_n));

    float w_aer[N_LAY], dw_dz[N_LAY], dw_ddz[N_LAY]; int l0, l1;
    compute_aerosol_box(z_mid, aer_dz, z_lev + p*(N_LAY+1), w_aer, dw_dz, dw_ddz, l0, l1);
    if (l1 >= K_TROPO) l1 = K_TROPO - 1;
    if (l1 - l0 >= MAX_AER_L) l1 = l0 + MAX_AER_L - 1;
    if (l0 > l1) l0 = l1;
    if (a == 0) {
        aer_bounds_out[p*2+0]=l0; aer_bounds_out[p*2+1]=l1;
        for (int l=0;l<N_LAY;++l) {
            w_aer_out[p*N_LAY+l] = w_aer[l];
            dw_dz_out[p*N_LAY+l] = dw_dz[l];
            if (dw_ddz_out) dw_ddz_out[p*N_LAY+l] = dw_ddz[l];
        }
    }
    const int aer_sp = get_px_species(p);
    const float g_L = DO_DELTAM ? get_aer_chi(M_MODES, aer_sp) : 0.0f;
    const size_t p_lay_base = (size_t)p * N_LAY * N_hr + wl;
    float pg[N_LAY], pr[N_LAY];
    for (int l = 0; l < N_LAY; ++l) {
        float ta = tau_gas_all[p_lay_base + (size_t)l*N_hr], tr = tau_ray_all[p_lay_base + (size_t)l*N_hr];
        pg[l] = ta; pr[l] = tr;
        float taer = aod*w_aer[l];
        float t_sca = tr + taer*aer_ssa, t_tot = ta + taer*(1.0f-aer_ssa) + t_sca;
        float ssa = (t_tot>1e-30f)?(t_sca/t_tot):0.0f, af = (t_sca>1e-30f)?(taer*aer_ssa/t_sca):0.0f;
        float ts = t_tot, ss = ssa;
        if constexpr (DO_DELTAM) { float f=af*g_L, sc=1.0f-ssa*f; ts=sc*t_tot; ss=(sc>1e-30f)?((1.0f-f)*ssa/sc):0.0f; }
        size_t oi = (size_t)pa*N_LAY + l;
        tau_anc[oi]=ts; ssa_anc[oi]=ss; af_anc[oi]=af;
    }
    if constexpr (!DO_DELTAM) {
        tms_anc[pa]=0;
        if (need_jac) {
            dtms_dz_anc[pa]=0; dtms_da_anc[pa]=0;
            if (fit_micro && dtms_dssa_anc && dtms_ddz_anc) { dtms_dssa_anc[pa]=0; dtms_ddz_anc[pa]=0; }
        }
    } else {
        const float mu0=fmaxf(1e-4f,cosf(sza_deg[p]*DEG2RAD)), muv=fmaxf(1e-4f,cosf(vza_deg[p]*DEG2RAD));
        const float cosT=-muv*mu0-sqrtf(fmaxf(0.0f,1.0f-muv*muv))*sqrtf(fmaxf(0.0f,1.0f-mu0*mu0))*cosf(raa_deg[p]*DEG2RAD);
        const float P_ray=1.0f+ray_beta2[wl]*(1.5f*cosT*cosT-0.5f);
        const float P_hg_ex=eval_aer_phase(cosT, aer_sp);
        float Pp=1, Pc=cosT, shg=1+3*get_aer_chi(1, aer_sp)*cosT, sone=1+3*cosT;
        for (int l=2;l<M_MODES;++l) { float Pn=((2*l-1)*cosT*Pc-(l-1)*Pp)/(float)l; shg=fmaf((float)(2*l+1)*get_aer_chi(l, aer_sp),Pn,shg); sone=fmaf((float)(2*l+1),Pn,sone); Pp=Pc; Pc=Pn; }
        auto eval_tms = [&](float zm, float aodv, float ssav, float dzv) -> float {
            float ww[N_LAY], dww[N_LAY], dwwd[N_LAY]; int ll0, ll1; compute_aerosol_box(zm, dzv, z_lev+p*(N_LAY+1), ww, dww, dwwd, ll0, ll1);
            float cve=0, cse=0, cvd=0, csd=0; df64 re(0,0), rd(0,0);
            for (int l=N_LAY-1;l>=0;--l) {
                float ta=pg[l], tr=pr[l], taer=aodv*ww[l];
                float tsca=tr+taer*ssav, ttot=ta+taer*(1.0f-ssav)+tsca;
                float ssa=(ttot>1e-30f)?(tsca/ttot):0.0f, af=(tsca>1e-30f)?(taer*ssav/tsca):0.0f;
                float f=af*g_L, sc=1.0f-ssa*f, ts=sc*ttot, ss=(sc>1e-30f)?((1.0f-f)*ssa/sc):0.0f;
                float Pex=(1.0f-af)*P_ray+af*P_hg_ex, Pdm=(f>0.0f)?(((1.0f-af)*P_ray+af*shg-f*sone)/(1.0f-f)):P_ray;
                float Ml = chapman_M[p*N_LAY+l];
                float inv_ml = 1.0f / muv + Ml, pref_l = 0.25f / (mu0 * (1.0f + muv * Ml));
                re=df_add_f(re, pref_l*ssa*Pex*(-expm1f(-ttot*inv_ml))*expf(-fminf(80.0f,cve+cse)));
                rd=df_add_f(rd, pref_l*ss *Pdm*(-expm1f(-ts  *inv_ml))*expf(-fminf(80.0f,cvd+csd)));
                cve+=ttot/muv; cse+=ttot*Ml; cvd+=ts/muv; csd+=ts*Ml;
            }
            return df_sub(re, rd).hi;
        };
        float t0 = eval_tms(z_mid, aod, aer_ssa, aer_dz); tms_anc[pa] = t0;
        if (need_jac) {
            dtms_dz_anc[pa]=(eval_tms(z_mid+2e-3f,aod,aer_ssa,aer_dz)-t0)/2e-3f;
            dtms_da_anc[pa]=(eval_tms(z_mid,aod*expf(2e-3f),aer_ssa,aer_dz)-t0)/2e-3f;
            if (fit_micro && dtms_dssa_anc && dtms_ddz_anc) {
                float hs  = (aer_ssa > 0.99f) ? -2e-3f : 2e-3f;
                float hdz = (aer_dz  > 1.99f) ? -2e-3f : 2e-3f;
                dtms_dssa_anc[pa] = (eval_tms(z_mid, aod, aer_ssa + hs, aer_dz) - t0) / hs;
                dtms_ddz_anc[pa]  = (eval_tms(z_mid, aod, aer_ssa, aer_dz + hdz) - t0) / hdz;
            }
        }
    }
}

template<int M_MODES, bool DO_DELTAM>
__device__ __forceinline__ void layer_dm_from_taer(float tg, float tr, float ta, float aer_ssa, float& ts, float& ss, float& af, int aer_sp = -1) {
    float t_sca = tr + ta*aer_ssa, t_tot = tg + ta*(1.0f-aer_ssa) + t_sca;
    float ssa = (t_tot>1e-30f)?(t_sca/t_tot):0.0f; af = (t_sca>1e-30f)?(ta*aer_ssa/t_sca):0.0f;
    if constexpr (DO_DELTAM) { float f=af*get_aer_chi(M_MODES, aer_sp), sc=1.0f-ssa*f; ts=sc*t_tot; ss=(sc>1e-30f)?((1.0f-f)*ssa/sc):0.0f; }
    else { ts=t_tot; ss=ssa; }
}

#include "vector_rt_3stokes.cuh"
#include "bilayer_aac.cuh"

template<int NG, int M_MODES, int N_ANC, bool DO_DELTAM>
__global__ void k_doubling_low_aer_hyper(
    int n_act, int N_hr, bool need_jac, bool fit_micro, float thresh_low,
    const int* __restrict__ act_list, const int* __restrict__ anc_wl, const int* __restrict__ aer_bounds,
    const float* __restrict__ state_x, const float* __restrict__ w_aer_arr,
    const float* __restrict__ tau_gas_all, const float* __restrict__ tau_ray_all, const float* __restrict__ ray_beta2,
    const float* __restrict__ u_arr, const float* __restrict__ dmup, const float* __restrict__ dmum, const uint8_t* __restrict__ dmus,
    const float* __restrict__ pb, const float* __restrict__ mb,
    float* __restrict__ R_aer_low, float* __restrict__ T_aer_low, float* __restrict__ dR_aer_low, float* __restrict__ dT_aer_low,
    float* __restrict__ dR_ssa_low = nullptr, float* __restrict__ dT_ssa_low = nullptr)
{
    constexpr int N = NG + 2, N2 = N * N;
    int bid = blockIdx.x, a_idx = bid%MAX_AER_L, tmp = bid/MAX_AER_L, m = tmp%3, idx = tmp/3;
    if (idx >= n_act*N_ANC) return;
    int ai = idx/N_ANC, anc = idx%N_ANC, p = act_list[ai], l0 = aer_bounds[p*2+0], l1 = aer_bounds[p*2+1], l = l0 + a_idx;
    if (l > l1) return;
    int pa = p*N_ANC + anc, wl = anc_wl[pa];
    size_t goi = ((size_t)p * N_LAY + l) * N_hr + wl;
    float tg = tau_gas_all[goi], tr = tau_ray_all[goi], ta = expf(state_x[p*NX+1])*w_aer_arr[p*N_LAY+l];
    const int aer_sp = get_px_species(p);
    float aer_ssa = state_x[p*NX+6];
    float ts, ss, af; layer_dm_from_taer<M_MODES, DO_DELTAM>(tg, tr, ta, aer_ssa, ts, ss, af, aer_sp);

    __shared__ float R[N2], Tm[N2], R0[N2], T0[N2], E[N], D[N2], Q[N2], AB[N2], U[N2], Rn[N2], Tn[N2];
    __shared__ int base_nd;
    const float *pb_m = pb + (size_t)(p*M_MODES+m)*M_MODES*N, *mb_m = mb + (size_t)(p*M_MODES+m)*M_MODES*N;
    build_layer_rt<NG, M_MODES, DO_DELTAM>(m, ts, ss, af, ray_beta2[wl], thresh_low, u_arr+p*N, dmup+p*N2, dmum+p*N2, dmus+p*N2, pb_m, mb_m, R, Tm, E, D, Q, AB, U, Rn, Tn, -1, &base_nd, 0.0f, aer_sp);
    size_t doff = ((size_t)(pa*3+m)*MAX_AER_L + a_idx)*N2 + threadIdx.x;
    if (threadIdx.x < N2) { R_aer_low[doff]=R[threadIdx.x]; T_aer_low[doff]=Tm[threadIdx.x]; R0[threadIdx.x]=R[threadIdx.x]; T0[threadIdx.x]=Tm[threadIdx.x]; }
    __syncthreads();
    if (need_jac) {
        float h = fmaxf(1e-4f, 2.5e-3f*ta), ts_p, ss_p, af_p;
        layer_dm_from_taer<M_MODES, DO_DELTAM>(tg, tr, ta+h, aer_ssa, ts_p, ss_p, af_p, aer_sp);
        build_layer_rt<NG, M_MODES, DO_DELTAM>(m, ts_p, ss_p, af_p, ray_beta2[wl], thresh_low, u_arr+p*N, dmup+p*N2, dmum+p*N2, dmus+p*N2, pb_m, mb_m, R, Tm, E, D, Q, AB, U, Rn, Tn, base_nd, nullptr, 0.0f, aer_sp);
        if (threadIdx.x < N2) { dR_aer_low[doff]=(R[threadIdx.x]-R0[threadIdx.x])/h; dT_aer_low[doff]=(Tm[threadIdx.x]-T0[threadIdx.x])/h; }
        if (fit_micro && dR_ssa_low && dT_ssa_low) {
            __syncthreads();
            float hs = (aer_ssa > 0.99f) ? -2.0e-3f : 2.0e-3f;
            layer_dm_from_taer<M_MODES, DO_DELTAM>(tg, tr, ta, aer_ssa + hs, ts_p, ss_p, af_p, aer_sp);
            build_layer_rt<NG, M_MODES, DO_DELTAM>(m, ts_p, ss_p, af_p, ray_beta2[wl], thresh_low, u_arr+p*N, dmup+p*N2, dmum+p*N2, dmus+p*N2, pb_m, mb_m, R, Tm, E, D, Q, AB, U, Rn, Tn, base_nd, nullptr, 0.0f, aer_sp);
            if (threadIdx.x < N2) { dR_ssa_low[doff]=(R[threadIdx.x]-R0[threadIdx.x])/hs; dT_ssa_low[doff]=(Tm[threadIdx.x]-T0[threadIdx.x])/hs; }
        }
    }
}

// ============================================================================
// EXACT 4-7 Layer Composite-Stack SOS + Reciprocal-Column Adjoint (100% SMEM!)
// Algebraically identical to full 37-layer SOS:
//   [Bot(0..l0-1), Aer_0 .. Aer_{na-1}, Top(l1+1..36)]
// Zero global memory traffic inside the entire 35-iteration SOS loop!
// ============================================================================
template<int NG, int M_MODES, int N_ANC, bool DO_DELTAM>
__global__ void k_sos_low_hyper_adjoint(
    int n_act, bool need_jac, bool fit_micro,
    const int* __restrict__ act_list, const int* __restrict__ aer_bounds,
    const float* __restrict__ state_x, const float* __restrict__ w_aer_arr, const float* __restrict__ dw_dz_arr, const float* __restrict__ dw_ddz_arr,
    const float* __restrict__ tau_anc, const float* __restrict__ alb_anc,
    const float* __restrict__ chapman_M, const float* __restrict__ u_arr,
    const float* __restrict__ Bot_comp, const float* __restrict__ Bot_E,
    const float* __restrict__ Top_comp, const float* __restrict__ Top_E,
    const float* __restrict__ R_aer_low, const float* __restrict__ T_aer_low,
    const float* __restrict__ dR_aer_low, const float* __restrict__ dT_aer_low,
    df64* __restrict__ r_modes_out, float* __restrict__ dr_dalb_out,
    df64* __restrict__ dr_dz_modes_out, df64* __restrict__ dr_da_modes_out,
    const float* __restrict__ dR_ssa_low = nullptr, const float* __restrict__ dT_ssa_low = nullptr,
    df64* __restrict__ dr_dssa_modes_out = nullptr, df64* __restrict__ dr_ddz_modes_out = nullptr,
    float* __restrict__ Fv_anc_out = nullptr)
{
    constexpr int N = NG + 2, N2 = N * N, MAX_SL = MAX_AER_L + 2; // <= 5 composite layers
    const int tid = threadIdx.x, bid = blockIdx.x, m = bid%3, idx = bid/3;
    if (idx >= n_act*N_ANC) return;
    const int ai = idx/N_ANC, anc = idx%N_ANC, p = act_list[ai], pa = p*N_ANC + anc;
    const float* u_px = u_arr + p*N;
    const int l0 = aer_bounds[p*2+0], l1 = min(l0 + MAX_AER_L - 1, aer_bounds[p*2+1]);
    const int na = l1 - l0 + 1;
    const int has_bot = (l0 > 0) ? 1 : 0;
    const int M_L = has_bot + na + 1; // <= 5

    // Load all <= 5 layers ONCE into shared memory:
    //   Bot (4 mats), Top (4 mats), Aer[0..na-1] (2 mats each) => 14 matrices total!
    __shared__ float s_Bot[4][N2], s_Top[4][N2], s_Ra[MAX_AER_L][N2], s_Ta[MAX_AER_L][N2];
    __shared__ float E_sl[MAX_SL][N], att_s[MAX_SL+1], att_v[MAX_SL+1];
    __shared__ float I_up_s[MAX_SL+1][N], I_dn_s[MAX_SL+1][N], S_up_s[MAX_SL+1][N], S_dn_s[MAX_SL+1][N];
    __shared__ float I_up_v[MAX_SL+1][N], I_dn_v[MAX_SL+1][N], S_up_v[MAX_SL+1][N], S_dn_v[MAX_SL+1][N];
    __shared__ float sh_n0, sh_nk;

    const size_t comp_base = (size_t)(pa*3 + m) * K_TROPO;
    const size_t aer_base  = (size_t)(pa*3 + m) * MAX_AER_L * N2;

    if (has_bot) {
        size_t boff = (comp_base + l0) * 4 * N2;
        for (int k = tid; k < 4*N2; k += blockDim.x) s_Bot[k/N2][k%N2] = Bot_comp[boff + k];
        if (tid < N) E_sl[0][tid] = Bot_E[(comp_base + l0)*N + tid];
    }
    {
        size_t toff = (comp_base + l1) * 4 * N2;
        for (int k = tid; k < 4*N2; k += blockDim.x) s_Top[k/N2][k%N2] = Top_comp[toff + k];
        if (tid < N) E_sl[M_L - 1][tid] = Top_E[(comp_base + l1)*N + tid];
    }
    for (int a = 0; a < na; ++a) {
        size_t aoff = aer_base + (size_t)a * N2;
        for (int k = tid; k < N2; k += blockDim.x) { s_Ra[a][k] = R_aer_low[aoff + k]; s_Ta[a][k] = T_aer_low[aoff + k]; }
        if (tid < N) {
            int l = l0 + a;
            float t = tau_anc[(size_t)pa*N_LAY + l];
            E_sl[has_bot + a][tid] = expf(-fminf(80.0f, t * ((tid==NG+1)?chapman_M[p*N_LAY+l]:(1.0f/u_px[tid]))));
        }
    }
    __syncthreads();

    if (tid == 0) {
        att_s[M_L] = 1.0f; att_v[M_L] = 1.0f;
        for (int s = M_L - 1; s >= 0; --s) {
            att_s[s] = att_s[s+1] * E_sl[s][NG+1];
            att_v[s] = att_v[s+1] * E_sl[s][NG];
        }
    }
    __syncthreads();

    auto get_Rt = [&](int s) -> const float* {
        if (has_bot && s == 0) return s_Bot[0];
        if (s == M_L - 1)      return s_Top[0];
        return s_Ra[s - has_bot];
    };
    auto get_Rb = [&](int s) -> const float* {
        if (has_bot && s == 0) return s_Bot[1];
        if (s == M_L - 1)      return s_Top[1];
        return s_Ra[s - has_bot];
    };
    auto get_Td = [&](int s) -> const float* {
        if (has_bot && s == 0) return s_Bot[2];
        if (s == M_L - 1)      return s_Top[2];
        return s_Ta[s - has_bot];
    };
    auto get_Tu = [&](int s) -> const float* {
        if (has_bot && s == 0) return s_Bot[3];
        if (s == M_L - 1)      return s_Top[3];
        return s_Ta[s - has_bot];
    };

    const float alb = (m == 0) ? alb_anc[pa] : 0.0f;
    for (int k = tid; k < (M_L+1)*N; k += blockDim.x) { int lev=k/N,i=k%N; I_up_s[lev][i]=0; I_dn_s[lev][i]=0; I_up_v[lev][i]=0; I_dn_v[lev][i]=0; }
    __syncthreads();
    if (tid < N) { I_up_s[0][tid]=alb*get_w<NG>(tid)*att_s[0]; if (need_jac) I_up_v[0][tid]=alb*get_w<NG>(tid)*att_v[0]; }
    for (int k = tid; k < M_L*N; k += blockDim.x) {
        int s=k/N, i=k%N; const float *Rt=get_Rt(s), *Td=get_Td(s);
        I_up_s[s+1][i]=Rt[i*N+(NG+1)]*att_s[s+1]; I_dn_s[s][i]=Td[i*N+(NG+1)]*att_s[s+1];
        if (need_jac) { I_up_v[s+1][i]=Rt[i*N+NG]*att_v[s+1]; I_dn_v[s][i]=Td[i*N+NG]*att_v[s+1]; }
    }
    __syncthreads();
    if (tid < N) {
        for (int s=0; s<M_L; ++s)     { I_up_s[s+1][tid]+=E_sl[s][tid]*I_up_s[s][tid]; if (need_jac) I_up_v[s+1][tid]+=E_sl[s][tid]*I_up_v[s][tid]; }
        for (int s=M_L-1; s>=0; --s)  { I_dn_s[s][tid]+=E_sl[s][tid]*I_dn_s[s+1][tid]; if (need_jac) I_dn_v[s][tid]+=E_sl[s][tid]*I_dn_v[s+1][tid]; }
    }
    __syncthreads();
    for (int k = tid; k < (M_L+1)*N; k += blockDim.x) { int lev=k/N,i=k%N; S_up_s[lev][i]=I_up_s[lev][i]; S_dn_s[lev][i]=I_dn_s[lev][i]; if (need_jac) { S_up_v[lev][i]=I_up_v[lev][i]; S_dn_v[lev][i]=I_dn_v[lev][i]; } }
    __syncthreads();

    df64 r_acc(0,0);
    if (tid == 0) {
        r_acc = df64(I_up_s[M_L][NG], 0.0f);
        float n0=0; for (int s=0;s<=M_L;++s) for (int i=0;i<NG;++i) n0+=I_up_s[s][i]*I_up_s[s][i]+I_dn_s[s][i]*I_dn_s[s][i];
        sh_n0 = sqrtf(n0);
    }
    __syncthreads();

    if (sh_n0 > 1e-30f) {
        for (int iter = 0; iter < 35; ++iter) {
            float su_s[2], sd_s[2], su_v[2], sd_v[2], g_s=0, g_v=0;
            if (tid < N && alb > 0.0f) {
                float a_s=0, a_v=0;
                #pragma unroll
                for (int k=0;k<NG;++k) { a_s=fmaf(get_w<NG>(k),I_dn_s[0][k],a_s); if (need_jac) a_v=fmaf(get_w<NG>(k),I_dn_v[0][k],a_v); }
                g_s=alb*get_w<NG>(tid)*a_s; g_v=alb*get_w<NG>(tid)*a_v;
            }
            int cnt=0;
            for (int k=tid; k<M_L*N; k+=blockDim.x) {
                int s=k/N, i=k%N;
                const float *Rt=get_Rt(s)+i*N, *Rb=get_Rb(s)+i*N, *Td=get_Td(s)+i*N, *Tu=get_Tu(s)+i*N;
                float u1=0, d1=0, u2=0, d2=0;
                #pragma unroll
                for (int j=0;j<NG;++j) {
                    u1=fmaf(Rt[j],I_dn_s[s+1][j],fmaf(Tu[j],I_up_s[s][j],u1));
                    d1=fmaf(Td[j],I_dn_s[s+1][j],fmaf(Rb[j],I_up_s[s][j],d1));
                    if (need_jac) {
                        u2=fmaf(Rt[j],I_dn_v[s+1][j],fmaf(Tu[j],I_up_v[s][j],u2));
                        d2=fmaf(Td[j],I_dn_v[s+1][j],fmaf(Rb[j],I_up_v[s][j],d2));
                    }
                }
                su_s[cnt]=u1; sd_s[cnt]=d1; su_v[cnt]=u2; sd_v[cnt]=d2; ++cnt;
            }
            __syncthreads();
            if (tid < N) { I_up_s[0][tid]=g_s; I_dn_s[M_L][tid]=0; if (need_jac) { I_up_v[0][tid]=g_v; I_dn_v[M_L][tid]=0; } }
            cnt=0;
            for (int k=tid; k<M_L*N; k+=blockDim.x) { int s=k/N,i=k%N; I_up_s[s+1][i]=su_s[cnt]; I_dn_s[s][i]=sd_s[cnt]; if (need_jac) { I_up_v[s+1][i]=su_v[cnt]; I_dn_v[s][i]=sd_v[cnt]; } ++cnt; }
            __syncthreads();
            if (tid < N) {
                for (int s=0; s<M_L; ++s)    { I_up_s[s+1][tid]+=E_sl[s][tid]*I_up_s[s][tid]; if (need_jac) I_up_v[s+1][tid]+=E_sl[s][tid]*I_up_v[s][tid]; }
                for (int s=M_L-1; s>=0; --s) { I_dn_s[s][tid]+=E_sl[s][tid]*I_dn_s[s+1][tid]; if (need_jac) I_dn_v[s][tid]+=E_sl[s][tid]*I_dn_v[s+1][tid]; }
            }
            __syncthreads();
            for (int k=tid; k<(M_L+1)*N; k+=blockDim.x) { int lev=k/N,i=k%N; S_up_s[lev][i]+=I_up_s[lev][i]; S_dn_s[lev][i]+=I_dn_s[lev][i]; if (need_jac) { S_up_v[lev][i]+=I_up_v[lev][i]; S_dn_v[lev][i]+=I_dn_v[lev][i]; } }
            if (tid == 0) {
                r_acc = df_add_f(r_acc, I_up_s[M_L][NG]);
                float nk=0; for (int s=0;s<=M_L;++s) for (int i=0;i<NG;++i) nk+=I_up_s[s][i]*I_up_s[s][i]+I_dn_s[s][i]*I_dn_s[s][i];
                sh_nk = sqrtf(nk);
            }
            __syncthreads();
            if (sh_nk <= 1e-5f * sh_n0) break;
        }
    }
    if (tid == 0) {
        r_modes_out[pa*M_MODES + m] = r_acc;
        if (!need_jac) return;
        if (m == 0) {
            float Fs=att_s[0], Fv=att_v[0];
            for (int k=0;k<NG;++k) { Fs+=get_w<NG>(k)*S_dn_s[0][k]; Fv+=get_w<NG>(k)*S_dn_v[0][k]; }
            dr_dalb_out[pa] = Fs * Fv;
            if (Fv_anc_out) Fv_anc_out[pa] = Fv;
        }
        const int aer_sp = get_px_species(p);
        float aod = expf(state_x[p*NX+1]), aer_ssa = state_x[p*NX+6];
        float dts_dtaer = DO_DELTAM ? (1.0f - aer_ssa*get_aer_chi(M_MODES, aer_sp)) : 1.0f;
        df64 dr_dz(0,0), dr_da(0,0), dr_dssa(0,0), dr_ddz(0,0);
        for (int a = 0; a < na; ++a) {
            int l = l0 + a, s = has_bot + a;
            const float *dRl = dR_aer_low+aer_base+(size_t)a*N2, *dTl = dT_aer_low+aer_base+(size_t)a*N2;
            float Ds[N], Us[N], Dv[N], Uv[N];
            for (int i=0;i<NG;++i) { Ds[i]=S_dn_s[s+1][i]; Us[i]=S_up_s[s][i]; Dv[i]=S_dn_v[s+1][i]; Uv[i]=S_up_v[s][i]; }
            Ds[NG]=0; Ds[NG+1]=att_s[s+1]; Us[NG]=0; Us[NG+1]=0; Dv[NG]=att_v[s+1]; Dv[NG+1]=0; Uv[NG]=0; Uv[NG+1]=0;
            df64 dR_dt(0,0);
            for (int i=0;i<N;++i) { float dvi=Dv[i],uvi=Uv[i]; if (dvi==0&&uvi==0) continue;
                for (int j=0;j<N;++j) { float dsj=Ds[j],usj=Us[j]; if (dsj==0&&usj==0) continue;
                    dR_dt=df_add_f(dR_dt, dvi*(dRl[i*N+j]*dsj+dTl[i*N+j]*usj)+uvi*(dRl[i*N+j]*usj+dTl[i*N+j]*dsj)); } }
            float att_d=0;
            for (int i=0;i<NG;++i) att_d -= (1.0f/u_px[i])*E_sl[s][i]*(S_up_s[s][i]*S_dn_v[s+1][i]+S_dn_s[s+1][i]*S_up_v[s][i]);
            att_d -= (1.0f/u_px[NG])*E_sl[s][NG]*S_up_s[s][NG]*att_v[s+1];
            att_d -= chapman_M[p*N_LAY+l]*E_sl[s][NG+1]*att_s[s+1]*S_up_v[s][NG+1];
            dR_dt = df_add_f(dR_dt, att_d*dts_dtaer);
            float ta_l = aod*w_aer_arr[p*N_LAY+l];
            dr_da = df_fma(dR_dt, df64(ta_l), dr_da);
            dr_dz = df_fma(dR_dt, df64(aod*dw_dz_arr[p*N_LAY+l]), dr_dz);
            if (fit_micro) {
                if (dw_ddz_arr) dr_ddz = df_fma(dR_dt, df64(aod*dw_ddz_arr[p*N_LAY+l]), dr_ddz);
                if (dR_ssa_low && dT_ssa_low) {
                    const float *dRs = dR_ssa_low+aer_base+(size_t)a*N2, *dTs = dT_ssa_low+aer_base+(size_t)a*N2;
                    df64 dR_ds(0,0);
                    for (int i=0;i<N;++i) { float dvi=Dv[i],uvi=Uv[i]; if (dvi==0&&uvi==0) continue;
                        for (int j=0;j<N;++j) { float dsj=Ds[j],usj=Us[j]; if (dsj==0&&usj==0) continue;
                            dR_ds=df_add_f(dR_ds, dvi*(dRs[i*N+j]*dsj+dTs[i*N+j]*usj)+uvi*(dRs[i*N+j]*usj+dTs[i*N+j]*dsj)); } }
                    float dts_dssa = DO_DELTAM ? (-ta_l * get_aer_chi(M_MODES, aer_sp)) : 0.0f;
                    dr_dssa = df_add(dr_dssa, df_add_f(dR_ds, att_d*dts_dssa));
                }
            }
        }
        dr_dz_modes_out[pa*M_MODES+m]=dr_dz; dr_da_modes_out[pa*M_MODES+m]=dr_da;
        if (fit_micro && dr_dssa_modes_out && dr_ddz_modes_out) {
            dr_dssa_modes_out[pa*M_MODES+m]=dr_dssa; dr_ddz_modes_out[pa*M_MODES+m]=dr_ddz;
        }
    }
}

template<int NG, int M_MODES, int M_SUM, int M_JAC, int N_ANC, bool DO_DELTAM>
__global__ void k_rt_high_hyper_adjoint(
    int n_act, int N_hr, bool need_jac, bool fit_micro, float thresh_high,
    const int* __restrict__ act_list, const int* __restrict__ anc_wl, const int* __restrict__ aer_bounds,
    const float* __restrict__ state_x, const float* __restrict__ w_aer_arr, const float* __restrict__ dw_dz_arr, const float* __restrict__ dw_ddz_arr,
    const float* __restrict__ tau_anc, const float* __restrict__ ssa_anc, const float* __restrict__ af_anc,
    const float* __restrict__ tau_gas_all, const float* __restrict__ tau_ray_all, const float* __restrict__ ray_beta2,
    const float* __restrict__ chapman_M, const float* __restrict__ u_arr,
    const float* __restrict__ dmup, const float* __restrict__ dmum, const uint8_t* __restrict__ dmus,
    const float* __restrict__ pb, const float* __restrict__ mb,
    df64* __restrict__ r_modes_out, df64* __restrict__ dr_dz_modes_out, df64* __restrict__ dr_da_modes_out,
    df64* __restrict__ dr_dssa_modes_out = nullptr, df64* __restrict__ dr_ddz_modes_out = nullptr)
{
    constexpr int N = NG + 2, N2 = N * N, N_HIGH = M_SUM - 3;
    const int tid = threadIdx.x, bid = blockIdx.x, m = 3 + (bid%N_HIGH), idx = bid/N_HIGH;
    if (idx >= n_act*N_ANC) return;
    const bool do_jac = need_jac && (m < M_JAC);
    const int ai = idx/N_ANC, anc = idx%N_ANC, p = act_list[ai], pa = p*N_ANC + anc, wl = anc_wl[pa];
    const float* u_px = u_arr + p*N;
    const int l0 = aer_bounds[p*2+0], l1 = min(l0+MAX_AER_L-1, aer_bounds[p*2+1]), na = l1 - l0 + 1;

    __shared__ float R_aer[MAX_AER_L][N2], T_aer[MAX_AER_L][N2];
    __shared__ float R[N2], Tm[N2], E[N], D[N2], Q[N2], AB[N2], U[N2], Rn[N2], Tn[N2];
    __shared__ float I_up_s[MAX_AER_L+1][N], I_dn_s[MAX_AER_L+1][N], S_up_s[MAX_AER_L+1][N], S_dn_s[MAX_AER_L+1][N];
    __shared__ float I_up_v[MAX_AER_L+1][N], I_dn_v[MAX_AER_L+1][N], S_up_v[MAX_AER_L+1][N], S_dn_v[MAX_AER_L+1][N];
    __shared__ float E_lay[MAX_AER_L][N], att_s[MAX_AER_L+1], att_v[MAX_AER_L+1], sh_n0, sh_nk;
    __shared__ int aer_nd[MAX_AER_L];

    const int aer_sp = get_px_species(p);
    const float *pb_m = pb+(size_t)(p*M_MODES+m)*M_MODES*N, *mb_m = mb+(size_t)(p*M_MODES+m)*M_MODES*N, rb2 = ray_beta2[wl];
    for (int a = 0; a < na; ++a) {
        int l = l0+a; size_t oi = (size_t)pa*N_LAY + l;
        build_layer_rt<NG, M_MODES, DO_DELTAM>(m, tau_anc[oi], ssa_anc[oi], af_anc[oi], rb2, thresh_high,
            u_px, dmup+p*N2, dmum+p*N2, dmus+p*N2, pb_m, mb_m, R, Tm, E, D, Q, AB, U, Rn, Tn, -1, &aer_nd[a], 0.0f, aer_sp);
        if (tid < N2) { R_aer[a][tid]=R[tid]; T_aer[a][tid]=Tm[tid]; }
        if (tid < N) E_lay[a][tid]=expf(-fminf(80.0f, tau_anc[oi]*((tid==NG+1)?chapman_M[p*N_LAY+l]:(1.0f/u_px[tid]))));
        __syncthreads();
    }
    if (tid == 0) {
        float tv=0, ts=0;
        for (int l=l1+1;l<N_LAY;++l) { float t=tau_anc[(size_t)pa*N_LAY+l]; tv+=t/u_px[NG]; ts+=t*chapman_M[p*N_LAY+l]; }
        att_v[na]=expf(-fminf(80.0f,tv)); att_s[na]=expf(-fminf(80.0f,ts));
        for (int a=na-1;a>=0;--a) { att_v[a]=att_v[a+1]*E_lay[a][NG]; att_s[a]=att_s[a+1]*E_lay[a][NG+1]; }
    }
    __syncthreads();
    for (int k=tid;k<(na+1)*N;k+=blockDim.x) { int lev=k/N,i=k%N; I_up_s[lev][i]=0; I_dn_s[lev][i]=0; I_up_v[lev][i]=0; I_dn_v[lev][i]=0; }
    __syncthreads();
    for (int k=tid;k<na*N;k+=blockDim.x) {
        int a=k/N,i=k%N;
        I_up_s[a+1][i]=R_aer[a][i*N+(NG+1)]*att_s[a+1]; I_dn_s[a][i]=T_aer[a][i*N+(NG+1)]*att_s[a+1];
        if (do_jac) { I_up_v[a+1][i]=R_aer[a][i*N+NG]*att_v[a+1]; I_dn_v[a][i]=T_aer[a][i*N+NG]*att_v[a+1]; }
    }
    __syncthreads();
    if (tid < N) {
        for (int a=0;a<na;++a) { I_up_s[a+1][tid]+=E_lay[a][tid]*I_up_s[a][tid]; if (do_jac) I_up_v[a+1][tid]+=E_lay[a][tid]*I_up_v[a][tid]; }
        for (int a=na-1;a>=0;--a) { I_dn_s[a][tid]+=E_lay[a][tid]*I_dn_s[a+1][tid]; if (do_jac) I_dn_v[a][tid]+=E_lay[a][tid]*I_dn_v[a+1][tid]; }
    }
    __syncthreads();
    for (int k=tid;k<(na+1)*N;k+=blockDim.x) { int lev=k/N,i=k%N; S_up_s[lev][i]=I_up_s[lev][i]; S_dn_s[lev][i]=I_dn_s[lev][i]; if (do_jac) { S_up_v[lev][i]=I_up_v[lev][i]; S_dn_v[lev][i]=I_dn_v[lev][i]; } }
    __syncthreads();

    df64 r_acc(0,0);
    if (tid == 0) {
        r_acc = df64(I_up_s[na][NG]*att_v[na], 0.0f);
        float n0=0; for (int a=0;a<=na;++a) for (int i=0;i<NG;++i) n0+=I_up_s[a][i]*I_up_s[a][i]+I_dn_s[a][i]*I_dn_s[a][i];
        sh_n0 = sqrtf(n0);
    }
    __syncthreads();
    if (sh_n0 > 1e-30f) {
        for (int it = 0; it < 25; ++it) {
            float us[2], ds[2], uv[2], dv[2]; int cnt=0;
            for (int k=tid;k<na*N;k+=blockDim.x) {
                int a=k/N,i=k%N; float u1=0,d1=0,u2=0,d2=0;
                #pragma unroll
                for (int j=0;j<NG;++j) {
                    float rj=R_aer[a][i*N+j], tj=T_aer[a][i*N+j];
                    u1=fmaf(rj,I_dn_s[a+1][j],fmaf(tj,I_up_s[a][j],u1)); d1=fmaf(tj,I_dn_s[a+1][j],fmaf(rj,I_up_s[a][j],d1));
                    if (do_jac) { u2=fmaf(rj,I_dn_v[a+1][j],fmaf(tj,I_up_v[a][j],u2)); d2=fmaf(tj,I_dn_v[a+1][j],fmaf(rj,I_up_v[a][j],d2)); }
                }
                us[cnt]=u1; ds[cnt]=d1; uv[cnt]=u2; dv[cnt]=d2; ++cnt;
            }
            __syncthreads();
            if (tid < N) { I_up_s[0][tid]=0; I_dn_s[na][tid]=0; if (do_jac) { I_up_v[0][tid]=0; I_dn_v[na][tid]=0; } }
            cnt=0;
            for (int k=tid;k<na*N;k+=blockDim.x) { int a=k/N,i=k%N; I_up_s[a+1][i]=us[cnt]; I_dn_s[a][i]=ds[cnt]; if (do_jac) { I_up_v[a+1][i]=uv[cnt]; I_dn_v[a][i]=dv[cnt]; } ++cnt; }
            __syncthreads();
            if (tid < N) {
                for (int a=0;a<na;++a) { I_up_s[a+1][tid]+=E_lay[a][tid]*I_up_s[a][tid]; if (do_jac) I_up_v[a+1][tid]+=E_lay[a][tid]*I_up_v[a][tid]; }
                for (int a=na-1;a>=0;--a) { I_dn_s[a][tid]+=E_lay[a][tid]*I_dn_s[a+1][tid]; if (do_jac) I_dn_v[a][tid]+=E_lay[a][tid]*I_dn_v[a+1][tid]; }
            }
            __syncthreads();
            for (int k=tid;k<(na+1)*N;k+=blockDim.x) { int lev=k/N,i=k%N; S_up_s[lev][i]+=I_up_s[lev][i]; S_dn_s[lev][i]+=I_dn_s[lev][i]; if (do_jac) { S_up_v[lev][i]+=I_up_v[lev][i]; S_dn_v[lev][i]+=I_dn_v[lev][i]; } }
            if (tid == 0) {
                r_acc = df_add_f(r_acc, I_up_s[na][NG]*att_v[na]);
                float nk=0; for (int a=0;a<=na;++a) for (int i=0;i<NG;++i) nk+=I_up_s[a][i]*I_up_s[a][i]+I_dn_s[a][i]*I_dn_s[a][i];
                sh_nk = sqrtf(nk);
            }
            __syncthreads();
            if (sh_nk <= 1e-5f * sh_n0) break;
        }
    }
    if (tid == 0) r_modes_out[pa*M_MODES + m] = r_acc;
    if (!do_jac) {
        if (tid == 0 && need_jac) {
            dr_dz_modes_out[pa*M_MODES+m]=df64(0,0); dr_da_modes_out[pa*M_MODES+m]=df64(0,0);
            if (fit_micro && dr_dssa_modes_out && dr_ddz_modes_out) {
                dr_dssa_modes_out[pa*M_MODES+m]=df64(0,0); dr_ddz_modes_out[pa*M_MODES+m]=df64(0,0);
            }
        }
        return;
    }

    float aod = expf(state_x[p*NX+1]), aer_ssa = state_x[p*NX+6];
    float dts_dtaer = DO_DELTAM ? (1.0f - aer_ssa*get_aer_chi(M_MODES, aer_sp)) : 1.0f;
    df64 dr_dz(0,0), dr_da(0,0), dr_dssa(0,0), dr_ddz(0,0);
    for (int a = 0; a < na; ++a) {
        int l = l0+a; size_t goi = ((size_t)p * N_LAY + l) * N_hr + wl;
        float tg=tau_gas_all[goi], tr=tau_ray_all[goi], ta=aod*w_aer_arr[p*N_LAY+l];
        float r0_sav = (tid < N2) ? R_aer[a][tid] : 0.0f;
        float t0_sav = (tid < N2) ? T_aer[a][tid] : 0.0f;
        float h=fmaxf(1e-4f, 2.5e-3f*ta), ts_p, ss_p, af_p;
        layer_dm_from_taer<M_MODES, DO_DELTAM>(tg, tr, ta+h, aer_ssa, ts_p, ss_p, af_p, aer_sp);
        build_layer_rt<NG, M_MODES, DO_DELTAM>(m, ts_p, ss_p, af_p, rb2, thresh_high, u_px, dmup+p*N2, dmum+p*N2, dmus+p*N2, pb_m, mb_m, R, Tm, E, D, Q, AB, U, Rn, Tn, aer_nd[a], nullptr, 0.0f, aer_sp);
        if (tid < N2) { R_aer[a][tid]=(R[tid]-r0_sav)/h; T_aer[a][tid]=(Tm[tid]-t0_sav)/h; }
        __syncthreads();
        float att_d_sav = 0.0f;
        if (tid == 0) {
            float Ds[N], Us[N], Dv[N], Uv[N];
            for (int i=0;i<NG;++i) { Ds[i]=S_dn_s[a+1][i]; Us[i]=S_up_s[a][i]; Dv[i]=S_dn_v[a+1][i]; Uv[i]=S_up_v[a][i]; }
            Ds[NG]=0; Ds[NG+1]=att_s[a+1]; Us[NG]=0; Us[NG+1]=0; Dv[NG]=att_v[a+1]; Dv[NG+1]=0; Uv[NG]=0; Uv[NG+1]=0;
            df64 dR_dt(0,0);
            for (int i=0;i<N;++i) { float dvi=Dv[i],uvi=Uv[i]; if (dvi==0&&uvi==0) continue;
                for (int j=0;j<N;++j) { float dsj=Ds[j],usj=Us[j]; if (dsj==0&&usj==0) continue;
                    dR_dt=df_add_f(dR_dt, dvi*(R_aer[a][i*N+j]*dsj+T_aer[a][i*N+j]*usj)+uvi*(R_aer[a][i*N+j]*usj+T_aer[a][i*N+j]*dsj)); } }
            float att_d=0;
            for (int i=0;i<NG;++i) att_d -= (1.0f/u_px[i])*E_lay[a][i]*(S_up_s[a][i]*S_dn_v[a+1][i]+S_dn_s[a+1][i]*S_up_v[a][i]);
            att_d -= (1.0f/u_px[NG])*E_lay[a][NG]*S_up_s[a][NG]*att_v[a+1];
            att_d -= chapman_M[p*N_LAY+l]*E_lay[a][NG+1]*att_s[a+1]*S_up_v[a][NG+1];
            att_d_sav = att_d;
            dR_dt = df_add_f(dR_dt, att_d*dts_dtaer);
            dr_da = df_fma(dR_dt, df64(ta), dr_da);
            dr_dz = df_fma(dR_dt, df64(aod*dw_dz_arr[p*N_LAY+l]), dr_dz);
            if (fit_micro && dw_ddz_arr) dr_ddz = df_fma(dR_dt, df64(aod*dw_ddz_arr[p*N_LAY+l]), dr_ddz);
        }
        __syncthreads();
        if (fit_micro && dr_dssa_modes_out) {
            float hs = (aer_ssa > 0.99f) ? -2.0e-3f : 2.0e-3f;
            layer_dm_from_taer<M_MODES, DO_DELTAM>(tg, tr, ta, aer_ssa + hs, ts_p, ss_p, af_p, aer_sp);
            build_layer_rt<NG, M_MODES, DO_DELTAM>(m, ts_p, ss_p, af_p, rb2, thresh_high, u_px, dmup+p*N2, dmum+p*N2, dmus+p*N2, pb_m, mb_m, R, Tm, E, D, Q, AB, U, Rn, Tn, aer_nd[a], nullptr, 0.0f, aer_sp);
            if (tid < N2) { R_aer[a][tid]=(R[tid]-r0_sav)/hs; T_aer[a][tid]=(Tm[tid]-t0_sav)/hs; }
            __syncthreads();
            if (tid == 0) {
                float Ds[N], Us[N], Dv[N], Uv[N];
                for (int i=0;i<NG;++i) { Ds[i]=S_dn_s[a+1][i]; Us[i]=S_up_s[a][i]; Dv[i]=S_dn_v[a+1][i]; Uv[i]=S_up_v[a][i]; }
                Ds[NG]=0; Ds[NG+1]=att_s[a+1]; Us[NG]=0; Us[NG+1]=0; Dv[NG]=att_v[a+1]; Dv[NG+1]=0; Uv[NG]=0; Uv[NG+1]=0;
                df64 dR_ds(0,0);
                for (int i=0;i<N;++i) { float dvi=Dv[i],uvi=Uv[i]; if (dvi==0&&uvi==0) continue;
                    for (int j=0;j<N;++j) { float dsj=Ds[j],usj=Us[j]; if (dsj==0&&usj==0) continue;
                        dR_ds=df_add_f(dR_ds, dvi*(R_aer[a][i*N+j]*dsj+T_aer[a][i*N+j]*usj)+uvi*(R_aer[a][i*N+j]*usj+T_aer[a][i*N+j]*dsj)); } }
                float dts_dssa = DO_DELTAM ? (-ta * get_aer_chi(M_MODES, aer_sp)) : 0.0f;
                dr_dssa = df_add(dr_dssa, df_add_f(dR_ds, att_d_sav*dts_dssa));
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        dr_dz_modes_out[pa*M_MODES+m]=dr_dz; dr_da_modes_out[pa*M_MODES+m]=dr_da;
        if (fit_micro && dr_dssa_modes_out && dr_ddz_modes_out) {
            dr_dssa_modes_out[pa*M_MODES+m]=dr_dssa; dr_ddz_modes_out[pa*M_MODES+m]=dr_ddz;
        }
    }
}

template<int M_MODES, int M_SUM, int M_JAC, int N_ANC>
__global__ void k_fourier_sum_hyper(
    int n_act, bool need_jac, bool fit_micro, const int* __restrict__ act_list,
    const int* __restrict__ anc_wl, const float* __restrict__ wl_hr_nm, const float* __restrict__ raa_deg,
    const df64* __restrict__ r_modes, const float* __restrict__ tms_corr,
    const df64* __restrict__ dr_dz_modes, const float* __restrict__ dtms_dz,
    const df64* __restrict__ dr_da_modes, const float* __restrict__ dtms_da,
    const float* __restrict__ dr_dalb, float* __restrict__ R_anc_out, float* __restrict__ K_anc_out,
    const df64* __restrict__ dr_dssa_modes = nullptr, const float* __restrict__ dtms_dssa = nullptr,
    const df64* __restrict__ dr_ddz_modes = nullptr, const float* __restrict__ dtms_ddz = nullptr,
    float wl_ref_nm = 764.0f)
{
    int idx = blockIdx.x*blockDim.x + threadIdx.x; if (idx >= n_act*N_ANC) return;
    int ai = idx/N_ANC, a = idx%N_ANC, p = act_list[ai], pa = p*N_ANC + a;
    float dphi = (180.0f - raa_deg[p])*DEG2RAD;
    df64 acc = r_modes[pa*M_MODES];
    df64 acc_z = need_jac?dr_dz_modes[pa*M_MODES]:df64(0,0);
    df64 acc_a = need_jac?dr_da_modes[pa*M_MODES]:df64(0,0);
    df64 acc_s = (need_jac && fit_micro && dr_dssa_modes)?dr_dssa_modes[pa*M_MODES]:df64(0,0);
    df64 acc_d = (need_jac && fit_micro && dr_ddz_modes) ?dr_ddz_modes[pa*M_MODES]:df64(0,0);
    for (int m=1;m<M_SUM;++m) {
        float w = 2.0f*cosf((float)m*dphi);
        acc = df_fma(df64(w), r_modes[pa*M_MODES+m], acc);
        if (need_jac && m < M_JAC) {
            acc_z=df_fma(df64(w),dr_dz_modes[pa*M_MODES+m],acc_z);
            acc_a=df_fma(df64(w),dr_da_modes[pa*M_MODES+m],acc_a);
            if (fit_micro && dr_dssa_modes && dr_ddz_modes) {
                acc_s=df_fma(df64(w),dr_dssa_modes[pa*M_MODES+m],acc_s);
                acc_d=df_fma(df64(w),dr_ddz_modes[pa*M_MODES+m],acc_d);
            }
        }
    }
    R_anc_out[pa] = df_add_f(acc, tms_corr[pa]).hi;
    if (need_jac) {
        int ks = fit_micro ? 6 : 4;
        float wl_n=(wl_hr_nm[anc_wl[pa]]-wl_ref_nm)/6.0f, dA=dr_dalb[pa];
        K_anc_out[(p*ks+0)*N_ANC+a]=df_add_f(acc_z,dtms_dz[pa]).hi;
        K_anc_out[(p*ks+1)*N_ANC+a]=df_add_f(acc_a,dtms_da[pa]).hi;
        K_anc_out[(p*ks+2)*N_ANC+a]=dA; K_anc_out[(p*ks+3)*N_ANC+a]=dA*wl_n;
        if (fit_micro && dtms_dssa && dtms_ddz) {
            K_anc_out[(p*ks+4)*N_ANC+a]=df_add_f(acc_s,dtms_dssa[pa]).hi;
            K_anc_out[(p*ks+5)*N_ANC+a]=df_add_f(acc_d,dtms_ddz[pa]).hi;
        }
    }
}

__device__ __forceinline__ float rbf_phi(float d0, float d1, float d2, float d3) {
    float r2 = d0*d0 + d1*d1 + d2*d2 + d3*d3; return r2 * sqrtf(r2);
}

template<int N_ANC>
__global__ void k_solve_rbf_hyper(
    int n_act, int N_hr, bool need_jac, bool fit_micro, const int* __restrict__ act_list, const int* __restrict__ anc_wl,
    const float* __restrict__ R_anc, const float* __restrict__ K_anc,
    const float* __restrict__ r_base, const float* __restrict__ dr_dz, const float* __restrict__ dr_da, const float* __restrict__ dr_dA,
    const float* __restrict__ feat4, float* __restrict__ weights_out,
    const float* __restrict__ dr_dssa = nullptr, const float* __restrict__ dr_ddz = nullptr)
{
    constexpr int M_RBF = N_ANC + NP_TREND;
    int ai = blockIdx.x; if (ai >= n_act) return;
    int p = act_list[ai], tid = threadIdx.x;
    int ks = fit_micro ? 6 : 4;
    int n_rhs = need_jac ? ks : 1;
    __shared__ float A[M_RBF*M_RBF], B[6][M_RBF], af[N_ANC*4], ap[N_ANC*NP_TREND];
    __shared__ int piv_row; __shared__ float piv_val;
    size_t p_off = (size_t)p*N_hr;
    if (tid < N_ANC) {
        int wl = anc_wl[p*N_ANC+tid]; size_t pw = p_off + wl;
        for (int c=0;c<4;++c) af[tid*4+c]=feat4[pw*4+c];
        ap[tid*5+0]=1; ap[tid*5+1]=af[tid*4+0]; ap[tid*5+2]=af[tid*4+1]; ap[tid*5+3]=af[tid*4+2]; ap[tid*5+4]=af[tid*4+3];
        B[0][tid]=R_anc[p*N_ANC+tid]-r_base[pw];
        if (need_jac) {
            B[1][tid]=K_anc[(p*ks+0)*N_ANC+tid]-dr_dz[pw];
            B[2][tid]=K_anc[(p*ks+1)*N_ANC+tid]-dr_da[pw];
            B[3][tid]=K_anc[(p*ks+2)*N_ANC+tid]-dr_dA[pw];
            if (fit_micro && dr_dssa && dr_ddz) {
                B[4][tid]=K_anc[(p*ks+4)*N_ANC+tid]-dr_dssa[pw];
                B[5][tid]=K_anc[(p*ks+5)*N_ANC+tid]-dr_ddz[pw];
            }
        }
    } else if (tid < M_RBF) { for (int r=0;r<n_rhs;++r) B[r][tid]=0; }
    __syncthreads();
    for (int idx=tid;idx<M_RBF*M_RBF;idx+=blockDim.x) {
        int r=idx/M_RBF, c=idx%M_RBF; float val=0;
        if (r<N_ANC && c<N_ANC) { val=rbf_phi(af[r*4+0]-af[c*4+0],af[r*4+1]-af[c*4+1],af[r*4+2]-af[c*4+2],0.25f*(af[r*4+3]-af[c*4+3])); if (r==c) val+=1e-8f; }
        else if (r<N_ANC) val=ap[r*5+(c-N_ANC)]; else if (c<N_ANC) val=ap[c*5+(r-N_ANC)]; else val=(r==c)?-1e-8f:0;
        A[idx]=val;
    }
    __syncthreads();
    for (int k=0;k<M_RBF;++k) {
        if (tid==0) { int pr=k; float best=fabsf(A[k*M_RBF+k]); for(int r=k+1;r<M_RBF;++r){float v=fabsf(A[r*M_RBF+k]); if(v>best){best=v;pr=r;}} piv_row=pr; piv_val=A[pr*M_RBF+k]; }
        __syncthreads();
        if (piv_row!=k) {
            for (int c=tid;c<M_RBF;c+=blockDim.x) { float t=A[k*M_RBF+c]; A[k*M_RBF+c]=A[piv_row*M_RBF+c]; A[piv_row*M_RBF+c]=t; }
            if (tid<n_rhs) { float t=B[tid][k]; B[tid][k]=B[tid][piv_row]; B[tid][piv_row]=t; }
            __syncthreads();
        }
        float ip=(fabsf(piv_val)>1e-30f)?(1.0f/piv_val):0.0f;
        for (int r=k+1+tid;r<M_RBF;r+=blockDim.x) {
            float f=A[r*M_RBF+k]*ip; A[r*M_RBF+k]=0;
            for (int c=k+1;c<M_RBF;++c) A[r*M_RBF+c]=fmaf(-f,A[k*M_RBF+c],A[r*M_RBF+c]);
            for (int j=0;j<n_rhs;++j) B[j][r]=fmaf(-f,B[j][k],B[j][r]);
        }
        __syncthreads();
    }
    if (tid<n_rhs) { for(int k=M_RBF-1;k>=0;--k){ float s=B[tid][k]; for(int c=k+1;c<M_RBF;++c) s=fmaf(-A[k*M_RBF+c],B[tid][c],s); B[tid][k]=(fabsf(A[k*M_RBF+k])>1e-30f)?(s/A[k*M_RBF+k]):0.0f; } }
    __syncthreads();
    for (int idx=tid;idx<n_rhs*M_RBF;idx+=blockDim.x) weights_out[(ai*ks+idx/M_RBF)*M_RBF+(idx%M_RBF)] = B[idx/M_RBF][idx%M_RBF];
}

template<int N_ANC>
__global__ void k_eval_rbf_hyper(
    int n_act, int N_hr, bool need_jac, bool fit_micro, const int* __restrict__ act_list, const int* __restrict__ anc_wl, const float* __restrict__ weights,
    const float* __restrict__ r_base, const float* __restrict__ dr_dz, const float* __restrict__ dr_da, const float* __restrict__ dr_dA,
    const float* __restrict__ feat4, float* __restrict__ FK_hr_compact,
    const float* __restrict__ dr_dssa = nullptr, const float* __restrict__ dr_ddz = nullptr)
{
    constexpr int M_RBF = N_ANC + NP_TREND;
    int ai = blockIdx.y; if (ai >= n_act) return;
    int p = act_list[ai], tid = threadIdx.x;
    int ks = fit_micro ? 6 : 4;
    int n_rhs = need_jac ? ks : 1;
    __shared__ float af[N_ANC*4], W[6][M_RBF];
    size_t p_off = (size_t)p*N_hr;
    if (tid < N_ANC) { int wa=anc_wl[p*N_ANC+tid]; for (int c=0;c<4;++c) af[tid*4+c]=feat4[(p_off+wa)*4+c]; }
    for (int idx=tid;idx<n_rhs*M_RBF;idx+=blockDim.x) W[idx/M_RBF][idx%M_RBF]=weights[(ai*ks+idx/M_RBF)*M_RBF+(idx%M_RBF)];
    __syncthreads();
    int wl = blockIdx.x*blockDim.x + tid; if (wl >= N_hr) return;
    size_t pw = p_off + wl;
    float u0=feat4[pw*4+0], u1=feat4[pw*4+1], u2=feat4[pw*4+2], u3=feat4[pw*4+3], s0=0,s1=0,s2=0,s3=0,s4=0,s5=0;
    for (int k=0;k<N_ANC;++k) {
        float phi = rbf_phi(u0-af[k*4+0], u1-af[k*4+1], u2-af[k*4+2], 0.25f*(u3-af[k*4+3]));
        s0=fmaf(W[0][k],phi,s0);
        if (need_jac) {
            s1=fmaf(W[1][k],phi,s1); s2=fmaf(W[2][k],phi,s2); s3=fmaf(W[3][k],phi,s3);
            if (fit_micro) { s4=fmaf(W[4][k],phi,s4); s5=fmaf(W[5][k],phi,s5); }
        }
    }
    float tr[5]={1,u0,u1,u2,u3};
    #pragma unroll
    for (int j=0;j<5;++j) {
        s0=fmaf(W[0][N_ANC+j],tr[j],s0);
        if (need_jac) {
            s1=fmaf(W[1][N_ANC+j],tr[j],s1); s2=fmaf(W[2][N_ANC+j],tr[j],s2); s3=fmaf(W[3][N_ANC+j],tr[j],s3);
            if (fit_micro) { s4=fmaf(W[4][N_ANC+j],tr[j],s4); s5=fmaf(W[5][N_ANC+j],tr[j],s5); }
        }
    }
    const int stride = need_jac ? (fit_micro ? 7 : 5) : 1;
    FK_hr_compact[(size_t)(ai*stride+0)*N_hr+wl] = r_base[pw]+s0;
    if (need_jac) {
        float dA0 = dr_dA[pw]+s3;
        FK_hr_compact[(size_t)(ai*stride+1)*N_hr+wl] = dr_dz[pw]+s1;
        FK_hr_compact[(size_t)(ai*stride+2)*N_hr+wl] = dr_da[pw]+s2;
        FK_hr_compact[(size_t)(ai*stride+3)*N_hr+wl] = dA0;
        FK_hr_compact[(size_t)(ai*stride+4)*N_hr+wl] = dA0*u3;
        if (fit_micro && dr_dssa && dr_ddz) {
            FK_hr_compact[(size_t)(ai*stride+5)*N_hr+wl] = dr_dssa[pw]+s4;
            FK_hr_compact[(size_t)(ai*stride+6)*N_hr+wl] = dr_ddz[pw]+s5;
        }
    }
}

__global__ void k_scatter_fk_nom(int n_act, int N_nom, int stride, const int* __restrict__ act_list, const float* __restrict__ src, float* __restrict__ dst) {
    int idx = blockIdx.x*blockDim.x + threadIdx.x; if (idx >= n_act*stride*N_nom) return;
    int ai = idx/(stride*N_nom), rem = idx%(stride*N_nom);
    dst[(size_t)act_list[ai]*stride*N_nom + rem] = src[idx];
}

__device__ __forceinline__ float eval_dF_dl(const float* __restrict__ F, const float* __restrict__ wl, int k, int N_nom) {
    if (k == 0) return (F[1] - F[0]) / (wl[1] - wl[0]);
    if (k == N_nom - 1) return (F[N_nom - 1] - F[N_nom - 2]) / (wl[N_nom - 1] - wl[N_nom - 2]);
    return (F[k + 1] - F[k - 1]) / (wl[k + 1] - wl[k - 1]);
}

static constexpr int N_UV = 5;
__constant__ float c_uv_wl[N_UV]        = {354.0f, 367.0f, 374.0f, 380.0f, 388.0f};
// Exact Bodhaine (1999) Rayleigh cross-section ratios vs o2a_static_bundle wl_hr[0]=757.2406 nm
__constant__ float c_uv_ray_ratio[N_UV] = {22.67018f, 19.47940f, 17.99553f, 16.83564f, 15.43194f};
__constant__ float c_uv_ray_beta2[N_UV] = {0.477378f, 0.477605f, 0.477714f, 0.477802f, 0.477911f};

// Per-pixel pure-optical aerosol species classifier (ZERO lat/lon hardcoding!)
// Output aer_sp_out[p]: 0 = coarse mineral dust (spheroid_dust, alpha=0.30, AAE=2.2),
//                       1 = fine biomass/urban smoke (mie_smoke, alpha=1.50, AAE=1.4).
__global__ void k_classify_aer_species(
    int Pn, int N_nom_A, int N_nom_B,
    const float* __restrict__ y_A, const float* __restrict__ se_A,
    const float* __restrict__ y_B, const float* __restrict__ se_B,
    const float* __restrict__ y_uv, const float* __restrict__ se_uv,
    uint8_t* __restrict__ aer_sp_out)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= Pn) return;
    float s758 = 0.0f; int n758 = 0;
    const float *ya = y_A + (size_t)p * N_nom_A, *sa = se_A + (size_t)p * N_nom_A;
    for (int k = 0; k < min(8, N_nom_A); ++k) {
        if (sa[k] < 1e5f && ya[k] > 0.0f) { s758 += ya[k]; ++n758; }
    }
    float R758 = (n758 > 0) ? (s758 / (float)n758) : 0.12f;

    float R685 = -1.0f;
    if (y_B && se_B && N_nom_B > 0) {
        float s685 = 0.0f; int n685 = 0;
        const float *yb = y_B + (size_t)p * N_nom_B, *sb = se_B + (size_t)p * N_nom_B;
        for (int k = 0; k < min(8, N_nom_B); ++k) {
            if (sb[k] < 1e5f && yb[k] > 0.0f) { s685 += yb[k]; ++n685; }
        }
        if (n685 > 0) R685 = s685 / (float)n685;
    }

    float R354 = -1.0f, R388 = -1.0f;
    if (y_uv && se_uv) {
        const float *yu = y_uv + (size_t)p * N_UV, *su = se_uv + (size_t)p * N_UV;
        if (su[0] < 1e5f && yu[0] > 0.01f && su[4] < 1e5f && yu[4] > 0.01f) {
            R354 = yu[0]; R388 = yu[4];
        }
    }

    bool is_dust = false;
    if (R685 > 0.0f && R388 > 0.0f) {
        float ndvi     = (R758 - R685) / fmaxf(1e-4f, R758 + R685);
        float r685_388 = R685 / fmaxf(1e-4f, R388);
        float r758_685 = R758 / fmaxf(1e-4f, R685);
        float r388_354 = R388 / fmaxf(1e-4f, R354);
        // Mineral desert sand/dust (bright red, low NDVI, strong Red/UV) OR offshore coarse dust over dark ocean (flat NIR/Red + steep UV hematite edge)
        is_dust = (R685 > 0.20f && ndvi < 0.20f && r685_388 > 0.95f) ||
                  (R758 < 0.18f && R685 > 0.085f && r758_685 > 0.88f && r388_354 > 0.815f);
    } else if (R685 > 0.0f) {
        float ndvi = (R758 - R685) / fmaxf(1e-4f, R758 + R685);
        is_dust = (R685 > 0.20f && ndvi < 0.20f);
    } else if (R388 > 0.0f) {
        float r388_354 = R388 / fmaxf(1e-4f, R354);
        float r758_388 = R758 / fmaxf(1e-4f, R388);
        is_dust = (R758 > 0.25f && r758_388 > 1.15f && r388_354 > 0.81f) ||
                  (R758 < 0.18f && R758 > 0.075f && r388_354 > 0.815f);
    } else {
        is_dust = (R758 > 0.26f);
    }
    aer_sp_out[p] = is_dust ? 0u : 1u;
}

#include "dualband_o2ab.cuh"
#include "bilayer_multiband.cuh"

__global__ void k_extract_f_nom_cal(
    int P, int N_nom, int stride,
    const float* __restrict__ FK_nom, const float* __restrict__ state_x,
    const float* __restrict__ wl_nom, const float* __restrict__ r_ring,
    float* __restrict__ F_out,
    const int* __restrict__ gpx_idx = nullptr, const float* __restrict__ nat_wl_row = nullptr, const int* __restrict__ nat_n = nullptr,
    const float* __restrict__ alb_isa_px = nullptr)
{
    int idx = blockIdx.x*blockDim.x + threadIdx.x; if (idx >= P*N_nom) return;
    int p = idx/N_nom, k = idx%N_nom;
    const float* F = FK_nom + (size_t)(p*stride)*N_nom;
    int n_use = N_nom;
    const float* wl_use = wl_nom;
    if (nat_wl_row && gpx_idx) {
        int gx = gpx_idx[p];
        n_use = nat_n[gx];
        wl_use = nat_wl_row + (size_t)gx * N_nom;
        if (k >= n_use) { F_out[idx] = 0.0f; return; }
    }
    float c_rrs = state_x[p*NX+4], dl_nm = state_x[p*NX+5];
    F_out[idx] = F[k] * (1.0f + c_rrs * r_ring[k]) + dl_nm * eval_dF_dl(F, wl_use, k, n_use);
}

__global__ void k_oe_propose_compact(
    int n_act, int N_nom, int fk_stride, const int* __restrict__ act_list,
    const float* __restrict__ y_meas, const float* __restrict__ se_meas, const float* __restrict__ FK_nom,
    const float* __restrict__ wl_nom, const float* __restrict__ r_ring,
    const float* __restrict__ x_cur, const float* __restrict__ x_prior, const float* __restrict__ inv_sa, const float* __restrict__ gamma_arr,
    float* __restrict__ cost_cur_out, float* __restrict__ chi2_cur_out, float* __restrict__ x_trial_out,
    const int* __restrict__ gpx_idx = nullptr, const float* __restrict__ nat_wl_row = nullptr, const int* __restrict__ nat_n = nullptr,
    bool bilayer_mode = false, const float* __restrict__ alb_isa_px = nullptr)
{
    int ai = blockIdx.x; if (ai >= n_act) return;
    int p = act_list[ai], tid = threadIdx.x;
    int n_use = N_nom;
    const float* wl_use = wl_nom;
    if (nat_wl_row && gpx_idx) {
        int gx = gpx_idx[p];
        n_use = nat_n[gx];
        wl_use = nat_wl_row + (size_t)gx * N_nom;
    }
    const float *y=y_meas+(size_t)p*N_nom, *se=se_meas+(size_t)p*N_nom;
    const float *F =FK_nom+(size_t)(p*fk_stride+0)*N_nom;
    const float *K0=FK_nom+(size_t)(p*fk_stride+1)*N_nom, *K1=FK_nom+(size_t)(p*fk_stride+2)*N_nom;
    const float *K2=FK_nom+(size_t)(p*fk_stride+3)*N_nom, *K3=FK_nom+(size_t)(p*fk_stride+4)*N_nom;
    const float *K4=(fk_stride>=7)?(FK_nom+(size_t)(p*fk_stride+5)*N_nom):nullptr;
    const float *K5=(fk_stride>=7)?(FK_nom+(size_t)(p*fk_stride+6)*N_nom):nullptr;
    const float c_rrs = x_cur[p*NX+4], dl_nm = x_cur[p*NX+5];
    // 1 (chi2) + 36 (upper tri 8x8) + 8 (grad) + 1 (n_eff) = 46 floats
    float loc[46]={0};
    for (int k=tid;k<n_use;k+=blockDim.x) {
        if (se[k] > 1e5f) continue;
        float w=1.0f/fmaxf(1e-12f,se[k]);
        float rr = r_ring[k], fac = 1.0f + c_rrs * rr;
        float dF = eval_dF_dl(F, wl_use, k, n_use);
        float Fcal = F[k]*fac + dl_nm*dF;
        float r = y[k] - Fcal;
        float k6 = K4 ? K4[k]*fac : 0.0f;
        float k7 = K5 ? K5[k]*fac : 0.0f;
        float kv[NX] = {K0[k]*fac, K1[k]*fac, K2[k]*fac, K3[k]*fac, F[k]*rr, dF, k6, k7};
        loc[0] += w*r*r;
        loc[45] += 1.0f;
        int id = 1;
        for (int i=0;i<NX;++i) {
            loc[37+i] += w*kv[i]*r;
            for (int j=i;j<NX;++j) loc[id++] += w*kv[i]*kv[j];
        }
    }
    __shared__ float sm[128][46];
    for(int c=0;c<46;++c) sm[tid][c]=loc[c];
    __syncthreads();
    for(int s=64;s>0;s>>=1){ if(tid<s) for(int c=0;c<46;++c) sm[tid][c]+=sm[tid+s][c]; __syncthreads(); }
    if (tid==0) {
        double H[NX][NX], g[NX], chi2=sm[0][0], pc=0, gam=gamma_arr[p];
        float n_eff = fmaxf(1.0f, sm[0][45]);
        int id=1;
        for(int i=0;i<NX;++i){ g[i]=sm[0][37+i]; for(int j=i;j<NX;++j){ H[i][j]=sm[0][id]; H[j][i]=sm[0][id]; ++id; } }
        bool is_ocn = (!bilayer_mode && x_prior[p*NX+2] < 0.040f && inv_sa[2] < 2000.0f);
        for(int i=0;i<NX;++i){
            double dx = x_cur[p*NX+i] - x_prior[p*NX+i];
            double isa = (i == 2 && !bilayer_mode && alb_isa_px) ? (double)alb_isa_px[p] : (double)inv_sa[i];
            if (is_ocn && i == 2 && isa < 2000.0) isa = 1.0 / (0.018 * 0.018);
            pc += isa*dx*dx; g[i] -= isa*dx;
            H[i][i] += isa + gam*fmax(isa, H[i][i]);
        }
        cost_cur_out[p]=(float)(chi2+pc); chi2_cur_out[p]=(float)(chi2/n_eff);
        double dx[NX]={0};
        for(int k=0;k<NX;++k){
            int pr=k; double mx=fabs(H[k][k]);
            for(int r=k+1;r<NX;++r) if(fabs(H[r][k])>mx){ mx=fabs(H[r][k]); pr=r; }
            if(pr!=k){
                for(int c=k;c<NX;++c){ double t=H[k][c]; H[k][c]=H[pr][c]; H[pr][c]=t; }
                double t=g[k]; g[k]=g[pr]; g[pr]=t;
            }
            if(fabs(H[k][k])<1e-30) continue;
            for(int r=k+1;r<NX;++r){
                double f=H[r][k]/H[k][k];
                for(int c=k+1;c<NX;++c) H[r][c]-=f*H[k][c];
                g[r]-=f*g[k];
            }
        }
        for(int k=NX-1;k>=0;--k){
            double s=g[k]; for(int c=k+1;c<NX;++c) s-=H[k][c]*dx[c];
            dx[k]=(fabs(H[k][k])>1e-30)?(s/H[k][k]):0.0;
        }
        dx[0]=fmax(-2.5, fmin(2.5, dx[0]));
        dx[1]=fmax(-1.2, fmin(1.2, dx[1]));
        dx[2]=fmax(-0.2, fmin(0.2, dx[2]));
        dx[3]=fmax(-0.1, fmin(0.1, dx[3]));
        dx[4]=fmax(-0.6, fmin(0.6, dx[4]));
        dx[5]=fmax(-0.015, fmin(0.015, dx[5]));
        if (bilayer_mode) {
            dx[6]=fmax(-2.0, fmin(2.0, dx[6]));
            dx[7]=fmax(-1.0, fmin(1.0, dx[7]));
            float zc_new = fminf(7.5f, fmaxf(0.25f, x_cur[p*NX+6]+(float)dx[6]));
            float za_new = fminf(12.5f, fmaxf(zc_new + 0.55f, x_cur[p*NX+0]+(float)dx[0]));
            x_trial_out[p*NX+0]=za_new;
            x_trial_out[p*NX+1]=fminf(2.2f,  fmaxf(-3.2f,  x_cur[p*NX+1]+(float)dx[1]));
            x_trial_out[p*NX+2]=fminf(0.95f, fmaxf(0.003f, x_cur[p*NX+2]+(float)dx[2]));
            x_trial_out[p*NX+3]=fminf(0.25f, fmaxf(-0.25f, x_cur[p*NX+3]+(float)dx[3]));
            x_trial_out[p*NX+4]=fminf(2.5f,  fmaxf(-0.5f,  x_cur[p*NX+4]+(float)dx[4]));
            x_trial_out[p*NX+5]=fminf(0.03f, fmaxf(-0.03f, x_cur[p*NX+5]+(float)dx[5]));
            x_trial_out[p*NX+6]=zc_new;
            x_trial_out[p*NX+7]=fminf(4.1f,  fmaxf(0.0f,   x_cur[p*NX+7]+(float)dx[7]));
        } else {
            dx[6]=fmax(-0.04, fmin(0.04, dx[6]));
            dx[7]=fmax(-0.35, fmin(0.35, dx[7]));
            x_trial_out[p*NX+0]=fminf(12.5f, fmaxf(0.10f,  x_cur[p*NX+0]+(float)dx[0]));
            x_trial_out[p*NX+1]=fminf(2.4f,  fmaxf(-3.2f,  x_cur[p*NX+1]+(float)dx[1]));
            x_trial_out[p*NX+2]=fminf(0.95f, fmaxf(0.003f, x_cur[p*NX+2]+(float)dx[2]));
            x_trial_out[p*NX+3]=fminf(0.25f, fmaxf(-0.25f, x_cur[p*NX+3]+(float)dx[3]));
            x_trial_out[p*NX+4]=fminf(2.5f,  fmaxf(-0.5f,  x_cur[p*NX+4]+(float)dx[4]));
            x_trial_out[p*NX+5]=fminf(0.03f, fmaxf(-0.03f, x_cur[p*NX+5]+(float)dx[5]));
            x_trial_out[p*NX+6]=fminf(0.995f,fmaxf(0.72f,  x_cur[p*NX+6]+(float)dx[6]));
            x_trial_out[p*NX+7]=fminf(2.00f, fmaxf(0.25f,  x_cur[p*NX+7]+(float)dx[7]));
        }
    }
}

__global__ void k_oe_accept_compact(
    int n_act, int N_nom, int fk_stride, int trial_stride, const int* __restrict__ act_list, uint8_t* __restrict__ active_flags,
    const float* __restrict__ y_meas, const float* __restrict__ se_meas,
    const float* __restrict__ wl_nom, const float* __restrict__ r_ring,
    float* __restrict__ FK_nom_cur, const float* __restrict__ FK_nom_trial_compact,
    float* __restrict__ x_cur, const float* __restrict__ x_trial,
    const float* __restrict__ x_prior, const float* __restrict__ inv_sa,
    const float* __restrict__ cost_cur, float* __restrict__ chi2_out, float* __restrict__ gamma_arr, int* __restrict__ iter_cnt,
    const int* __restrict__ gpx_idx = nullptr, const float* __restrict__ nat_wl_row = nullptr, const int* __restrict__ nat_n = nullptr,
    bool bilayer_mode = false, const float* __restrict__ alb_isa_px = nullptr)
{
    int ai = blockIdx.x; if (ai >= n_act) return;
    int p = act_list[ai], tid = threadIdx.x;
    int n_use = N_nom;
    const float* wl_use = wl_nom;
    if (nat_wl_row && gpx_idx) {
        int gx = gpx_idx[p];
        n_use = nat_n[gx];
        wl_use = nat_wl_row + (size_t)gx * N_nom;
    }
    const float *y=y_meas+(size_t)p*N_nom, *se=se_meas+(size_t)p*N_nom, *Ft=FK_nom_trial_compact+(size_t)(ai*trial_stride)*N_nom;
    const float c_rrs = x_trial[p*NX+4], dl_nm = x_trial[p*NX+5];
    float loc=0, loc_n=0;
    for(int k=tid;k<n_use;k+=blockDim.x){
        if (se[k] > 1e5f) continue;
        float Fcal = Ft[k]*(1.0f + c_rrs*r_ring[k]) + dl_nm*eval_dF_dl(Ft, wl_use, k, n_use);
        float r=y[k]-Fcal; loc+=r*r/fmaxf(1e-12f,se[k]); loc_n += 1.0f;
    }
    __shared__ float sm[128], sm_n[128]; __shared__ bool accepted; sm[tid]=loc; sm_n[tid]=loc_n; __syncthreads();
    for(int s=64;s>0;s>>=1){if(tid<s){ sm[tid]+=sm[tid+s]; sm_n[tid]+=sm_n[tid+s]; } __syncthreads();}
    if (tid==0) {
        double c2=sm[0], pt=0;
        float n_eff = fmaxf(1.0f, sm_n[0]);
        bool is_ocn = (!bilayer_mode && x_prior[p*NX+2] < 0.040f && inv_sa[2] < 2000.0f);
        for(int i=0;i<NX;++i){
            double isa = (i == 2 && !bilayer_mode && alb_isa_px) ? (double)alb_isa_px[p] : (double)inv_sa[i];
            if (is_ocn && i == 2 && isa < 2000.0) isa = 1.0 / (0.018 * 0.018);
            double dx=x_trial[p*NX+i]-x_prior[p*NX+i]; pt+=isa*dx*dx;
        }
        float ct=(float)(c2+pt); iter_cnt[p]+=1; accepted=(ct<cost_cur[p]);
        if (accepted) {
            float dz=fabsf(x_trial[p*NX+0]-x_cur[p*NX+0]), da=fabsf(x_trial[p*NX+1]-x_cur[p*NX+1]), d0=fabsf(x_trial[p*NX+2]-x_cur[p*NX+2]);
            float dssa=fabsf(x_trial[p*NX+6]-x_cur[p*NX+6]), ddz=fabsf(x_trial[p*NX+7]-x_cur[p*NX+7]);
            for(int i=0;i<NX;++i) x_cur[p*NX+i]=x_trial[p*NX+i];
            chi2_out[p]=(float)(c2/n_eff); gamma_arr[p]=fmaxf(1e-3f,gamma_arr[p]*0.25f);
            if ((!bilayer_mode && dz<0.05f && da<0.03f && d0<3e-3f && dssa<4e-3f && ddz<0.04f) ||
                ( bilayer_mode && dz<0.05f && da<0.04f && dssa<0.05f && ddz<0.04f)) active_flags[p]=0;
        } else { gamma_arr[p]=fminf(1e4f,gamma_arr[p]*6.0f); if (gamma_arr[p]>=2e2f) active_flags[p]=0; }
    }
    __syncthreads();
    if (accepted) {
        size_t db=(size_t)p*fk_stride*N_nom, sb=(size_t)ai*trial_stride*N_nom;
        for(int k=tid;k<trial_stride*N_nom;k+=blockDim.x) FK_nom_cur[db+k]=FK_nom_trial_compact[sb+k];
    }
}

__global__ void k_compact_active(int P, const uint8_t* __restrict__ flags, int* __restrict__ act_list, int* __restrict__ n_act_out) {
    if (threadIdx.x==0 && blockIdx.x==0) { int c=0; for(int p=0;p<P;++p) if(flags[p]) act_list[c++]=p; *n_act_out=c; }
}

// Compute exact Rodgers OE posterior covariance S_x = (K^T S_eps^-1 K + S_a^-1)^-1,
// Averaging Kernel diagonals A_ii = 1 - S_x[i,i]*S_a^-1[i], and DFS = tr(A) for every pixel!
__global__ void k_oe_posterior_diagnostics(
    int Pn, int N_nom, int fk_stride,
    const float* __restrict__ se_meas, const float* __restrict__ FK_nom,
    const float* __restrict__ wl_nom, const float* __restrict__ r_ring,
    const float* __restrict__ x_cur, const float* __restrict__ inv_sa,
    float* __restrict__ diag_out,   // [Pn * 7]: sig_alh, sig_aod, sig_A0, sig_A1, ak_alh, ak_aod, dfs
    float* __restrict__ cov4x4_out, // [Pn * 16]: upper-left 4x4 posterior covariance
    const int* __restrict__ gpx_idx = nullptr, const float* __restrict__ nat_wl_row = nullptr, const int* __restrict__ nat_n = nullptr,
    const float* __restrict__ alb_isa_px = nullptr)
{
    int p = blockIdx.x; if (p >= Pn) return;
    int tid = threadIdx.x;
    int n_use = N_nom;
    const float* wl_use = wl_nom;
    if (nat_wl_row && gpx_idx) {
        int gx = gpx_idx[p];
        n_use = nat_n[gx];
        wl_use = nat_wl_row + (size_t)gx * N_nom;
    }
    const float *se = se_meas + (size_t)p * N_nom;
    const float *F  = FK_nom + (size_t)(p*fk_stride+0)*N_nom;
    const float *K0 = FK_nom + (size_t)(p*fk_stride+1)*N_nom, *K1 = FK_nom + (size_t)(p*fk_stride+2)*N_nom;
    const float *K2 = FK_nom + (size_t)(p*fk_stride+3)*N_nom, *K3 = FK_nom + (size_t)(p*fk_stride+4)*N_nom;
    const float *K4 = (fk_stride >= 7) ? (FK_nom + (size_t)(p*fk_stride+5)*N_nom) : nullptr;
    const float *K5 = (fk_stride >= 7) ? (FK_nom + (size_t)(p*fk_stride+6)*N_nom) : nullptr;
    const float c_rrs = x_cur[p*NX+4];

    float loc[36] = {0}; // upper triangle of 8x8 K^T S_eps^-1 K
    for (int k = tid; k < n_use; k += blockDim.x) {
        if (se[k] > 1e5f) continue;
        float w = 1.0f / fmaxf(1e-12f, se[k]);
        float rr = r_ring[k], fac = 1.0f + c_rrs * rr;
        float dF = eval_dF_dl(F, wl_use, k, n_use);
        float k6 = K4 ? K4[k]*fac : 0.0f;
        float k7 = K5 ? K5[k]*fac : 0.0f;
        float kv[NX] = {K0[k]*fac, K1[k]*fac, K2[k]*fac, K3[k]*fac, F[k]*rr, dF, k6, k7};
        int id = 0;
        for (int i = 0; i < NX; ++i)
            for (int j = i; j < NX; ++j)
                loc[id++] += w * kv[i] * kv[j];
    }
    __shared__ float sm[128][36];
    for (int c = 0; c < 36; ++c) sm[tid][c] = loc[c];
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) for (int c = 0; c < 36; ++c) sm[tid][c] += sm[tid + s][c];
        __syncthreads();
    }
    if (tid == 0) {
        double A[NX][NX], Inv[NX][NX];
        int id = 0;
        for (int i = 0; i < NX; ++i) {
            for (int j = i; j < NX; ++j) {
                A[i][j] = sm[0][id]; A[j][i] = sm[0][id]; ++id;
            }
            for (int j = 0; j < NX; ++j) Inv[i][j] = (i == j) ? 1.0 : 0.0;
            A[i][i] += (i == 2 && alb_isa_px) ? (double)alb_isa_px[p] : (double)inv_sa[i];
        }
        // Full Gauss-Jordan inversion of 8x8 posterior precision matrix H = K^T S_e^-1 K + S_a^-1
        for (int k = 0; k < NX; ++k) {
            int pr = k; double mx = fabs(A[k][k]);
            for (int r = k + 1; r < NX; ++r) if (fabs(A[r][k]) > mx) { mx = fabs(A[r][k]); pr = r; }
            if (pr != k) {
                for (int c = 0; c < NX; ++c) {
                    double t = A[k][c]; A[k][c] = A[pr][c]; A[pr][c] = t;
                    t = Inv[k][c]; Inv[k][c] = Inv[pr][c]; Inv[pr][c] = t;
                }
            }
            double piv = A[k][k];
            if (fabs(piv) < 1e-30) continue;
            double ip = 1.0 / piv;
            for (int c = 0; c < NX; ++c) { A[k][c] *= ip; Inv[k][c] *= ip; }
            for (int r = 0; r < NX; ++r) {
                if (r == k) continue;
                double f = A[r][k];
                for (int c = 0; c < NX; ++c) { A[r][c] -= f * A[k][c]; Inv[r][c] -= f * Inv[k][c]; }
            }
        }
        float aod = expf(x_cur[p*NX+1]);
        float s0 = (float)sqrt(fmax(0.0, Inv[0][0]));
        float s1 = aod * (float)sqrt(fmax(0.0, Inv[1][1]));
        float s2 = (float)sqrt(fmax(0.0, Inv[2][2]));
        float s3 = (float)sqrt(fmax(0.0, Inv[3][3]));
        float ak0 = (float)fmax(0.0, fmin(1.0, 1.0 - Inv[0][0] * (double)inv_sa[0]));
        float ak1 = (float)fmax(0.0, fmin(1.0, 1.0 - Inv[1][1] * (double)inv_sa[1]));
        float dfs = 0.0f;
        for (int i = 0; i < 4; ++i) dfs += (float)fmax(0.0, fmin(1.0, 1.0 - Inv[i][i] * (double)inv_sa[i]));
        if (fk_stride >= 7) {
            if (inv_sa[6] < 1e9f) dfs += (float)fmax(0.0, fmin(1.0, 1.0 - Inv[6][6] * (double)inv_sa[6]));
            if (inv_sa[7] < 1e9f) dfs += (float)fmax(0.0, fmin(1.0, 1.0 - Inv[7][7] * (double)inv_sa[7]));
        }

        diag_out[p*7+0] = s0;  diag_out[p*7+1] = s1;  diag_out[p*7+2] = s2; diag_out[p*7+3] = s3;
        diag_out[p*7+4] = ak0; diag_out[p*7+5] = ak1; diag_out[p*7+6] = dfs;
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                cov4x4_out[p*16 + i*4 + j] = (float)Inv[i][j];
    }
}

// ============================================================================
// Swath Binary File Header (Version 2, float32 streaming!)
//   Header (80 bytes):
//     uint32 magic ("SWAT"), version (2), P_total, n_lay (37), n_sub (148),
//            N_hr, N_nom, nc_p, nc_T, K_lut
//     float  lnP_min, lnP_max, lnT_min, lnT_max, inv_sa[6]
//   Static spectral payload (read ONCE):
//     float wl_hr[N_hr], wl_nom[N_nom], ray_sig[N_hr], ray_b2[N_hr],
//           cia_a0_s[N_hr], cia_a1_s[N_hr], cia_a2_s[N_hr] (pre-scaled by 1e40!),
//           C_lut[K_lut * N_hr], W_isrf[N_hr * N_nom], r_ring[N_nom]
//   Per-pixel streaming records (P_total records, read in tiles of P_TILE!):
//     Each pixel record is packed contiguously (float32):
//       float sza, vza, raa
//       float x_init[6]   (z_mid_agl_km, ln_aod, A0, A1, c_rrs, dl_nm)
//       float x_prior[6]  (z_mid_agl_km, ln_aod, A0, A1, c_rrs, dl_nm)
//       float sub_p[148], sub_T[148], sub_dz[148], sub_na[148]
//       float z_lev[38]
//       float y_meas[N_nom], se_meas[N_nom]
// ============================================================================
struct SwathHeader {
    uint32_t magic, version, P_total, n_lay, n_sub, N_hr, N_nom, nc_p, nc_T, K_lut;
    float lnP_min, lnP_max, lnT_min, lnT_max;
    float inv_sa[NX_SWATH];
};

struct SwathOutHeader {
    uint32_t magic, version, P_total, N_nom, has_spectra, mode_id;
    float elapsed_sec, throughput_px_s;
};

template<int NG, int M_MODES, int M_SUM, int M_JAC, int N_ANC, bool DO_DELTAM, bool USE_VEC3 = false>
void run_swath_engine(
    FILE* fin, FILE* fout, const SwathHeader& hdr,
    bool do_retrieve, int max_iter, int P_TILE, bool write_spectra,
    float thresh_low, float thresh_high, uint32_t mode_id, const char* mode_name)
{
    constexpr int N = NG + 2, N2 = N * N, N_HIGH = M_SUM - 3, M_RBF = N_ANC + NP_TREND;
    constexpr int DMAX = 3 * N, D2MAX = DMAX * DMAX;
    constexpr int BLK_RT  = (NG <= 6) ? 64 : ((NG == 8) ? 128 : 144);
    constexpr int BLK_SOS = (NG <= 6) ? 64 : 128;
    if constexpr (USE_VEC3) { if (P_TILE > 64) P_TILE = 64; }
    const uint32_t P_total = hdr.P_total;
    const int N_hr = (int)hdr.N_hr, N_nom = (int)hdr.N_nom, K_lut = (int)hdr.K_lut;

    // 1. Read static spectral tables ONCE
    auto read_vec = [&](size_t n) {
        std::vector<float> v(n);
        if (fread(v.data(), sizeof(float), n, fin) != n) { fprintf(stderr, "EOF reading static tables\n"); exit(1); }
        return v;
    };
    auto wl_hr = read_vec(N_hr), wl_nom = read_vec(N_nom);
    auto ray_sig = read_vec(N_hr), ray_b2 = read_vec(N_hr);
    auto cia_a0 = read_vec(N_hr), cia_a1 = read_vec(N_hr), cia_a2 = read_vec(N_hr);
    auto C_lut  = read_vec((size_t)K_lut * N_hr);
    auto W_isrf = read_vec((size_t)N_hr * N_nom);
    auto r_ring = read_vec(N_nom);

    cublasHandle_t cublas; CUBLAS_CHECK(cublasCreate(&cublas));
    auto up = [](const std::vector<float>& v){float* d;CUDA_CHECK(cudaMalloc(&d,v.size()*4));CUDA_CHECK(cudaMemcpy(d,v.data(),v.size()*4,cudaMemcpyHostToDevice));return d;};
    auto al = [](auto** p, size_t n){CUDA_CHECK(cudaMalloc(p,n*sizeof(**p)));};

    float *d_Clut=up(C_lut),*d_Wisrf=up(W_isrf),*d_wlhr=up(wl_hr),*d_wlnom=up(wl_nom),*d_rring=up(r_ring);
    float *d_rsig=up(ray_sig),*d_rb2=up(ray_b2),*d_ca0=up(cia_a0),*d_ca1=up(cia_a1),*d_ca2=up(cia_a2);

    // 2. Allocate flat tile VRAM (~550 MB regardless of P_total!)
    float *d_sza,*d_vza,*d_raa,*d_sp,*d_sT,*d_sdz,*d_sna,*d_zl,*d_y,*d_se,*d_xc,*d_xt,*d_xp,*d_isa,*d_cc,*d_chi2,*d_gam;
    uint8_t *d_af,*d_dmus; int *d_ic,*d_al,*d_na,*d_awl,*d_ab;
    float *d_B,*d_sig,*d_tgas,*d_tray,*d_strat2s,*d_f4,*d_tgcol,*d_chap,*d_u,*d_dp,*d_dm,*d_pb,*d_mb;
    float *d_rb,*d_drz,*d_dra,*d_drA,*d_ta,*d_sa,*d_afa,*d_wa,*d_dwz,*d_alba,*d_tmsa,*d_dtz,*d_dta;
    float *d_dwddz = nullptr, *d_drssa = nullptr, *d_drddz = nullptr, *d_dtssa = nullptr, *d_dtdz = nullptr;
    float *d_dRssa = nullptr, *d_dTssa = nullptr;
    float *d_cfa = nullptr, *d_wc = nullptr, *d_dwcz = nullptr, *d_Midc = nullptr, *d_MidE = nullptr;
    int   *d_bl_bounds = nullptr, *d_bl_act = nullptr;
    // Dual-Band O2-B (687 nm) device buffers
    float *d_Clut_B=nullptr, *d_Wisrf_B=nullptr, *d_wlhr_B=nullptr, *d_wlnom_B=nullptr, *d_solnom_B=nullptr;
    float *d_rsig_B=nullptr, *d_rb2_B=nullptr, *d_ca0_B=nullptr, *d_ca1_B=nullptr, *d_ca2_B=nullptr;
    float *d_wlwin_B=nullptr, *d_rawrad_B=nullptr, *d_rawndb_B=nullptr;
    uint8_t *d_rawql_B=nullptr;
    float *d_sig_B=nullptr, *d_tgas_B=nullptr, *d_tray_B=nullptr, *d_strat2s_B=nullptr, *d_f4_B=nullptr, *d_tgcol_B=nullptr;
    int   *d_awl_B=nullptr;
    float *d_Botc_B=nullptr, *d_BotE_B=nullptr, *d_Topc_B=nullptr, *d_TopE_B=nullptr;
    float *d_rb_B=nullptr, *d_drz_B=nullptr, *d_dra_B=nullptr, *d_drA_B=nullptr;
    float *d_FKhr_B=nullptr, *d_FKnom_B=nullptr, *d_FKtr_B=nullptr, *d_y_B=nullptr, *d_se_B=nullptr, *d_xb5=nullptr, *d_opalh=nullptr;
    float *d_Fv_anc=nullptr, *d_Fv_hr=nullptr, *d_Ksif_A=nullptr, *d_Ksif_A_tr=nullptr, *d_Ksif_B=nullptr, *d_Ksif_B_tr=nullptr, *d_sif_c=nullptr, *d_sif_t=nullptr;
    float *d_irB_solhr=nullptr, *d_irB_nat_wl=nullptr, *d_irB_nat_sol=nullptr, *d_irB_peak=nullptr, *d_irB_cwltc=nullptr;
    int   *d_irB_nat_c0=nullptr, *d_irB_nat_n=nullptr, *d_irB_wlo=nullptr, *d_irB_whi=nullptr, *d_irB_cwlic=nullptr;
    uint16_t *d_irB_u16=nullptr;
    float *d_Botc,*d_BotE,*d_Topc,*d_TopE,*d_Raer,*d_Taer,*d_dRaer,*d_dTaer,*d_drA_a,*d_Ra,*d_Ka,*d_rw,*d_FKhr,*d_FKnom,*d_FKtr,*d_Fonly;
    float *d_gsf = nullptr;
    df64 *d_rm,*d_drzm,*d_dram;
    df64 *d_drssam = nullptr, *d_drdzm2 = nullptr;

    al(&d_sza,P_TILE); al(&d_vza,P_TILE); al(&d_raa,P_TILE);
    al(&d_sp,(size_t)P_TILE*N_SUB); al(&d_sT,(size_t)P_TILE*N_SUB); al(&d_sdz,(size_t)P_TILE*N_SUB); al(&d_sna,(size_t)P_TILE*N_SUB);
    al(&d_zl,(size_t)P_TILE*(N_LAY+1)); al(&d_y,(size_t)P_TILE*N_nom); al(&d_se,(size_t)P_TILE*N_nom);
    al(&d_xc,P_TILE*NX); al(&d_xt,P_TILE*NX); al(&d_xp,P_TILE*NX); al(&d_isa,NX);
    al(&d_cc,P_TILE); al(&d_chi2,P_TILE); al(&d_gam,P_TILE); al(&d_af,P_TILE); al(&d_ic,P_TILE);
    al(&d_al,P_TILE); al(&d_na,1); al(&d_awl,P_TILE*N_ANC); al(&d_ab,P_TILE*2);
    al(&d_B,(size_t)P_TILE*N_SUB*K_lut); al(&d_sig,(size_t)P_TILE*N_SUB*N_hr);
    al(&d_tgas,(size_t)P_TILE*N_hr*N_LAY); al(&d_tray,(size_t)P_TILE*N_hr*N_LAY);
    al(&d_strat2s,(size_t)P_TILE*9*N_hr);
    al(&d_f4,(size_t)P_TILE*N_hr*4); al(&d_tgcol,(size_t)P_TILE*N_hr); al(&d_chap,P_TILE*N_LAY);
    al(&d_u,P_TILE*N); al(&d_dp,P_TILE*N2); al(&d_dm,P_TILE*N2); al(&d_dmus,P_TILE*N2);
    al(&d_pb,(size_t)P_TILE*M_MODES*M_MODES*N); al(&d_mb,(size_t)P_TILE*M_MODES*M_MODES*N);
    al(&d_rb,(size_t)P_TILE*N_hr); al(&d_drz,(size_t)P_TILE*N_hr); al(&d_dra,(size_t)P_TILE*N_hr); al(&d_drA,(size_t)P_TILE*N_hr);
    al(&d_ta,(size_t)P_TILE*N_ANC*N_LAY); al(&d_sa,(size_t)P_TILE*N_ANC*N_LAY); al(&d_afa,(size_t)P_TILE*N_ANC*N_LAY);
    al(&d_wa,P_TILE*N_LAY); al(&d_dwz,P_TILE*N_LAY); al(&d_alba,P_TILE*N_ANC);
    al(&d_tmsa,P_TILE*N_ANC); al(&d_dtz,P_TILE*N_ANC); al(&d_dta,P_TILE*N_ANC);
    if constexpr (USE_VEC3) {
        al(&d_gsf,   (size_t)P_TILE*3*6*M_MODES*N);
        al(&d_Botc,  (size_t)P_TILE*N_ANC*3*K_TROPO*4*D2MAX); al(&d_BotE,  (size_t)P_TILE*N_ANC*3*K_TROPO*DMAX);
        al(&d_Topc,  (size_t)P_TILE*N_ANC*3*K_TROPO*4*D2MAX); al(&d_TopE,  (size_t)P_TILE*N_ANC*3*K_TROPO*DMAX);
        al(&d_Raer,  (size_t)P_TILE*N_ANC*3*MAX_AER_L_V3*D2MAX); al(&d_Taer,  (size_t)P_TILE*N_ANC*3*MAX_AER_L_V3*D2MAX);
        al(&d_dRaer, (size_t)P_TILE*N_ANC*3*MAX_AER_L_V3*D2MAX); al(&d_dTaer, (size_t)P_TILE*N_ANC*3*MAX_AER_L_V3*D2MAX);
    } else {
        al(&d_Botc,(size_t)P_TILE*N_ANC*3*K_TROPO*4*N2); al(&d_BotE,(size_t)P_TILE*N_ANC*3*K_TROPO*N);
        al(&d_Topc,(size_t)P_TILE*N_ANC*3*K_TROPO*4*N2); al(&d_TopE,(size_t)P_TILE*N_ANC*3*K_TROPO*N);
        al(&d_Raer,(size_t)P_TILE*N_ANC*3*MAX_AER_L*N2); al(&d_Taer,(size_t)P_TILE*N_ANC*3*MAX_AER_L*N2);
        al(&d_dRaer,(size_t)P_TILE*N_ANC*3*MAX_AER_L*N2); al(&d_dTaer,(size_t)P_TILE*N_ANC*3*MAX_AER_L*N2);
    }
    al(&d_rm,(size_t)P_TILE*N_ANC*M_MODES); al(&d_drzm,(size_t)P_TILE*N_ANC*M_MODES); al(&d_dram,(size_t)P_TILE*N_ANC*M_MODES);
    al(&d_drA_a,P_TILE*N_ANC); al(&d_Ra,P_TILE*N_ANC); al(&d_Ka,P_TILE*4*N_ANC);
    al(&d_rw,P_TILE*4*M_RBF); al(&d_FKhr,(size_t)P_TILE*5*N_hr);
    al(&d_FKnom,(size_t)P_TILE*5*N_nom); al(&d_FKtr,(size_t)P_TILE*5*N_nom); al(&d_Fonly,(size_t)P_TILE*N_nom);

    float h_isa_sw[NX] = {
        hdr.inv_sa[0], hdr.inv_sa[1], hdr.inv_sa[2], hdr.inv_sa[3], hdr.inv_sa[4], hdr.inv_sa[5],
        1.0e12f, 1.0e12f
    };
    CUDA_CHECK(cudaMemcpy(d_isa, h_isa_sw, NX*sizeof(float), cudaMemcpyHostToDevice));

    // Pinned host staging buffers for fast H2D/D2H tile transfers
    float *h_sza,*h_vza,*h_raa,*h_sp,*h_sT,*h_sdz,*h_sna,*h_zl,*h_y,*h_se,*h_xi,*h_xp,*h_xo,*h_chi2,*h_Fout;
    int *h_ic;
    auto pal = [](auto** p, size_t n){ CUDA_CHECK(cudaMallocHost(p, n*sizeof(**p))); };
    pal(&h_sza,P_TILE); pal(&h_vza,P_TILE); pal(&h_raa,P_TILE);
    pal(&h_sp,(size_t)P_TILE*N_SUB); pal(&h_sT,(size_t)P_TILE*N_SUB); pal(&h_sdz,(size_t)P_TILE*N_SUB); pal(&h_sna,(size_t)P_TILE*N_SUB);
    pal(&h_zl,(size_t)P_TILE*(N_LAY+1)); pal(&h_y,(size_t)P_TILE*N_nom); pal(&h_se,(size_t)P_TILE*N_nom);
    pal(&h_xi,P_TILE*NX); pal(&h_xp,P_TILE*NX); pal(&h_xo,P_TILE*NX); pal(&h_chi2,P_TILE); pal(&h_ic,P_TILE);
    pal(&h_Fout,(size_t)P_TILE*N_nom);

    const size_t pix_floats = 3 + NX_SWATH + NX_SWATH + 4*N_SUB + (N_LAY + 1) + 2*N_nom;
    std::vector<float> rec_buf(P_TILE * pix_floats);

    // Reserve output header (v2: 8 state floats [z_mid_agl, aod, A0, A1, c_rrs, dl_nm, chi2_dof, n_iter])
    SwathOutHeader ohdr{SWATH_OUT_MAGIC, 2, P_total, (uint32_t)N_nom, write_spectra ? 1u : 0u, mode_id, 0.0f, 0.0f};
    fwrite(&ohdr, sizeof(SwathOutHeader), 1, fout);
    fwrite(wl_nom.data(), sizeof(float), N_nom, fout);

    const float one = 1.0f, zero = 0.0f;
    auto precompute_tile = [&](int Pn) {
        k_precompute_chapman_and_geom<NG><<<Pn, BLK_RT>>>(Pn, d_sza, d_vza, d_zl, d_u, d_dp, d_dm, d_dmus, d_chap);
        k_build_plm<NG, M_MODES><<<Pn*M_MODES, N>>>(Pn, d_u, d_pb, d_mb);
        k_legendre_basis<<<(Pn*N_SUB+255)/256, 256>>>(Pn*N_SUB, (int)hdr.nc_T, (int)hdr.nc_p, hdr.lnP_min, hdr.lnP_max, hdr.lnT_min, hdr.lnT_max, d_sp, d_sT, d_B);
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N_hr, Pn*N_SUB, K_lut, &one, d_Clut, N_hr, d_B, K_lut, &zero, d_sig, N_hr));
        k_precompute_static_layer_gas<<<((size_t)Pn*N_hr+255)/256, 256>>>(
            Pn, N_hr, d_sig, d_sT, d_sdz, d_sna, d_zl, d_chap, d_rsig, d_rb2, d_ca0, d_ca1, d_ca2, d_wlhr, d_sza, d_vza, d_raa,
            d_tgas, d_tray, d_strat2s, d_f4, d_tgcol);
        k_select_anchors_fps<N_ANC><<<Pn, 256, N_hr*4>>>(Pn, N_hr, d_f4, d_tgcol, d_awl);
        if constexpr (USE_VEC3) {
            k_build_gsf_vec3<NG, M_MODES><<<Pn*3, N>>>(Pn, d_u, d_gsf);
            k_precompute_rayleigh_composites_vec3<NG, M_MODES, N_ANC, DO_DELTAM><<<Pn*N_ANC*3, 128>>>(
                Pn, N_hr, d_awl, d_tgas, d_tray, d_rb2, d_chap, d_u, d_dp, d_dm, d_dmus, d_gsf,
                d_Botc, d_BotE, d_Topc, d_TopE);
        } else {
            k_precompute_rayleigh_composites<NG, M_MODES, N_ANC, DO_DELTAM><<<Pn*N_ANC*3, BLK_RT>>>(
                Pn, N_hr, d_awl, d_tgas, d_tray, d_rb2, d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb,
                d_Botc, d_BotE, d_Topc, d_TopE);
        }
    };

    auto eval_compact = [&](int n_act, bool need_jac, const float* d_xin, float* d_out_compact) {
        k_all_wl_base_hyper<<<((size_t)n_act*N_hr+255)/256, 256>>>(
            n_act, N_hr, need_jac, false, d_al, d_xin, d_tgas, d_tray, d_strat2s, d_zl, d_chap, d_rb2, d_wlhr, d_sza, d_vza, d_raa, d_rb, d_drz, d_dra, d_drA);
        k_assemble_anchor_hyper<M_MODES, N_ANC, DO_DELTAM><<<(n_act*N_ANC+127)/128, 128>>>(
            n_act, N_hr, need_jac, false, d_al, d_awl, d_xin, d_tgas, d_tray, d_zl, d_chap, d_rb2, d_wlhr, d_sza, d_vza, d_raa,
            d_ta, d_sa, d_afa, d_wa, d_dwz, nullptr, d_ab, d_alba, d_tmsa, d_dtz, d_dta);
        if constexpr (USE_VEC3) {
            k_doubling_low_aer_vec3<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3*MAX_AER_L_V3, 128>>>(
                n_act, N_hr, need_jac, thresh_low, d_al, d_awl, d_ab, d_xin, d_wa, d_tgas, d_tray, d_rb2, d_u, d_dp, d_dm, d_dmus, d_gsf,
                d_Raer, d_Taer, d_dRaer, d_dTaer);
            k_sos_low_vec3_adjoint<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3, 128>>>(
                n_act, need_jac, d_al, d_ab, d_xin, d_wa, d_dwz, d_ta, d_alba, d_chap, d_u,
                d_Botc, d_BotE, d_Topc, d_TopE, d_Raer, d_Taer, d_dRaer, d_dTaer,
                d_rm, d_drA_a, d_drzm, d_dram);
        } else {
            k_doubling_low_aer_hyper<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3*MAX_AER_L, BLK_RT>>>(
                n_act, N_hr, need_jac, false, thresh_low, d_al, d_awl, d_ab, d_xin, d_wa, d_tgas, d_tray, d_rb2, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb,
                d_Raer, d_Taer, d_dRaer, d_dTaer);
            k_sos_low_hyper_adjoint<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3, BLK_SOS>>>(
                n_act, need_jac, false, d_al, d_ab, d_xin, d_wa, d_dwz, nullptr, d_ta, d_alba, d_chap, d_u,
                d_Botc, d_BotE, d_Topc, d_TopE, d_Raer, d_Taer, d_dRaer, d_dTaer,
                d_rm, d_drA_a, d_drzm, d_dram);
        }
        k_rt_high_hyper_adjoint<NG, M_MODES, M_SUM, M_JAC, N_ANC, DO_DELTAM><<<n_act*N_ANC*N_HIGH, BLK_RT>>>(
            n_act, N_hr, need_jac, false, thresh_high, d_al, d_awl, d_ab, d_xin, d_wa, d_dwz, nullptr, d_ta, d_sa, d_afa, d_tgas, d_tray, d_rb2,
            d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_rm, d_drzm, d_dram);
        k_fourier_sum_hyper<M_MODES, M_SUM, M_JAC, N_ANC><<<(n_act*N_ANC+255)/256, 256>>>(
            n_act, need_jac, false, d_al, d_awl, d_wlhr, d_raa, d_rm, d_tmsa, d_drzm, d_dtz, d_dram, d_dta, d_drA_a, d_Ra, d_Ka);
        k_solve_rbf_hyper<N_ANC><<<n_act, 128>>>(n_act, N_hr, need_jac, false, d_al, d_awl, d_Ra, d_Ka, d_rb, d_drz, d_dra, d_drA, d_f4, d_rw);
        k_eval_rbf_hyper<N_ANC><<<dim3((N_hr+255)/256, n_act), 256>>>(n_act, N_hr, need_jac, false, d_al, d_awl, d_rw, d_rb, d_drz, d_dra, d_drA, d_f4, d_FKhr);
        const int stride = need_jac ? 5 : 1;
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N_nom, n_act * stride, N_hr, &one, d_Wisrf, N_nom, d_FKhr, N_hr, &zero, d_out_compact, N_nom));
    };

    std::vector<uint8_t> hf(P_TILE, 1);
    std::vector<float> hgam(P_TILE, 0.02f);
    std::vector<int> hic0(P_TILE, 0), hal0(P_TILE);
    for (int i = 0; i < P_TILE; ++i) hal0[i] = i;

    double gpu_sec = 0.0;
    auto t_wall0 = std::chrono::steady_clock::now();

    for (uint32_t p0 = 0; p0 < P_total; p0 += (uint32_t)P_TILE) {
        int Pn = (int)std::min((uint32_t)P_TILE, P_total - p0);
        if (fread(rec_buf.data(), sizeof(float), (size_t)Pn * pix_floats, fin) != (size_t)Pn * pix_floats) {
            fprintf(stderr, "EOF reading pixel tile at %u\n", p0); exit(1);
        }
        // Unpack tile into pinned SoA buffers
        for (int i = 0; i < Pn; ++i) {
            const float* r = rec_buf.data() + (size_t)i * pix_floats;
            h_sza[i] = r[0]; h_vza[i] = r[1]; h_raa[i] = r[2]; r += 3;
            memcpy(h_xi + i*NX, r, NX_SWATH*4); r += NX_SWATH;
            h_xi[i*NX+6] = AER_SSA_DEF; h_xi[i*NX+7] = AER_DZ_DEF;
            memcpy(h_xp + i*NX, r, NX_SWATH*4); r += NX_SWATH;
            h_xp[i*NX+6] = AER_SSA_DEF; h_xp[i*NX+7] = AER_DZ_DEF;
            memcpy(h_sp  + i*N_SUB, r, N_SUB*4); r += N_SUB;
            memcpy(h_sT  + i*N_SUB, r, N_SUB*4); r += N_SUB;
            memcpy(h_sdz + i*N_SUB, r, N_SUB*4); r += N_SUB;
            memcpy(h_sna + i*N_SUB, r, N_SUB*4); r += N_SUB;
            memcpy(h_zl  + i*(N_LAY+1), r, (N_LAY+1)*4); r += (N_LAY+1);
            memcpy(h_y   + i*N_nom, r, N_nom*4); r += N_nom;
            memcpy(h_se  + i*N_nom, r, N_nom*4);
        }

        auto tg0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaMemcpy(d_sza, h_sza, Pn*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vza, h_vza, Pn*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_raa, h_raa, Pn*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sp,  h_sp,  (size_t)Pn*N_SUB*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sT,  h_sT,  (size_t)Pn*N_SUB*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sdz, h_sdz, (size_t)Pn*N_SUB*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sna, h_sna, (size_t)Pn*N_SUB*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_zl,  h_zl,  (size_t)Pn*(N_LAY+1)*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_xc,  h_xi,  Pn*NX*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_al,  hal0.data(), Pn*4, cudaMemcpyHostToDevice));

        precompute_tile(Pn);

        if (!do_retrieve) {
            eval_compact(Pn, false, d_xc, d_FKtr);
            CUDA_CHECK(cudaMemcpy(h_xo, d_xc, Pn*NX*4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < Pn; ++i) { h_chi2[i] = 0.0f; h_ic[i] = 0; }
            if (write_spectra) {
                k_extract_f_nom_cal<<<(Pn*N_nom+255)/256, 256>>>(Pn, N_nom, 1, d_FKtr, d_xc, d_wlnom, d_rring, d_Fonly);
                CUDA_CHECK(cudaMemcpy(h_Fout, d_Fonly, (size_t)Pn*N_nom*4, cudaMemcpyDeviceToHost));
            }
        } else {
            CUDA_CHECK(cudaMemcpy(d_y,  h_y,  (size_t)Pn*N_nom*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_se, h_se, (size_t)Pn*N_nom*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_xp, h_xp, Pn*NX*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_af, hf.data(), Pn, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_gam, hgam.data(), Pn*4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ic, hic0.data(), Pn*4, cudaMemcpyHostToDevice));

            int n_act = Pn;
            eval_compact(n_act, true, d_xc, d_FKtr);
            k_scatter_fk_nom<<<(n_act*5*N_nom+255)/256, 256>>>(n_act, N_nom, 5, d_al, d_FKtr, d_FKnom);

            for (int it = 0; it < max_iter && n_act > 0; ++it) {
                bool nj = (it + 1 < max_iter);
                k_oe_propose_compact<<<n_act, 128>>>(n_act, N_nom, 5, d_al, d_y, d_se, d_FKnom, d_wlnom, d_rring, d_xc, d_xp, d_isa, d_gam, d_cc, d_chi2, d_xt);
                eval_compact(n_act, nj, d_xt, d_FKtr);
                k_oe_accept_compact<<<n_act, 128>>>(n_act, N_nom, 5, nj ? 5 : 1, d_al, d_af, d_y, d_se, d_wlnom, d_rring, d_FKnom, d_FKtr, d_xc, d_xt, d_xp, d_isa, d_cc, d_chi2, d_gam, d_ic);
                k_compact_active<<<1, 1>>>(Pn, d_af, d_al, d_na);
                CUDA_CHECK(cudaMemcpy(&n_act, d_na, 4, cudaMemcpyDeviceToHost));
            }
            CUDA_CHECK(cudaMemcpy(h_xo,   d_xc,   Pn*NX*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_chi2, d_chi2, Pn*4,  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ic,   d_ic,   Pn*4,  cudaMemcpyDeviceToHost));
            if (write_spectra) {
                k_extract_f_nom_cal<<<(Pn*N_nom+255)/256, 256>>>(Pn, N_nom, 5, d_FKnom, d_xc, d_wlnom, d_rring, d_Fonly);
                CUDA_CHECK(cudaMemcpy(h_Fout, d_Fonly, (size_t)Pn*N_nom*4, cudaMemcpyDeviceToHost));
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        gpu_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();

        // Stream output records: per pixel -> [z_mid_agl, aod, A0, A1, c_rrs, dl_nm, chi2_dof, n_iter] + optional F_nom[N_nom]
        for (int i = 0; i < Pn; ++i) {
            float rec[8] = {
                h_xo[i*NX+0], expf(h_xo[i*NX+1]), h_xo[i*NX+2], h_xo[i*NX+3],
                h_xo[i*NX+4], h_xo[i*NX+5], h_chi2[i], (float)h_ic[i]
            };
            fwrite(rec, sizeof(float), 8, fout);
            if (write_spectra) fwrite(h_Fout + (size_t)i*N_nom, sizeof(float), N_nom, fout);
        }
    }

    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
    ohdr.elapsed_sec = (float)gpu_sec;
    ohdr.throughput_px_s = (float)((double)P_total / std::max(1e-9, gpu_sec));
    fseek(fout, 0, SEEK_SET);
    fwrite(&ohdr, sizeof(SwathOutHeader), 1, fout);

    printf("[DISAMAR-SWATH-GPU] mode=%s task=%s P=%u tile=%d max_iter=%d | GPU=%.3f s (%.2f ms/px = %.1f px/s) | total_wall=%.3f s (%.1f px/s)\n",
           mode_name, do_retrieve ? "retrieve" : "forward", P_total, P_TILE, max_iter,
           gpu_sec, 1000.0*gpu_sec/P_total, P_total/gpu_sec, wall_sec, P_total/wall_sec);

    cudaFreeHost(h_sza); cudaFreeHost(h_vza); cudaFreeHost(h_raa);
    cudaFreeHost(h_sp); cudaFreeHost(h_sT); cudaFreeHost(h_sdz); cudaFreeHost(h_sna); cudaFreeHost(h_zl);
    cudaFreeHost(h_y); cudaFreeHost(h_se); cudaFreeHost(h_xi); cudaFreeHost(h_xp);
    cudaFreeHost(h_xo); cudaFreeHost(h_chi2); cudaFreeHost(h_ic); cudaFreeHost(h_Fout);
    cublasDestroy(cublas);
    cudaFree(d_Clut); cudaFree(d_Wisrf); cudaFree(d_wlhr); cudaFree(d_wlnom); cudaFree(d_rring);
    cudaFree(d_rsig); cudaFree(d_rb2); cudaFree(d_ca0); cudaFree(d_ca1); cudaFree(d_ca2);
    cudaFree(d_sza); cudaFree(d_vza); cudaFree(d_raa); cudaFree(d_sp); cudaFree(d_sT); cudaFree(d_sdz); cudaFree(d_sna); cudaFree(d_zl);
    cudaFree(d_y); cudaFree(d_se); cudaFree(d_xc); cudaFree(d_xt); cudaFree(d_xp); cudaFree(d_isa);
    cudaFree(d_cc); cudaFree(d_chi2); cudaFree(d_gam); cudaFree(d_af); cudaFree(d_ic); cudaFree(d_al); cudaFree(d_na);
    cudaFree(d_awl); cudaFree(d_ab); cudaFree(d_B); cudaFree(d_sig); cudaFree(d_tgas); cudaFree(d_tray); cudaFree(d_strat2s);
    cudaFree(d_f4); cudaFree(d_tgcol); cudaFree(d_chap); cudaFree(d_u); cudaFree(d_dp); cudaFree(d_dm); cudaFree(d_dmus);
    cudaFree(d_pb); cudaFree(d_mb); cudaFree(d_rb); cudaFree(d_drz); cudaFree(d_dra); cudaFree(d_drA);
    cudaFree(d_ta); cudaFree(d_sa); cudaFree(d_afa); cudaFree(d_wa); cudaFree(d_dwz); cudaFree(d_alba);
    cudaFree(d_tmsa); cudaFree(d_dtz); cudaFree(d_dta);
    if (d_dwddz) cudaFree(d_dwddz);
    if (d_drssa) cudaFree(d_drssa);
    if (d_drddz) cudaFree(d_drddz);
    if (d_dtssa) cudaFree(d_dtssa);
    if (d_dtdz)  cudaFree(d_dtdz);
    if (d_dRssa) cudaFree(d_dRssa);
    if (d_dTssa) cudaFree(d_dTssa);
    if (d_drssam) cudaFree(d_drssam);
    if (d_drdzm2) cudaFree(d_drdzm2);
    if (d_cfa) cudaFree(d_cfa);
    if (d_wc) cudaFree(d_wc);
    if (d_dwcz) cudaFree(d_dwcz);
    if (d_bl_bounds) cudaFree(d_bl_bounds);
    if (d_bl_act) cudaFree(d_bl_act);
    if (d_Midc) cudaFree(d_Midc);
    if (d_MidE) cudaFree(d_MidE);
    if (d_Clut_B) {
        cudaFree(d_Clut_B); cudaFree(d_Wisrf_B); cudaFree(d_wlhr_B); cudaFree(d_wlnom_B); cudaFree(d_solnom_B);
        cudaFree(d_rsig_B); cudaFree(d_rb2_B); cudaFree(d_ca0_B); cudaFree(d_ca1_B); cudaFree(d_ca2_B);
        cudaFree(d_sig_B); cudaFree(d_tgas_B); cudaFree(d_tray_B); cudaFree(d_strat2s_B); cudaFree(d_f4_B); cudaFree(d_tgcol_B);
        cudaFree(d_awl_B); cudaFree(d_Botc_B); cudaFree(d_BotE_B); cudaFree(d_Topc_B); cudaFree(d_TopE_B);
        cudaFree(d_rb_B); cudaFree(d_drz_B); cudaFree(d_dra_B); cudaFree(d_drA_B);
        cudaFree(d_FKhr_B); cudaFree(d_FKnom_B); cudaFree(d_FKtr_B); cudaFree(d_y_B); cudaFree(d_se_B); cudaFree(d_xb5); cudaFree(d_opalh);
        if (d_Fv_anc) { cudaFree(d_Fv_anc); cudaFree(d_Fv_hr); cudaFree(d_Ksif_B); cudaFree(d_Ksif_B_tr); cudaFree(d_sif_c); cudaFree(d_sif_t); }
        if (d_Ksif_A) { cudaFree(d_Ksif_A); cudaFree(d_Ksif_A_tr); }
    }
    if (d_wlwin_B) { cudaFree(d_wlwin_B); cudaFree(d_rawrad_B); cudaFree(d_rawndb_B); cudaFree(d_rawql_B); }
    if (d_irB_solhr) {
        cudaFree(d_irB_solhr); cudaFree(d_irB_nat_wl); cudaFree(d_irB_nat_sol); cudaFree(d_irB_peak); cudaFree(d_irB_cwltc);
        cudaFree(d_irB_nat_c0); cudaFree(d_irB_nat_n); cudaFree(d_irB_wlo); cudaFree(d_irB_whi); cudaFree(d_irB_cwlic); cudaFree(d_irB_u16);
    }
    if (d_gsf) cudaFree(d_gsf);
    cudaFree(d_Botc); cudaFree(d_BotE); cudaFree(d_Topc); cudaFree(d_TopE);
    cudaFree(d_Raer); cudaFree(d_Taer); cudaFree(d_dRaer); cudaFree(d_dTaer);
    cudaFree(d_rm); cudaFree(d_drzm); cudaFree(d_dram); cudaFree(d_drA_a); cudaFree(d_Ra); cudaFree(d_Ka);
    cudaFree(d_rw); cudaFree(d_FKhr); cudaFree(d_FKnom); cudaFree(d_FKtr); cudaFree(d_Fonly);
}

#ifdef HAVE_HDF5
// Pure-FP32 GPU Kernel: Full-Spectrum Raw-L1B Priors (0 FP64 ops!)
// Combines ALL THREE unused raw-L1B spectral windows extracted at 0.00s extra I/O:
//   1. Band-6 O2-free continuum (752-757.5nm & 774-784nm) -> exact A1 slope + Band-5 Red-Edge (665-678nm & 705-715nm) -> NDVI & A1_B
//   2. Band-6 725-734nm H2O band depth (2 km scale height) -> Clausius-Clapeyron moisture-shielding height basin over humid ocean/veg
//   3. Band-3 393.4nm Ca II K Raman Ring + 360nm O2-O2 (O4) P^2 path-length probes
__global__ void k_apply_fullspec_priors(
    int Pn, bool pure_l1b, bool dualband_mode, bool bilayer_mode, bool fit_ring,
    const float* __restrict__ aux_spec, // [Pn * 6]: r755, a1_obs, tau_h2o, r670, r710, ndvi
    const float* __restrict__ uv_probe, // [Pn * 2]: ring_ca, o4_360_raw (optional)
    const float* __restrict__ sza_deg, const float* __restrict__ vza_deg,
    const float* __restrict__ z_surf,  const float* __restrict__ T_met,
    float* __restrict__ x_init, float* __restrict__ x_prior)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= Pn || bilayer_mode) return;
    const float* ax = aux_spec + (size_t)p * 6;
    float r755    = ax[0];
    float a1_obs  = ax[1];
    float tau_h2o = ax[2];
    float r670    = ax[3];
    float r710    = ax[4];
    float ndvi    = ax[5];
    if (r755 <= 0.0f) return;

    float mu0 = fmaxf(0.15f, __cosf(sza_deg[p] * DEG2RAD));
    float muv = fmaxf(0.15f, __cosf(vza_deg[p] * DEG2RAD));
    float amf = 1.0f / mu0 + 1.0f / muv;
    float aod_c = fminf(1.5f, fmaxf(0.05f, __expf(x_prior[p*NX+1])));
    float t_aer = fmaxf(0.65f, __expf(-0.08f * aod_c * amf));

    // 1A. Exact O2-free Band-6 continuum slope (755 -> 779 nm) -> A1 prior & init over land
    //     (Dark ocean already has A1 ~ 0 and low SNR at 779nm, so leave ocean A1 prior at 0)
    bool is_ocean = (z_surf[p] >= -0.002f && z_surf[p] <= 0.005f && r755 < 0.22f);
    if (!is_ocean) {
        float a1_p = fminf(0.045f, fmaxf(-0.045f, a1_obs / t_aer));
        x_prior[p*NX+3] = a1_p;
        x_init[p*NX+3]  = a1_p;
    }

    // 1B. Zero-L2 Vegetation-aware NIR surface albedo adjustment (fixes dense Veg/Forest underestimate via live NDVI or 755->779nm slope)
    bool has_ndvi = (ndvi > -2.0f);
    float veg_w = 0.0f;
    if (!is_ocean) {
        if (has_ndvi) veg_w = fminf(1.0f, fmaxf(0.0f, (ndvi - 0.26f) / 0.26f));
        else if (r755 > 0.16f && r755 < 0.38f && a1_obs > 0.0028f) veg_w = fminf(1.0f, (a1_obs - 0.0028f) / 0.0032f);
        if (pure_l1b && veg_w > 0.05f) {
            float a0_adj = fminf(0.58f, fmaxf(0.045f, x_prior[p*NX+2] + 0.016f * veg_w));
            x_prior[p*NX+2] = a0_adj;
            x_init[p*NX+2]  = a0_adj;
        }
    }

    // 1C. Exact Band-5 Red-Edge slope (670 -> 710 nm) -> A1_B prior across O2-B (687 nm) over land
    if (dualband_mode && !is_ocean && r670 > 0.0f && r710 > 0.0f) {
        float a1_b = fminf(0.12f, fmaxf(-0.05f, (r710 - r670) * (6.0f / 40.0f) / t_aer));
        x_prior[p*NX+7] = a1_b;
        x_init[p*NX+7]  = a1_b;
    }

    // 2. Band-6 725-734 nm H2O boundary-layer shielding as LM starting basin over vegetated land ONLY
    //    (Escapes the bright-NIR-vegetation near-surface local minimum; never perturbs Dark Ocean where
    //     baseline z_init=2.0km already converges cleanly without dry-subsidence local-minimum traps)
    if (!is_ocean && veg_w > 0.20f && tau_h2o > 0.005f && tau_h2o < 0.50f) {
        float T_s = T_met[(size_t)p * N_MET_P + 0];
        if (!(T_s > 230.0f && T_s < 330.0f)) T_s = 290.0f;
        float t_c = fminf(45.0f, fmaxf(-25.0f, T_s - 273.15f));
        float e_s = 6.112f * __expf((17.67f * t_c) / (t_c + 243.5f)); // Clausius-Clapeyron hPa
        float tau_ref = fminf(0.18f, fmaxf(0.035f, 0.0048f * e_s));
        float s_h2o = fminf(1.25f, fmaxf(0.0f, tau_h2o / tau_ref));
        float z_h2o = fminf(4.2f, fmaxf(1.2f, 4.5f * (1.0f - 0.72f * s_h2o)));
        x_init[p*NX+0] = z_h2o;
    }

    // 3. Band-3 393.4 nm Ca II K Rotational Raman Ring in-filling -> c_rrs prior when --fit-ring 1
    if (fit_ring && !dualband_mode && uv_probe) {
        float ring_ca = uv_probe[p * 2 + 0];
        if (isfinite(ring_ca) && ring_ca > 0.0f && ring_ca < 0.30f) {
            float c_r = fminf(1.8f, fmaxf(0.0f, ring_ca / 0.065f));
            x_prior[p*NX+4] = c_r;
            x_init[p*NX+4]  = c_r;
        }
    }
}

// Pure-FP32 GPU kernel (0 FP64 ops):
//   1. Band-4 477 nm O2-O2 (O4) P^2 pressure-shielding height basin & soft prior
//      (Completely immune to humidity/dry-air bias; breaks the 2 km low-troposphere trap
//       when elevated 4-6 km wildfire plumes shield O4 over Dark Ocean & Bright Forest!)
//   2. Ocean-only Band-7 2.3 um SWIR + Band-4 blue iron-oxide species refinement
__global__ void k_apply_bd4_swir_priors(
    int Pn, bool auto_phase, bool bilayer_mode,
    const float* __restrict__ bd4_feat, // [Pn * 4]: r440, r492, blue_ratio, tau_o4_477 (optional)
    const float* __restrict__ bd7_feat, // [Pn * 2]: r2313, tau_co_2328 (optional)
    const float* __restrict__ z_surf,
    float* __restrict__ x_init,
    float* __restrict__ x_prior,
    uint8_t* __restrict__ aer_sp_out)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= Pn || bilayer_mode) return;

    float a758 = x_prior[p * NX + 2];
    bool is_ocean = (z_surf[p] >= -0.002f && z_surf[p] <= 0.005f && a758 < 0.08f);

    // 1. Band-4 477 nm O2-O2 (O4) P^2 elevated-plume height probe (r = -0.43 Ocean, -0.60 Bright Land!)
    if (bd4_feat) {
        float r440   = bd4_feat[p * 4 + 0];
        float tau_o4 = bd4_feat[p * 4 + 3];
        if (isfinite(r440) && isfinite(tau_o4) && r440 > 0.01f && r440 < 0.80f && tau_o4 > 0.0005f && tau_o4 < 0.025f) {
            float zs = fmaxf(0.0f, z_surf[p]);
            // Surface-albedo & P^2-adjusted clear-sky O4 reference (dark ocean ~0.0060, bright Sahara ~0.0076)
            float tau_ref = (0.0058f + 0.0095f * fminf(0.30f, fmaxf(0.0f, r440 - 0.05f))) * __expf(-0.25f * zs);
            float s_o4 = tau_o4 / fmaxf(0.0020f, tau_ref);
            // Fire ONLY when O4 is strongly shielded (s_o4 < 0.72 over land, < 0.68 over ocean -> genuine elevated 3.5-6 km plume!)
            float thr_o4 = is_ocean ? 0.68f : 0.72f;
            if (s_o4 < thr_o4) {
                float z_o4 = zs + fminf(6.2f, fmaxf(2.4f, 1.8f + 9.0f * (0.90f - s_o4)));
                if (z_o4 > x_init[p * NX + 0]) x_init[p * NX + 0] = z_o4;
                // Only gently guide x_prior[0] when O4 shielding is extreme (s_o4 < 0.62 -> unmistakable 4-6 km lofted plume!)
                if (s_o4 < 0.62f) {
                    x_prior[p * NX + 0] = 0.60f * x_prior[p * NX + 0] + 0.40f * z_o4;
                }
            }
        }
    }

    // 2. Ocean-only SWIR 2.3um + Blue iron-oxide species refinement (zero land-surface confusion!)
    if (!auto_phase || !aer_sp_out || !is_ocean) return;
    float dust_score = 0.0f;
    bool has_sig = false;
    if (bd7_feat) {
        float r2313 = bd7_feat[p * 2 + 0];
        if (isfinite(r2313) && r2313 > 0.0f && r2313 < 0.5f) {
            // Fine smoke is transparent at 2.3um (med 0.024); coarse dust scatters strongly (med 0.062)!
            dust_score += (r2313 - 0.038f) * 28.0f;
            has_sig = true;
        }
    }
    if (bd4_feat) {
        float blue_ratio = bd4_feat[p * 4 + 2];
        if (isfinite(blue_ratio) && blue_ratio > -0.6f && blue_ratio < 0.8f) {
            dust_score += (blue_ratio + 0.14f) * 3.5f;
            has_sig = true;
        }
    }
    if (has_sig) {
        if (dust_score > 0.55f)       aer_sp_out[p] = 0; // spheroid_dust
        else if (dust_score < -0.55f) aer_sp_out[p] = 1; // mie_smoke
    }
}

__global__ void k_unpack_b6_to_dual(int Pn, const float* __restrict__ x_b6, float* __restrict__ x_dual) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= Pn) return;
    x_dual[p*NX+0] = x_b6[p*NX+0];
    x_dual[p*NX+1] = x_b6[p*NX+1];
    x_dual[p*NX+2] = x_b6[p*NX+2];
    x_dual[p*NX+3] = x_b6[p*NX+3];
    x_dual[p*NX+5] = x_b6[p*NX+5];
}

__global__ void k_select_5band_mask(
    int Pn, const float* __restrict__ x_cur, const float* __restrict__ chi2,
    const float* __restrict__ uv_aai, uint8_t* __restrict__ af_out, uint8_t* __restrict__ sel_out)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= Pn) return;
    float aai = (uv_aai && isfinite(uv_aai[p])) ? uv_aai[p] : 0.0f;
    float a0  = x_cur[p*NX+2];
    float c2  = chi2[p];
    // Upgrade to full 5-Band Joint OE on plumes (AAI >= 0.60), bright deserts (A0 >= 0.28), or high-chi2 pixels!
    uint8_t sel = (aai >= 0.60f || a0 >= 0.28f || c2 > 120.0f) ? 1u : 0u;
    af_out[p]  = sel;
    sel_out[p] = sel;
}

__global__ void k_merge_selected_post(
    int Pn, const uint8_t* __restrict__ sel,
    const float* __restrict__ d_src, float* __restrict__ d_dst,
    const float* __restrict__ c_src, float* __restrict__ c_dst)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= Pn || !sel[p]) return;
    for (int k = 0; k < 7;  ++k) d_dst[p*7  + k] = d_src[p*7  + k];
    for (int k = 0; k < 16; ++k) c_dst[p*16 + k] = c_src[p*16 + k];
}

template<int NG, int M_MODES, int M_SUM, int M_JAC, int N_ANC, bool DO_DELTAM, bool USE_VEC3 = false>
void run_orbit_hdf5_engine(
    const std::string& l1b_path, const std::string& l2_path, const std::string& cloud_path,
    const std::string& met_path, const std::string& dem_path, const std::string& lut_path, const std::string& isrf_path,
    const std::string& l1b_b5_path, const std::string& lut_b5_path, const std::string& isrf_b5_path,
    const std::string& l1b_b3_path, const std::string& ir_uvn_path, const std::string& uv_cache_out,
    const std::string& uv_bin_path, float uv_ssa_prior, float uv_aae, bool fit_uv_ssa, bool fit_cf_req, float uv_surf_alb,
    bool clear_uv_req, bool auto_phase, bool cloud_ctx_req, bool full_spec_req,
    const std::string& surf_map_path, const std::string& l1b_b4_path, const std::string& l1b_b7_path, const std::string& ir_sir_path,
    float aai_min, float uv_ler_max,
    bool warm_start_req, bool selective_5band_req, bool spatial_mrf_req, bool cloud_3d_adj_req, bool twolayer_req,
    const std::string& nc_out_path,
    FILE* fout, bool do_retrieve, int max_iter, int P_TILE, bool write_spectra,
    float qa_min, int max_pixels, bool fit_ring, bool fit_shift, bool fit_ssa, bool fit_dz, bool bilayer_req,
    bool dualband_sim, float angstrom_exp, int fit_sif,
    float aer_ssa_prior, float aer_dz_prior, bool use_au_scale, bool use_per_px_met,
    float cloud_refl_max, float thresh_low, float thresh_high, uint32_t mode_id, const char* mode_name)
{
    constexpr int N = NG + 2, N2 = N * N, N_HIGH = M_SUM - 3, M_RBF = N_ANC + NP_TREND;
    constexpr int DMAX = 3 * N, D2MAX = DMAX * DMAX;
    constexpr int BLK_RT  = (NG <= 6) ? 64 : ((NG == 8) ? 128 : 144);
    constexpr int BLK_SOS = (NG <= 6) ? 64 : 128;
    const bool bilayer_mode = bilayer_req && !USE_VEC3;
    const bool has_b5_req   = !l1b_b5_path.empty() && !USE_VEC3;
    const bool has_uv_src   = !uv_bin_path.empty() || (!l1b_b3_path.empty() && !ir_uvn_path.empty());
    const bool has_uv_req   = has_uv_src && bilayer_mode;
    const bool dualband_mode = (!l1b_b5_path.empty() || dualband_sim) && !USE_VEC3 && !bilayer_mode;
    const bool clear_uv_mode = dualband_mode && clear_uv_req && has_uv_src && (fit_sif == 0);
    const bool bilayer_mb_mode = bilayer_mode && (has_b5_req || has_uv_req);
    const bool need_b5 = dualband_mode || (bilayer_mode && has_b5_req);
    const bool fit_micro = !bilayer_mode && !dualband_mode && (fit_ssa || fit_dz) && !USE_VEC3;
    const bool use_extra6 = fit_micro || bilayer_mode;
    if constexpr (USE_VEC3) {
        if (fit_ssa || fit_dz || bilayer_req || !l1b_b5_path.empty() || dualband_sim || has_uv_src)
            fprintf(stderr, "[WARN] --fit-ssa/--fit-dz/--bilayer/--l1b-b5/--uv-bin/--l1b-b3 currently supported in scalar mode (--stokes 1)\n");
        if (P_TILE > 64) P_TILE = 64; // Keep 3-Stokes composite VRAM under ~650 MB!
    }
    const int k_stride = use_extra6 ? 6 : 4;
    const int fk_stride = use_extra6 ? 7 : 5;
    const int fk_stride_B = bilayer_mode ? 7 : 5;
    const float ln_aod_b5_shift = -angstrom_exp * logf(691.0f / 764.0f);

    auto t_wall0 = std::chrono::steady_clock::now();

    // 1. Load compact standalone static physics bundle (2.3 MB)
    FILE* flut = fopen(lut_path.c_str(), "rb");
    if (!flut) { fprintf(stderr, "[LUT] Failed to open static bundle: %s\n", lut_path.c_str()); exit(1); }
    StaticBundleHeader bh{};
    if (fread(&bh, sizeof(StaticBundleHeader), 1, flut) != 1 || bh.magic != OLUT_MAGIC || bh.version != 1) {
        fprintf(stderr, "[LUT] Invalid static bundle header in %s\n", lut_path.c_str()); exit(1);
    }
    const int N_hr = (int)bh.N_hr, N_nom = (int)bh.N_nom, K_lut = (int)bh.K_lut, n_ref = (int)bh.n_ref;
    auto rd_lut = [&](size_t n) {
        std::vector<float> v(n);
        if (fread(v.data(), sizeof(float), n, flut) != n) { fprintf(stderr, "[LUT] EOF\n"); exit(1); }
        return v;
    };
    auto wl_hr = rd_lut(N_hr), wl_nom = rd_lut(N_nom), solar_nom = rd_lut(N_nom);
    auto ray_sig = rd_lut(N_hr), ray_b2 = rd_lut(N_hr);
    auto cia_a0 = rd_lut(N_hr), cia_a1 = rd_lut(N_hr), cia_a2 = rd_lut(N_hr);
    auto C_lut = rd_lut((size_t)K_lut * N_hr), W_isrf = rd_lut((size_t)N_hr * N_nom);
    auto r_ring = rd_lut(N_nom);
    auto z_ref = rd_lut(n_ref), lnp_ref = rd_lut(n_ref), T_ref = rd_lut(n_ref);
    fclose(flut);

    // Optional O2-B (687 nm, Band 5) static physics bundle for Tier 2.6 Dual-Band O2-A + O2-B!
    StaticBundleHeader bhB{};
    int N_hr_B = 0, N_nom_B = 0, K_lut_B = 0;
    std::vector<float> wl_hr_B, wl_nom_B, solar_nom_B, ray_sig_B, ray_b2_B, cia_a0_B, cia_a1_B, cia_a2_B, C_lut_B, W_isrf_B;
    bool has_row_isrf_B = false;
    RowIsrfHeader irhB{};
    std::vector<float> irB_cwl, irB_sol_hr_dw, irB_dw_hr, irB_sol_nom_row, irB_peak;
    std::vector<uint16_t> irB_u16;
    if (need_b5) {
        FILE* flb = fopen(lut_b5_path.c_str(), "rb");
        if (!flb) { fprintf(stderr, "[LUT-B5] Failed to open O2-B static bundle: %s (run build_o2b_bundle.py)\n", lut_b5_path.c_str()); exit(1); }
        if (fread(&bhB, sizeof(StaticBundleHeader), 1, flb) != 1 || bhB.magic != OLUT_MAGIC || bhB.version != 1) {
            fprintf(stderr, "[LUT-B5] Invalid O2-B static bundle header\n"); exit(1);
        }
        N_hr_B = (int)bhB.N_hr; N_nom_B = (int)bhB.N_nom; K_lut_B = (int)bhB.K_lut;
        auto rdB = [&](size_t n) { std::vector<float> v(n); if (fread(v.data(), 4, n, flb) != n) exit(1); return v; };
        wl_hr_B = rdB(N_hr_B); wl_nom_B = rdB(N_nom_B); solar_nom_B = rdB(N_nom_B);
        ray_sig_B = rdB(N_hr_B); ray_b2_B = rdB(N_hr_B);
        cia_a0_B = rdB(N_hr_B); cia_a1_B = rdB(N_hr_B); cia_a2_B = rdB(N_hr_B);
        C_lut_B = rdB((size_t)K_lut_B * N_hr_B); W_isrf_B = rdB((size_t)N_hr_B * N_nom_B);
        fclose(flb);
        printf("[DUAL-BAND] Loaded O2-B (687 nm) HITRAN 2D Legendre bundle: N_hr=%d N_nom=%d (alpha=%.2f, ln_shift=%+.4f)\n",
               N_hr_B, N_nom_B, angstrom_exp, ln_aod_b5_shift);
        if (!isrf_b5_path.empty() && !l1b_b5_path.empty()) {
            FILE* fib = fopen(isrf_b5_path.c_str(), "rb");
            if (fib) {
                if (fread(&irhB, sizeof(RowIsrfHeader), 1, fib) == 1 && irhB.magic == ROW_ISRF_MAGIC && irhB.version == 2 &&
                    (int)irhB.N_hr == N_hr_B && (int)irhB.N_nom == N_nom_B) {
                    irB_cwl.resize(irhB.n_cwl); irB_sol_hr_dw.resize(N_hr_B); irB_dw_hr.resize(N_hr_B);
                    irB_sol_nom_row.resize((size_t)irhB.n_gpx * N_nom_B);
                    irB_peak.resize((size_t)irhB.n_gpx * irhB.n_cwl);
                    irB_u16.resize((size_t)irhB.n_gpx * irhB.n_cwl * irhB.n_dwl);
                    bool ok = (fread(irB_cwl.data(), 4, irB_cwl.size(), fib) == irB_cwl.size()) &&
                              (fread(irB_sol_hr_dw.data(), 4, irB_sol_hr_dw.size(), fib) == irB_sol_hr_dw.size()) &&
                              (fread(irB_dw_hr.data(), 4, irB_dw_hr.size(), fib) == irB_dw_hr.size()) &&
                              (fread(irB_sol_nom_row.data(), 4, irB_sol_nom_row.size(), fib) == irB_sol_nom_row.size()) &&
                              (fread(irB_peak.data(), 4, irB_peak.size(), fib) == irB_peak.size()) &&
                              (fread(irB_u16.data(), 2, irB_u16.size(), fib) == irB_u16.size());
                    if (ok) has_row_isrf_B = true;
                }
                fclose(fib);
            }
        }
    }

    // Optional exact 448-row ESA/KNMI Band-6 ISRF calibration table (cache/band6_isrf_448.bin v2)
    // Automatically composes with cache/o2a_oss_lift.bin (OSSL v1) when N_hr < irh.N_hr (OSS mode)!
    bool has_row_isrf = false;
    bool has_oss_isrf = false;
    RowIsrfHeader irh{};
    OssLiftHeader olh{};
    std::vector<float> ir_cwl, ir_sol_hr_dw, ir_dw_hr, ir_sol_nom_row, ir_peak;
    std::vector<uint16_t> ir_u16;
    std::vector<float> oss_wl_full, oss_lift_w;
    std::vector<uint16_t> oss_lift_idx;
    if (!isrf_path.empty()) {
        FILE* fir = fopen(isrf_path.c_str(), "rb");
        if (fir) {
            if (fread(&irh, sizeof(RowIsrfHeader), 1, fir) == 1 && irh.magic == ROW_ISRF_MAGIC && irh.version == 2 &&
                (int)irh.N_nom == N_nom)
            {
                bool match_exact = ((int)irh.N_hr == N_hr);
                bool match_oss = false;
                if (!match_exact && (int)irh.N_hr > N_hr) {
                    // Look for o2a_oss_lift.bin alongside lut_path or in cache/
                    std::string lut_dir = ".";
                    size_t sl = lut_path.find_last_of("/\\");
                    if (sl != std::string::npos) lut_dir = lut_path.substr(0, sl);
                    const std::string lcands[] = { lut_dir + "/o2a_oss_lift.bin", "cache/o2a_oss_lift.bin" };
                    for (const auto& lc : lcands) {
                        FILE* fl = fopen(lc.c_str(), "rb");
                        if (!fl) continue;
                        if (fread(&olh, sizeof(OssLiftHeader), 1, fl) == 1 && olh.magic == OSSL_MAGIC && olh.version == 1 &&
                            olh.N_hr_full == irh.N_hr && (int)olh.N_oss == N_hr)
                        {
                            oss_wl_full.resize(olh.N_hr_full);
                            std::vector<uint32_t> tmp_idx(olh.N_oss);
                            oss_lift_idx.resize((size_t)olh.N_hr_full * olh.K_lift);
                            oss_lift_w.resize((size_t)olh.N_hr_full * olh.K_lift);
                            if (fread(oss_wl_full.data(), 4, oss_wl_full.size(), fl) == oss_wl_full.size() &&
                                fread(tmp_idx.data(), 4, tmp_idx.size(), fl) == tmp_idx.size() &&
                                fread(oss_lift_idx.data(), 2, oss_lift_idx.size(), fl) == oss_lift_idx.size() &&
                                fread(oss_lift_w.data(), 4, oss_lift_w.size(), fl) == oss_lift_w.size())
                            {
                                match_oss = true;
                            }
                        }
                        fclose(fl);
                        if (match_oss) break;
                    }
                }
                if (match_exact || match_oss) {
                    int n_hr_ir = (int)irh.N_hr;
                    ir_cwl.resize(irh.n_cwl);
                    ir_sol_hr_dw.resize(n_hr_ir);
                    ir_dw_hr.resize(n_hr_ir);
                    ir_sol_nom_row.resize((size_t)irh.n_gpx * N_nom);
                    ir_peak.resize((size_t)irh.n_gpx * irh.n_cwl);
                    ir_u16.resize((size_t)irh.n_gpx * irh.n_cwl * irh.n_dwl);
                    bool ok = (fread(ir_cwl.data(), 4, ir_cwl.size(), fir) == ir_cwl.size()) &&
                              (fread(ir_sol_hr_dw.data(), 4, ir_sol_hr_dw.size(), fir) == ir_sol_hr_dw.size()) &&
                              (fread(ir_dw_hr.data(), 4, ir_dw_hr.size(), fir) == ir_dw_hr.size()) &&
                              (fread(ir_sol_nom_row.data(), 4, ir_sol_nom_row.size(), fir) == ir_sol_nom_row.size()) &&
                              (fread(ir_peak.data(), 4, ir_peak.size(), fir) == ir_peak.size()) &&
                              (fread(ir_u16.data(), 2, ir_u16.size(), fir) == ir_u16.size());
                    if (ok) { has_row_isrf = true; has_oss_isrf = match_oss; }
                }
            }
            fclose(fir);
        }
    }

    // Upload 1D atmosphere constants to GPU __constant__ memory
    float h_ze[N_LAY + 1], h_zq[N_SUB], h_dzq[N_SUB];
    for (int l = 0; l <= 16; ++l) h_ze[l] = 0.5f * l;
    for (int l = 1; l <= 12; ++l) h_ze[16 + l] = 8.0f + 1.0f * l;
    for (int l = 1; l <= 9;  ++l) h_ze[28 + l] = 20.0f + 4.0f * l;
    const double gl_x[4] = {-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526};
    const double gl_w[4] = { 0.3478548451374538,  0.6521451548625461, 0.6521451548625461, 0.3478548451374538};
    for (int l = 0; l < N_LAY; ++l) {
        double dz = (double)h_ze[l + 1] - (double)h_ze[l];
        for (int q = 0; q < 4; ++q) {
            h_zq[l * 4 + q]  = (float)((double)h_ze[l] + 0.5 * (gl_x[q] + 1.0) * dz);
            h_dzq[l * 4 + q] = (float)(0.5 * gl_w[q] * dz);
        }
    }
    CUDA_CHECK(cudaMemcpyToSymbol(c_z_edges, h_ze, sizeof(h_ze)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_zq, h_zq, sizeof(h_zq)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_dzq, h_dzq, sizeof(h_dzq)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_z_ref, z_ref.data(), n_ref * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_lnp_ref, lnp_ref.data(), n_ref * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_T_ref, T_ref.data(), n_ref * sizeof(float)));

    // 2. Load optional synoptic meteorology grid (.metbin), global 0.25-deg DEM, & Band-3 UV5B (for UV-in-OE AND pure-L1B UV-AAI screening!)
    met_prof::MetGrid met_grid;
    met_prof::DemGrid dem_grid;
    std::string met_src = use_per_px_met ? "AFGL_seasonal_climatology" : "US76_standard";
    if (!met_path.empty()) {
        if (met_prof::load_metbin(met_path, met_grid)) met_src = "ECMWF_IFS_synoptic:" + met_path;
    }
    if (!dem_path.empty()) {
        met_prof::load_dem(dem_path, dem_grid);
    }

    int uv_nscan = 0, uv_ngpx = 0;
    std::vector<float> uv_refl_grid, uv_sig_grid, uv_probe_grid;
    bool has_uv_obs = false;
    const bool load_uv_file = has_uv_src && (has_uv_req || clear_uv_mode || l2_path.empty() || auto_phase);
    s5p_h5::UvRayleighLut uv_lut;
    if (load_uv_file) {
        if (!uv_bin_path.empty()) {
            FILE* fuv = fopen(uv_bin_path.c_str(), "rb");
            if (!fuv) { fprintf(stderr, "[UV] Failed to open UV binary: %s\n", uv_bin_path.c_str()); exit(1); }
            uint32_t uhdr[5] = {0};
            float uwl[N_UV] = {0};
            if (fread(uhdr, 4, 5, fuv) != 5 || uhdr[0] != 0x42355655u || uhdr[1] != 1u || uhdr[4] != (uint32_t)N_UV ||
                fread(uwl, 4, N_UV, fuv) != N_UV) {
                fprintf(stderr, "[UV] Invalid UV5B header in %s\n", uv_bin_path.c_str()); exit(1);
            }
            uv_nscan = (int)uhdr[2]; uv_ngpx = (int)uhdr[3];
            size_t uv_tot = (size_t)uv_nscan * uv_ngpx * N_UV;
            uv_refl_grid.resize(uv_tot); uv_sig_grid.resize(uv_tot);
            if (fread(uv_refl_grid.data(), 4, uv_tot, fuv) != uv_tot || fread(uv_sig_grid.data(), 4, uv_tot, fuv) != uv_tot) {
                fprintf(stderr, "[UV] Truncated UV5B file: %s\n", uv_bin_path.c_str()); exit(1);
            }
            fclose(fuv);
            printf("[UV] Loaded cached %dx%d x %d Band-3 UV channels (%.0f..%.0f nm)\n",
                   uv_nscan, uv_ngpx, N_UV, uwl[0], uwl[N_UV-1]);
        } else {
            if (!s5p_h5::extract_uv5_from_l1b_cpp(l1b_b3_path, ir_uvn_path, l1b_path, uv_nscan, uv_ngpx, uv_refl_grid, uv_sig_grid, uv_cache_out, full_spec_req ? &uv_probe_grid : nullptr)) {
                fprintf(stderr, "[UV] Native C++ Band-3 UV extraction failed!\n");
                exit(1);
            }
        }
        has_uv_obs = has_uv_req || clear_uv_mode;
        if (l2_path.empty()) {
            uv_lut.load("cache/uv_rayleigh_lut.bin");
        }
        printf("[UV] Band-3 UV ready (uv_in_oe=%d, clear_uv=%d, pure_l1b_aai=%d)\n",
               has_uv_obs ? 1 : 0, clear_uv_mode ? 1 : 0, uv_lut.loaded ? 1 : 0);
    }

    s5p_ctx::SwathCloudContext cloud_ctx;
    if (cloud_ctx_req && !USE_VEC3) {
        cloud_ctx = s5p_ctx::build_swath_cloud_context(
            l1b_path, l1b_b3_path,
            !uv_refl_grid.empty() ? uv_refl_grid.data() : nullptr, uv_nscan, uv_ngpx);
    }

    s5p_surf::SurfMapHost surf_map;
    if (!surf_map_path.empty() && !USE_VEC3 && !bilayer_mode) {
        s5p_surf::load_surfmap(surf_map_path, surf_map);
    }

    s5p_b47::Band4Grid bd4_grid;
    if (!l1b_b4_path.empty() && !ir_uvn_path.empty() && !USE_VEC3) {
        s5p_b47::extract_band4_o4(l1b_b4_path, ir_uvn_path, l1b_path, bd4_grid);
    }
    s5p_b47::Band7Grid bd7_grid;
    if (!l1b_b7_path.empty() && !ir_sir_path.empty() && !USE_VEC3) {
        s5p_b47::extract_band7_swir(l1b_b7_path, ir_sir_path, l1b_path, bd7_grid);
    }

    auto t_idx0 = std::chrono::steady_clock::now();
    s5p_h5::OrbitIndex oidx = s5p_h5::index_s5p_orbit(
        l1b_path, l2_path, cloud_path, met_grid, wl_nom.front(), wl_nom.back(), qa_min, max_pixels, cloud_refl_max, bilayer_mode,
        dem_grid.loaded ? &dem_grid : nullptr,
        uv_lut.loaded ? &uv_lut : nullptr,
        !uv_refl_grid.empty() ? uv_refl_grid.data() : nullptr, uv_nscan, uv_ngpx, aai_min, uv_ler_max);
    s5p_h5::Band5Index b5idx;
    if (need_b5 && !l1b_b5_path.empty()) {
        b5idx = s5p_h5::index_band5_l1b(l1b_b5_path, wl_nom_B.front(), wl_nom_B.back());
    }
    const bool full_spec = full_spec_req && !USE_VEC3 && !bilayer_mode;
    std::vector<float> irr6_full, irr5_full;
    if (full_spec && !ir_uvn_path.empty()) {
        bool ok6 = s5p_h5::load_band_irradiance_full(ir_uvn_path, "BAND6_IRRADIANCE", oidx.wl_full, oidx.n_gpx, oidx.n_ch_full, irr6_full);
        bool ok5 = (b5idx.has_b5) ? s5p_h5::load_band_irradiance_full(ir_uvn_path, "BAND5_IRRADIANCE", b5idx.wl_full, b5idx.n_gpx, b5idx.n_ch_full, irr5_full) : false;
        printf("[FULL-SPEC] Raw-L1B full-spectrum priors enabled (BD6 725-784nm irr=%d, BD5 665-715nm irr=%d, BD3 CaII+O4=%d, 0.00s extra HDF5 I/O!)\n",
               ok6 ? 1 : 0, ok5 ? 1 : 0, !uv_probe_grid.empty() ? 1 : 0);
    }
    const uint32_t P_cand = (uint32_t)oidx.pixels.size();
    const int n_ch_win = oidx.n_ch_win;
    const float dau2 = use_au_scale ? oidx.dau2 : 1.0f;
    double idx_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_idx0).count();
    printf("[S5P-HDF5] indexed %u %s pixels (%dx%d grid, Band-6 win [%d..%d) = %d ch, d_AU=%.5f -> dau2=%.5f, met=%s) in %.2fs\n",
           P_cand, bilayer_mode ? "cloudy Bi-Layer AAC candidate" : (oidx.pure_l1b ? "pure-L1B candidate" : "valid L2-matched"),
           oidx.n_scan, oidx.n_gpx, oidx.ch0, oidx.ch1, n_ch_win, oidx.esd_au, dau2, met_src.c_str(), idx_sec);
    if (P_cand == 0) { fprintf(stderr, "[S5P-HDF5] No valid pixels matched\n"); return; }

    // 3. Allocate GPU buffers (flat ~550 MB VRAM for ANY orbit size!)
    cublasHandle_t cublas; CUBLAS_CHECK(cublasCreate(&cublas));
    auto up = [](const std::vector<float>& v){float* d;CUDA_CHECK(cudaMalloc(&d,v.size()*4));CUDA_CHECK(cudaMemcpy(d,v.data(),v.size()*4,cudaMemcpyHostToDevice));return d;};
    auto al = [](auto** p, size_t n){CUDA_CHECK(cudaMalloc(p,n*sizeof(**p)));};

    float *d_Clut=up(C_lut), *d_Wisrf=up(W_isrf), *d_wlhr=up(wl_hr), *d_wlnom=up(wl_nom), *d_solnom=up(solar_nom), *d_rring=up(r_ring);
    float *d_rsig=up(ray_sig), *d_rb2=up(ray_b2), *d_ca0=up(cia_a0), *d_ca1=up(cia_a1), *d_ca2=up(cia_a2);
    float *d_wlwin = up(oidx.wl_win);
    float *d_ir_solhr = nullptr, *d_ir_nat_wl = nullptr, *d_ir_nat_sol = nullptr, *d_ir_peak = nullptr, *d_ir_cwltc = nullptr;
    int *d_ir_nat_c0 = nullptr, *d_ir_nat_n = nullptr, *d_ir_wlo = nullptr, *d_ir_whi = nullptr, *d_ir_cwlic = nullptr;
    uint16_t *d_ir_u16 = nullptr;
    int *d_oss_lo = nullptr, *d_oss_hi = nullptr, *d_oss_off = nullptr;
    float *d_oss_wt = nullptr;
    if (has_row_isrf && (int)irh.n_gpx == oidx.n_gpx) {
        const int ng = oidx.n_gpx, ncwl = (int)irh.n_cwl, ndwl = (int)irh.n_dwl;
        const float inv_ds = 1.0f / irh.dwl_step;
        const std::vector<float>& wl_isrf_grid = has_oss_isrf ? oss_wl_full : wl_hr;
        std::vector<int>   h_nat_c0(ng, 0), h_nat_n(ng, 0);
        std::vector<int>   h_wlo((size_t)ng * N_nom, 0), h_whi((size_t)ng * N_nom, 0), h_ic((size_t)ng * N_nom, 0);
        std::vector<float> h_nat_wl((size_t)ng * N_nom, 0.0f), h_nat_sol((size_t)ng * N_nom, 1.0f), h_tc((size_t)ng * N_nom, 0.0f);
        std::vector<int>   h_oss_lo, h_oss_hi, h_oss_off;
        std::vector<float> h_oss_wt, w_acc;
        if (has_oss_isrf) {
            h_oss_lo.assign((size_t)ng * N_nom, 0);
            h_oss_hi.assign((size_t)ng * N_nom, -1);
            h_oss_off.assign((size_t)ng * N_nom, 0);
            h_oss_wt.reserve((size_t)ng * N_nom * 68);
            w_acc.resize(N_hr);
        }
        // Build exact native-detector wavelength & ESA-ISRF-convolved solar table for all 448 rows (ZERO radiance interpolation!)
        for (int gx = 0; gx < ng; ++gx) {
            const float* wrow = oidx.wl_win.data() + (size_t)gx * n_ch_win;
            int c0 = 0;
            while (c0 < n_ch_win && wrow[c0] < wl_nom.front() - 0.05f) ++c0;
            int nn = 0;
            while (c0 + nn < n_ch_win && nn < N_nom && wrow[c0 + nn] <= wl_nom.back() + 0.05f) ++nn;
            h_nat_c0[gx] = c0;
            h_nat_n[gx]  = nn;
            for (int k = 0; k < nn; ++k) {
                float w0 = wrow[c0 + k];
                int gk = gx * N_nom + k;
                h_nat_wl[gk] = w0;
                int ic = 0; while (ic + 1 < ncwl - 1 && ir_cwl[ic + 1] < w0) ++ic;
                float tc = fminf(1.0f, fmaxf(0.0f, (w0 - ir_cwl[ic]) / fmaxf(1e-6f, ir_cwl[ic + 1] - ir_cwl[ic])));
                h_ic[gk] = ic; h_tc[gk] = tc;
                int lo = (int)(std::lower_bound(wl_isrf_grid.begin(), wl_isrf_grid.end(), w0 + irh.dwl_min) - wl_isrf_grid.begin());
                int hi = (int)(std::upper_bound(wl_isrf_grid.begin(), wl_isrf_grid.end(), w0 + irh.dwl_max) - wl_isrf_grid.begin()) - 1;
                if (hi < lo) hi = lo;
                h_wlo[gk] = lo; h_whi[gk] = hi;
                // Exact ESA-ISRF-convolved solar irradiance at native detector wavelength w0!
                float pk0 = ir_peak[gx * ncwl + ic] * (1.0f / 65535.0f);
                float pk1 = ir_peak[gx * ncwl + ic + 1] * (1.0f / 65535.0f);
                const uint16_t* r0 = ir_u16.data() + ((size_t)gx * ncwl + ic) * ndwl;
                const uint16_t* r1 = r0 + ndwl;
                double num = 0.0, den = 0.0;
                if (has_oss_isrf) std::fill(w_acc.begin(), w_acc.end(), 0.0f);
                for (int w = lo; w <= hi; ++w) {
                    float u = (wl_isrf_grid[w] - w0 - irh.dwl_min) * inv_ds;
                    if (u < 0.0f || u > (float)(ndwl - 1)) continue;
                    int i0 = std::min(ndwl - 2, std::max(0, (int)u));
                    float fu = u - (float)i0;
                    float k0 = ((1.0f - fu) * (float)r0[i0] + fu * (float)r0[i0 + 1]) * pk0;
                    float k1 = ((1.0f - fu) * (float)r1[i0] + fu * (float)r1[i0 + 1]) * pk1;
                    double ker = (1.0 - tc) * k0 + tc * k1;
                    double w_sol = ker * (double)ir_sol_hr_dw[w];
                    num += w_sol;
                    den += ker * (double)ir_dw_hr[w];
                    if (has_oss_isrf) {
                        const uint16_t* li = oss_lift_idx.data() + (size_t)w * olh.K_lift;
                        const float*    lw = oss_lift_w.data()   + (size_t)w * olh.K_lift;
                        float wf = (float)w_sol;
                        for (uint32_t t = 0; t < olh.K_lift; ++t) w_acc[li[t]] += wf * lw[t];
                    }
                }
                h_nat_sol[gk] = (float)(num / fmax(1e-30, den));
                if (has_oss_isrf) {
                    float inv_num = (float)(1.0 / fmax(1e-30, num));
                    int olo = N_hr, ohi = -1;
                    for (int j = 0; j < N_hr; ++j) {
                        float v = w_acc[j] * inv_num;
                        w_acc[j] = v;
                        if (fabsf(v) > 1e-7f) {
                            if (j < olo) olo = j;
                            if (j > ohi) ohi = j;
                        }
                    }
                    if (ohi < olo) { olo = 0; ohi = -1; }
                    h_oss_lo[gk]  = olo;
                    h_oss_hi[gk]  = ohi;
                    h_oss_off[gk] = (int)h_oss_wt.size();
                    for (int j = olo; j <= ohi; ++j) h_oss_wt.push_back(w_acc[j]);
                }
            }
        }
        if (has_oss_isrf) {
            printf("[OSS-ISRF] Composed exact %d-row native ESA CKD ISRF onto N_oss=%d wavelengths (mean %.1f FMA taps/ch, %.1f MB VRAM)!\n",
                   ng, N_hr, (double)h_oss_wt.size() / std::max(1, ng * h_nat_n[ng/2]), h_oss_wt.size() * 4.0 / (1024.0 * 1024.0));
            d_ir_nat_wl  = up(h_nat_wl);
            d_ir_nat_sol = up(h_nat_sol);
            al(&d_ir_nat_c0, ng);  CUDA_CHECK(cudaMemcpy(d_ir_nat_c0, h_nat_c0.data(), ng * sizeof(int), cudaMemcpyHostToDevice));
            al(&d_ir_nat_n,  ng);  CUDA_CHECK(cudaMemcpy(d_ir_nat_n,  h_nat_n.data(),  ng * sizeof(int), cudaMemcpyHostToDevice));
            al(&d_oss_lo,  h_oss_lo.size());  CUDA_CHECK(cudaMemcpy(d_oss_lo,  h_oss_lo.data(),  h_oss_lo.size()  * sizeof(int), cudaMemcpyHostToDevice));
            al(&d_oss_hi,  h_oss_hi.size());  CUDA_CHECK(cudaMemcpy(d_oss_hi,  h_oss_hi.data(),  h_oss_hi.size()  * sizeof(int), cudaMemcpyHostToDevice));
            al(&d_oss_off, h_oss_off.size()); CUDA_CHECK(cudaMemcpy(d_oss_off, h_oss_off.data(), h_oss_off.size() * sizeof(int), cudaMemcpyHostToDevice));
            d_oss_wt = up(h_oss_wt);
        } else {
            printf("[ISRF] Loaded exact %d-row ESA Band-6 CKD ISRF on NATIVE optical-smile detector grid (%d ch/row, zero L1B interp!) from %s\n",
                   ng, h_nat_n[ng/2], isrf_path.c_str());
            d_ir_solhr   = up(ir_sol_hr_dw);
            d_ir_nat_wl  = up(h_nat_wl);
            d_ir_nat_sol = up(h_nat_sol);
            d_ir_peak    = up(ir_peak);
            d_ir_cwltc   = up(h_tc);
            al(&d_ir_nat_c0, ng);  CUDA_CHECK(cudaMemcpy(d_ir_nat_c0, h_nat_c0.data(), ng * sizeof(int), cudaMemcpyHostToDevice));
            al(&d_ir_nat_n,  ng);  CUDA_CHECK(cudaMemcpy(d_ir_nat_n,  h_nat_n.data(),  ng * sizeof(int), cudaMemcpyHostToDevice));
            al(&d_ir_wlo, h_wlo.size());  CUDA_CHECK(cudaMemcpy(d_ir_wlo,   h_wlo.data(), h_wlo.size() * sizeof(int), cudaMemcpyHostToDevice));
            al(&d_ir_whi, h_whi.size());  CUDA_CHECK(cudaMemcpy(d_ir_whi,   h_whi.data(), h_whi.size() * sizeof(int), cudaMemcpyHostToDevice));
            al(&d_ir_cwlic, h_ic.size()); CUDA_CHECK(cudaMemcpy(d_ir_cwlic, h_ic.data(),  h_ic.size()  * sizeof(int), cudaMemcpyHostToDevice));
            al(&d_ir_u16, ir_u16.size()); CUDA_CHECK(cudaMemcpy(d_ir_u16, ir_u16.data(), ir_u16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        }
    } else {
        has_row_isrf = false;
        has_oss_isrf = false;
    }

    float *d_sza,*d_vza,*d_raa,*d_surfp,*d_zsurfin,*d_Tmet,*d_aodp,*d_albp,*d_zsurf,*d_rawrad,*d_rawndb;
    float *d_diag,*d_cov4;
    uint8_t *d_rawql; int *d_gpx;
    float *d_sp,*d_sT,*d_sdz,*d_sna,*d_zl,*d_y,*d_se,*d_xc,*d_xt,*d_xp,*d_isa,*d_cc,*d_chi2,*d_gam;
    uint8_t *d_af,*d_dmus; int *d_ic,*d_al,*d_na,*d_awl,*d_ab;
    float *d_B,*d_sig,*d_tgas,*d_tray,*d_strat2s,*d_f4,*d_tgcol,*d_chap,*d_u,*d_dp,*d_dm,*d_pb,*d_mb;
    float *d_rb,*d_drz,*d_dra,*d_drA,*d_ta,*d_sa,*d_afa,*d_wa,*d_dwz,*d_alba,*d_tmsa,*d_dtz,*d_dta;
    float *d_dwddz = nullptr, *d_drssa = nullptr, *d_drddz = nullptr, *d_dtssa = nullptr, *d_dtdz = nullptr;
    float *d_dRssa = nullptr, *d_dTssa = nullptr;
    float *d_cfa = nullptr, *d_wc = nullptr, *d_dwcz = nullptr, *d_Midc = nullptr, *d_MidE = nullptr;
    int   *d_bl_bounds = nullptr, *d_bl_act = nullptr;
    // Dual-Band O2-B (687 nm) device buffers
    float *d_Clut_B=nullptr, *d_Wisrf_B=nullptr, *d_wlhr_B=nullptr, *d_wlnom_B=nullptr, *d_solnom_B=nullptr;
    float *d_rsig_B=nullptr, *d_rb2_B=nullptr, *d_ca0_B=nullptr, *d_ca1_B=nullptr, *d_ca2_B=nullptr;
    float *d_wlwin_B=nullptr, *d_rawrad_B=nullptr, *d_rawndb_B=nullptr;
    uint8_t *d_rawql_B=nullptr;
    float *d_sig_B=nullptr, *d_tgas_B=nullptr, *d_tray_B=nullptr, *d_strat2s_B=nullptr, *d_f4_B=nullptr, *d_tgcol_B=nullptr;
    int   *d_awl_B=nullptr;
    float *d_Botc_B=nullptr, *d_BotE_B=nullptr, *d_Topc_B=nullptr, *d_TopE_B=nullptr;
    float *d_rb_B=nullptr, *d_drz_B=nullptr, *d_dra_B=nullptr, *d_drA_B=nullptr;
    float *d_FKhr_B=nullptr, *d_FKnom_B=nullptr, *d_FKtr_B=nullptr, *d_y_B=nullptr, *d_se_B=nullptr, *d_xb5=nullptr, *d_opalh=nullptr;
    float *d_Fv_anc=nullptr, *d_Fv_hr=nullptr, *d_Ksif_A=nullptr, *d_Ksif_A_tr=nullptr, *d_Ksif_B=nullptr, *d_Ksif_B_tr=nullptr, *d_sif_c=nullptr, *d_sif_t=nullptr;
    float *d_irB_solhr=nullptr, *d_irB_nat_wl=nullptr, *d_irB_nat_sol=nullptr, *d_irB_peak=nullptr, *d_irB_cwltc=nullptr;
    int   *d_irB_nat_c0=nullptr, *d_irB_nat_n=nullptr, *d_irB_wlo=nullptr, *d_irB_whi=nullptr, *d_irB_cwlic=nullptr;
    uint16_t *d_irB_u16=nullptr;
    float *d_Botc,*d_BotE,*d_Topc,*d_TopE,*d_Raer,*d_Taer,*d_dRaer,*d_dTaer,*d_drA_a,*d_Ra,*d_Ka,*d_rw,*d_FKhr,*d_FKnom,*d_FKtr,*d_Fonly;
    float *d_gsf = nullptr;
    df64 *d_rm,*d_drzm,*d_dram;
    df64 *d_drssam = nullptr, *d_drdzm2 = nullptr;

    const bool fit_cf = bilayer_mb_mode && fit_cf_req;
    const int uv_st = clear_uv_mode ? 6 : (fit_cf ? 7 : 6);
    float *d_cf_c=nullptr, *d_cf_t=nullptr, *d_cf_p=nullptr;
    float *d_ctx3d=nullptr, *d_aux_spec=nullptr, *d_uv_probe=nullptr;
    float *d_surf_a758=nullptr, *d_surf_brdf=nullptr, *d_surf_a1=nullptr;
    uint8_t *d_surf_cnt=nullptr;
    float *d_lat_t=nullptr, *d_lon_t=nullptr, *d_alb_isa=nullptr;
    float *d_bd4_feat=nullptr, *d_bd7_feat=nullptr, *d_uvaai_t=nullptr;
    float *d_diag_p1=nullptr, *d_cov4_p1=nullptr, *d_xp_b6=nullptr;
    uint8_t *d_sel5=nullptr;
    al(&d_uvaai_t, P_TILE);
    const bool selective_5band = selective_5band_req && dualband_mode;
    if (selective_5band) {
        al(&d_diag_p1, (size_t)P_TILE * 7);
        al(&d_cov4_p1, (size_t)P_TILE * 16);
        al(&d_xp_b6,   (size_t)P_TILE * NX);
        al(&d_sel5,    P_TILE);
    }
    if (cloud_ctx.loaded) {
        al(&d_ctx3d, (size_t)P_TILE * 4);
    }
    if (full_spec && !irr6_full.empty()) {
        al(&d_aux_spec, (size_t)P_TILE * 6);
        if (!uv_probe_grid.empty()) al(&d_uv_probe, (size_t)P_TILE * 2);
    }
    if (surf_map.loaded) {
        d_surf_a758 = up(surf_map.a758);
        d_surf_brdf = up(surf_map.brdf);
        d_surf_a1   = up(surf_map.a1);
        al(&d_surf_cnt, s5p_surf::SURF_NCELL);
        CUDA_CHECK(cudaMemcpy(d_surf_cnt, surf_map.cnt.data(), s5p_surf::SURF_NCELL, cudaMemcpyHostToDevice));
        al(&d_lat_t, P_TILE); al(&d_lon_t, P_TILE); al(&d_alb_isa, P_TILE);
    }
    if (bd4_grid.loaded) al(&d_bd4_feat, (size_t)P_TILE * 4);
    if (bd7_grid.loaded) al(&d_bd7_feat, (size_t)P_TILE * 2);
    float *d_FKclr_A=nullptr, *d_FKclr_A_tr=nullptr, *d_FKclr_B=nullptr, *d_FKclr_B_tr=nullptr;
    float *d_y_uv=nullptr, *d_se_uv=nullptr, *d_FKuv=nullptr, *d_FKuv_tr=nullptr, *d_extra_p=nullptr;
    uint8_t *d_aer_sp=nullptr;
    if (auto_phase) {
        al(&d_aer_sp, P_TILE);
        CUDA_CHECK(cudaMemset(d_aer_sp, 1, P_TILE));
        CUDA_CHECK(cudaMemcpyToSymbol(g_px_aer_sp, &d_aer_sp, sizeof(d_aer_sp)));
    }

    al(&d_sza,P_TILE); al(&d_vza,P_TILE); al(&d_raa,P_TILE); al(&d_surfp,P_TILE);
    al(&d_zsurfin,P_TILE); al(&d_Tmet,(size_t)P_TILE*N_MET_P);
    al(&d_aodp,P_TILE); al(&d_albp,P_TILE); al(&d_zsurf,P_TILE); al(&d_gpx,P_TILE);
    al(&d_diag,P_TILE*7); al(&d_cov4,P_TILE*16);
    al(&d_rawrad,(size_t)P_TILE*n_ch_win); al(&d_rawndb,(size_t)P_TILE*n_ch_win); al(&d_rawql,(size_t)P_TILE*n_ch_win);
    al(&d_sp,(size_t)P_TILE*N_SUB); al(&d_sT,(size_t)P_TILE*N_SUB); al(&d_sdz,(size_t)P_TILE*N_SUB); al(&d_sna,(size_t)P_TILE*N_SUB);
    al(&d_zl,(size_t)P_TILE*(N_LAY+1)); al(&d_y,(size_t)P_TILE*N_nom); al(&d_se,(size_t)P_TILE*N_nom);
    al(&d_xc,P_TILE*NX); al(&d_xt,P_TILE*NX); al(&d_xp,P_TILE*NX); al(&d_isa,NX);
    al(&d_cc,P_TILE); al(&d_chi2,P_TILE); al(&d_gam,P_TILE); al(&d_af,P_TILE); al(&d_ic,P_TILE);
    al(&d_al,P_TILE); al(&d_na,1); al(&d_awl,P_TILE*N_ANC); al(&d_ab,P_TILE*2);
    al(&d_B,(size_t)P_TILE*N_SUB*K_lut); al(&d_sig,(size_t)P_TILE*N_SUB*N_hr);
    al(&d_tgas,(size_t)P_TILE*N_hr*N_LAY); al(&d_tray,(size_t)P_TILE*N_hr*N_LAY);
    al(&d_strat2s,(size_t)P_TILE*9*N_hr);
    al(&d_f4,(size_t)P_TILE*N_hr*4); al(&d_tgcol,(size_t)P_TILE*N_hr); al(&d_chap,P_TILE*N_LAY);
    al(&d_u,P_TILE*N); al(&d_dp,P_TILE*N2); al(&d_dm,P_TILE*N2); al(&d_dmus,P_TILE*N2);
    al(&d_pb,(size_t)P_TILE*M_MODES*M_MODES*N); al(&d_mb,(size_t)P_TILE*M_MODES*M_MODES*N);
    al(&d_rb,(size_t)P_TILE*N_hr); al(&d_drz,(size_t)P_TILE*N_hr); al(&d_dra,(size_t)P_TILE*N_hr); al(&d_drA,(size_t)P_TILE*N_hr);
    al(&d_ta,(size_t)P_TILE*N_ANC*N_LAY); al(&d_sa,(size_t)P_TILE*N_ANC*N_LAY); al(&d_afa,(size_t)P_TILE*N_ANC*N_LAY);
    al(&d_wa,P_TILE*N_LAY); al(&d_dwz,P_TILE*N_LAY); al(&d_alba,P_TILE*N_ANC);
    al(&d_tmsa,P_TILE*N_ANC); al(&d_dtz,P_TILE*N_ANC); al(&d_dta,P_TILE*N_ANC);
    if constexpr (USE_VEC3) {
        al(&d_gsf,   (size_t)P_TILE*3*6*M_MODES*N);
        al(&d_Botc,  (size_t)P_TILE*N_ANC*3*K_TROPO*4*D2MAX); al(&d_BotE,  (size_t)P_TILE*N_ANC*3*K_TROPO*DMAX);
        al(&d_Topc,  (size_t)P_TILE*N_ANC*3*K_TROPO*4*D2MAX); al(&d_TopE,  (size_t)P_TILE*N_ANC*3*K_TROPO*DMAX);
        al(&d_Raer,  (size_t)P_TILE*N_ANC*3*MAX_AER_L_V3*D2MAX); al(&d_Taer,  (size_t)P_TILE*N_ANC*3*MAX_AER_L_V3*D2MAX);
        al(&d_dRaer, (size_t)P_TILE*N_ANC*3*MAX_AER_L_V3*D2MAX); al(&d_dTaer, (size_t)P_TILE*N_ANC*3*MAX_AER_L_V3*D2MAX);
    } else {
        al(&d_Botc,(size_t)P_TILE*N_ANC*3*K_TROPO*4*N2); al(&d_BotE,(size_t)P_TILE*N_ANC*3*K_TROPO*N);
        al(&d_Topc,(size_t)P_TILE*N_ANC*3*K_TROPO*4*N2); al(&d_TopE,(size_t)P_TILE*N_ANC*3*K_TROPO*N);
        al(&d_Raer,(size_t)P_TILE*N_ANC*3*MAX_AER_L*N2); al(&d_Taer,(size_t)P_TILE*N_ANC*3*MAX_AER_L*N2);
        al(&d_dRaer,(size_t)P_TILE*N_ANC*3*MAX_AER_L*N2); al(&d_dTaer,(size_t)P_TILE*N_ANC*3*MAX_AER_L*N2);
        if (use_extra6) {
            al(&d_dwddz, P_TILE*N_LAY);
            al(&d_drssa, (size_t)P_TILE*N_hr); al(&d_drddz, (size_t)P_TILE*N_hr);
            al(&d_dtssa, P_TILE*N_ANC);        al(&d_dtdz,  P_TILE*N_ANC);
            al(&d_dRssa, (size_t)P_TILE*N_ANC*3*MAX_AER_L*N2);
            al(&d_dTssa, (size_t)P_TILE*N_ANC*3*MAX_AER_L*N2);
            al(&d_drssam,(size_t)P_TILE*N_ANC*M_MODES);
            al(&d_drdzm2,(size_t)P_TILE*N_ANC*M_MODES);
        }
        if (bilayer_mode) {
            al(&d_cfa, (size_t)P_TILE*N_ANC*N_LAY);
            al(&d_wc,  P_TILE*N_LAY); al(&d_dwcz, P_TILE*N_LAY);
            al(&d_bl_bounds, P_TILE*4); al(&d_bl_act, P_TILE*5);
            al(&d_Midc, (size_t)P_TILE*N_ANC*3*4*N2);
            al(&d_MidE, (size_t)P_TILE*N_ANC*3*N);
        }
        if (need_b5) {
            d_Clut_B=up(C_lut_B); d_Wisrf_B=up(W_isrf_B); d_wlhr_B=up(wl_hr_B); d_wlnom_B=up(wl_nom_B); d_solnom_B=up(solar_nom_B);
            d_rsig_B=up(ray_sig_B); d_rb2_B=up(ray_b2_B); d_ca0_B=up(cia_a0_B); d_ca1_B=up(cia_a1_B); d_ca2_B=up(cia_a2_B);
            al(&d_sig_B, (size_t)P_TILE*N_SUB*N_hr_B);
            al(&d_tgas_B, (size_t)P_TILE*N_hr_B*N_LAY); al(&d_tray_B, (size_t)P_TILE*N_hr_B*N_LAY);
            al(&d_strat2s_B, (size_t)P_TILE*9*N_hr_B); al(&d_f4_B, (size_t)P_TILE*N_hr_B*4); al(&d_tgcol_B, (size_t)P_TILE*N_hr_B);
            al(&d_awl_B, P_TILE*N_ANC);
            al(&d_Botc_B, (size_t)P_TILE*N_ANC*3*K_TROPO*4*N2); al(&d_BotE_B, (size_t)P_TILE*N_ANC*3*K_TROPO*N);
            al(&d_Topc_B, (size_t)P_TILE*N_ANC*3*K_TROPO*4*N2); al(&d_TopE_B, (size_t)P_TILE*N_ANC*3*K_TROPO*N);
            al(&d_rb_B, (size_t)P_TILE*N_hr_B); al(&d_drz_B, (size_t)P_TILE*N_hr_B); al(&d_dra_B, (size_t)P_TILE*N_hr_B); al(&d_drA_B, (size_t)P_TILE*N_hr_B);
            al(&d_FKhr_B, (size_t)P_TILE*fk_stride_B*N_hr_B); al(&d_FKnom_B, (size_t)P_TILE*fk_stride_B*N_nom_B); al(&d_FKtr_B, (size_t)P_TILE*fk_stride_B*N_nom_B);
            al(&d_y_B, (size_t)P_TILE*N_nom_B); al(&d_se_B, (size_t)P_TILE*N_nom_B);
            al(&d_xb5, P_TILE*NX); al(&d_opalh, P_TILE);
            if (dualband_mode && fit_sif > 0) {
                al(&d_Fv_anc, (size_t)P_TILE*N_ANC);
                al(&d_Fv_hr,  (size_t)P_TILE*std::max(N_hr, N_hr_B));
                al(&d_Ksif_B, (size_t)P_TILE*N_nom_B); al(&d_Ksif_B_tr, (size_t)P_TILE*N_nom_B);
                if (fit_sif >= 2) { al(&d_Ksif_A, (size_t)P_TILE*N_nom); al(&d_Ksif_A_tr, (size_t)P_TILE*N_nom); }
                al(&d_sif_c, (size_t)P_TILE*3); al(&d_sif_t, (size_t)P_TILE*3);
                printf("[SIF] Joint chlorophyll fluorescence + red-edge A2_B enabled (--fit-sif %d: %s)\n",
                       fit_sif, fit_sif >= 2 ? "SIF_687 + SIF_760 + A2_B" : "SIF_687 + A2_B in O2-B");
            }
            if (clear_uv_mode) {
                al(&d_sif_c, (size_t)P_TILE*3); al(&d_sif_t, (size_t)P_TILE*3); al(&d_extra_p, (size_t)P_TILE*3);
                printf("[CLEAR-UV] Joint 3-band Clear-Sky UV(354-388nm) + O2-B(687nm) + O2-A(760nm) OE enabled (live A_uv + SSA_388 + d_alpha, ZERO DLER!)\n");
            }
            if (b5idx.has_b5) {
                d_wlwin_B = up(b5idx.wl_win);
                al(&d_rawrad_B, (size_t)P_TILE*b5idx.n_ch_win);
                al(&d_rawndb_B, (size_t)P_TILE*b5idx.n_ch_win);
                al(&d_rawql_B,  (size_t)P_TILE*b5idx.n_ch_win);
                if (has_row_isrf_B && (int)irhB.n_gpx == b5idx.n_gpx) {
                    const int ng = b5idx.n_gpx, ncwl = (int)irhB.n_cwl;
                    const float inv_ds = 1.0f / irhB.dwl_step;
                    std::vector<int> h_c0(ng, 0), h_nn(ng, 0), h_wlo((size_t)ng*N_nom_B, 0), h_whi((size_t)ng*N_nom_B, 0), h_ic((size_t)ng*N_nom_B, 0);
                    std::vector<float> h_nwl((size_t)ng*N_nom_B, 0.0f), h_nsol((size_t)ng*N_nom_B, 1.0f), h_tc((size_t)ng*N_nom_B, 0.0f);
                    for (int gx = 0; gx < ng; ++gx) {
                        const float* wrow = b5idx.wl_win.data() + (size_t)gx * b5idx.n_ch_win;
                        int c0 = 0; while (c0 < b5idx.n_ch_win && wrow[c0] < wl_nom_B.front() - 0.05f) ++c0;
                        int nn = 0; while (c0 + nn < b5idx.n_ch_win && nn < N_nom_B && wrow[c0 + nn] <= wl_nom_B.back() + 0.05f) ++nn;
                        h_c0[gx] = c0; h_nn[gx] = nn;
                        for (int k = 0; k < nn; ++k) {
                            float w0 = wrow[c0 + k]; int gk = gx * N_nom_B + k; h_nwl[gk] = w0;
                            int ic = 0; while (ic + 1 < ncwl - 1 && irB_cwl[ic + 1] < w0) ++ic;
                            float tc = fminf(1.0f, fmaxf(0.0f, (w0 - irB_cwl[ic]) / fmaxf(1e-6f, irB_cwl[ic + 1] - irB_cwl[ic])));
                            h_ic[gk] = ic; h_tc[gk] = tc;
                            int lo = (int)(std::lower_bound(wl_hr_B.begin(), wl_hr_B.end(), w0 + irhB.dwl_min) - wl_hr_B.begin());
                            int hi = (int)(std::upper_bound(wl_hr_B.begin(), wl_hr_B.end(), w0 + irhB.dwl_max) - wl_hr_B.begin()) - 1;
                            if (hi < lo) hi = lo;
                            h_wlo[gk] = lo; h_whi[gk] = hi;
                            // Use exact per-row on-orbit TROPOMI L1B_IR_UVN irradiance (irB_sol_nom_row[gx]) interpolated to native w0
                            // so we preserve exact row-to-row radiometric calibration without double-convolving Fraunhofer lines!
                            const float* srow = irB_sol_nom_row.data() + (size_t)gx * N_nom_B;
                            int j = (int)(std::lower_bound(wl_nom_B.begin(), wl_nom_B.end(), w0) - wl_nom_B.begin());
                            if (j <= 0) h_nsol[gk] = srow[0];
                            else if (j >= N_nom_B) h_nsol[gk] = srow[N_nom_B - 1];
                            else {
                                float t = (w0 - wl_nom_B[j - 1]) / fmaxf(1e-6f, wl_nom_B[j] - wl_nom_B[j - 1]);
                                h_nsol[gk] = (1.0f - t) * srow[j - 1] + t * srow[j];
                            }
                        }
                    }
                    d_irB_solhr = up(irB_sol_hr_dw); d_irB_nat_wl = up(h_nwl); d_irB_nat_sol = up(h_nsol);
                    d_irB_peak = up(irB_peak); d_irB_cwltc = up(h_tc);
                    al(&d_irB_nat_c0, ng); CUDA_CHECK(cudaMemcpy(d_irB_nat_c0, h_c0.data(), ng*4, cudaMemcpyHostToDevice));
                    al(&d_irB_nat_n,  ng); CUDA_CHECK(cudaMemcpy(d_irB_nat_n,  h_nn.data(), ng*4, cudaMemcpyHostToDevice));
                    al(&d_irB_wlo, h_wlo.size()); CUDA_CHECK(cudaMemcpy(d_irB_wlo, h_wlo.data(), h_wlo.size()*4, cudaMemcpyHostToDevice));
                    al(&d_irB_whi, h_whi.size()); CUDA_CHECK(cudaMemcpy(d_irB_whi, h_whi.data(), h_whi.size()*4, cudaMemcpyHostToDevice));
                    al(&d_irB_cwlic, h_ic.size()); CUDA_CHECK(cudaMemcpy(d_irB_cwlic, h_ic.data(), h_ic.size()*4, cudaMemcpyHostToDevice));
                    al(&d_irB_u16, irB_u16.size()); CUDA_CHECK(cudaMemcpy(d_irB_u16, irB_u16.data(), irB_u16.size()*2, cudaMemcpyHostToDevice));
                    printf("[ISRF-B5] Loaded exact %d-row ESA Band-5 CKD ISRF on NATIVE detector grid (%d ch/row)\n", ng, h_nn[ng/2]);
                } else {
                    has_row_isrf_B = false;
                }
            }
        }
        if (has_uv_obs || (auto_phase && !uv_refl_grid.empty())) {
            al(&d_y_uv, (size_t)P_TILE*N_UV); al(&d_se_uv, (size_t)P_TILE*N_UV);
        }
        if (has_uv_obs) {
            al(&d_FKuv, (size_t)P_TILE*uv_st*N_UV); al(&d_FKuv_tr, (size_t)P_TILE*uv_st*N_UV);
            if (!d_xb5) al(&d_xb5, P_TILE*NX);
        }
        if (fit_cf) {
            al(&d_cf_c, P_TILE); al(&d_cf_t, P_TILE); al(&d_cf_p, P_TILE);
            al(&d_FKclr_A, (size_t)P_TILE*5*N_nom); al(&d_FKclr_A_tr, (size_t)P_TILE*5*N_nom);
            if (need_b5) { al(&d_FKclr_B, (size_t)P_TILE*5*N_nom_B); al(&d_FKclr_B_tr, (size_t)P_TILE*5*N_nom_B); }
            printf("[IPA-CF] Sub-pixel cloud fraction IPA enabled in 3-band Bi-Layer AAC (--fit-cf 1, fit_uv_ssa=%d)\n", fit_uv_ssa ? 1 : 0);
        }
    }
    al(&d_rm,(size_t)P_TILE*N_ANC*M_MODES); al(&d_drzm,(size_t)P_TILE*N_ANC*M_MODES); al(&d_dram,(size_t)P_TILE*N_ANC*M_MODES);
    al(&d_drA_a,P_TILE*N_ANC); al(&d_Ra,P_TILE*N_ANC); al(&d_Ka,P_TILE*k_stride*N_ANC);
    al(&d_rw,P_TILE*k_stride*M_RBF); al(&d_FKhr,(size_t)P_TILE*fk_stride*N_hr);
    al(&d_FKnom,(size_t)P_TILE*fk_stride*N_nom); al(&d_FKtr,(size_t)P_TILE*fk_stride*N_nom); al(&d_Fonly,(size_t)P_TILE*N_nom);

    float alb_sigma = bilayer_mode ? 0.12f : (oidx.pure_l1b ? 0.048f : 0.015f); // Land pure-L1B prior (ocean tightened to 0.018 in OE)
    float h_isa[NX] = {
        1.0f / (4.0f * 4.0f),
        bilayer_mb_mode ? (has_uv_obs ? (1.0f / (2.8f * 2.8f)) : (1.0f / (1.8f * 1.8f))) : (bilayer_mode ? (1.0f / (1.8f * 1.8f)) : (1.0f / (1.5f * 1.5f))),
        bilayer_mb_mode ? (fit_cf ? (1.0f / (0.20f * 0.20f)) : (1.0f / (0.08f * 0.08f))) : (1.0f / (alb_sigma * alb_sigma)),
        bilayer_mb_mode ? (has_uv_obs ? (fit_uv_ssa ? (1.0f / (0.06f * 0.06f)) : 1.0e12f) : (1.0f / (0.08f * 0.08f))) : ((full_spec && !irr6_full.empty()) ? (1.0f / (0.035f * 0.035f)) : (1.0f / (0.04f * 0.04f))),
        (dualband_mode || (bilayer_mb_mode && has_b5_req)) ? (fit_shift ? (1.0f / (0.012f * 0.012f)) : 1.0e12f) : (fit_ring ? (1.0f / (0.6f * 0.6f)) : 1.0e12f),
        fit_shift ? (1.0f / (0.012f * 0.012f)) : 1.0e12f,
        dualband_mode ? (1.0f / (0.055f * 0.055f)) : (bilayer_mode ? (1.0f / (3.0f * 3.0f)) : ((fit_micro && fit_ssa) ? (1.0f / (0.06f * 0.06f)) : 1.0e12f)),
        dualband_mode ? ((full_spec && !irr5_full.empty()) ? (1.0f / (0.035f * 0.035f)) : (1.0f / (0.04f * 0.04f))) : (bilayer_mode ? (1.0f / (1.5f * 1.5f)) : ((fit_micro && fit_dz)  ? (1.0f / (0.60f * 0.60f)) : 1.0e12f)),
    };
    float c_rrs_prior = fit_ring ? 0.5f : 0.0f;
    CUDA_CHECK(cudaMemcpy(d_isa, h_isa, NX * sizeof(float), cudaMemcpyHostToDevice));

    // Allocate 2 pinned double-buffered tile slots + pinned output buffers
    auto pal = [](auto** p, size_t n){ CUDA_CHECK(cudaMallocHost(p, n*sizeof(**p))); };
    s5p_h5::TileRing ring;
    for (int s = 0; s < 2; ++s) {
        auto& sl = ring.slots[s];
        pal(&sl.sza, P_TILE); pal(&sl.vza, P_TILE); pal(&sl.raa, P_TILE); pal(&sl.surf_p, P_TILE); pal(&sl.z_surf_in, P_TILE);
        pal(&sl.aod_p, P_TILE); pal(&sl.alb_p, P_TILE); pal(&sl.lat, P_TILE); pal(&sl.lon, P_TILE); pal(&sl.op_alh, P_TILE);
        pal(&sl.T_met, (size_t)P_TILE * N_MET_P);
        pal(&sl.scanline, P_TILE); pal(&sl.gpx, P_TILE); pal(&sl.glint_risk, P_TILE);
        pal(&sl.uv_aai, P_TILE); pal(&sl.uv_ler388, P_TILE);
        pal(&sl.raw_rad, (size_t)P_TILE * n_ch_win);
        pal(&sl.raw_ndb, (size_t)P_TILE * n_ch_win);
        pal(&sl.raw_ql,  (size_t)P_TILE * n_ch_win);
        if (b5idx.has_b5) {
            pal(&sl.raw_rad_b5, (size_t)P_TILE * b5idx.n_ch_win);
            pal(&sl.raw_ndb_b5, (size_t)P_TILE * b5idx.n_ch_win);
            pal(&sl.raw_ql_b5,  (size_t)P_TILE * b5idx.n_ch_win);
        }
        if (d_aux_spec) pal(&sl.aux_spec, (size_t)P_TILE * 6);
    }
    float *h_xo, *h_zsurf, *h_chi2, *h_diag, *h_cov4, *h_Fout, *h_Yout, *h_sif = nullptr, *h_cf = nullptr; int *h_ic;
    std::vector<uint8_t> h_aer_sp(auto_phase ? P_TILE : 0, 1);
    size_t n_sp_dust = 0, n_sp_smoke = 0;
    double sum_auv = 0.0, sum_ssa388 = 0.0, sum_dalp = 0.0; size_t n_cuv_tot = 0;
    double sum_a1obs = 0.0, sum_h2o = 0.0, sum_ndvi = 0.0, sum_ring = 0.0, sum_o4 = 0.0;
    size_t n_fs_a1 = 0, n_fs_h2o = 0, n_fs_ndvi = 0, n_fs_uvp = 0;
    double sum_o4_477 = 0.0, sum_blue_r = 0.0, sum_r2313 = 0.0, sum_tco = 0.0;
    size_t n_bd4_v = 0, n_bd7_v = 0, n_sel5_tot = 0, n_snow_flagged = 0;
    pal(&h_xo, P_TILE * NX); pal(&h_zsurf, P_TILE); pal(&h_chi2, P_TILE); pal(&h_ic, P_TILE);
    if ((dualband_mode && fit_sif > 0) || clear_uv_mode) pal(&h_sif, P_TILE * 3);
    if (fit_cf) pal(&h_cf, P_TILE);
    pal(&h_diag, P_TILE * 7); pal(&h_cov4, P_TILE * 16);
    pal(&h_Fout, (size_t)P_TILE * N_nom); pal(&h_Yout, (size_t)P_TILE * N_nom);

    std::vector<nc4_out::PixelResultRecord> nc_recs;
    if (!nc_out_path.empty()) nc_recs.reserve(P_cand);

    // Reserve output header ("SORB" v1)
    OrbitOutHeader ohdr{SORB_MAGIC, 1, 0, (uint32_t)N_nom, (uint32_t)oidx.n_scan, (uint32_t)oidx.n_gpx,
                        write_spectra ? 1u : 0u, mode_id, 0.0f, 0.0f, 0.0f, dau2};
    if (fout) {
        fwrite(&ohdr, sizeof(OrbitOutHeader), 1, fout);
        fwrite(wl_nom.data(), sizeof(float), N_nom, fout);
    }

    const float one = 1.0f, zero = 0.0f;
    auto precompute_tile = [&](int Pn) {
        k_precompute_chapman_and_geom<NG><<<Pn, BLK_RT>>>(Pn, d_sza, d_vza, d_zl, d_u, d_dp, d_dm, d_dmus, d_chap);
        k_build_plm<NG, M_MODES><<<Pn*M_MODES, N>>>(Pn, d_u, d_pb, d_mb);
        k_legendre_basis<<<(Pn*N_SUB+255)/256, 256>>>(Pn*N_SUB, (int)bh.nc_T, (int)bh.nc_p, bh.lnP_min, bh.lnP_max, bh.lnT_min, bh.lnT_max, d_sp, d_sT, d_B);
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N_hr, Pn*N_SUB, K_lut, &one, d_Clut, N_hr, d_B, K_lut, &zero, d_sig, N_hr));
        k_precompute_static_layer_gas<<<((size_t)Pn*N_hr+255)/256, 256>>>(
            Pn, N_hr, d_sig, d_sT, d_sdz, d_sna, d_zl, d_chap, d_rsig, d_rb2, d_ca0, d_ca1, d_ca2, d_wlhr, d_sza, d_vza, d_raa,
            d_tgas, d_tray, d_strat2s, d_f4, d_tgcol);
        k_select_anchors_fps<N_ANC><<<Pn, 256, N_hr*4>>>(Pn, N_hr, d_f4, d_tgcol, d_awl);
        if constexpr (USE_VEC3) {
            k_build_gsf_vec3<NG, M_MODES><<<Pn*3, N>>>(Pn, d_u, d_gsf);
            k_precompute_rayleigh_composites_vec3<NG, M_MODES, N_ANC, DO_DELTAM><<<Pn*N_ANC*3, 128>>>(
                Pn, N_hr, d_awl, d_tgas, d_tray, d_rb2, d_chap, d_u, d_dp, d_dm, d_dmus, d_gsf,
                d_Botc, d_BotE, d_Topc, d_TopE);
        } else {
            k_precompute_rayleigh_composites<NG, M_MODES, N_ANC, DO_DELTAM><<<Pn*N_ANC*3, BLK_RT>>>(
                Pn, N_hr, d_awl, d_tgas, d_tray, d_rb2, d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb,
                d_Botc, d_BotE, d_Topc, d_TopE);
            if (need_b5) {
                // Reuse exact same pixel geometry (d_u, d_dp, d_dm, d_pb, d_mb) & recompute Band-5 Legendre basis + Rayleigh composites!
                k_legendre_basis<<<(Pn*N_SUB+255)/256, 256>>>(Pn*N_SUB, (int)bhB.nc_T, (int)bhB.nc_p, bhB.lnP_min, bhB.lnP_max, bhB.lnT_min, bhB.lnT_max, d_sp, d_sT, d_B);
                CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N_hr_B, Pn*N_SUB, K_lut_B, &one, d_Clut_B, N_hr_B, d_B, K_lut_B, &zero, d_sig_B, N_hr_B));
                k_precompute_static_layer_gas<<<((size_t)Pn*N_hr_B+255)/256, 256>>>(
                    Pn, N_hr_B, d_sig_B, d_sT, d_sdz, d_sna, d_zl, d_chap, d_rsig_B, d_rb2_B, d_ca0_B, d_ca1_B, d_ca2_B, d_wlhr_B, d_sza, d_vza, d_raa,
                    d_tgas_B, d_tray_B, d_strat2s_B, d_f4_B, d_tgcol_B, 691.0f);
                k_select_anchors_fps<N_ANC><<<Pn, 256, N_hr_B*4>>>(Pn, N_hr_B, d_f4_B, d_tgcol_B, d_awl_B);
                k_precompute_rayleigh_composites<NG, M_MODES, N_ANC, DO_DELTAM><<<Pn*N_ANC*3, BLK_RT>>>(
                    Pn, N_hr_B, d_awl_B, d_tgas_B, d_tray_B, d_rb2_B, d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb,
                    d_Botc_B, d_BotE_B, d_Topc_B, d_TopE_B);
            }
        }
    };

    auto eval_band5_raw = [&](int n_act, bool need_jac, const float* d_x_b5_in, float* d_out_B) {
        if (bilayer_mode) {
            k_all_wl_base_bilayer<<<((size_t)n_act*N_hr_B+255)/256, 256>>>(
                n_act, N_hr_B, need_jac, d_al, d_x_b5_in, d_tgas_B, d_tray_B, d_strat2s_B, d_zl, d_chap, d_rb2_B, d_wlhr_B, d_sza, d_vza, d_raa,
                d_rb_B, d_drz_B, d_dra_B, d_drA_B, d_drssa, d_drddz, 691.0f);
            k_assemble_anchor_bilayer<M_MODES, N_ANC, DO_DELTAM><<<(n_act*N_ANC+127)/128, 128>>>(
                n_act, N_hr_B, need_jac, d_al, d_awl_B, d_x_b5_in, d_tgas_B, d_tray_B, d_zl, d_chap, d_rb2_B, d_wlhr_B, d_sza, d_vza, d_raa,
                d_ta, d_sa, d_afa, d_cfa, d_wa, d_dwz, d_wc, d_dwcz, d_bl_bounds, d_bl_act,
                d_alba, d_tmsa, d_dtz, d_dta, d_dtssa, d_dtdz, 691.0f);
            k_doubling_low_bilayer<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3*MAX_BL_L, BLK_RT>>>(
                n_act, N_hr_B, need_jac, thresh_low, d_al, d_awl_B, d_bl_act, d_x_b5_in, d_wa, d_wc, d_tgas_B, d_tray_B, d_rb2_B,
                d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_Raer, d_Taer, d_dRaer, d_dTaer, d_dRssa, d_dTssa);
            k_build_mid_ray_bilayer<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3, BLK_RT>>>(
                n_act, N_hr_B, d_al, d_awl_B, d_bl_bounds, d_tgas_B, d_tray_B, d_rb2_B, d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb,
                d_Midc, d_MidE);
            k_sos_low_bilayer_adjoint<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3, BLK_SOS>>>(
                n_act, need_jac, d_al, d_bl_bounds, d_bl_act, d_x_b5_in, d_wa, d_dwz, d_wc, d_dwcz, d_ta, d_alba, d_chap, d_u,
                d_Botc_B, d_BotE_B, d_Midc, d_MidE, d_Topc_B, d_TopE_B, d_Raer, d_Taer, d_dRaer, d_dTaer, d_dRssa, d_dTssa,
                d_rm, d_drA_a, d_drzm, d_dram, d_drssam, d_drdzm2);
            k_rt_high_bilayer_adjoint<NG, M_MODES, M_SUM, M_JAC, N_ANC, DO_DELTAM><<<n_act*N_ANC*N_HIGH, BLK_RT>>>(
                n_act, N_hr_B, need_jac, thresh_high, d_al, d_awl_B, d_bl_bounds, d_bl_act, d_x_b5_in, d_wa, d_dwz, d_wc, d_dwcz,
                d_ta, d_sa, d_afa, d_cfa, d_tgas_B, d_tray_B, d_rb2_B, d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb,
                d_rm, d_drzm, d_dram, d_drssam, d_drdzm2);
            k_fourier_sum_hyper<M_MODES, M_SUM, M_JAC, N_ANC><<<(n_act*N_ANC+255)/256, 256>>>(
                n_act, need_jac, true, d_al, d_awl_B, d_wlhr_B, d_raa, d_rm, d_tmsa, d_drzm, d_dtz, d_dram, d_dta, d_drA_a, d_Ra, d_Ka,
                d_drssam, d_dtssa, d_drdzm2, d_dtdz, 691.0f);
            k_solve_rbf_hyper<N_ANC><<<n_act, 128>>>(n_act, N_hr_B, need_jac, true, d_al, d_awl_B, d_Ra, d_Ka, d_rb_B, d_drz_B, d_dra_B, d_drA_B, d_f4_B, d_rw, d_drssa, d_drddz);
            k_eval_rbf_hyper<N_ANC><<<dim3((N_hr_B+255)/256, n_act), 256>>>(n_act, N_hr_B, need_jac, true, d_al, d_awl_B, d_rw, d_rb_B, d_drz_B, d_dra_B, d_drA_B, d_f4_B, d_FKhr_B, d_drssa, d_drddz);
        } else {
            k_all_wl_base_hyper<<<((size_t)n_act*N_hr_B+255)/256, 256>>>(
                n_act, N_hr_B, need_jac, false, d_al, d_x_b5_in, d_tgas_B, d_tray_B, d_strat2s_B, d_zl, d_chap, d_rb2_B, d_wlhr_B, d_sza, d_vza, d_raa,
                d_rb_B, d_drz_B, d_dra_B, d_drA_B, nullptr, nullptr, 691.0f);
            k_assemble_anchor_hyper<M_MODES, N_ANC, DO_DELTAM><<<(n_act*N_ANC+127)/128, 128>>>(
                n_act, N_hr_B, need_jac, false, d_al, d_awl_B, d_x_b5_in, d_tgas_B, d_tray_B, d_zl, d_chap, d_rb2_B, d_wlhr_B, d_sza, d_vza, d_raa,
                d_ta, d_sa, d_afa, d_wa, d_dwz, nullptr, d_ab, d_alba, d_tmsa, d_dtz, d_dta, nullptr, nullptr, 691.0f);
            k_doubling_low_aer_hyper<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3*MAX_AER_L, BLK_RT>>>(
                n_act, N_hr_B, need_jac, false, thresh_low, d_al, d_awl_B, d_ab, d_x_b5_in, d_wa, d_tgas_B, d_tray_B, d_rb2_B,
                d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_Raer, d_Taer, d_dRaer, d_dTaer);
            k_sos_low_hyper_adjoint<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3, BLK_SOS>>>(
                n_act, need_jac, false, d_al, d_ab, d_x_b5_in, d_wa, d_dwz, nullptr, d_ta, d_alba, d_chap, d_u,
                d_Botc_B, d_BotE_B, d_Topc_B, d_TopE_B, d_Raer, d_Taer, d_dRaer, d_dTaer,
                d_rm, d_drA_a, d_drzm, d_dram, nullptr, nullptr, nullptr, nullptr,
                (dualband_mode && fit_sif >= 1 && need_jac) ? d_Fv_anc : nullptr);
            if (dualband_mode && fit_sif >= 1 && need_jac && has_row_isrf_B && d_irB_nat_wl) {
                k_eval_sif_hr<N_ANC><<<n_act, 256>>>(
                    n_act, N_hr_B, 691.0f, 0.0f, d_al, d_awl_B, d_x_b5_in,
                    d_tgcol_B, d_tray_B, d_rsig_B, d_wlhr_B, d_vza, d_Fv_anc, d_Fv_hr);
                k_convolve_sif_per_row<<<n_act, 128>>>(
                    n_act, N_hr_B, N_nom_B, dau2, (int)irhB.n_gpx, (int)irhB.n_cwl, (int)irhB.n_dwl,
                    irhB.dwl_min, 1.0f / irhB.dwl_step, d_al, d_gpx, d_sza, d_wlhr_B, d_irB_nat_wl, d_irB_nat_n,
                    d_irB_nat_sol, d_irB_wlo, d_irB_whi, d_irB_cwlic, d_irB_cwltc, d_irB_peak, d_irB_u16,
                    d_Fv_hr, d_Ksif_B_tr);
            }
            k_rt_high_hyper_adjoint<NG, M_MODES, M_SUM, M_JAC, N_ANC, DO_DELTAM><<<n_act*N_ANC*N_HIGH, BLK_RT>>>(
                n_act, N_hr_B, need_jac, false, thresh_high, d_al, d_awl_B, d_ab, d_x_b5_in, d_wa, d_dwz, nullptr, d_ta, d_sa, d_afa, d_tgas_B, d_tray_B, d_rb2_B,
                d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_rm, d_drzm, d_dram);
            k_fourier_sum_hyper<M_MODES, M_SUM, M_JAC, N_ANC><<<(n_act*N_ANC+255)/256, 256>>>(
                n_act, need_jac, false, d_al, d_awl_B, d_wlhr_B, d_raa, d_rm, d_tmsa, d_drzm, d_dtz, d_dram, d_dta, d_drA_a, d_Ra, d_Ka,
                nullptr, nullptr, nullptr, nullptr, 691.0f);
            k_solve_rbf_hyper<N_ANC><<<n_act, 128>>>(n_act, N_hr_B, need_jac, false, d_al, d_awl_B, d_Ra, d_Ka, d_rb_B, d_drz_B, d_dra_B, d_drA_B, d_f4_B, d_rw);
            k_eval_rbf_hyper<N_ANC><<<dim3((N_hr_B+255)/256, n_act), 256>>>(n_act, N_hr_B, need_jac, false, d_al, d_awl_B, d_rw, d_rb_B, d_drz_B, d_dra_B, d_drA_B, d_f4_B, d_FKhr_B);
        }
        const int stB = need_jac ? fk_stride_B : 1;
        if (has_row_isrf_B && d_irB_nat_wl) {
            k_convolve_isrf_per_row<<<n_act, 128>>>(
                n_act, stB, N_hr_B, N_nom_B, (int)irhB.n_gpx, (int)irhB.n_cwl, (int)irhB.n_dwl,
                irhB.dwl_min, 1.0f / irhB.dwl_step, d_al, d_gpx, d_wlhr_B, d_irB_nat_wl, d_irB_nat_n, d_irB_solhr,
                d_irB_wlo, d_irB_whi, d_irB_cwlic, d_irB_cwltc, d_irB_peak, d_irB_u16, d_FKhr_B, d_out_B);
        } else {
            CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N_nom_B, n_act * stB, N_hr_B, &one, d_Wisrf_B, N_nom_B, d_FKhr_B, N_hr_B, &zero, d_out_B, N_nom_B));
        }
    };
    auto eval_band5 = [&](int n_act, bool need_jac, const float* d_xjoint, float* d_out_B, const float* d_ex_in = nullptr) {
        if (bilayer_mode) {
            k_pack_bl_b5<<<(n_act + 63) / 64, 64>>>(n_act, d_al, d_xjoint, ln_aod_b5_shift, has_uv_obs, fit_cf, d_xb5);
        } else {
            k_pack_band5_state<<<(n_act + 63) / 64, 64>>>(n_act, d_al, d_xjoint, ln_aod_b5_shift, d_xb5, d_ex_in, clear_uv_mode);
        }
        eval_band5_raw(n_act, need_jac, d_xb5, d_out_B);
    };
    auto eval_clear_A = [&](int n_act, bool need_jac, const float* d_xjoint, float* d_out_clr) {
        k_pack_bl_clr_b6<<<(n_act + 63) / 64, 64>>>(n_act, d_al, d_xjoint, d_xb5);
        k_all_wl_base_hyper<<<((size_t)n_act*N_hr+255)/256, 256>>>(
            n_act, N_hr, need_jac, false, d_al, d_xb5, d_tgas, d_tray, d_strat2s, d_zl, d_chap, d_rb2, d_wlhr, d_sza, d_vza, d_raa,
            d_rb, d_drz, d_dra, d_drA, nullptr, nullptr);
        k_assemble_anchor_hyper<M_MODES, N_ANC, DO_DELTAM><<<(n_act*N_ANC+127)/128, 128>>>(
            n_act, N_hr, need_jac, false, d_al, d_awl, d_xb5, d_tgas, d_tray, d_zl, d_chap, d_rb2, d_wlhr, d_sza, d_vza, d_raa,
            d_ta, d_sa, d_afa, d_wa, d_dwz, nullptr, d_ab, d_alba, d_tmsa, d_dtz, d_dta, nullptr, nullptr);
        k_doubling_low_aer_hyper<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3*MAX_AER_L, BLK_RT>>>(
            n_act, N_hr, need_jac, false, thresh_low, d_al, d_awl, d_ab, d_xb5, d_wa, d_tgas, d_tray, d_rb2, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb,
            d_Raer, d_Taer, d_dRaer, d_dTaer);
        k_sos_low_hyper_adjoint<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3, BLK_SOS>>>(
            n_act, need_jac, false, d_al, d_ab, d_xb5, d_wa, d_dwz, nullptr, d_ta, d_alba, d_chap, d_u,
            d_Botc, d_BotE, d_Topc, d_TopE, d_Raer, d_Taer, d_dRaer, d_dTaer, d_rm, d_drA_a, d_drzm, d_dram);
        k_rt_high_hyper_adjoint<NG, M_MODES, M_SUM, M_JAC, N_ANC, DO_DELTAM><<<n_act*N_ANC*N_HIGH, BLK_RT>>>(
            n_act, N_hr, need_jac, false, thresh_high, d_al, d_awl, d_ab, d_xb5, d_wa, d_dwz, nullptr, d_ta, d_sa, d_afa, d_tgas, d_tray, d_rb2,
            d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_rm, d_drzm, d_dram);
        k_fourier_sum_hyper<M_MODES, M_SUM, M_JAC, N_ANC><<<(n_act*N_ANC+255)/256, 256>>>(
            n_act, need_jac, false, d_al, d_awl, d_wlhr, d_raa, d_rm, d_tmsa, d_drzm, d_dtz, d_dram, d_dta, d_drA_a, d_Ra, d_Ka);
        k_solve_rbf_hyper<N_ANC><<<n_act, 128>>>(n_act, N_hr, need_jac, false, d_al, d_awl, d_Ra, d_Ka, d_rb, d_drz, d_dra, d_drA, d_f4, d_rw);
        k_eval_rbf_hyper<N_ANC><<<dim3((N_hr+255)/256, n_act), 256>>>(n_act, N_hr, need_jac, false, d_al, d_awl, d_rw, d_rb, d_drz, d_dra, d_drA, d_f4, d_FKhr);
        const int st = need_jac ? 5 : 1;
        if (has_oss_isrf) {
            k_convolve_oss_per_row<<<n_act, 128>>>(
                n_act, st, N_hr, N_nom, (int)irh.n_gpx,
                d_al, d_gpx, d_ir_nat_n, d_oss_lo, d_oss_hi, d_oss_off, d_oss_wt, d_FKhr, d_out_clr);
        } else if (has_row_isrf) {
            k_convolve_isrf_per_row<<<n_act, 128>>>(
                n_act, st, N_hr, N_nom, (int)irh.n_gpx, (int)irh.n_cwl, (int)irh.n_dwl,
                irh.dwl_min, 1.0f / irh.dwl_step, d_al, d_gpx, d_wlhr, d_ir_nat_wl, d_ir_nat_n, d_ir_solhr,
                d_ir_wlo, d_ir_whi, d_ir_cwlic, d_ir_cwltc, d_ir_peak, d_ir_u16, d_FKhr, d_out_clr);
        } else {
            CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N_nom, n_act * st, N_hr, &one, d_Wisrf, N_nom, d_FKhr, N_hr, &zero, d_out_clr, N_nom));
        }
    };
    auto eval_clear_B = [&](int n_act, bool need_jac, const float* d_xjoint, float* d_out_clr) {
        k_pack_bl_clr_b5<<<(n_act + 63) / 64, 64>>>(n_act, d_al, d_xjoint, ln_aod_b5_shift, has_uv_obs, d_xb5);
        k_all_wl_base_hyper<<<((size_t)n_act*N_hr_B+255)/256, 256>>>(
            n_act, N_hr_B, need_jac, false, d_al, d_xb5, d_tgas_B, d_tray_B, d_strat2s_B, d_zl, d_chap, d_rb2_B, d_wlhr_B, d_sza, d_vza, d_raa,
            d_rb_B, d_drz_B, d_dra_B, d_drA_B, nullptr, nullptr, 691.0f);
        k_assemble_anchor_hyper<M_MODES, N_ANC, DO_DELTAM><<<(n_act*N_ANC+127)/128, 128>>>(
            n_act, N_hr_B, need_jac, false, d_al, d_awl_B, d_xb5, d_tgas_B, d_tray_B, d_zl, d_chap, d_rb2_B, d_wlhr_B, d_sza, d_vza, d_raa,
            d_ta, d_sa, d_afa, d_wa, d_dwz, nullptr, d_ab, d_alba, d_tmsa, d_dtz, d_dta, nullptr, nullptr, 691.0f);
        k_doubling_low_aer_hyper<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3*MAX_AER_L, BLK_RT>>>(
            n_act, N_hr_B, need_jac, false, thresh_low, d_al, d_awl_B, d_ab, d_xb5, d_wa, d_tgas_B, d_tray_B, d_rb2_B, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb,
            d_Raer, d_Taer, d_dRaer, d_dTaer);
        k_sos_low_hyper_adjoint<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3, BLK_SOS>>>(
            n_act, need_jac, false, d_al, d_ab, d_xb5, d_wa, d_dwz, nullptr, d_ta, d_alba, d_chap, d_u,
            d_Botc_B, d_BotE_B, d_Topc_B, d_TopE_B, d_Raer, d_Taer, d_dRaer, d_dTaer, d_rm, d_drA_a, d_drzm, d_dram);
        k_rt_high_hyper_adjoint<NG, M_MODES, M_SUM, M_JAC, N_ANC, DO_DELTAM><<<n_act*N_ANC*N_HIGH, BLK_RT>>>(
            n_act, N_hr_B, need_jac, false, thresh_high, d_al, d_awl_B, d_ab, d_xb5, d_wa, d_dwz, nullptr, d_ta, d_sa, d_afa, d_tgas_B, d_tray_B, d_rb2_B,
            d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_rm, d_drzm, d_dram);
        k_fourier_sum_hyper<M_MODES, M_SUM, M_JAC, N_ANC><<<(n_act*N_ANC+255)/256, 256>>>(
            n_act, need_jac, false, d_al, d_awl_B, d_wlhr_B, d_raa, d_rm, d_tmsa, d_drzm, d_dtz, d_dram, d_dta, d_drA_a, d_Ra, d_Ka,
            nullptr, nullptr, nullptr, nullptr, 691.0f);
        k_solve_rbf_hyper<N_ANC><<<n_act, 128>>>(n_act, N_hr_B, need_jac, false, d_al, d_awl_B, d_Ra, d_Ka, d_rb_B, d_drz_B, d_dra_B, d_drA_B, d_f4_B, d_rw);
        k_eval_rbf_hyper<N_ANC><<<dim3((N_hr_B+255)/256, n_act), 256>>>(n_act, N_hr_B, need_jac, false, d_al, d_awl_B, d_rw, d_rb_B, d_drz_B, d_dra_B, d_drA_B, d_f4_B, d_FKhr_B);
        const int st = need_jac ? 5 : 1;
        if (has_row_isrf_B && d_irB_nat_wl) {
            k_convolve_isrf_per_row<<<n_act, 128>>>(
                n_act, st, N_hr_B, N_nom_B, (int)irhB.n_gpx, (int)irhB.n_cwl, (int)irhB.n_dwl,
                irhB.dwl_min, 1.0f / irhB.dwl_step, d_al, d_gpx, d_wlhr_B, d_irB_nat_wl, d_irB_nat_n, d_irB_solhr,
                d_irB_wlo, d_irB_whi, d_irB_cwlic, d_irB_cwltc, d_irB_peak, d_irB_u16, d_FKhr_B, d_out_clr);
        } else {
            CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N_nom_B, n_act * st, N_hr_B, &one, d_Wisrf_B, N_nom_B, d_FKhr_B, N_hr_B, &zero, d_out_clr, N_nom_B));
        }
    };
    auto eval_uv = [&](int n_act, bool need_jac, const float* d_xjoint, const float* d_cf_in, float* d_out_uv) {
        k_uv5_bilayer_rt<NG, M_MODES, DO_DELTAM><<<n_act * N_UV, BLK_RT>>>(
            n_act, N_hr, need_jac, fit_uv_ssa, angstrom_exp, uv_ssa_prior, uv_aae, uv_surf_alb, thresh_low,
            d_al, d_xjoint, d_tray, d_zl, d_chap, d_sza, d_vza, d_raa, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_out_uv,
            fit_cf ? d_cf_in : nullptr);
    };
    auto eval_uv_clear = [&](int n_act, bool need_jac, const float* d_xjoint, const float* d_ex_in, float* d_out_uv) {
        k_uv5_clearsky_rt<NG, M_MODES, DO_DELTAM><<<n_act * N_UV, BLK_RT>>>(
            n_act, N_hr, need_jac, angstrom_exp, uv_aae, thresh_low,
            d_al, d_xjoint, d_ex_in, d_tray, d_zl, d_chap, d_sza, d_vza, d_raa, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_out_uv);
    };

    auto eval_compact = [&](int n_act, bool need_jac, const float* d_xin, float* d_out_compact) {
        if (bilayer_mode) {
            k_all_wl_base_bilayer<<<((size_t)n_act*N_hr+255)/256, 256>>>(
                n_act, N_hr, need_jac, d_al, d_xin, d_tgas, d_tray, d_strat2s, d_zl, d_chap, d_rb2, d_wlhr, d_sza, d_vza, d_raa,
                d_rb, d_drz, d_dra, d_drA, d_drssa, d_drddz);
            k_assemble_anchor_bilayer<M_MODES, N_ANC, DO_DELTAM><<<(n_act*N_ANC+127)/128, 128>>>(
                n_act, N_hr, need_jac, d_al, d_awl, d_xin, d_tgas, d_tray, d_zl, d_chap, d_rb2, d_wlhr, d_sza, d_vza, d_raa,
                d_ta, d_sa, d_afa, d_cfa, d_wa, d_dwz, d_wc, d_dwcz, d_bl_bounds, d_bl_act,
                d_alba, d_tmsa, d_dtz, d_dta, d_dtssa, d_dtdz);
            k_doubling_low_bilayer<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3*MAX_BL_L, BLK_RT>>>(
                n_act, N_hr, need_jac, thresh_low, d_al, d_awl, d_bl_act, d_xin, d_wa, d_wc, d_tgas, d_tray, d_rb2,
                d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_Raer, d_Taer, d_dRaer, d_dTaer, d_dRssa, d_dTssa);
            k_build_mid_ray_bilayer<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3, BLK_RT>>>(
                n_act, N_hr, d_al, d_awl, d_bl_bounds, d_tgas, d_tray, d_rb2, d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb,
                d_Midc, d_MidE);
            k_sos_low_bilayer_adjoint<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3, BLK_SOS>>>(
                n_act, need_jac, d_al, d_bl_bounds, d_bl_act, d_xin, d_wa, d_dwz, d_wc, d_dwcz, d_ta, d_alba, d_chap, d_u,
                d_Botc, d_BotE, d_Midc, d_MidE, d_Topc, d_TopE, d_Raer, d_Taer, d_dRaer, d_dTaer, d_dRssa, d_dTssa,
                d_rm, d_drA_a, d_drzm, d_dram, d_drssam, d_drdzm2);
            k_rt_high_bilayer_adjoint<NG, M_MODES, M_SUM, M_JAC, N_ANC, DO_DELTAM><<<n_act*N_ANC*N_HIGH, BLK_RT>>>(
                n_act, N_hr, need_jac, thresh_high, d_al, d_awl, d_bl_bounds, d_bl_act, d_xin, d_wa, d_dwz, d_wc, d_dwcz,
                d_ta, d_sa, d_afa, d_cfa, d_tgas, d_tray, d_rb2, d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb,
                d_rm, d_drzm, d_dram, d_drssam, d_drdzm2);
        } else {
            k_all_wl_base_hyper<<<((size_t)n_act*N_hr+255)/256, 256>>>(
                n_act, N_hr, need_jac, fit_micro, d_al, d_xin, d_tgas, d_tray, d_strat2s, d_zl, d_chap, d_rb2, d_wlhr, d_sza, d_vza, d_raa,
                d_rb, d_drz, d_dra, d_drA, d_drssa, d_drddz);
            k_assemble_anchor_hyper<M_MODES, N_ANC, DO_DELTAM><<<(n_act*N_ANC+127)/128, 128>>>(
                n_act, N_hr, need_jac, fit_micro, d_al, d_awl, d_xin, d_tgas, d_tray, d_zl, d_chap, d_rb2, d_wlhr, d_sza, d_vza, d_raa,
                d_ta, d_sa, d_afa, d_wa, d_dwz, d_dwddz, d_ab, d_alba, d_tmsa, d_dtz, d_dta, d_dtssa, d_dtdz);
            if constexpr (USE_VEC3) {
                k_doubling_low_aer_vec3<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3*MAX_AER_L_V3, 128>>>(
                    n_act, N_hr, need_jac, thresh_low, d_al, d_awl, d_ab, d_xin, d_wa, d_tgas, d_tray, d_rb2, d_u, d_dp, d_dm, d_dmus, d_gsf,
                    d_Raer, d_Taer, d_dRaer, d_dTaer);
                k_sos_low_vec3_adjoint<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3, 128>>>(
                    n_act, need_jac, d_al, d_ab, d_xin, d_wa, d_dwz, d_ta, d_alba, d_chap, d_u,
                    d_Botc, d_BotE, d_Topc, d_TopE, d_Raer, d_Taer, d_dRaer, d_dTaer,
                    d_rm, d_drA_a, d_drzm, d_dram);
            } else {
                k_doubling_low_aer_hyper<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3*MAX_AER_L, BLK_RT>>>(
                    n_act, N_hr, need_jac, fit_micro, thresh_low, d_al, d_awl, d_ab, d_xin, d_wa, d_tgas, d_tray, d_rb2, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb,
                    d_Raer, d_Taer, d_dRaer, d_dTaer, d_dRssa, d_dTssa);
                k_sos_low_hyper_adjoint<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3, BLK_SOS>>>(
                    n_act, need_jac, fit_micro, d_al, d_ab, d_xin, d_wa, d_dwz, d_dwddz, d_ta, d_alba, d_chap, d_u,
                    d_Botc, d_BotE, d_Topc, d_TopE, d_Raer, d_Taer, d_dRaer, d_dTaer,
                    d_rm, d_drA_a, d_drzm, d_dram, d_dRssa, d_dTssa, d_drssam, d_drdzm2,
                    (dualband_mode && fit_sif >= 2 && need_jac) ? d_Fv_anc : nullptr);
                if (dualband_mode && fit_sif >= 2 && need_jac && has_row_isrf && d_ir_nat_wl) {
                    k_eval_sif_hr<N_ANC><<<n_act, 256>>>(
                        n_act, N_hr, 764.0f, 0.0f, d_al, d_awl, d_xin,
                        d_tgcol, d_tray, d_rsig, d_wlhr, d_vza, d_Fv_anc, d_Fv_hr);
                    k_convolve_sif_per_row<<<n_act, 128>>>(
                        n_act, N_hr, N_nom, dau2, (int)irh.n_gpx, (int)irh.n_cwl, (int)irh.n_dwl,
                        irh.dwl_min, 1.0f / irh.dwl_step, d_al, d_gpx, d_sza, d_wlhr, d_ir_nat_wl, d_ir_nat_n,
                        d_ir_nat_sol, d_ir_wlo, d_ir_whi, d_ir_cwlic, d_ir_cwltc, d_ir_peak, d_ir_u16,
                        d_Fv_hr, d_Ksif_A_tr);
                }
            }
            k_rt_high_hyper_adjoint<NG, M_MODES, M_SUM, M_JAC, N_ANC, DO_DELTAM><<<n_act*N_ANC*N_HIGH, BLK_RT>>>(
                n_act, N_hr, need_jac, fit_micro, thresh_high, d_al, d_awl, d_ab, d_xin, d_wa, d_dwz, d_dwddz, d_ta, d_sa, d_afa, d_tgas, d_tray, d_rb2,
                d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_rm, d_drzm, d_dram, d_drssam, d_drdzm2);
        }
        k_fourier_sum_hyper<M_MODES, M_SUM, M_JAC, N_ANC><<<(n_act*N_ANC+255)/256, 256>>>(
            n_act, need_jac, use_extra6, d_al, d_awl, d_wlhr, d_raa, d_rm, d_tmsa, d_drzm, d_dtz, d_dram, d_dta, d_drA_a, d_Ra, d_Ka,
            d_drssam, d_dtssa, d_drdzm2, d_dtdz);
        k_solve_rbf_hyper<N_ANC><<<n_act, 128>>>(n_act, N_hr, need_jac, use_extra6, d_al, d_awl, d_Ra, d_Ka, d_rb, d_drz, d_dra, d_drA, d_f4, d_rw, d_drssa, d_drddz);
        k_eval_rbf_hyper<N_ANC><<<dim3((N_hr+255)/256, n_act), 256>>>(n_act, N_hr, need_jac, use_extra6, d_al, d_awl, d_rw, d_rb, d_drz, d_dra, d_drA, d_f4, d_FKhr, d_drssa, d_drddz);
        const int stride = need_jac ? fk_stride : 1;
        if (has_oss_isrf) {
            k_convolve_oss_per_row<<<n_act, 128>>>(
                n_act, stride, N_hr, N_nom, (int)irh.n_gpx,
                d_al, d_gpx, d_ir_nat_n, d_oss_lo, d_oss_hi, d_oss_off, d_oss_wt, d_FKhr, d_out_compact);
        } else if (has_row_isrf) {
            k_convolve_isrf_per_row<<<n_act, 128>>>(
                n_act, stride, N_hr, N_nom, (int)irh.n_gpx, (int)irh.n_cwl, (int)irh.n_dwl,
                irh.dwl_min, 1.0f / irh.dwl_step, d_al, d_gpx, d_wlhr, d_ir_nat_wl, d_ir_nat_n, d_ir_solhr,
                d_ir_wlo, d_ir_whi, d_ir_cwlic, d_ir_cwltc, d_ir_peak, d_ir_u16, d_FKhr, d_out_compact);
        } else {
            CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N_nom, n_act * stride, N_hr, &one, d_Wisrf, N_nom, d_FKhr, N_hr, &zero, d_out_compact, N_nom));
        }
    };

    std::vector<uint8_t> hf(P_TILE, 1);
    std::vector<float> hgam(P_TILE, 0.02f);
    std::vector<int> hic0(P_TILE, 0), hal0(P_TILE);
    for (int i = 0; i < P_TILE; ++i) hal0[i] = i;

    // 4. Launch background HDF5 scanline streamer thread!
    float solar_758_ref = solar_nom.front();
    std::thread prod(s5p_h5::producer_stream_l1b, std::cref(l1b_path), std::cref(oidx), solar_758_ref, P_TILE, &ring,
                     std::cref(l1b_b5_path), b5idx.has_b5 ? &b5idx : nullptr,
                     (d_aux_spec != nullptr),
                     !irr6_full.empty() ? &irr6_full : nullptr,
                     !irr5_full.empty() ? &irr5_full : nullptr);

    double gpu_sec = 0.0;
    uint32_t done_px = 0;
    int r = 0;
    while (true) {
        {
            std::unique_lock<std::mutex> lk(ring.mtx);
            ring.cv_cons.wait(lk, [&] { return ring.ready[r]; });
        }
        s5p_h5::PinnedOrbitTile& sl = ring.slots[r];
        if (sl.eof) {
            std::lock_guard<std::mutex> lk(ring.mtx);
            ring.ready[r] = false;
            ring.cv_prod.notify_one();
            break;
        }
        int Pn = sl.count;
        auto tg0 = std::chrono::steady_clock::now();

        // Compact H2D
        CUDA_CHECK(cudaMemcpy(d_sza,     sl.sza,       Pn * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vza,     sl.vza,       Pn * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_raa,     sl.raa,       Pn * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_surfp,   sl.surf_p,    Pn * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_zsurfin, sl.z_surf_in, Pn * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Tmet,    sl.T_met,     (size_t)Pn * N_MET_P * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_aodp,    sl.aod_p,     Pn * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_albp,    sl.alb_p,     Pn * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gpx,     sl.gpx,       Pn * sizeof(int),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rawrad,  sl.raw_rad,   (size_t)Pn * n_ch_win * sizeof(float),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rawndb,  sl.raw_ndb,   (size_t)Pn * n_ch_win * sizeof(float),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rawql,   sl.raw_ql,    (size_t)Pn * n_ch_win * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_al, hal0.data(), Pn * sizeof(int), cudaMemcpyHostToDevice));

        // GPU-side per-pixel hydrostatic atmosphere builder & L1B spectral resampler!
        k_build_atmosphere<<<(Pn + 63) / 64, 64>>>(
            Pn, n_ref, bh.P_min, bh.P_max, bh.T_min, bh.T_max, c_rrs_prior, use_per_px_met, aer_ssa_prior, aer_dz_prior,
            d_surfp, d_zsurfin, d_Tmet, d_aodp, d_albp, d_zsurf, d_sp, d_sT, d_sdz, d_sna, d_zl, d_xc, d_xp);
        k_resample_l1b_spectra<<<Pn, 128>>>(
            Pn, N_nom, n_ch_win, dau2, has_row_isrf ? (int)irh.n_gpx : 0, d_gpx, d_sza, d_wlwin,
            d_rawrad, d_rawndb, d_rawql, d_wlnom, d_solnom, d_ir_nat_c0, d_ir_nat_n, d_ir_nat_sol, d_y, d_se);
        if (bilayer_mode) {
            k_init_bilayer_from_y<<<(Pn + 63) / 64, 64>>>(
                Pn, N_nom, d_y, d_se, d_wlnom, d_gpx, d_ir_nat_wl, d_ir_nat_n, d_xc, d_xp);
        }

        precompute_tile(Pn);

        if (need_b5) {
            if (b5idx.has_b5) {
                CUDA_CHECK(cudaMemcpy(d_rawrad_B, sl.raw_rad_b5, (size_t)Pn * b5idx.n_ch_win * sizeof(float),   cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_rawndb_B, sl.raw_ndb_b5, (size_t)Pn * b5idx.n_ch_win * sizeof(float),   cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_rawql_B,  sl.raw_ql_b5,  (size_t)Pn * b5idx.n_ch_win * sizeof(uint8_t), cudaMemcpyHostToDevice));
                k_resample_l1b_spectra<<<Pn, 128>>>(
                    Pn, N_nom_B, b5idx.n_ch_win, dau2, has_row_isrf_B ? (int)irhB.n_gpx : 0, d_gpx, d_sza, d_wlwin_B,
                    d_rawrad_B, d_rawndb_B, d_rawql_B, d_wlnom_B, d_solnom_B, d_irB_nat_c0, d_irB_nat_n, d_irB_nat_sol, d_y_B, d_se_B);
            } else {
                // --dualband-sim 1: generate physically exact O2-B observations on GPU with vegetation red edge!
                CUDA_CHECK(cudaMemcpy(d_opalh, sl.op_alh, Pn * sizeof(float), cudaMemcpyHostToDevice));
                k_make_sim_b5_truth_state<<<(Pn + 63) / 64, 64>>>(Pn, ln_aod_b5_shift, d_opalh, d_zsurf, d_aodp, d_albp, d_xb5);
                eval_band5_raw(Pn, false, d_xb5, d_FKtr_B);
                k_make_sim_b5_obs<<<((size_t)Pn*N_nom_B+255)/256, 256>>>(Pn, N_nom_B, done_px * 97u + 1337u, d_FKtr_B, 800.0f, d_y_B, d_se_B);
            }
            if (dualband_mode) {
                k_init_dualband_b5_state<<<(Pn + 63) / 64, 64>>>(Pn, N_nom_B, d_y_B, d_se_B, d_xc, d_xp);
            }
        }
        if (d_y_uv && !uv_refl_grid.empty()) {
            std::vector<float> h_yuv((size_t)Pn * N_UV, 0.0f), h_seuv((size_t)Pn * N_UV, 1e10f);
            for (int i = 0; i < Pn; ++i) {
                int sc = sl.scanline[i], gx = sl.gpx[i];
                if (sc >= 0 && sc < uv_nscan && gx >= 0 && gx < uv_ngpx) {
                    size_t base = ((size_t)sc * uv_ngpx + gx) * N_UV;
                    for (int iw = 0; iw < N_UV; ++iw) {
                        float rv = uv_refl_grid[base + iw], sv = uv_sig_grid[base + iw];
                        if (std::isfinite(rv) && rv > 0.0f && rv < 2.0f && std::isfinite(sv) && sv > 0.0f) {
                            h_yuv[(size_t)i * N_UV + iw] = rv;
                            h_seuv[(size_t)i * N_UV + iw] = sv * sv;
                        }
                    }
                }
            }
            CUDA_CHECK(cudaMemcpy(d_y_uv,  h_yuv.data(),  (size_t)Pn * N_UV * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_se_uv, h_seuv.data(), (size_t)Pn * N_UV * sizeof(float), cudaMemcpyHostToDevice));
        }
        if (auto_phase && d_aer_sp) {
            k_classify_aer_species<<<(Pn + 63) / 64, 64>>>(
                Pn, N_nom, need_b5 ? N_nom_B : 0, d_y, d_se,
                need_b5 ? d_y_B : nullptr, need_b5 ? d_se_B : nullptr,
                d_y_uv, d_se_uv, d_aer_sp);
        }
        if (clear_uv_mode) {
            k_init_clear_uv_extra<<<(Pn + 63) / 64, 64>>>(Pn, uv_ssa_prior, d_xc, d_sif_c, d_extra_p);
        }
        if (d_aux_spec && sl.aux_spec) {
            CUDA_CHECK(cudaMemcpy(d_aux_spec, sl.aux_spec, (size_t)Pn * 6 * sizeof(float), cudaMemcpyHostToDevice));
            for (int i = 0; i < Pn; ++i) {
                const float* ax = sl.aux_spec + (size_t)i * 6;
                if (ax[0] > 0.0f) { sum_a1obs += ax[1]; ++n_fs_a1; }
                if (ax[2] > 0.0f) { sum_h2o += ax[2]; ++n_fs_h2o; }
                if (ax[5] > -2.0f) { sum_ndvi += ax[5]; ++n_fs_ndvi; }
            }
            if (d_uv_probe && !uv_probe_grid.empty()) {
                std::vector<float> h_uvp((size_t)Pn * 2, NAN);
                for (int i = 0; i < Pn; ++i) {
                    int sc = sl.scanline[i], gx = sl.gpx[i];
                    if (sc >= 0 && sc < uv_nscan && gx >= 0 && gx < uv_ngpx) {
                        size_t b = ((size_t)sc * uv_ngpx + gx) * 2;
                        h_uvp[i*2+0] = uv_probe_grid[b + 0];
                        h_uvp[i*2+1] = uv_probe_grid[b + 1];
                        if (std::isfinite(h_uvp[i*2+0]) && std::isfinite(h_uvp[i*2+1])) {
                            sum_ring += h_uvp[i*2+0]; sum_o4 += h_uvp[i*2+1]; ++n_fs_uvp;
                        }
                    }
                }
                CUDA_CHECK(cudaMemcpy(d_uv_probe, h_uvp.data(), (size_t)Pn * 2 * sizeof(float), cudaMemcpyHostToDevice));
            }
            k_apply_fullspec_priors<<<(Pn + 63) / 64, 64>>>(
                Pn, oidx.pure_l1b, dualband_mode, bilayer_mode, fit_ring,
                d_aux_spec, d_uv_probe, d_sza, d_vza, d_zsurf, d_Tmet, d_xc, d_xp);
        }
        if (surf_map.loaded && d_alb_isa) {
            CUDA_CHECK(cudaMemcpy(d_lat_t, sl.lat, Pn * sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_lon_t, sl.lon, Pn * sizeof(float), cudaMemcpyHostToDevice));
            s5p_surf::k_apply_surfmap_adaptive<<<(Pn + 63) / 64, 64>>>(
                Pn, oidx.pure_l1b, bilayer_mode,
                d_surf_a758, d_surf_brdf, d_surf_a1, d_surf_cnt,
                d_lat_t, d_lon_t, d_vza, d_gpx, d_zsurf, d_aodp,
                d_xc, d_xp, d_alb_isa, h_isa[2]);
        }
        if (d_bd4_feat || d_bd7_feat) {
            if (d_bd4_feat) {
                std::vector<float> h4((size_t)Pn * 4, NAN);
                for (int i = 0; i < Pn; ++i) {
                    int sc = sl.scanline[i], gx = sl.gpx[i];
                    if (sc >= 0 && sc < bd4_grid.n_scan && gx >= 0 && gx < bd4_grid.n_gpx) {
                        const float* src = bd4_grid.feat4.data() + ((size_t)sc * bd4_grid.n_gpx + gx) * 4;
                        for (int k = 0; k < 4; ++k) h4[i*4+k] = src[k];
                        if (std::isfinite(src[3])) { sum_blue_r += src[2]; sum_o4_477 += src[3]; ++n_bd4_v; }
                    }
                }
                CUDA_CHECK(cudaMemcpy(d_bd4_feat, h4.data(), (size_t)Pn * 4 * sizeof(float), cudaMemcpyHostToDevice));
            }
            if (d_bd7_feat) {
                std::vector<float> h7((size_t)Pn * 2, NAN);
                for (int i = 0; i < Pn; ++i) {
                    int sc = sl.scanline[i], gx = sl.gpx[i];
                    if (sc >= 0 && sc < bd7_grid.n_scan && gx >= 0 && gx < bd7_grid.n_gpx) {
                        const float* src = bd7_grid.feat2.data() + ((size_t)sc * bd7_grid.n_gpx + gx) * 2;
                        h7[i*2+0] = src[0]; h7[i*2+1] = src[1];
                        if (std::isfinite(src[0])) {
                            sum_r2313 += src[0];
                            if (std::isfinite(src[1])) sum_tco += src[1];
                            ++n_bd7_v;
                        }
                    }
                }
                CUDA_CHECK(cudaMemcpy(d_bd7_feat, h7.data(), (size_t)Pn * 2 * sizeof(float), cudaMemcpyHostToDevice));
            }
            k_apply_bd4_swir_priors<<<(Pn + 63) / 64, 64>>>(
                Pn, auto_phase, bilayer_mode, d_bd4_feat, d_bd7_feat, d_zsurf, d_xc, d_xp, d_aer_sp);
        }
        CUDA_CHECK(cudaMemcpy(d_uvaai_t, sl.uv_aai, Pn * sizeof(float), cudaMemcpyHostToDevice));
        if (warm_start_req && !bilayer_mode) {
            warmstart::k_warmstart_mlp<<<(Pn + 63) / 64, 64>>>(
                Pn, N_nom, d_y, d_se, d_wlnom, d_gpx, d_ir_nat_wl, d_ir_nat_n,
                d_sza, d_vza, d_zsurf, d_uvaai_t, d_xc, NX);
        }
        if (cloud_ctx.loaded && d_ctx3d) {
            std::vector<float> h_ctx((size_t)Pn * 4, 0.0f);
            for (int i = 0; i < Pn; ++i) {
                int sc = sl.scanline[i], gx = sl.gpx[i];
                if (sc >= 0 && sc < cloud_ctx.n_scan && gx >= 0 && gx < cloud_ctx.n_gpx) {
                    const float* src = cloud_ctx.ctx4.data() + ((size_t)sc * cloud_ctx.n_gpx + gx) * 4;
                    h_ctx[i*4+0] = src[0]; h_ctx[i*4+1] = src[1]; h_ctx[i*4+2] = src[2]; h_ctx[i*4+3] = src[3];
                }
            }
            CUDA_CHECK(cudaMemcpy(d_ctx3d, h_ctx.data(), (size_t)Pn * 4 * sizeof(float), cudaMemcpyHostToDevice));
        }
        if (bilayer_mb_mode) {
            k_init_bl_multiband<<<(Pn + 63) / 64, 64>>>(
                Pn, has_uv_obs, fit_cf, uv_ssa_prior, d_y_uv, d_se_uv, d_albp, d_xc, d_xp, d_cf_c, d_cf_p, d_ctx3d);
        }

        if (!do_retrieve) {
            eval_compact(Pn, false, d_xc, d_FKtr);
            CUDA_CHECK(cudaMemcpy(h_xo, d_xc, Pn * NX * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_zsurf, d_zsurf, Pn * 4, cudaMemcpyDeviceToHost));
            for (int i = 0; i < Pn; ++i) { h_chi2[i] = 0.0f; h_ic[i] = 0; }
            memset(h_diag, 0, Pn * 7 * sizeof(float));
            memset(h_cov4, 0, Pn * 16 * sizeof(float));
            if (write_spectra) {
                k_extract_f_nom_cal<<<(Pn*N_nom+255)/256, 256>>>(Pn, N_nom, 1, d_FKtr, d_xc, d_wlnom, d_rring, d_Fonly, d_gpx, d_ir_nat_wl, d_ir_nat_n);
                CUDA_CHECK(cudaMemcpy(h_Fout, d_Fonly, (size_t)Pn * N_nom * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_Yout, d_y,     (size_t)Pn * N_nom * 4, cudaMemcpyDeviceToHost));
            }
        } else {
            CUDA_CHECK(cudaMemcpy(d_af,  hf.data(),   Pn,     cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_gam, hgam.data(), Pn * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ic,  hic0.data(), Pn * 4, cudaMemcpyHostToDevice));

            int n_act = Pn;
            if (selective_5band) {
                // PASS 1: Fast O2-A OE across ALL tile pixels (~2,100-3,500 px/s)
                k_pack_band6_state<<<(Pn + 63) / 64, 64>>>(Pn, d_al, d_xc, d_xb5);
                k_pack_band6_state<<<(Pn + 63) / 64, 64>>>(Pn, d_al, d_xp, d_xp_b6);
                eval_compact(Pn, true, d_xb5, d_FKtr);
                k_scatter_fk_nom<<<(Pn*fk_stride*N_nom+255)/256, 256>>>(Pn, N_nom, fk_stride, d_al, d_FKtr, d_FKnom);
                int p1_iters = std::min(max_iter, warm_start_req ? 3 : 4);
                for (int it = 0; it < p1_iters && n_act > 0; ++it) {
                    bool nj = (it + 1 < p1_iters);
                    k_oe_propose_compact<<<n_act, 128>>>(n_act, N_nom, fk_stride, d_al, d_y, d_se, d_FKnom, d_wlnom, d_rring, d_xb5, d_xp_b6, d_isa, d_gam, d_cc, d_chi2, d_xt, d_gpx, d_ir_nat_wl, d_ir_nat_n, false, d_alb_isa);
                    eval_compact(n_act, nj, d_xt, d_FKtr);
                    k_oe_accept_compact<<<n_act, 128>>>(n_act, N_nom, fk_stride, nj ? fk_stride : 1, d_al, d_af, d_y, d_se, d_wlnom, d_rring, d_FKnom, d_FKtr, d_xb5, d_xt, d_xp_b6, d_isa, d_cc, d_chi2, d_gam, d_ic, d_gpx, d_ir_nat_wl, d_ir_nat_n, false, d_alb_isa);
                    k_compact_active<<<1, 1>>>(Pn, d_af, d_al, d_na);
                    CUDA_CHECK(cudaMemcpy(&n_act, d_na, 4, cudaMemcpyDeviceToHost));
                }
                k_unpack_b6_to_dual<<<(Pn + 63) / 64, 64>>>(Pn, d_xb5, d_xc);
                if (!nc_out_path.empty()) {
                    k_oe_posterior_diagnostics<<<Pn, 128>>>(Pn, N_nom, fk_stride, d_se, d_FKnom, d_wlnom, d_rring, d_xb5, d_isa, d_diag_p1, d_cov4_p1, d_gpx, d_ir_nat_wl, d_ir_nat_n, d_alb_isa);
                }
                // PASS 2: Upgrade ONLY plumes (AAI>=0.60), bright deserts (A0>=0.28), or high-chi2 pixels to full 5-Band Joint OE!
                k_select_5band_mask<<<(Pn + 63) / 64, 64>>>(Pn, d_xc, d_chi2, d_uvaai_t, d_af, d_sel5);
                CUDA_CHECK(cudaMemcpy(d_gam, hgam.data(), Pn * 4, cudaMemcpyHostToDevice));
                k_compact_active<<<1, 1>>>(Pn, d_af, d_al, d_na);
                CUDA_CHECK(cudaMemcpy(&n_act, d_na, 4, cudaMemcpyDeviceToHost));
                n_sel5_tot += (size_t)n_act;
                if (n_act > 0) {
                    k_pack_band6_state<<<(n_act + 63) / 64, 64>>>(n_act, d_al, d_xc, d_xb5);
                    eval_compact(n_act, true, d_xb5, d_FKtr);
                    k_scatter_fk_nom<<<(n_act*fk_stride*N_nom+255)/256, 256>>>(n_act, N_nom, fk_stride, d_al, d_FKtr, d_FKnom);
                    eval_band5(n_act, true, d_xc, d_FKtr_B, clear_uv_mode ? d_sif_c : nullptr);
                    k_scatter_fk_nom<<<(n_act*fk_stride_B*N_nom_B+255)/256, 256>>>(n_act, N_nom_B, fk_stride_B, d_al, d_FKtr_B, d_FKnom_B);
                    if (clear_uv_mode) {
                        eval_uv_clear(n_act, true, d_xc, d_sif_c, d_FKuv_tr);
                        k_scatter_fk_nom<<<(n_act*uv_st*N_UV+255)/256, 256>>>(n_act, N_UV, uv_st, d_al, d_FKuv_tr, d_FKuv);
                    }
                    int p2_iters = std::min(max_iter, 4);
                    for (int it = 0; it < p2_iters && n_act > 0; ++it) {
                        bool nj = (it + 1 < p2_iters);
                        k_oe_propose_dualband<<<n_act, 128>>>(
                            n_act, N_nom, N_nom_B, d_al,
                            d_y, d_se, d_FKnom, d_wlnom, d_gpx, d_ir_nat_wl, d_ir_nat_n,
                            d_y_B, d_se_B, d_FKnom_B, d_wlnom_B, d_irB_nat_wl, d_irB_nat_n,
                            d_xc, d_xp, d_isa, d_gam, d_cc, d_chi2, d_xt,
                            fit_sif, d_Ksif_A, d_Ksif_B, d_sif_c, d_sif_t,
                            clear_uv_mode, d_y_uv, d_se_uv, d_FKuv, d_extra_p, d_alb_isa);
                        k_pack_band6_state<<<(n_act + 63) / 64, 64>>>(n_act, d_al, d_xt, d_xb5);
                        eval_compact(n_act, nj, d_xb5, d_FKtr);
                        eval_band5(n_act, nj, d_xt, d_FKtr_B, clear_uv_mode ? d_sif_t : nullptr);
                        if (clear_uv_mode) eval_uv_clear(n_act, nj, d_xt, d_sif_t, d_FKuv_tr);
                        k_oe_accept_dualband<<<n_act, 128>>>(
                            n_act, N_nom, N_nom_B, nj ? 5 : 1, d_al, d_af,
                            d_y, d_se, d_wlnom, d_gpx, d_ir_nat_wl, d_ir_nat_n, d_FKnom, d_FKtr,
                            d_y_B, d_se_B, d_wlnom_B, d_irB_nat_wl, d_irB_nat_n, d_FKnom_B, d_FKtr_B,
                            d_xc, d_xt, d_xp, d_isa, d_cc, d_chi2, d_gam, d_ic,
                            fit_sif, d_Ksif_A, nj ? d_Ksif_A_tr : d_Ksif_A,
                            d_Ksif_B, nj ? d_Ksif_B_tr : d_Ksif_B, d_sif_c, d_sif_t,
                            clear_uv_mode, nj ? 6 : 1, d_y_uv, d_se_uv, d_FKuv, d_FKuv_tr, d_extra_p, d_alb_isa);
                        k_compact_active<<<1, 1>>>(Pn, d_af, d_al, d_na);
                        CUDA_CHECK(cudaMemcpy(&n_act, d_na, 4, cudaMemcpyDeviceToHost));
                    }
                }
                if (!nc_out_path.empty()) {
                    k_oe_posterior_dualband<<<Pn, 128>>>(
                        Pn, N_nom, N_nom_B, d_se, d_FKnom, d_wlnom, d_gpx, d_ir_nat_wl, d_ir_nat_n,
                        d_se_B, d_FKnom_B, d_wlnom_B, d_irB_nat_wl, d_irB_nat_n, d_xc, d_isa, d_diag, d_cov4,
                        fit_sif, d_Ksif_A, d_Ksif_B,
                        clear_uv_mode, d_y_uv, d_se_uv, d_FKuv, d_alb_isa);
                    k_merge_selected_post<<<(Pn + 63) / 64, 64>>>(Pn, d_sel5, d_diag, d_diag_p1, d_cov4, d_cov4_p1);
                    CUDA_CHECK(cudaMemcpy(h_diag, d_diag_p1, Pn * 7 * 4,  cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_cov4, d_cov4_p1, Pn * 16 * 4, cudaMemcpyDeviceToHost));
                }
            } else {
            if (dualband_mode) {
                if (fit_sif > 0) {
                    CUDA_CHECK(cudaMemset(d_sif_c, 0, (size_t)Pn * 3 * sizeof(float)));
                    CUDA_CHECK(cudaMemset(d_sif_t, 0, (size_t)Pn * 3 * sizeof(float)));
                }
                k_pack_band6_state<<<(n_act + 63) / 64, 64>>>(n_act, d_al, d_xc, d_xb5);
                eval_compact(n_act, true, d_xb5, d_FKtr);
                if (fit_sif >= 2) CUDA_CHECK(cudaMemcpy(d_Ksif_A, d_Ksif_A_tr, (size_t)Pn * N_nom * sizeof(float), cudaMemcpyDeviceToDevice));
            } else if (bilayer_mb_mode) {
                k_pack_bl_b6<<<(n_act + 63) / 64, 64>>>(n_act, d_al, d_xc, d_xb5);
                eval_compact(n_act, true, d_xb5, d_FKtr);
            } else {
                eval_compact(n_act, true, d_xc, d_FKtr);
            }
            k_scatter_fk_nom<<<(n_act*fk_stride*N_nom+255)/256, 256>>>(n_act, N_nom, fk_stride, d_al, d_FKtr, d_FKnom);
            if (fit_cf) {
                eval_clear_A(n_act, true, d_xc, d_FKclr_A_tr);
                k_scatter_fk_nom<<<(n_act*5*N_nom+255)/256, 256>>>(n_act, N_nom, 5, d_al, d_FKclr_A_tr, d_FKclr_A);
            }
            if (need_b5) {
                eval_band5(n_act, true, d_xc, d_FKtr_B, clear_uv_mode ? d_sif_c : nullptr);
                k_scatter_fk_nom<<<(n_act*fk_stride_B*N_nom_B+255)/256, 256>>>(n_act, N_nom_B, fk_stride_B, d_al, d_FKtr_B, d_FKnom_B);
                if (dualband_mode && fit_sif >= 1) CUDA_CHECK(cudaMemcpy(d_Ksif_B, d_Ksif_B_tr, (size_t)Pn * N_nom_B * sizeof(float), cudaMemcpyDeviceToDevice));
                if (fit_cf) {
                    eval_clear_B(n_act, true, d_xc, d_FKclr_B_tr);
                    k_scatter_fk_nom<<<(n_act*5*N_nom_B+255)/256, 256>>>(n_act, N_nom_B, 5, d_al, d_FKclr_B_tr, d_FKclr_B);
                }
            }
            if (has_uv_obs) {
                if (clear_uv_mode) {
                    eval_uv_clear(n_act, true, d_xc, d_sif_c, d_FKuv_tr);
                } else {
                    eval_uv(n_act, true, d_xc, d_cf_c, d_FKuv_tr);
                }
                k_scatter_fk_nom<<<(n_act*uv_st*N_UV+255)/256, 256>>>(n_act, N_UV, uv_st, d_al, d_FKuv_tr, d_FKuv);
            }

            for (int it = 0; it < max_iter && n_act > 0; ++it) {
                bool nj = (it + 1 < max_iter);
                if (bilayer_mb_mode) {
                    k_oe_propose_bl_mb<<<n_act, 128>>>(
                        n_act, N_nom, N_nom_B, need_b5, has_uv_obs, fit_uv_ssa, d_al,
                        d_y, d_se, d_FKnom, d_wlnom, d_gpx, d_ir_nat_wl, d_ir_nat_n,
                        d_y_B, d_se_B, d_FKnom_B, d_wlnom_B, d_irB_nat_wl, d_irB_nat_n,
                        d_y_uv, d_se_uv, d_FKuv,
                        d_xc, d_xp, d_isa, d_gam, d_cc, d_chi2, d_xt,
                        fit_cf, d_FKclr_A, d_FKclr_B, d_cf_c, d_cf_p, d_cf_t, d_ctx3d);
                    k_pack_bl_b6<<<(n_act + 63) / 64, 64>>>(n_act, d_al, d_xt, d_xb5);
                    eval_compact(n_act, nj, d_xb5, d_FKtr);
                    if (fit_cf) eval_clear_A(n_act, nj, d_xt, d_FKclr_A_tr);
                    if (need_b5) {
                        eval_band5(n_act, nj, d_xt, d_FKtr_B);
                        if (fit_cf) eval_clear_B(n_act, nj, d_xt, d_FKclr_B_tr);
                    }
                    if (has_uv_obs) eval_uv(n_act, nj, d_xt, d_cf_t, d_FKuv_tr);
                    k_oe_accept_bl_mb<<<n_act, 128>>>(
                        n_act, N_nom, N_nom_B, nj ? 7 : 1, nj ? uv_st : 1, need_b5, has_uv_obs, d_al, d_af,
                        d_y, d_se, d_wlnom, d_gpx, d_ir_nat_wl, d_ir_nat_n, d_FKnom, d_FKtr,
                        d_y_B, d_se_B, d_wlnom_B, d_irB_nat_wl, d_irB_nat_n, d_FKnom_B, d_FKtr_B,
                        d_y_uv, d_se_uv, d_FKuv, d_FKuv_tr,
                        d_xc, d_xt, d_xp, d_isa, d_cc, d_chi2, d_gam, d_ic,
                        fit_cf, nj ? 5 : 1, d_FKclr_A, d_FKclr_A_tr, d_FKclr_B, d_FKclr_B_tr, d_cf_c, d_cf_t, d_cf_p, d_ctx3d);
                } else if (dualband_mode) {
                    k_oe_propose_dualband<<<n_act, 128>>>(
                        n_act, N_nom, N_nom_B, d_al,
                        d_y, d_se, d_FKnom, d_wlnom, d_gpx, d_ir_nat_wl, d_ir_nat_n,
                        d_y_B, d_se_B, d_FKnom_B, d_wlnom_B, d_irB_nat_wl, d_irB_nat_n,
                        d_xc, d_xp, d_isa, d_gam, d_cc, d_chi2, d_xt,
                        fit_sif, d_Ksif_A, d_Ksif_B, d_sif_c, d_sif_t,
                        clear_uv_mode, d_y_uv, d_se_uv, d_FKuv, d_extra_p, d_alb_isa);
                    k_pack_band6_state<<<(n_act + 63) / 64, 64>>>(n_act, d_al, d_xt, d_xb5);
                    eval_compact(n_act, nj, d_xb5, d_FKtr);
                    eval_band5(n_act, nj, d_xt, d_FKtr_B, clear_uv_mode ? d_sif_t : nullptr);
                    if (clear_uv_mode) eval_uv_clear(n_act, nj, d_xt, d_sif_t, d_FKuv_tr);
                    k_oe_accept_dualband<<<n_act, 128>>>(
                        n_act, N_nom, N_nom_B, nj ? 5 : 1, d_al, d_af,
                        d_y, d_se, d_wlnom, d_gpx, d_ir_nat_wl, d_ir_nat_n, d_FKnom, d_FKtr,
                        d_y_B, d_se_B, d_wlnom_B, d_irB_nat_wl, d_irB_nat_n, d_FKnom_B, d_FKtr_B,
                        d_xc, d_xt, d_xp, d_isa, d_cc, d_chi2, d_gam, d_ic,
                        fit_sif, d_Ksif_A, nj ? d_Ksif_A_tr : d_Ksif_A,
                        d_Ksif_B, nj ? d_Ksif_B_tr : d_Ksif_B, d_sif_c, d_sif_t,
                        clear_uv_mode, nj ? 6 : 1, d_y_uv, d_se_uv, d_FKuv, d_FKuv_tr, d_extra_p, d_alb_isa);
                } else {
                    k_oe_propose_compact<<<n_act, 128>>>(n_act, N_nom, fk_stride, d_al, d_y, d_se, d_FKnom, d_wlnom, d_rring, d_xc, d_xp, d_isa, d_gam, d_cc, d_chi2, d_xt, d_gpx, d_ir_nat_wl, d_ir_nat_n, bilayer_mode, d_alb_isa);
                    eval_compact(n_act, nj, d_xt, d_FKtr);
                    k_oe_accept_compact<<<n_act, 128>>>(n_act, N_nom, fk_stride, nj ? fk_stride : 1, d_al, d_af, d_y, d_se, d_wlnom, d_rring, d_FKnom, d_FKtr, d_xc, d_xt, d_xp, d_isa, d_cc, d_chi2, d_gam, d_ic, d_gpx, d_ir_nat_wl, d_ir_nat_n, bilayer_mode, d_alb_isa);
                }
                k_compact_active<<<1, 1>>>(Pn, d_af, d_al, d_na);
                CUDA_CHECK(cudaMemcpy(&n_act, d_na, 4, cudaMemcpyDeviceToHost));
            }
            if (!nc_out_path.empty()) {
                if (bilayer_mb_mode) {
                    k_oe_posterior_bl_mb<<<Pn, 128>>>(
                        Pn, N_nom, N_nom_B, need_b5, has_uv_obs, fit_uv_ssa,
                        d_se, d_FKnom, d_wlnom, d_gpx, d_ir_nat_wl, d_ir_nat_n,
                        d_se_B, d_FKnom_B, d_wlnom_B, d_irB_nat_wl, d_irB_nat_n,
                        d_se_uv, d_FKuv, d_xc, d_isa, d_diag, d_cov4,
                        fit_cf, d_FKclr_A, d_FKclr_B, d_cf_c, d_ctx3d);
                } else if (dualband_mode) {
                    k_oe_posterior_dualband<<<Pn, 128>>>(
                        Pn, N_nom, N_nom_B, d_se, d_FKnom, d_wlnom, d_gpx, d_ir_nat_wl, d_ir_nat_n,
                        d_se_B, d_FKnom_B, d_wlnom_B, d_irB_nat_wl, d_irB_nat_n, d_xc, d_isa, d_diag, d_cov4,
                        fit_sif, d_Ksif_A, d_Ksif_B,
                        clear_uv_mode, d_y_uv, d_se_uv, d_FKuv, d_alb_isa);
                } else {
                    k_oe_posterior_diagnostics<<<Pn, 128>>>(Pn, N_nom, fk_stride, d_se, d_FKnom, d_wlnom, d_rring, d_xc, d_isa, d_diag, d_cov4, d_gpx, d_ir_nat_wl, d_ir_nat_n, d_alb_isa);
                }
                CUDA_CHECK(cudaMemcpy(h_diag, d_diag, Pn * 7 * 4,  cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_cov4, d_cov4, Pn * 16 * 4, cudaMemcpyDeviceToHost));
            }
            } // end !selective_5band
            CUDA_CHECK(cudaMemcpy(h_xo,    d_xc,    Pn * NX * 4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_zsurf, d_zsurf, Pn * 4,      cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_chi2,  d_chi2,  Pn * 4,      cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ic,    d_ic,    Pn * 4,      cudaMemcpyDeviceToHost));
            if (h_sif && d_sif_c) CUDA_CHECK(cudaMemcpy(h_sif, d_sif_c, Pn * 3 * 4, cudaMemcpyDeviceToHost));
            if (h_cf  && d_cf_c)  CUDA_CHECK(cudaMemcpy(h_cf,  d_cf_c,  Pn * 4,     cudaMemcpyDeviceToHost));
            if (auto_phase && d_aer_sp) CUDA_CHECK(cudaMemcpy(h_aer_sp.data(), d_aer_sp, Pn, cudaMemcpyDeviceToHost));
            if (write_spectra) {
                k_extract_f_nom_cal<<<(Pn*N_nom+255)/256, 256>>>(Pn, N_nom, fk_stride, d_FKnom, d_xc, d_wlnom, d_rring, d_Fonly, d_gpx, d_ir_nat_wl, d_ir_nat_n);
                CUDA_CHECK(cudaMemcpy(h_Fout, d_Fonly, (size_t)Pn * N_nom * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_Yout, d_y,     (size_t)Pn * N_nom * 4, cudaMemcpyDeviceToHost));
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        gpu_sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();

        // Stream binary .orbitout records + optional CF-NetCDF4 records
        for (int i = 0; i < Pn; ++i) {
            if (auto_phase) { if (h_aer_sp[i] == 0) ++n_sp_dust; else ++n_sp_smoke; }
            if (clear_uv_mode && h_sif) {
                sum_auv += h_sif[i*3+0]; sum_ssa388 += h_sif[i*3+1]; sum_dalp += h_sif[i*3+2]; ++n_cuv_tot;
            }
            float z_agl = h_xo[i*NX+0], z_amsl = z_agl + h_zsurf[i], aod_r = expf(h_xo[i*NX+1]);
            if (fout) {
                float rec[15] = {
                    (float)sl.scanline[i], (float)sl.gpx[i], sl.lat[i], sl.lon[i],
                    h_zsurf[i], sl.op_alh[i], z_amsl, z_agl,
                    aod_r, h_xo[i*NX+2], h_xo[i*NX+3],
                    h_xo[i*NX+4], h_xo[i*NX+5], h_chi2[i], (float)h_ic[i]
                };
                fwrite(rec, sizeof(float), 15, fout);
                if (write_spectra) {
                    fwrite(h_Yout + (size_t)i * N_nom, sizeof(float), N_nom, fout);
                    fwrite(h_Fout + (size_t)i * N_nom, sizeof(float), N_nom, fout);
                }
            }
            if (!nc_out_path.empty()) {
                nc4_out::PixelResultRecord r{};
                r.scanline = sl.scanline[i]; r.gpx = sl.gpx[i];
                r.lat = sl.lat[i]; r.lon = sl.lon[i];
                r.z_surf_km = h_zsurf[i]; r.op_alh_km = sl.op_alh[i];
                r.z_amsl_km = z_amsl; r.z_agl_km = z_agl;
                r.aod = aod_r; r.A0 = h_xo[i*NX+2]; r.A1 = h_xo[i*NX+3];
                r.c_rrs = h_xo[i*NX+4]; r.dl_nm = h_xo[i*NX+5];
                if (bilayer_mode) {
                    r.aer_ssa = has_uv_obs ? h_xo[i*NX+3] : AER_SSA_DEF; r.aer_dz_km = AER_DZ_DEF;
                    r.cld_amsl_km = h_xo[i*NX+6] + h_zsurf[i];
                    r.cld_cod = expf(h_xo[i*NX+7]);
                    r.cld_cf = (h_cf && fit_cf) ? h_cf[i] : NAN;
                } else {
                    r.aer_ssa = (clear_uv_mode && h_sif) ? h_sif[i*3+1] : h_xo[i*NX+6];
                    r.aer_dz_km = h_xo[i*NX+7];
                    r.cld_amsl_km = NAN; r.cld_cod = NAN; r.cld_cf = NAN;
                }
                r.sif_687_mw = (!clear_uv_mode && h_sif && fit_sif >= 1) ? h_sif[i*3+0] : NAN;
                r.sif_760_mw = (!clear_uv_mode && h_sif && fit_sif >= 2) ? h_sif[i*3+1] : NAN;
                r.chi2_dof = h_chi2[i]; r.n_iter = h_ic[i];
                r.sig_alh_km = h_diag[i*7+0]; r.sig_aod = h_diag[i*7+1];
                r.sig_A0 = h_diag[i*7+2]; r.sig_A1 = h_diag[i*7+3];
                r.ak_alh = h_diag[i*7+4]; r.ak_aod = h_diag[i*7+5]; r.dfs = h_diag[i*7+6];
                memcpy(r.cov4x4, h_cov4 + i*16, 16 * sizeof(float));
                // Compute formal continuous qa_value [0..1] & processing_quality_flags
                uint32_t pqf = nc4_out::PQF_SUCCESS;
                float q = 1.0f;
                if (r.n_iter >= max_iter) { pqf |= nc4_out::PQF_MAX_ITER; q *= 0.85f; }
                if (r.chi2_dof > 400.0f)  { pqf |= nc4_out::PQF_HIGH_CHI2; q *= 0.50f; }
                else if (r.chi2_dof > 150.0f) { q *= 0.80f; }
                if (r.dfs < 1.2f || r.ak_alh < 0.25f) { pqf |= nc4_out::PQF_LOW_DFS; q *= 0.65f; }
                if (z_agl >= 12.4f) { pqf |= nc4_out::PQF_BOUND_CLIPPED; q *= 0.65f; }
                else if (z_agl <= 0.11f) { pqf |= nc4_out::PQF_BOUND_CLIPPED; q *= 0.92f; }
                if (sl.glint_risk[i]) { pqf |= nc4_out::PQF_SUNGLINT_RISK; q *= 0.70f; }
                if (oidx.pure_l1b)    { pqf |= nc4_out::PQF_PURE_L1B_SCREEN; }
                if (bilayer_mode)     { pqf |= nc4_out::PQF_BILAYER_AAC; }
                if constexpr (USE_VEC3) { pqf |= nc4_out::PQF_VECTOR_RT; }
                // Native Pure-L1B White-Cirrus / Thin-Cloud Gate (ZERO L2__CLOUD!):
                // Elevated retrieved layer (>= 3.8 km AMSL) with zero UV aerosol absorption (AAI < 0.35),
                // or optically thin elevated layer (AOD < 0.30 & AAI < 0.50) -> white ice cirrus, not smoke/dust!
                if (!bilayer_mode && oidx.has_uv_screen && std::isfinite(sl.uv_aai[i])) {
                    if ((z_amsl >= 3.8f && sl.uv_aai[i] < 0.35f) ||
                        (z_amsl >= 3.8f && aod_r < 0.30f && sl.uv_aai[i] < 0.50f)) {
                        pqf |= nc4_out::PQF_CIRRUS_SUSPECT;
                        q *= 0.25f;
                    }
                }
                // Native Pure-L1B 2.3 um SWIR Snow/Ice Mask (NDSI: Band-4 490nm vs Band-7 2313nm — ZERO L2!):
                // Snow/sea-ice is bright at 490 nm (>0.25) and pitch dark at 2.3 um (<0.09); desert sand is bright at 2.3 um (~0.39).
                if (!bilayer_mode && bd4_grid.loaded && bd7_grid.loaded) {
                    int sc = r.scanline, gx = r.gpx;
                    if (sc >= 0 && sc < bd4_grid.n_scan && gx >= 0 && gx < bd4_grid.n_gpx &&
                        sc < bd7_grid.n_scan && gx < bd7_grid.n_gpx) {
                        float r490  = bd4_grid.feat4[((size_t)sc * bd4_grid.n_gpx + gx) * 4 + 1];
                        float r2313 = bd7_grid.feat2[((size_t)sc * bd7_grid.n_gpx + gx) * 2 + 0];
                        if (std::isfinite(r490) && std::isfinite(r2313) && r490 > 0.25f && r2313 < 0.09f) {
                            float ndsi = (r490 - r2313) / fmaxf(1e-4f, r490 + r2313);
                            if (ndsi > 0.55f && (fabsf(r.lat) > 35.0f || r.z_surf_km > 2.2f)) {
                                pqf |= nc4_out::PQF_SNOW_ICE;
                                q *= 0.30f;
                                ++n_snow_flagged;
                            }
                        }
                    }
                }
                r.qa_val = q; r.pqf = pqf;
                nc_recs.push_back(r);
            }
        }
        done_px += (uint32_t)Pn;

        // Release slot back to producer thread immediately!
        {
            std::lock_guard<std::mutex> lk(ring.mtx);
            ring.ready[r] = false;
        }
        ring.cv_prod.notify_one();
        r ^= 1;
    }

    prod.join();

    double wall_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
    if (fout) {
        ohdr.P_total = done_px;
        ohdr.elapsed_gpu_sec = (float)gpu_sec;
        ohdr.elapsed_wall_sec = (float)wall_sec;
        ohdr.throughput_gpu_px_s = (float)((double)done_px / std::max(1e-9, gpu_sec));
        fseek(fout, 0, SEEK_SET);
        fwrite(&ohdr, sizeof(OrbitOutHeader), 1, fout);
    }
    if (!nc_out_path.empty()) {
        if (cloud_3d_adj_req || spatial_mrf_req) {
            swath_mrf::apply_swath_post_physics_gpu(
                oidx.n_scan, oidx.n_gpx, cloud_3d_adj_req, spatial_mrf_req,
                oidx.cld_mask, oidx.uv_aai_full, nc_recs);
        }
        if (twolayer_req && !bilayer_mode) {
            twolayer::run_twolayer_decomposition_gpu(
                oidx.n_scan, oidx.n_gpx, oidx.uv_aai_full,
                bd4_grid.feat4, bd4_grid.n_scan, bd4_grid.n_gpx,
                oidx.sza_full, oidx.vza_full, nc_recs);
        }
        nc4_out::write_cf_netcdf4(nc_out_path, oidx.n_scan, oidx.n_gpx, nc_recs,
                                  mode_name, USE_VEC3 ? 3 : 1, met_src, l1b_path, oidx.pure_l1b, gpu_sec, wall_sec, oidx.esd_au, bilayer_mode);
    }
    if (selective_5band) {
        printf("[SELECTIVE-5B] Upgraded %zu/%u pixels (%.1f%%) to full 5-Band Joint OE\n",
               n_sel5_tot, done_px, 100.0 * n_sel5_tot / std::max(1u, done_px));
    }
    if (n_snow_flagged > 0) {
        printf("[SNOW-NDSI] Native 2.3um SWIR NDSI flagged %zu snow/sea-ice pixels (PQF_SNOW_ICE)\n", n_snow_flagged);
    }

    if (auto_phase) {
        printf("[PHASE-AUTO] Optical species breakdown: %zu spheroid_dust (%.1f%%) | %zu mie_smoke (%.1f%%)\n",
               n_sp_dust, 100.0 * n_sp_dust / std::max<size_t>(1, n_sp_dust + n_sp_smoke),
               n_sp_smoke, 100.0 * n_sp_smoke / std::max<size_t>(1, n_sp_dust + n_sp_smoke));
    }
    if (clear_uv_mode && n_cuv_tot > 0) {
        printf("[CLEAR-UV] Mean retrieved live UV state (N=%zu): A_uv_388=%.4f, SSA_388=%.4f, d_alpha=%+.3f\n",
               n_cuv_tot, sum_auv / n_cuv_tot, sum_ssa388 / n_cuv_tot, sum_dalp / n_cuv_tot);
    }
    if (d_aux_spec && n_fs_a1 > 0) {
        printf("[FULL-SPEC] Raw-L1B diagnostics (N=%zu): mean A1_obs=%+.5f, tau_H2O=%.4f (N=%zu), NDVI=%+.3f (N=%zu), CaII_Ring=%+.4f & O4_360=%+.4f (N=%zu)\n",
               n_fs_a1, sum_a1obs / n_fs_a1,
               n_fs_h2o  ? (sum_h2o  / n_fs_h2o)  : 0.0, n_fs_h2o,
               n_fs_ndvi ? (sum_ndvi / n_fs_ndvi) : 0.0, n_fs_ndvi,
               n_fs_uvp  ? (sum_ring / n_fs_uvp)  : 0.0,
               n_fs_uvp  ? (sum_o4   / n_fs_uvp)  : 0.0, n_fs_uvp);
    }
    if (n_bd4_v > 0) {
        printf("[BD4-O4] Diagnostics (N=%zu): mean tau_O4_477=%+.5f, mean blue_ratio=%+.4f\n",
               n_bd4_v, sum_o4_477 / n_bd4_v, sum_blue_r / n_bd4_v);
    }
    if (n_bd7_v > 0) {
        printf("[BD7-SWIR] Diagnostics (N=%zu): mean r2313=%.4f, mean tau_CO_2328=%.4f\n",
               n_bd7_v, sum_r2313 / n_bd7_v, sum_tco / n_bd7_v);
    }
    printf("[DISAMAR-ORBIT-GPU] mode=%s stokes=%d task=%s P=%u tile=%d max_iter=%d met=%s pure_l1b=%d | GPU=%.3f s (%.2f ms/px = %.1f px/s) | total_wall=%.3f s (%.1f px/s, incl HDF5)\n",
           mode_name, USE_VEC3 ? 3 : 1, do_retrieve ? "retrieve" : "forward", done_px, P_TILE, max_iter, met_src.c_str(), oidx.pure_l1b ? 1 : 0,
           gpu_sec, 1000.0*gpu_sec/std::max(1u, done_px), done_px/std::max(1e-9, gpu_sec), wall_sec, done_px/std::max(1e-9, wall_sec));

    for (int s = 0; s < 2; ++s) {
        auto& sl = ring.slots[s];
        cudaFreeHost(sl.sza); cudaFreeHost(sl.vza); cudaFreeHost(sl.raa); cudaFreeHost(sl.surf_p); cudaFreeHost(sl.z_surf_in);
        cudaFreeHost(sl.aod_p); cudaFreeHost(sl.alb_p); cudaFreeHost(sl.lat); cudaFreeHost(sl.lon); cudaFreeHost(sl.op_alh);
        cudaFreeHost(sl.T_met); cudaFreeHost(sl.scanline); cudaFreeHost(sl.gpx); cudaFreeHost(sl.glint_risk);
        cudaFreeHost(sl.uv_aai); cudaFreeHost(sl.uv_ler388);
        cudaFreeHost(sl.raw_rad); cudaFreeHost(sl.raw_ndb); cudaFreeHost(sl.raw_ql);
        if (sl.raw_rad_b5) { cudaFreeHost(sl.raw_rad_b5); cudaFreeHost(sl.raw_ndb_b5); cudaFreeHost(sl.raw_ql_b5); }
        if (sl.aux_spec) cudaFreeHost(sl.aux_spec);
    }
    cudaFreeHost(h_xo); cudaFreeHost(h_zsurf); cudaFreeHost(h_chi2); cudaFreeHost(h_ic);
    if (h_sif) cudaFreeHost(h_sif);
    if (h_cf)  cudaFreeHost(h_cf);
    cudaFreeHost(h_diag); cudaFreeHost(h_cov4); cudaFreeHost(h_Fout); cudaFreeHost(h_Yout);
    cublasDestroy(cublas);
    cudaFree(d_Clut); cudaFree(d_Wisrf); cudaFree(d_wlhr); cudaFree(d_wlnom); cudaFree(d_solnom); cudaFree(d_rring);
    cudaFree(d_rsig); cudaFree(d_rb2); cudaFree(d_ca0); cudaFree(d_ca1); cudaFree(d_ca2); cudaFree(d_wlwin);
    cudaFree(d_sza); cudaFree(d_vza); cudaFree(d_raa); cudaFree(d_surfp); cudaFree(d_zsurfin); cudaFree(d_Tmet);
    cudaFree(d_aodp); cudaFree(d_albp); cudaFree(d_zsurf); cudaFree(d_gpx); cudaFree(d_diag); cudaFree(d_cov4);
    cudaFree(d_rawrad); cudaFree(d_rawndb); cudaFree(d_rawql);
    cudaFree(d_sp); cudaFree(d_sT); cudaFree(d_sdz); cudaFree(d_sna); cudaFree(d_zl);
    cudaFree(d_y); cudaFree(d_se); cudaFree(d_xc); cudaFree(d_xt); cudaFree(d_xp); cudaFree(d_isa);
    cudaFree(d_cc); cudaFree(d_chi2); cudaFree(d_gam); cudaFree(d_af); cudaFree(d_ic); cudaFree(d_al); cudaFree(d_na);
    cudaFree(d_awl); cudaFree(d_ab); cudaFree(d_B); cudaFree(d_sig); cudaFree(d_tgas); cudaFree(d_tray); cudaFree(d_strat2s);
    cudaFree(d_f4); cudaFree(d_tgcol); cudaFree(d_chap); cudaFree(d_u); cudaFree(d_dp); cudaFree(d_dm); cudaFree(d_dmus);
    cudaFree(d_pb); cudaFree(d_mb); cudaFree(d_rb); cudaFree(d_drz); cudaFree(d_dra); cudaFree(d_drA);
    cudaFree(d_ta); cudaFree(d_sa); cudaFree(d_afa); cudaFree(d_wa); cudaFree(d_dwz); cudaFree(d_alba);
    cudaFree(d_tmsa); cudaFree(d_dtz); cudaFree(d_dta);
    if (d_dwddz) cudaFree(d_dwddz);
    if (d_drssa) cudaFree(d_drssa);
    if (d_drddz) cudaFree(d_drddz);
    if (d_dtssa) cudaFree(d_dtssa);
    if (d_dtdz)  cudaFree(d_dtdz);
    if (d_dRssa) cudaFree(d_dRssa);
    if (d_dTssa) cudaFree(d_dTssa);
    if (d_drssam) cudaFree(d_drssam);
    if (d_drdzm2) cudaFree(d_drdzm2);
    if (d_cfa) cudaFree(d_cfa);
    if (d_wc) cudaFree(d_wc);
    if (d_dwcz) cudaFree(d_dwcz);
    if (d_bl_bounds) cudaFree(d_bl_bounds);
    if (d_bl_act) cudaFree(d_bl_act);
    if (d_Midc) cudaFree(d_Midc);
    if (d_MidE) cudaFree(d_MidE);
    if (d_Clut_B) {
        cudaFree(d_Clut_B); cudaFree(d_Wisrf_B); cudaFree(d_wlhr_B); cudaFree(d_wlnom_B); cudaFree(d_solnom_B);
        cudaFree(d_rsig_B); cudaFree(d_rb2_B); cudaFree(d_ca0_B); cudaFree(d_ca1_B); cudaFree(d_ca2_B);
        cudaFree(d_sig_B); cudaFree(d_tgas_B); cudaFree(d_tray_B); cudaFree(d_strat2s_B); cudaFree(d_f4_B); cudaFree(d_tgcol_B);
        cudaFree(d_awl_B); cudaFree(d_Botc_B); cudaFree(d_BotE_B); cudaFree(d_Topc_B); cudaFree(d_TopE_B);
        cudaFree(d_rb_B); cudaFree(d_drz_B); cudaFree(d_dra_B); cudaFree(d_drA_B);
        cudaFree(d_FKhr_B); cudaFree(d_FKnom_B); cudaFree(d_FKtr_B); cudaFree(d_y_B); cudaFree(d_se_B); cudaFree(d_xb5); cudaFree(d_opalh);
        if (d_Fv_anc) { cudaFree(d_Fv_anc); cudaFree(d_Fv_hr); cudaFree(d_Ksif_B); cudaFree(d_Ksif_B_tr); cudaFree(d_sif_c); cudaFree(d_sif_t); }
        if (d_Ksif_A) { cudaFree(d_Ksif_A); cudaFree(d_Ksif_A_tr); }
    }
    if (d_wlwin_B) { cudaFree(d_wlwin_B); cudaFree(d_rawrad_B); cudaFree(d_rawndb_B); cudaFree(d_rawql_B); }
    if (d_irB_solhr) {
        cudaFree(d_irB_solhr); cudaFree(d_irB_nat_wl); cudaFree(d_irB_nat_sol); cudaFree(d_irB_peak); cudaFree(d_irB_cwltc);
        cudaFree(d_irB_nat_c0); cudaFree(d_irB_nat_n); cudaFree(d_irB_wlo); cudaFree(d_irB_whi); cudaFree(d_irB_cwlic); cudaFree(d_irB_u16);
    }
    if (d_gsf) cudaFree(d_gsf);
    cudaFree(d_Botc); cudaFree(d_BotE); cudaFree(d_Topc); cudaFree(d_TopE);
    cudaFree(d_Raer); cudaFree(d_Taer); cudaFree(d_dRaer); cudaFree(d_dTaer);
    cudaFree(d_rm); cudaFree(d_drzm); cudaFree(d_dram); cudaFree(d_drA_a); cudaFree(d_Ra); cudaFree(d_Ka);
    if (d_ir_solhr)   cudaFree(d_ir_solhr);
    if (d_ir_nat_wl)  cudaFree(d_ir_nat_wl);
    if (d_ir_nat_sol) cudaFree(d_ir_nat_sol);
    if (d_ir_nat_c0)  cudaFree(d_ir_nat_c0);
    if (d_ir_nat_n)   cudaFree(d_ir_nat_n);
    if (d_y_uv)  { cudaFree(d_y_uv); cudaFree(d_se_uv); }
    if (d_FKuv)  { cudaFree(d_FKuv); cudaFree(d_FKuv_tr); }
    if (d_cf_c) { cudaFree(d_cf_c); cudaFree(d_cf_t); cudaFree(d_cf_p); cudaFree(d_FKclr_A); cudaFree(d_FKclr_A_tr); }
    if (d_ctx3d) cudaFree(d_ctx3d);
    if (d_aux_spec) cudaFree(d_aux_spec);
    if (d_uv_probe) cudaFree(d_uv_probe);
    if (d_surf_a758) { cudaFree(d_surf_a758); cudaFree(d_surf_brdf); cudaFree(d_surf_a1); cudaFree(d_surf_cnt); cudaFree(d_lat_t); cudaFree(d_lon_t); cudaFree(d_alb_isa); }
    if (d_bd4_feat) cudaFree(d_bd4_feat);
    if (d_bd7_feat) cudaFree(d_bd7_feat);
    if (d_uvaai_t)  cudaFree(d_uvaai_t);
    if (d_diag_p1)  cudaFree(d_diag_p1);
    if (d_cov4_p1)  cudaFree(d_cov4_p1);
    if (d_xp_b6)    cudaFree(d_xp_b6);
    if (d_sel5)     cudaFree(d_sel5);
    if (d_FKclr_B) { cudaFree(d_FKclr_B); cudaFree(d_FKclr_B_tr); }
    if (d_xb5 && !d_Clut_B) cudaFree(d_xb5);
    if (d_ir_peak)    cudaFree(d_ir_peak);
    if (d_ir_cwltc)   cudaFree(d_ir_cwltc);
    if (d_ir_wlo)     cudaFree(d_ir_wlo);
    if (d_ir_whi)     cudaFree(d_ir_whi);
    if (d_ir_cwlic)   cudaFree(d_ir_cwlic);
    if (d_ir_u16)     cudaFree(d_ir_u16);
    if (d_oss_lo)     cudaFree(d_oss_lo);
    if (d_oss_hi)     cudaFree(d_oss_hi);
    if (d_oss_off)    cudaFree(d_oss_off);
    if (d_oss_wt)     cudaFree(d_oss_wt);
    cudaFree(d_rw); cudaFree(d_FKhr); cudaFree(d_FKnom); cudaFree(d_FKtr); cudaFree(d_Fonly);
}
#endif // HAVE_HDF5

#include "osse_identifiability.cuh"

int main(int argc, char** argv) {
    std::string in_path, l1b_path, l2_path, cloud_path, met_path, dem_path, lut_path, isrf_path, l1b_b5_path, lut_b5_path, isrf_b5_path, l1b_b3_path, ir_uvn_path, uv_cache_out, uv_bin_path, out_path, nc_out_path, osse_out_path, mode = "warp6", task = "retrieve", phase_mode = "hg";
    std::string build_surf_dir, surf_map_out, surf_map_path, l1b_b4_path, l1b_b7_path, ir_sir_path;
    int max_iter = 6, tile = 256, max_pixels = 0, stokes_dim = 1, osse_n_per_regime = 0, fit_sif = 0;
    bool write_spectra = true, fit_ring = false, fit_shift = true, fit_ssa = false, fit_dz = false, bilayer_mode = false, dualband_sim = false, fit_uv_ssa = false, fit_cf = false, clear_uv = false, cloud_ctx = false, full_spec = false;
    bool warm_start = false, selective_5band = false, spatial_mrf = false, cloud_3d_adj = false, twolayer = false;
    bool use_au_scale = true, use_per_px_met = true, use_row_isrf = true, test_vector = false;
    float cli_tlow = -1.0f, cli_thigh = -1.0f, qa_min = 0.5f, cloud_refl_max = 0.44f, angstrom_exp = 1.5f;
    float aer_ssa_prior = AER_SSA_DEF, aer_dz_prior = AER_DZ_DEF;
    float uv_ssa_prior = 0.87f, uv_aae = 2.0f, uv_surf_alb = 0.05f, aai_min = -999.0f, uv_ler_max = 0.34f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if      (a == "--in"  && i+1 < argc) in_path  = argv[++i];
        else if (a == "--l1b" && i+1 < argc) l1b_path = argv[++i];
        else if (a == "--l1b-b5" && i+1 < argc) l1b_b5_path = argv[++i];
        else if (a == "--l2"  && i+1 < argc) l2_path  = argv[++i];
        else if (a == "--cloud" && i+1 < argc) cloud_path = argv[++i];
        else if (a == "--met" && i+1 < argc) met_path = argv[++i];
        else if (a == "--dem" && i+1 < argc) dem_path = argv[++i];
        else if (a == "--aai-min" && i+1 < argc) aai_min = (float)atof(argv[++i]);
        else if (a == "--uv-ler-max" && i+1 < argc) uv_ler_max = (float)atof(argv[++i]);
        else if (a == "--lut" && i+1 < argc) lut_path = argv[++i];
        else if (a == "--lut-b5" && i+1 < argc) lut_b5_path = argv[++i];
        else if (a == "--isrf" && i+1 < argc) isrf_path = argv[++i];
        else if (a == "--isrf-b5" && i+1 < argc) isrf_b5_path = argv[++i];
        else if (a == "--use-row-isrf" && i+1 < argc) use_row_isrf = (atoi(argv[++i]) != 0);
        else if (a == "--out" && i+1 < argc) out_path = argv[++i];
        else if (a == "--nc-out" && i+1 < argc) nc_out_path = argv[++i];
        else if (a == "--mode" && i+1 < argc) mode = argv[++i];
        else if (a == "--stokes" && i+1 < argc) stokes_dim = atoi(argv[++i]);
        else if (a == "--test-vector") test_vector = true;
        else if (a == "--task" && i+1 < argc) task = argv[++i];
        else if (a == "--max-iter" && i+1 < argc) max_iter = atoi(argv[++i]);
        else if (a == "--tile" && i+1 < argc) tile = atoi(argv[++i]);
        else if (a == "--max-pixels" && i+1 < argc) max_pixels = atoi(argv[++i]);
        else if (a == "--bbox" && i+1 < argc) {
            float b0, b1, b2, b3;
            if (sscanf(argv[++i], "%f,%f,%f,%f", &b0, &b1, &b2, &b3) == 4) {
                s5p_h5::g_cli_bbox = {true, b0, b1, b2, b3};
                printf("[BBOX] Regional scanline/pixel filter enabled: lat=[%.2f..%.2f], lon=[%.2f..%.2f]\n", b0, b1, b2, b3);
            }
        }
        else if (a == "--qa-min" && i+1 < argc) qa_min = (float)atof(argv[++i]);
        else if (a == "--cloud-refl-max" && i+1 < argc) cloud_refl_max = (float)atof(argv[++i]);
        else if (a == "--write-spectra" && i+1 < argc) write_spectra = (atoi(argv[++i]) != 0);
        else if (a == "--fit-ring" && i+1 < argc) fit_ring = (atoi(argv[++i]) != 0);
        else if (a == "--fit-shift" && i+1 < argc) fit_shift = (atoi(argv[++i]) != 0);
        else if (a == "--fit-ssa" && i+1 < argc) fit_ssa = (atoi(argv[++i]) != 0);
        else if (a == "--fit-dz"  && i+1 < argc) fit_dz  = (atoi(argv[++i]) != 0);
        else if (a == "--fit-sif" && i+1 < argc) fit_sif = atoi(argv[++i]);
        else if (a == "--bilayer" && i+1 < argc) bilayer_mode = (atoi(argv[++i]) != 0);
        else if (a == "--l1b-b3" && i+1 < argc) l1b_b3_path = argv[++i];
        else if (a == "--ir-uvn" && i+1 < argc) ir_uvn_path = argv[++i];
        else if (a == "--uv-cache-out" && i+1 < argc) uv_cache_out = argv[++i];
        else if (a == "--clear-uv" && i+1 < argc) clear_uv = (atoi(argv[++i]) != 0);
        else if (a == "--cloud-ctx" && i+1 < argc) cloud_ctx = (atoi(argv[++i]) != 0);
        else if (a == "--full-spec" && i+1 < argc) full_spec = (atoi(argv[++i]) != 0);
        else if (a == "--build-surf-map" && i+1 < argc) build_surf_dir = argv[++i];
        else if (a == "--surf-map-out" && i+1 < argc) surf_map_out = argv[++i];
        else if (a == "--surf-map" && i+1 < argc) surf_map_path = argv[++i];
        else if (a == "--l1b-b4" && i+1 < argc) l1b_b4_path = argv[++i];
        else if (a == "--l1b-b7" && i+1 < argc) l1b_b7_path = argv[++i];
        else if (a == "--ir-sir" && i+1 < argc) ir_sir_path = argv[++i];
        else if (a == "--warm-start" && i+1 < argc) warm_start = (atoi(argv[++i]) != 0);
        else if (a == "--selective-5band" && i+1 < argc) selective_5band = (atoi(argv[++i]) != 0);
        else if (a == "--spatial-mrf" && i+1 < argc) spatial_mrf = (atoi(argv[++i]) != 0);
        else if (a == "--cloud-3d-adj" && i+1 < argc) cloud_3d_adj = (atoi(argv[++i]) != 0);
        else if (a == "--twolayer" && i+1 < argc) twolayer = (atoi(argv[++i]) != 0);
        else if (a == "--uv-bin" && i+1 < argc) uv_bin_path = argv[++i];
        else if (a == "--uv-ssa" && i+1 < argc) uv_ssa_prior = (float)atof(argv[++i]);
        else if (a == "--uv-aae" && i+1 < argc) uv_aae = (float)atof(argv[++i]);
        else if (a == "--fit-uv-ssa" && i+1 < argc) fit_uv_ssa = (atoi(argv[++i]) != 0);
        else if (a == "--fit-cf" && i+1 < argc) fit_cf = (atoi(argv[++i]) != 0);
        else if (a == "--phase" && i+1 < argc) phase_mode = argv[++i];
        else if (a == "--uv-surf-alb" && i+1 < argc) uv_surf_alb = (float)atof(argv[++i]);
        else if (a == "--osse-sweep" && i+1 < argc) osse_n_per_regime = atoi(argv[++i]);
        else if (a == "--osse-out" && i+1 < argc) osse_out_path = argv[++i];
        else if (a == "--dualband-sim" && i+1 < argc) dualband_sim = (atoi(argv[++i]) != 0);
        else if (a == "--angstrom" && i+1 < argc) angstrom_exp = (float)atof(argv[++i]);
        else if (a == "--aer-ssa" && i+1 < argc) aer_ssa_prior = (float)atof(argv[++i]);
        else if (a == "--aer-dz"  && i+1 < argc) aer_dz_prior  = (float)atof(argv[++i]);
        else if (a == "--au-scale" && i+1 < argc) use_au_scale = (atoi(argv[++i]) != 0);
        else if (a == "--use-met" && i+1 < argc) use_per_px_met = (atoi(argv[++i]) != 0);
        else if (a == "--thresh-low" && i+1 < argc) cli_tlow = (float)atof(argv[++i]);
        else if (a == "--thresh-high" && i+1 < argc) cli_thigh = (float)atof(argv[++i]);
        else if (a == "--help" || a == "-h") {
            printf("Usage:\n"
                   "  Native S5P Orbit HDF5 mode (local .nc OR zero-disk s3://eodata/Sentinel-5P/... URLs!):\n"
                   "    disamar-swath-gpu --l1b <RA_BD6.nc|s3://...> [--l2 <AER_LH.nc|s3://...>] [--cloud <CLOUD.nc>]\n"
                   "                      [--l1b-b5 <RA_BD5.nc>] [--l1b-b3 <RA_BD3.nc>] [--l1b-b4 <RA_BD4.nc>] [--l1b-b7 <RA_BD7.nc>]\n"
                   "                      [--ir-uvn <IR_UVN.nc>] [--ir-sir <IR_SIR.nc>] [--met <orbit.metbin>] [--dem <dem.bin>]\n"
                   "                      [--surf-map <surf.surfmap>] [--build-surf-map <dir> --surf-map-out <out.surfmap>]\n"
                   "                      [--lut <o2a_bundle.bin>] [--isrf <band6_isrf_448.bin>] [--out <out.orbitout>] [--nc-out <out.nc>]\n"
                   "                      [--mode warp6|warp4_oss|warp6_oss|balanced8|gold10] [--stokes 1|3] [--tile 256|512]\n"
                   "                      [--phase hg|mie_smoke|mie_dust|spheroid_dust|auto] [--clear-uv 0|1] [--selective-5band 0|1]\n"
                   "                      [--full-spec 0|1] [--spatial-mrf 0|1] [--cloud-3d-adj 0|1] [--twolayer 0|1] [--warm-start 0|1]\n"
                   "                      [--aai-min -999] [--uv-ler-max 0.34] [--qa-min 0.5] [--max-pixels 0] [--max-iter 6]\n"
                   "                      [--bbox lat_min,lat_max,lon_min,lon_max]\n"
                   "                      [--bilayer 0|1] [--cloud-ctx 0|1] [--fit-cf 0|1] [--fit-uv-ssa 0|1] [--fit-sif 0|1|2]\n"
                   "                      [--fit-ssa 0|1] [--fit-dz 0|1] [--fit-shift 1] [--fit-ring 0] [--use-row-isrf 1]\n"
                   "                      [--write-spectra 0] [--osse-sweep N] [--test-vector]\n"
                   "  Packed .swath mode:\n"
                   "    disamar-swath-gpu --in <in.swath> --out <out.swathout> [--mode ...] [--tile 128]\n");
            return 0;
        }
    }

    float hg_chi[34], cld_chi[34], aer_p181[181] = {0};
    int aer_use_lut = 0;
    for (int l = 0; l < 34; ++l) {
        hg_chi[l]  = (float)pow((double)AER_G, (double)l);
        cld_chi[l] = (float)pow((double)CLD_G, (double)l);
    }
    if (phase_mode == "mie_smoke") {
        aer_use_lut = 1;
        memcpy(hg_chi,   H_MIE_SMOKE_CHI,  sizeof(hg_chi));
        memcpy(aer_p181, H_MIE_SMOKE_P181, sizeof(aer_p181));
        printf("[PHASE] Exact Bohren-Huffman Mie fine-mode smoke (g=%.4f, P(180)=%.3f)\n", hg_chi[1], aer_p181[180]);
    } else if (phase_mode == "mie_dust") {
        aer_use_lut = 1;
        memcpy(hg_chi,   H_MIE_DUST_CHI,  sizeof(hg_chi));
        memcpy(aer_p181, H_MIE_DUST_P181, sizeof(aer_p181));
        printf("[PHASE] Exact Bohren-Huffman Mie coarse-mode dust (g=%.4f, P(180)=%.3f)\n", hg_chi[1], aer_p181[180]);
    } else if (phase_mode == "spheroid_dust") {
        aer_use_lut = 1;
        memcpy(hg_chi,   H_SPHEROID_DUST_CHI,  sizeof(hg_chi));
        memcpy(aer_p181, H_SPHEROID_DUST_P181, sizeof(aer_p181));
        printf("[PHASE] Non-Spherical Mineral Dust Spheroids (Volten/Dubovik, g=%.4f, P(120)=%.3f, P(180)=%.3f)\n",
               hg_chi[1], aer_p181[120], aer_p181[180]);
    } else if (phase_mode == "auto") {
        aer_use_lut = 1;
        memcpy(hg_chi,   H_MIE_SMOKE_CHI,  sizeof(hg_chi));
        memcpy(aer_p181, H_MIE_SMOKE_P181, sizeof(aer_p181));
        int auto_flag = 1;
        float sp_chi[2][34], sp_p181[2][181];
        memcpy(sp_chi[0],  H_SPHEROID_DUST_CHI,  sizeof(sp_chi[0]));
        memcpy(sp_chi[1],  H_MIE_SMOKE_CHI,      sizeof(sp_chi[1]));
        memcpy(sp_p181[0], H_SPHEROID_DUST_P181, sizeof(sp_p181[0]));
        memcpy(sp_p181[1], H_MIE_SMOKE_P181,     sizeof(sp_p181[1]));
        CUDA_CHECK(cudaMemcpyToSymbol(c_aer_auto_phase, &auto_flag, sizeof(int)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_aer_chi_sp,     sp_chi,     sizeof(sp_chi)));
        CUDA_CHECK(cudaMemcpyToSymbol(c_aer_p181_sp,    sp_p181,    sizeof(sp_p181)));
        printf("[PHASE] Per-pixel optical auto species: spheroid_dust (alpha=0.30, AAE=2.2) vs mie_smoke (alpha=1.50, AAE=1.4)\n");
    } else if (phase_mode != "hg") {
        fprintf(stderr, "Unknown --phase '%s' (expected hg, mie_smoke, mie_dust, spheroid_dust, or auto)\n", phase_mode.c_str());
        return 1;
    }
    bool auto_phase = (phase_mode == "auto");
    CUDA_CHECK(cudaMemcpyToSymbol(c_hg_chi,        hg_chi,       sizeof(hg_chi)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_cld_chi,       cld_chi,      sizeof(cld_chi)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_aer_use_lut,   &aer_use_lut, sizeof(int)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_aer_phase_lut, aer_p181,     sizeof(aer_p181)));

    if (osse_n_per_regime > 0) {
        if (lut_path.empty()) lut_path = "cache/o2a_static_bundle.bin";
        if (lut_b5_path.empty()) lut_b5_path = "cache/o2b_static_bundle.bin";
        if (osse_out_path.empty()) osse_out_path = "out/osse_identifiability/osse_sweep.bin";
        float tl = (cli_tlow > 0) ? cli_tlow : 3.0e-4f, th = (cli_thigh > 0) ? cli_thigh : 1.0e-3f;
        run_osse_identifiability_sweep<6, 12, 6, 5, 16, true>(
            osse_n_per_regime, lut_path, lut_b5_path, osse_out_path, max_iter, std::min(tile, 128),
            angstrom_exp, uv_ssa_prior, uv_aae, uv_surf_alb, tl, th);
        return 0;
    }

    if (test_vector) {
        float *d_iqu = nullptr, h_iqu[9] = {0};
        CUDA_CHECK(cudaMalloc(&d_iqu, 9 * sizeof(float)));
        k_test_cds_vec3<<<3, 128>>>(d_iqu);
        CUDA_CHECK(cudaMemcpy(h_iqu, d_iqu, 9 * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_iqu));
        const float ref_I[3] = {0.19252f, 0.22598f, 0.31320f};
        const float ref_Q[3] = {-0.11392f, 0.06887f, 0.00677f};
        const float phis[3]  = {0.0f, 90.0f, 180.0f};
        printf("[VEC3-TEST] Coulson-Dave-Sekera (1960) Pure Rayleigh Benchmark (tau=1.0, rho=0, mu0=0.6, muv=0.8):\n");
        for (int k = 0; k < 3; ++k) {
            float ph = phis[k] * DEG2RAD;
            float I = h_iqu[0] + 2.0f*(h_iqu[3]*cosf(ph) + h_iqu[6]*cosf(2.0f*ph));
            float Q = h_iqu[1] + 2.0f*(h_iqu[4]*cosf(ph) + h_iqu[7]*cosf(2.0f*ph));
            float U = 2.0f*(h_iqu[5]*sinf(ph) + h_iqu[8]*sinf(2.0f*ph));
            printf("  phi=%5.1f deg | GPU I_CDS=%.5f (ref %.5f, diff %+.5f) | Q_CDS=%+.5f (ref %+.5f) | U_CDS=%+.5f\n",
                   phis[k], 0.6f*I, ref_I[k], 0.6f*I - ref_I[k], 0.6f*Q, ref_Q[k], 0.6f*U);
        }
        return 0;
    }

    bool do_retrieve = (task != "forward");

    if (!build_surf_dir.empty()) {
#ifndef HAVE_HDF5
        fprintf(stderr, "Error: binary built without libhdf5 support\n");
        return 1;
#else
        if (ir_uvn_path.empty() || surf_map_out.empty()) {
            fprintf(stderr, "Error: --build-surf-map requires --ir-uvn <IR_UVN.nc> and --surf-map-out <out.surfmap>\n");
            return 1;
        }
        // Load BAND6_IRRADIANCE wavelength grid & irradiance directly from IR_UVN
        hid_t fir = s5p_s3::open_h5_readonly(ir_uvn_path, H5P_DEFAULT);
        if (fir < 0) { fprintf(stderr, "[SURF14] Cannot open IR_UVN: %s\n", ir_uvn_path.c_str()); return 1; }
        std::vector<hsize_t> di_e;
        std::vector<float> irr6;
        bool ok_i = s5p_b47::read_nd_f32(fir, "/BAND6_IRRADIANCE/STANDARD_MODE/OBSERVATIONS/irradiance", di_e, irr6);
        H5Fclose(fir);
        if (!ok_i || di_e.size() < 2) { fprintf(stderr, "[SURF14] Missing BAND6_IRRADIANCE\n"); return 1; }
        int irr_ng = (int)di_e[di_e.size() - 2], irr_nc = (int)di_e[di_e.size() - 1];
        return s5p_surf::build_surfmap_from_dir(build_surf_dir, irr6, irr_ng, irr_nc, surf_map_out) ? 0 : 1;
#endif
    }

    if (!l1b_path.empty()) {
#ifndef HAVE_HDF5
        fprintf(stderr, "Error: binary built without libhdf5 support (rebuild via build.sh with hdf5.h installed)\n");
        return 1;
#else
        if (out_path.empty() && nc_out_path.empty()) {
            fprintf(stderr, "Error: at least one of --out or --nc-out is required with --l1b\n"); return 1;
        }
        if (lut_path.empty()) {
            std::string exe_dir = ".";
            std::string av0(argv[0]);
            size_t sl = av0.find_last_of("/\\");
            if (sl != std::string::npos) exe_dir = av0.substr(0, sl);
            bool want_oss = (mode == "warp4_oss" || mode == "warp6_oss");
            const std::string lut_name = want_oss ? "o2a_oss_bundle.bin" : "o2a_static_bundle.bin";
            const std::string cands[] = {
                "cache/" + lut_name,
                exe_dir + "/../cache/" + lut_name,
                exe_dir + "/cache/" + lut_name,
                "cache/o2a_static_bundle.bin"
            };
            lut_path = cands[0];
            for (const auto& c : cands) {
                FILE* tf = fopen(c.c_str(), "rb");
                if (tf) { fclose(tf); lut_path = c; break; }
            }
        }
        if (use_row_isrf && isrf_path.empty()) {
            std::string exe_dir = ".";
            std::string av0(argv[0]);
            size_t sl = av0.find_last_of("/\\");
            if (sl != std::string::npos) exe_dir = av0.substr(0, sl);
            const std::string icands[] = {
                "cache/band6_isrf_448.bin",
                exe_dir + "/../cache/band6_isrf_448.bin",
                exe_dir + "/cache/band6_isrf_448.bin"
            };
            for (const auto& c : icands) {
                FILE* tf = fopen(c.c_str(), "rb");
                if (tf) { fclose(tf); isrf_path = c; break; }
            }
        }
        if (!use_row_isrf) isrf_path.clear();
        if ((!l1b_b5_path.empty() || dualband_sim) && lut_b5_path.empty()) {
            std::string exe_dir = "."; std::string av0(argv[0]); size_t sl = av0.find_last_of("/\\");
            if (sl != std::string::npos) exe_dir = av0.substr(0, sl);
            const std::string cands[] = { "cache/o2b_static_bundle.bin", exe_dir + "/../cache/o2b_static_bundle.bin", exe_dir + "/cache/o2b_static_bundle.bin" };
            lut_b5_path = cands[0];
            for (const auto& c : cands) { FILE* tf = fopen(c.c_str(), "rb"); if (tf) { fclose(tf); lut_b5_path = c; break; } }
        }
        if (use_row_isrf && !l1b_b5_path.empty() && isrf_b5_path.empty()) {
            std::string exe_dir = "."; std::string av0(argv[0]); size_t sl = av0.find_last_of("/\\");
            if (sl != std::string::npos) exe_dir = av0.substr(0, sl);
            const std::string cands[] = { "cache/band5_isrf_448.bin", exe_dir + "/../cache/band5_isrf_448.bin", exe_dir + "/cache/band5_isrf_448.bin" };
            for (const auto& c : cands) { FILE* tf = fopen(c.c_str(), "rb"); if (tf) { fclose(tf); isrf_b5_path = c; break; } }
        }
        FILE* fout = nullptr;
        if (!out_path.empty()) {
            fout = fopen(out_path.c_str(), "wb");
            if (!fout) { perror("fopen --out"); return 1; }
        }
        if (dem_path.empty()) {
            if (FILE* fd = fopen("cache/global_dem_025deg.bin", "rb")) { fclose(fd); dem_path = "cache/global_dem_025deg.bin"; }
        }
        if (stokes_dim == 3) {
            float tl = (cli_tlow > 0) ? cli_tlow : 3.0e-4f, th = (cli_thigh > 0) ? cli_thigh : 1.0e-3f;
            run_orbit_hdf5_engine<6, 12, 6, 5, 16, true, true>(l1b_path, l2_path, cloud_path, met_path, dem_path, lut_path, isrf_path, l1b_b5_path, lut_b5_path, isrf_b5_path, l1b_b3_path, ir_uvn_path, uv_cache_out, uv_bin_path, uv_ssa_prior, uv_aae, fit_uv_ssa, fit_cf, uv_surf_alb, clear_uv, auto_phase, cloud_ctx, full_spec, surf_map_path, l1b_b4_path, l1b_b7_path, ir_sir_path, aai_min, uv_ler_max, warm_start, selective_5band, spatial_mrf, cloud_3d_adj, twolayer, nc_out_path, fout, do_retrieve, max_iter, tile, write_spectra, qa_min, max_pixels, fit_ring, fit_shift, fit_ssa, fit_dz, bilayer_mode, dualband_sim, angstrom_exp, fit_sif, aer_ssa_prior, aer_dz_prior, use_au_scale, use_per_px_met, cloud_refl_max, tl, th, 3, "warp6_vec3");
        } else if (mode == "warp4_oss") {
            float tl = (cli_tlow > 0) ? cli_tlow : 3.0e-4f, th = (cli_thigh > 0) ? cli_thigh : 1.0e-3f;
            run_orbit_hdf5_engine<4, 8, 4, 3, 16, true>(l1b_path, l2_path, cloud_path, met_path, dem_path, lut_path, isrf_path, l1b_b5_path, lut_b5_path, isrf_b5_path, l1b_b3_path, ir_uvn_path, uv_cache_out, uv_bin_path, uv_ssa_prior, uv_aae, fit_uv_ssa, fit_cf, uv_surf_alb, clear_uv, auto_phase, cloud_ctx, full_spec, surf_map_path, l1b_b4_path, l1b_b7_path, ir_sir_path, aai_min, uv_ler_max, warm_start, selective_5band, spatial_mrf, cloud_3d_adj, twolayer, nc_out_path, fout, do_retrieve, max_iter, tile, write_spectra, qa_min, max_pixels, fit_ring, fit_shift, fit_ssa, fit_dz, bilayer_mode, dualband_sim, angstrom_exp, fit_sif, aer_ssa_prior, aer_dz_prior, use_au_scale, use_per_px_met, cloud_refl_max, tl, th, 5, "warp4_oss");
        } else if (mode == "warp6_oss") {
            float tl = (cli_tlow > 0) ? cli_tlow : 3.0e-4f, th = (cli_thigh > 0) ? cli_thigh : 1.0e-3f;
            run_orbit_hdf5_engine<6, 12, 4, 3, 16, true>(l1b_path, l2_path, cloud_path, met_path, dem_path, lut_path, isrf_path, l1b_b5_path, lut_b5_path, isrf_b5_path, l1b_b3_path, ir_uvn_path, uv_cache_out, uv_bin_path, uv_ssa_prior, uv_aae, fit_uv_ssa, fit_cf, uv_surf_alb, clear_uv, auto_phase, cloud_ctx, full_spec, surf_map_path, l1b_b4_path, l1b_b7_path, ir_sir_path, aai_min, uv_ler_max, warm_start, selective_5band, spatial_mrf, cloud_3d_adj, twolayer, nc_out_path, fout, do_retrieve, max_iter, tile, write_spectra, qa_min, max_pixels, fit_ring, fit_shift, fit_ssa, fit_dz, bilayer_mode, dualband_sim, angstrom_exp, fit_sif, aer_ssa_prior, aer_dz_prior, use_au_scale, use_per_px_met, cloud_refl_max, tl, th, 6, "warp6_oss");
        } else if (mode == "warp6_pca12") {
            float tl = (cli_tlow > 0) ? cli_tlow : 3.0e-4f, th = (cli_thigh > 0) ? cli_thigh : 1.0e-3f;
            run_orbit_hdf5_engine<6, 12, 6, 5, 12, true>(l1b_path, l2_path, cloud_path, met_path, dem_path, lut_path, isrf_path, l1b_b5_path, lut_b5_path, isrf_b5_path, l1b_b3_path, ir_uvn_path, uv_cache_out, uv_bin_path, uv_ssa_prior, uv_aae, fit_uv_ssa, fit_cf, uv_surf_alb, clear_uv, auto_phase, cloud_ctx, full_spec, surf_map_path, l1b_b4_path, l1b_b7_path, ir_sir_path, aai_min, uv_ler_max, warm_start, selective_5band, spatial_mrf, cloud_3d_adj, twolayer, nc_out_path, fout, do_retrieve, max_iter, tile, write_spectra, qa_min, max_pixels, fit_ring, fit_shift, fit_ssa, fit_dz, bilayer_mode, dualband_sim, angstrom_exp, fit_sif, aer_ssa_prior, aer_dz_prior, use_au_scale, use_per_px_met, cloud_refl_max, tl, th, 4, "warp6_pca12");
        } else if (mode == "warp6") {
            float tl = (cli_tlow > 0) ? cli_tlow : 3.0e-4f, th = (cli_thigh > 0) ? cli_thigh : 1.0e-3f;
            run_orbit_hdf5_engine<6, 12, 6, 5, 16, true>(l1b_path, l2_path, cloud_path, met_path, dem_path, lut_path, isrf_path, l1b_b5_path, lut_b5_path, isrf_b5_path, l1b_b3_path, ir_uvn_path, uv_cache_out, uv_bin_path, uv_ssa_prior, uv_aae, fit_uv_ssa, fit_cf, uv_surf_alb, clear_uv, auto_phase, cloud_ctx, full_spec, surf_map_path, l1b_b4_path, l1b_b7_path, ir_sir_path, aai_min, uv_ler_max, warm_start, selective_5band, spatial_mrf, cloud_3d_adj, twolayer, nc_out_path, fout, do_retrieve, max_iter, tile, write_spectra, qa_min, max_pixels, fit_ring, fit_shift, fit_ssa, fit_dz, bilayer_mode, dualband_sim, angstrom_exp, fit_sif, aer_ssa_prior, aer_dz_prior, use_au_scale, use_per_px_met, cloud_refl_max, tl, th, 0, "warp6");
        } else if (mode == "balanced8") {
            float tl = (cli_tlow > 0) ? cli_tlow : 2.0e-4f, th = (cli_thigh > 0) ? cli_thigh : 5.0e-4f;
            run_orbit_hdf5_engine<8, 16, 8, 6, 16, true>(l1b_path, l2_path, cloud_path, met_path, dem_path, lut_path, isrf_path, l1b_b5_path, lut_b5_path, isrf_b5_path, l1b_b3_path, ir_uvn_path, uv_cache_out, uv_bin_path, uv_ssa_prior, uv_aae, fit_uv_ssa, fit_cf, uv_surf_alb, clear_uv, auto_phase, cloud_ctx, full_spec, surf_map_path, l1b_b4_path, l1b_b7_path, ir_sir_path, aai_min, uv_ler_max, warm_start, selective_5band, spatial_mrf, cloud_3d_adj, twolayer, nc_out_path, fout, do_retrieve, max_iter, tile, write_spectra, qa_min, max_pixels, fit_ring, fit_shift, fit_ssa, fit_dz, bilayer_mode, dualband_sim, angstrom_exp, fit_sif, aer_ssa_prior, aer_dz_prior, use_au_scale, use_per_px_met, cloud_refl_max, tl, th, 1, "balanced8");
        } else if (mode == "gold10") {
            float tl = (cli_tlow > 0) ? cli_tlow : 1.0e-4f, th = (cli_thigh > 0) ? cli_thigh : 3.0e-4f;
            run_orbit_hdf5_engine<10, 33, 12, 6, 16, false>(l1b_path, l2_path, cloud_path, met_path, dem_path, lut_path, isrf_path, l1b_b5_path, lut_b5_path, isrf_b5_path, l1b_b3_path, ir_uvn_path, uv_cache_out, uv_bin_path, uv_ssa_prior, uv_aae, fit_uv_ssa, fit_cf, uv_surf_alb, clear_uv, auto_phase, cloud_ctx, full_spec, surf_map_path, l1b_b4_path, l1b_b7_path, ir_sir_path, aai_min, uv_ler_max, warm_start, selective_5band, spatial_mrf, cloud_3d_adj, twolayer, nc_out_path, fout, do_retrieve, max_iter, tile, write_spectra, qa_min, max_pixels, fit_ring, fit_shift, fit_ssa, fit_dz, bilayer_mode, dualband_sim, angstrom_exp, fit_sif, aer_ssa_prior, aer_dz_prior, use_au_scale, use_per_px_met, cloud_refl_max, tl, th, 2, "gold10");
        } else {
            fprintf(stderr, "Unknown --mode '%s'\n", mode.c_str()); if (fout) fclose(fout); return 1;
        }
        if (fout) fclose(fout);
        return 0;
#endif
    }

    if (in_path.empty() || out_path.empty()) {
        fprintf(stderr, "Error: either (--l1b, --l2, --out) or (--in, --out) are required. Use --help.\n");
        return 1;
    }

    FILE* fin = fopen(in_path.c_str(), "rb");
    if (!fin) { perror("fopen --in"); return 1; }
    SwathHeader hdr{};
    if (fread(&hdr, sizeof(SwathHeader), 1, fin) != 1 || hdr.magic != SWATH_IN_MAGIC || hdr.version != 2) {
        fprintf(stderr, "Error: invalid .swath header (magic=0x%08x ver=%u, expected v2)\n", hdr.magic, hdr.version);
        fclose(fin); return 1;
    }
    if (hdr.n_lay != N_LAY || hdr.n_sub != N_SUB) {
        fprintf(stderr, "Error: expected n_lay=%d n_sub=%d, got %u/%u\n", N_LAY, N_SUB, hdr.n_lay, hdr.n_sub);
        fclose(fin); return 1;
    }
    FILE* fout = fopen(out_path.c_str(), "wb");
    if (!fout) { perror("fopen --out"); fclose(fin); return 1; }

    if (mode == "warp6") {
        float tl = (cli_tlow > 0) ? cli_tlow : 3.0e-4f;
        float th = (cli_thigh > 0) ? cli_thigh : 1.0e-3f;
        run_swath_engine<6, 12, 6, 5, 16, true>(fin, fout, hdr, do_retrieve, max_iter, tile, write_spectra, tl, th, 0, "warp6");
    } else if (mode == "balanced8") {
        float tl = (cli_tlow > 0) ? cli_tlow : 2.0e-4f;
        float th = (cli_thigh > 0) ? cli_thigh : 5.0e-4f;
        run_swath_engine<8, 16, 8, 6, 16, true>(fin, fout, hdr, do_retrieve, max_iter, tile, write_spectra, tl, th, 1, "balanced8");
    } else if (mode == "gold10") {
        float tl = (cli_tlow > 0) ? cli_tlow : 1.0e-4f;
        float th = (cli_thigh > 0) ? cli_thigh : 3.0e-4f;
        run_swath_engine<10, 33, 12, 6, 16, false>(fin, fout, hdr, do_retrieve, max_iter, tile, write_spectra, tl, th, 2, "gold10");
    } else {
        fprintf(stderr, "Unknown --mode '%s' (expected warp6, balanced8, or gold10)\n", mode.c_str());
        fclose(fin); fclose(fout); return 1;
    }

    fclose(fin); fclose(fout);
    return 0;
}
