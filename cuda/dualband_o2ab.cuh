#pragma once
// ============================================================================
// Tier 2.6: Joint Two-Band O2-A (760 nm) + O2-B (687 nm) Coupled OE Kernels
// (swath_v2/cuda/dualband_o2ab.cuh)
//
// Coupled 8-state vector (reusing NX = 8):
//   x[0] = z_mid_agl_km  (SHARED aerosol mid-height across O2-A & O2-B)
//   x[1] = ln(AOD_760)   (SHARED aerosol optical depth; Band 5 scaled by Angstrom law)
//   x[2] = A0_A          (O2-A 764 nm surface albedo)
//   x[3] = A1_A          (O2-A linear surface albedo slope)
//   x[4] = dl_B          (O2-B wavelength calibration shift, nm)
//   x[5] = dl_A          (O2-A wavelength calibration shift, nm)
//   x[6] = A0_B          (O2-B 691 nm surface albedo -- dark over vegetation!)
//   x[7] = A1_B          (O2-B linear surface albedo slope)
// ============================================================================

__global__ void k_pack_band6_state(
    int n_act, const int* __restrict__ act_list,
    const float* __restrict__ x_joint,
    float* __restrict__ x_b6_out)
{
    int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if (ai >= n_act) return;
    int p = act_list[ai];
    x_b6_out[p*NX+0] = x_joint[p*NX+0];
    x_b6_out[p*NX+1] = x_joint[p*NX+1];
    x_b6_out[p*NX+2] = x_joint[p*NX+2];
    x_b6_out[p*NX+3] = x_joint[p*NX+3];
    x_b6_out[p*NX+4] = 0.0f;
    x_b6_out[p*NX+5] = x_joint[p*NX+5];
    x_b6_out[p*NX+6] = AER_SSA_DEF;
    x_b6_out[p*NX+7] = AER_DZ_DEF;
}

__global__ void k_pack_band5_state(
    int n_act, const int* __restrict__ act_list,
    const float* __restrict__ x_joint, float ln_aod_b5_shift,
    float* __restrict__ x_b5_out)
{
    int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if (ai >= n_act) return;
    int p = act_list[ai];
    x_b5_out[p*NX+0] = x_joint[p*NX+0];
    x_b5_out[p*NX+1] = x_joint[p*NX+1] + ln_aod_b5_shift;
    x_b5_out[p*NX+2] = x_joint[p*NX+6];
    x_b5_out[p*NX+3] = x_joint[p*NX+7];
    x_b5_out[p*NX+4] = 0.0f;
    x_b5_out[p*NX+5] = x_joint[p*NX+4];
    x_b5_out[p*NX+6] = AER_SSA_DEF;
    x_b5_out[p*NX+7] = AER_DZ_DEF;
}

// Initialize Band-5 surface albedo prior from Band-5 continuum reflectance y_B (or vegetation red-edge heuristic)
__global__ void k_init_dualband_b5_state(
    int Pn, int N_nom_B,
    const float* __restrict__ y_B, const float* __restrict__ se_B,
    float* __restrict__ x_init, float* __restrict__ x_prior)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= Pn) return;
    const float* yb = y_B + (size_t)p * N_nom_B;
    const float* sb = se_B + (size_t)p * N_nom_B;
    float sum_c = 0.0f; int nc = 0;
    for (int k = 0; k < min(8, N_nom_B); ++k) {
        if (sb[k] < 1e5f && yb[k] > 0.0f) { sum_c += yb[k]; ++nc; }
    }
    float R_cont = (nc > 0) ? (sum_c / (float)nc) : 0.08f;
    float alb_b0 = fminf(0.65f, fmaxf(0.015f, 0.85f * R_cont));
    x_prior[p*NX+4] = 0.0f;   x_init[p*NX+4] = 0.0f;
    x_prior[p*NX+6] = alb_b0; x_init[p*NX+6] = alb_b0;
    x_prior[p*NX+7] = 0.0f;   x_init[p*NX+7] = 0.0f;
}

__global__ void k_make_sim_b5_truth_state(
    int Pn, float ln_aod_b5_shift,
    const float* __restrict__ op_alh_km, const float* __restrict__ z_surf_km,
    const float* __restrict__ aod_p, const float* __restrict__ alb_p,
    float* __restrict__ x_b5_true)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= Pn) return;
    float za = op_alh_km[p] - z_surf_km[p];
    if (!(za > 0.15f && za < 12.0f)) za = 2.2f;
    float aod = fminf(5.0f, fmaxf(0.06f, aod_p[p]));
    float aa  = alb_p[p];
    // Chlorophyll red edge: vegetated land (A0_A > 0.22) is dark (~0.065) in O2-B (687 nm)!
    float ab  = (aa > 0.22f) ? 0.065f : fminf(0.50f, fmaxf(0.015f, 0.85f * aa));
    x_b5_true[p*NX+0] = za;
    x_b5_true[p*NX+1] = logf(aod) + ln_aod_b5_shift;
    x_b5_true[p*NX+2] = ab;
    x_b5_true[p*NX+3] = 0.01f;
    x_b5_true[p*NX+4] = 0.0f;
    x_b5_true[p*NX+5] = 0.0f;
    x_b5_true[p*NX+6] = AER_SSA_DEF;
    x_b5_true[p*NX+7] = AER_DZ_DEF;
}

// Build realistic synthetic Band-5 observations on GPU from Band-5 forward spectrum (for --dualband-sim 1 verification)
__global__ void k_make_sim_b5_obs(
    int Pn, int N_nom_B, uint32_t seed_base,
    const float* __restrict__ F_B_true, float snr_b5,
    float* __restrict__ y_B_out, float* __restrict__ se_B_out)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)Pn * N_nom_B) return;
    float f = F_B_true[idx];
    float sig_shot = fmaxf(1e-5f, f / snr_b5);
    float sig_flr  = 0.002f * fmaxf(f, 0.01f);
    // Deterministic Box-Muller hash noise
    uint32_t h1 = (uint32_t)(idx + seed_base) * 747796405u + 2891336453u;
    h1 = ((h1 >> ((h1 >> 28u) + 4u)) ^ h1) * 277803737u;
    h1 ^= (h1 >> 22u);
    uint32_t h2 = h1 * 747796405u + 2891336453u;
    h2 = ((h2 >> ((h2 >> 28u) + 4u)) ^ h2) * 277803737u;
    h2 ^= (h2 >> 22u);
    float u1 = fmaxf(1e-6f, (float)(h1 & 0x00FFFFFFu) / 16777216.0f);
    float u2 = (float)(h2 & 0x00FFFFFFu) / 16777216.0f;
    float g  = sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * u2);
    y_B_out[idx]  = fmaxf(1e-4f, f + g * sig_shot);
    se_B_out[idx] = sig_shot * sig_shot + sig_flr * sig_flr;
}

// ============================================================================
// Solar-Induced Chlorophyll Fluorescence (SIF) Upward Transmittance & ISRF Kernels
//   R_total(lambda) = R_refl(lambda) + F_sif * K_sif(lambda)
// where F_sif is in physical mW m^-2 sr^-1 nm^-1 and
//   K_sif(lambda_k) = (pi * dau2 / mu0) * (lambda_k / (1.1962656e11 * E0_mol(lambda_k)))
//                     * (ISRF * [phi(lambda) * F_v(lambda)])_k
// with F_v(lambda) = t_up(mu_v, lambda) / (1 - A(lambda)*s_bar(lambda)) anchored
// to the exact 6-stream adding-doubling Fv at all N_ANC wavelengths!
// ============================================================================
template<int N_ANC>
__global__ void k_eval_sif_hr(
    int n_act, int N_hr, float wl_ref, float ln_aod_shift,
    const int* __restrict__ act_list, const int* __restrict__ anc_wl,
    const float* __restrict__ state_x,
    const float* __restrict__ tgcol, const float* __restrict__ tau_ray_all,
    const float* __restrict__ ray_sig, const float* __restrict__ wl_hr,
    const float* __restrict__ vza_deg, const float* __restrict__ Fv_anc,
    float* __restrict__ Fv_hr_out)
{
    int ai = blockIdx.x;
    if (ai >= n_act) return;
    int p = act_list[ai];
    int tid = threadIdx.x;

    __shared__ float s_tg[N_ANC], s_eta[N_ANC], s_tr0, s_inv_rs0;
    const float muv = fmaxf(1e-4f, cosf(vza_deg[p] * DEG2RAD));
    const float aod = expf(state_x[p * NX + 1] + ln_aod_shift);

    if (tid == 0) {
        float tr0 = 0.0f;
        size_t base = (size_t)p * N_LAY * N_hr;
        for (int l = 0; l < N_LAY; ++l) tr0 += tau_ray_all[base + (size_t)l * N_hr];
        s_tr0 = tr0;
        s_inv_rs0 = 1.0f / fmaxf(1e-30f, ray_sig[0]);
    }
    __syncthreads();

    if (tid < N_ANC) {
        int wa = anc_wl[p * N_ANC + tid];
        float tg = tgcol[(size_t)p * N_hr + wa];
        float tr = s_tr0 * (ray_sig[wa] * s_inv_rs0);
        float tdir = expf(-fminf(80.0f, (tg + tr + aod) / muv));
        float fv = Fv_anc[p * N_ANC + tid];
        s_tg[tid] = tg;
        s_eta[tid] = (tdir > 1e-8f) ? fminf(3.0f, fmaxf(0.95f, fv / tdir)) : 1.05f;
    }
    __syncthreads();

    if (tid == 0) {
        for (int i = 1; i < N_ANC; ++i) {
            float kt = s_tg[i], ke = s_eta[i];
            int j = i - 1;
            while (j >= 0 && s_tg[j] > kt) {
                s_tg[j + 1] = s_tg[j];
                s_eta[j + 1] = s_eta[j];
                --j;
            }
            s_tg[j + 1] = kt;
            s_eta[j + 1] = ke;
        }
    }
    __syncthreads();

    const bool is_o2b = (wl_ref < 720.0f);
    const float phi_norm = is_o2b
        ? expf(0.5f * ((687.0f - 685.0f) / 12.0f) * ((687.0f - 685.0f) / 12.0f))
        : expf(0.5f * ((758.0f - 740.0f) / 22.0f) * ((758.0f - 740.0f) / 22.0f));

    for (int wl = tid; wl < N_hr; wl += blockDim.x) {
        float tg = tgcol[(size_t)p * N_hr + wl];
        float eta = s_eta[0];
        if (tg >= s_tg[N_ANC - 1]) {
            eta = s_eta[N_ANC - 1];
        } else if (tg > s_tg[0]) {
            int hi = 1;
            while (hi < N_ANC - 1 && s_tg[hi] < tg) ++hi;
            int lo = hi - 1;
            float l0 = log1pf(s_tg[lo]), l1 = log1pf(s_tg[hi]), lt = log1pf(tg);
            float f = (l1 > l0 + 1e-9f) ? ((lt - l0) / (l1 - l0)) : 0.0f;
            eta = s_eta[lo] + f * (s_eta[hi] - s_eta[lo]);
        }
        float tr = s_tr0 * (ray_sig[wl] * s_inv_rs0);
        float tdir = expf(-fminf(80.0f, (tg + tr + aod) / muv));
        float w = wl_hr[wl];
        float dw_p = is_o2b ? ((w - 685.0f) / 12.0f) : ((w - 740.0f) / 22.0f);
        float phi = expf(-0.5f * dw_p * dw_p) * phi_norm;
        Fv_hr_out[(size_t)ai * N_hr + wl] = tdir * eta * phi;
    }
}

__global__ void k_convolve_sif_per_row(
    int n_act, int N_hr, int N_nom, float dau2,
    int n_gpx, int n_cwl, int n_dwl, float dwl_min, float inv_dwl_step,
    const int* __restrict__ act_list, const int* __restrict__ gpx_idx,
    const float* __restrict__ sza_deg, const float* __restrict__ wl_hr,
    const float* __restrict__ nat_wl_row, const int* __restrict__ nat_n,
    const float* __restrict__ nat_sol_row,
    const int* __restrict__ w_lo_row, const int* __restrict__ w_hi_row,
    const int* __restrict__ cwl_ic_row, const float* __restrict__ cwl_tc_row,
    const float* __restrict__ isrf_peak, const uint16_t* __restrict__ isrf_u16,
    const float* __restrict__ Fv_hr_compact, float* __restrict__ K_sif_out)
{
    int ai = blockIdx.x, k = threadIdx.x;
    if (ai >= n_act || k >= N_nom) return;
    int p = act_list[ai];
    int gx = min(n_gpx - 1, max(0, gpx_idx[p]));
    if (k >= nat_n[gx]) {
        K_sif_out[(size_t)p * N_nom + k] = 0.0f;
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
    const float* fv = Fv_hr_compact + (size_t)ai * N_hr;

    float sw = 0.0f, acc = 0.0f;
    for (int w = lo; w <= hi; ++w) {
        float u = (wl_hr[w] - w0 - dwl_min) * inv_dwl_step;
        if (u < 0.0f || u > (float)(n_dwl - 1)) continue;
        int i0 = min(n_dwl - 2, max(0, (int)u));
        float fu = u - (float)i0;
        float k0 = ((1.0f - fu) * (float)row0[i0] + fu * (float)row0[i0 + 1]) * pk0;
        float k1 = ((1.0f - fu) * (float)row1[i0] + fu * (float)row1[i0 + 1]) * pk1;
        float dw = (w == 0) ? (wl_hr[1] - wl_hr[0])
                 : ((w == N_hr - 1) ? (wl_hr[N_hr - 1] - wl_hr[N_hr - 2])
                                    : 0.5f * (wl_hr[w + 1] - wl_hr[w - 1]));
        float wt = ((1.0f - tc) * k0 + tc * k1) * dw;
        sw += wt;
        acc = fmaf(wt, fv[w], acc);
    }
    float tup = acc / fmaxf(1e-30f, sw);
    float mu0 = fmaxf(1e-4f, cosf(sza_deg[p] * DEG2RAD));
    float e0_mol = nat_sol_row[gk];
    float e0_mw = (e0_mol > 1e-12f && e0_mol < 1e2f)
        ? (e0_mol * (1.1962656e11f / fmaxf(200.0f, w0)))
        : ((w0 < 720.0f) ? 1471.0f : 1244.0f);
    K_sif_out[(size_t)p * N_nom + k] = (3.14159265358979323846f * dau2 / (mu0 * e0_mw)) * tup;
}

// Coupled O2-A + O2-B (+ optional SIF_687 / SIF_760 + quadratic Band-5 red-edge A2_B) Rodgers LM kernel
__global__ void k_oe_propose_dualband(
    int n_act, int N_nom_A, int N_nom_B, const int* __restrict__ act_list,
    const float* __restrict__ y_A, const float* __restrict__ se_A, const float* __restrict__ FK_A,
    const float* __restrict__ wl_A, const int* __restrict__ gpx_idx,
    const float* __restrict__ nat_wl_A, const int* __restrict__ nat_n_A,
    const float* __restrict__ y_B, const float* __restrict__ se_B, const float* __restrict__ FK_B,
    const float* __restrict__ wl_B,
    const float* __restrict__ nat_wl_B, const int* __restrict__ nat_n_B,
    const float* __restrict__ x_cur, const float* __restrict__ x_prior, const float* __restrict__ inv_sa, const float* __restrict__ gamma_arr,
    float* __restrict__ cost_cur_out, float* __restrict__ chi2_cur_out, float* __restrict__ x_trial_out,
    int fit_sif = 0, const float* __restrict__ K_sif_A = nullptr, const float* __restrict__ K_sif_B = nullptr,
    const float* __restrict__ sif_cur = nullptr, float* __restrict__ sif_trial_out = nullptr)
{
    constexpr int NS = 11; // 0..7 standard dual-band, 8 = SIF_687 (O2-B), 9 = SIF_760 (O2-A), 10 = A2_B (quadratic red-edge)
    constexpr int NLOC = 1 + (NS * (NS + 1)) / 2 + NS + 1; // 1 + 66 + 11 + 1 = 79
    int ai = blockIdx.x; if (ai >= n_act) return;
    int p = act_list[ai], tid = threadIdx.x;

    int nA = N_nom_A; const float* wA = wl_A;
    if (nat_wl_A && gpx_idx) { int gx = gpx_idx[p]; nA = nat_n_A[gx]; wA = nat_wl_A + (size_t)gx * N_nom_A; }
    int nB = N_nom_B; const float* wB = wl_B;
    if (nat_wl_B && gpx_idx) { int gx = gpx_idx[p]; nB = nat_n_B[gx]; wB = nat_wl_B + (size_t)gx * N_nom_B; }

    const float *ya = y_A + (size_t)p * N_nom_A, *sa = se_A + (size_t)p * N_nom_A;
    const float *FA = FK_A + (size_t)(p*5+0)*N_nom_A, *KA0 = FK_A + (size_t)(p*5+1)*N_nom_A;
    const float *KA1 = FK_A + (size_t)(p*5+2)*N_nom_A, *KA2 = FK_A + (size_t)(p*5+3)*N_nom_A, *KA3 = FK_A + (size_t)(p*5+4)*N_nom_A;
    const float *KSA = (fit_sif >= 2 && K_sif_A) ? (K_sif_A + (size_t)p * N_nom_A) : nullptr;

    const float *yb = y_B + (size_t)p * N_nom_B, *sb = se_B + (size_t)p * N_nom_B;
    const float *FB = FK_B + (size_t)(p*5+0)*N_nom_B, *KB0 = FK_B + (size_t)(p*5+1)*N_nom_B;
    const float *KB1 = FK_B + (size_t)(p*5+2)*N_nom_B, *KB2 = FK_B + (size_t)(p*5+3)*N_nom_B, *KB3 = FK_B + (size_t)(p*5+4)*N_nom_B;
    const float *KSB = (fit_sif >= 1 && K_sif_B) ? (K_sif_B + (size_t)p * N_nom_B) : nullptr;

    const float dl_B = x_cur[p*NX+4], dl_A = x_cur[p*NX+5];
    const float sif_b = (KSB && sif_cur) ? sif_cur[p*3+0] : 0.0f;
    const float sif_a = (KSA && sif_cur) ? sif_cur[p*3+1] : 0.0f;
    const float a2_b  = (KSB && sif_cur) ? sif_cur[p*3+2] : 0.0f;
    float loc[NLOC] = {0};

    // Band 6 (O2-A) contribution
    for (int k = tid; k < nA; k += blockDim.x) {
        if (sa[k] > 1e5f) continue;
        float w = 1.0f / fmaxf(1e-12f, sa[k]);
        float dF = eval_dF_dl(FA, wA, k, nA);
        if (KSA) dF += sif_a * eval_dF_dl(KSA, wA, k, nA);
        float ksa = KSA ? KSA[k] : 0.0f;
        float r = ya[k] - (FA[k] + sif_a * ksa + dl_A * dF);
        float kv[NS] = {KA0[k], KA1[k], KA2[k], KA3[k], 0.0f, dF, 0.0f, 0.0f, 0.0f, ksa, 0.0f};
        loc[0] += w * r * r;
        loc[NLOC - 1] += 1.0f;
        int id = 1;
        for (int i = 0; i < NS; ++i) {
            loc[67 + i] += w * kv[i] * r;
            for (int j = i; j < NS; ++j) loc[id++] += w * kv[i] * kv[j];
        }
    }
    // Band 5 (O2-B) contribution
    for (int k = tid; k < nB; k += blockDim.x) {
        if (sb[k] > 1e5f) continue;
        float w = 1.0f / fmaxf(1e-12f, sb[k]);
        float uc = (wB[k] - 689.15f) / 3.65f;
        float p2 = 0.5f * (3.0f * uc * uc - 1.0f);
        float ka2 = KSB ? (KB2[k] * p2) : 0.0f;
        float dF = eval_dF_dl(FB, wB, k, nB);
        if (KSB) dF += sif_b * eval_dF_dl(KSB, wB, k, nB);
        float ksb = KSB ? KSB[k] : 0.0f;
        float r = yb[k] - (FB[k] + sif_b * ksb + a2_b * ka2 + dl_B * dF);
        float kv[NS] = {KB0[k], KB1[k], 0.0f, 0.0f, dF, 0.0f, KB2[k], KB3[k], ksb, 0.0f, ka2};
        loc[0] += w * r * r;
        loc[NLOC - 1] += 1.0f;
        int id = 1;
        for (int i = 0; i < NS; ++i) {
            loc[67 + i] += w * kv[i] * r;
            for (int j = i; j < NS; ++j) loc[id++] += w * kv[i] * kv[j];
        }
    }

    __shared__ float sm[128][NLOC];
    for (int c = 0; c < NLOC; ++c) sm[tid][c] = loc[c];
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (tid < s) for (int c = 0; c < NLOC; ++c) sm[tid][c] += sm[tid + s][c]; __syncthreads(); }

    if (tid == 0) {
        double H[NS][NS], g[NS], chi2 = sm[0][0], pc = 0, gam = gamma_arr[p];
        float n_eff = fmaxf(1.0f, sm[0][NLOC - 1]);
        int id = 1;
        for (int i = 0; i < NS; ++i) { g[i] = sm[0][67 + i]; for (int j = i; j < NS; ++j) { H[i][j] = sm[0][id]; H[j][i] = sm[0][id]; ++id; } }
        double inv_sa_all[NS];
        for (int i = 0; i < NX; ++i) inv_sa_all[i] = inv_sa[i];
        inv_sa_all[8]  = (fit_sif >= 1) ? (1.0 / (4.0 * 4.0))   : 1.0e12;
        inv_sa_all[9]  = (fit_sif >= 2) ? (1.0 / (4.0 * 4.0))   : 1.0e12;
        inv_sa_all[10] = (fit_sif >= 1) ? (1.0 / (0.04 * 0.04)) : 1.0e12;
        double xc_all[NS], xp_all[NS];
        for (int i = 0; i < NX; ++i) { xc_all[i] = x_cur[p*NX+i]; xp_all[i] = x_prior[p*NX+i]; }
        xc_all[8] = sif_b; xp_all[8] = 0.0;
        xc_all[9] = sif_a; xp_all[9] = 0.0;
        xc_all[10] = a2_b; xp_all[10] = 0.0;

        for (int i = 0; i < NS; ++i) {
            double dx = xc_all[i] - xp_all[i], isa = inv_sa_all[i];
            pc += isa * dx * dx; g[i] -= isa * dx;
            H[i][i] += isa + gam * fmax(isa, H[i][i]);
        }
        cost_cur_out[p] = (float)(chi2 + pc);
        chi2_cur_out[p] = (float)(chi2 / n_eff);
        double dx[NS] = {0};
        for (int k = 0; k < NS; ++k) {
            int pr = k; double mx = fabs(H[k][k]);
            for (int r = k + 1; r < NS; ++r) if (fabs(H[r][k]) > mx) { mx = fabs(H[r][k]); pr = r; }
            if (pr != k) {
                for (int c = k; c < NS; ++c) { double t = H[k][c]; H[k][c] = H[pr][c]; H[pr][c] = t; }
                double t = g[k]; g[k] = g[pr]; g[pr] = t;
            }
            if (fabs(H[k][k]) < 1e-30) continue;
            for (int r = k + 1; r < NS; ++r) {
                double f = H[r][k] / H[k][k];
                for (int c = k + 1; c < NS; ++c) H[r][c] -= f * H[k][c];
                g[r] -= f * g[k];
            }
        }
        for (int k = NS - 1; k >= 0; --k) {
            double s = g[k]; for (int c = k + 1; c < NS; ++c) s -= H[k][c] * dx[c];
            dx[k] = (fabs(H[k][k]) > 1e-30) ? (s / H[k][k]) : 0.0;
        }
        dx[0] = fmax(-2.5, fmin(2.5, dx[0]));
        dx[1] = fmax(-1.2, fmin(1.2, dx[1]));
        dx[2] = fmax(-0.2, fmin(0.2, dx[2]));
        dx[3] = fmax(-0.1, fmin(0.1, dx[3]));
        dx[4] = fmax(-0.015, fmin(0.015, dx[4]));
        dx[5] = fmax(-0.015, fmin(0.015, dx[5]));
        dx[6] = fmax(-0.2, fmin(0.2, dx[6]));
        dx[7] = fmax(-0.1, fmin(0.1, dx[7]));
        dx[8] = fmax(-3.0, fmin(3.0, dx[8]));
        dx[9] = fmax(-3.0, fmin(3.0, dx[9]));
        dx[10] = fmax(-0.05, fmin(0.05, dx[10]));
        x_trial_out[p*NX+0] = fminf(12.5f, fmaxf(0.10f,  x_cur[p*NX+0] + (float)dx[0]));
        x_trial_out[p*NX+1] = fminf(2.4f,  fmaxf(-3.2f,  x_cur[p*NX+1] + (float)dx[1]));
        x_trial_out[p*NX+2] = fminf(0.95f, fmaxf(0.003f, x_cur[p*NX+2] + (float)dx[2]));
        x_trial_out[p*NX+3] = fminf(0.25f, fmaxf(-0.25f, x_cur[p*NX+3] + (float)dx[3]));
        x_trial_out[p*NX+4] = fminf(0.03f, fmaxf(-0.03f, x_cur[p*NX+4] + (float)dx[4]));
        x_trial_out[p*NX+5] = fminf(0.03f, fmaxf(-0.03f, x_cur[p*NX+5] + (float)dx[5]));
        x_trial_out[p*NX+6] = fminf(0.95f, fmaxf(0.003f, x_cur[p*NX+6] + (float)dx[6]));
        x_trial_out[p*NX+7] = fminf(0.25f, fmaxf(-0.25f, x_cur[p*NX+7] + (float)dx[7]));
        if (sif_trial_out) {
            sif_trial_out[p*3+0] = (fit_sif >= 1) ? fminf(12.0f, fmaxf(-4.0f, sif_b + (float)dx[8])) : 0.0f;
            sif_trial_out[p*3+1] = (fit_sif >= 2) ? fminf(12.0f, fmaxf(-4.0f, sif_a + (float)dx[9])) : 0.0f;
            sif_trial_out[p*3+2] = (fit_sif >= 1) ? fminf(0.15f, fmaxf(-0.15f, a2_b + (float)dx[10])) : 0.0f;
        }
    }
}

__global__ void k_oe_accept_dualband(
    int n_act, int N_nom_A, int N_nom_B, int trial_stride, const int* __restrict__ act_list, uint8_t* __restrict__ active_flags,
    const float* __restrict__ y_A, const float* __restrict__ se_A, const float* __restrict__ wl_A,
    const int* __restrict__ gpx_idx, const float* __restrict__ nat_wl_A, const int* __restrict__ nat_n_A,
    float* __restrict__ FK_A_cur, const float* __restrict__ FK_A_tr,
    const float* __restrict__ y_B, const float* __restrict__ se_B, const float* __restrict__ wl_B,
    const float* __restrict__ nat_wl_B, const int* __restrict__ nat_n_B,
    float* __restrict__ FK_B_cur, const float* __restrict__ FK_B_tr,
    float* __restrict__ x_cur, const float* __restrict__ x_trial,
    const float* __restrict__ x_prior, const float* __restrict__ inv_sa,
    const float* __restrict__ cost_cur, float* __restrict__ chi2_out, float* __restrict__ gamma_arr, int* __restrict__ iter_cnt,
    int fit_sif = 0, float* __restrict__ K_sif_A_cur = nullptr, const float* __restrict__ K_sif_A_tr = nullptr,
    float* __restrict__ K_sif_B_cur = nullptr, const float* __restrict__ K_sif_B_tr = nullptr,
    float* __restrict__ sif_cur = nullptr, const float* __restrict__ sif_trial = nullptr)
{
    int ai = blockIdx.x; if (ai >= n_act) return;
    int p = act_list[ai], tid = threadIdx.x;

    int nA = N_nom_A; const float* wA = wl_A;
    if (nat_wl_A && gpx_idx) { int gx = gpx_idx[p]; nA = nat_n_A[gx]; wA = nat_wl_A + (size_t)gx * N_nom_A; }
    int nB = N_nom_B; const float* wB = wl_B;
    if (nat_wl_B && gpx_idx) { int gx = gpx_idx[p]; nB = nat_n_B[gx]; wB = nat_wl_B + (size_t)gx * N_nom_B; }

    const float *ya = y_A + (size_t)p * N_nom_A, *sa = se_A + (size_t)p * N_nom_A, *FA = FK_A_tr + (size_t)(ai * trial_stride) * N_nom_A;
    const float *yb = y_B + (size_t)p * N_nom_B, *sb = se_B + (size_t)p * N_nom_B, *FB = FK_B_tr + (size_t)(ai * trial_stride) * N_nom_B;
    const float *KB2 = (trial_stride >= 4) ? (FK_B_tr + (size_t)(ai * trial_stride + 3) * N_nom_B) : (FK_B_cur + (size_t)(p * 5 + 3) * N_nom_B);
    const float *KSA = (fit_sif >= 2 && K_sif_A_tr) ? (K_sif_A_tr + (size_t)p * N_nom_A) : nullptr;
    const float *KSB = (fit_sif >= 1 && K_sif_B_tr) ? (K_sif_B_tr + (size_t)p * N_nom_B) : nullptr;
    const float dl_B = x_trial[p*NX+4], dl_A = x_trial[p*NX+5];
    const float sif_b = (KSB && sif_trial) ? sif_trial[p*3+0] : 0.0f;
    const float sif_a = (KSA && sif_trial) ? sif_trial[p*3+1] : 0.0f;
    const float a2_b  = (KSB && sif_trial) ? sif_trial[p*3+2] : 0.0f;

    float loc = 0.0f, loc_n = 0.0f;
    for (int k = tid; k < nA; k += blockDim.x) {
        if (sa[k] > 1e5f) continue;
        float dF = eval_dF_dl(FA, wA, k, nA) + (KSA ? (sif_a * eval_dF_dl(KSA, wA, k, nA)) : 0.0f);
        float r = ya[k] - (FA[k] + (KSA ? (sif_a * KSA[k]) : 0.0f) + dl_A * dF);
        loc += r * r / fmaxf(1e-12f, sa[k]); loc_n += 1.0f;
    }
    for (int k = tid; k < nB; k += blockDim.x) {
        if (sb[k] > 1e5f) continue;
        float uc = (wB[k] - 689.15f) / 3.65f;
        float p2 = 0.5f * (3.0f * uc * uc - 1.0f);
        float dF = eval_dF_dl(FB, wB, k, nB) + (KSB ? (sif_b * eval_dF_dl(KSB, wB, k, nB)) : 0.0f);
        float r = yb[k] - (FB[k] + (KSB ? (sif_b * KSB[k] + a2_b * KB2[k] * p2) : 0.0f) + dl_B * dF);
        loc += r * r / fmaxf(1e-12f, sb[k]); loc_n += 1.0f;
    }

    __shared__ float sm[128], sm_n[128]; __shared__ bool accepted;
    sm[tid] = loc; sm_n[tid] = loc_n; __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (tid < s) { sm[tid] += sm[tid + s]; sm_n[tid] += sm_n[tid + s]; } __syncthreads(); }
    if (tid == 0) {
        double c2 = sm[0], pt = 0;
        float n_eff = fmaxf(1.0f, sm_n[0]);
        for (int i = 0; i < NX; ++i) { double dx = x_trial[p*NX+i] - x_prior[p*NX+i]; pt += inv_sa[i] * dx * dx; }
        if (fit_sif >= 1) pt += (1.0 / 16.0) * (double)sif_b * (double)sif_b + (1.0 / (0.04 * 0.04)) * (double)a2_b * (double)a2_b;
        if (fit_sif >= 2) pt += (1.0 / 16.0) * (double)sif_a * (double)sif_a;
        float ct = (float)(c2 + pt); iter_cnt[p] += 1; accepted = (ct < cost_cur[p]);
        if (accepted) {
            float dz = fabsf(x_trial[p*NX+0] - x_cur[p*NX+0]), da = fabsf(x_trial[p*NX+1] - x_cur[p*NX+1]);
            float d2 = fabsf(x_trial[p*NX+2] - x_cur[p*NX+2]), d6 = fabsf(x_trial[p*NX+6] - x_cur[p*NX+6]);
            float dsif = (fit_sif >= 1 && sif_cur && sif_trial) ? fabsf(sif_trial[p*3+0] - sif_cur[p*3+0]) : 0.0f;
            for (int i = 0; i < NX; ++i) x_cur[p*NX+i] = x_trial[p*NX+i];
            if (sif_cur && sif_trial) { sif_cur[p*3+0] = sif_trial[p*3+0]; sif_cur[p*3+1] = sif_trial[p*3+1]; sif_cur[p*3+2] = sif_trial[p*3+2]; }
            chi2_out[p] = (float)(c2 / n_eff);
            gamma_arr[p] = fmaxf(1e-3f, gamma_arr[p] * 0.25f);
            if (dz < 0.04f && da < 0.03f && d2 < 3e-3f && d6 < 3e-3f && dsif < 0.08f) active_flags[p] = 0;
        } else {
            gamma_arr[p] = fminf(1e4f, gamma_arr[p] * 6.0f);
            if (gamma_arr[p] >= 2e2f) active_flags[p] = 0;
        }
    }
    __syncthreads();
    if (accepted) {
        size_t dbA = (size_t)p * 5 * N_nom_A, sbA = (size_t)ai * trial_stride * N_nom_A;
        for (int k = tid; k < trial_stride * N_nom_A; k += blockDim.x) FK_A_cur[dbA + k] = FK_A_tr[sbA + k];
        size_t dbB = (size_t)p * 5 * N_nom_B, sbB = (size_t)ai * trial_stride * N_nom_B;
        for (int k = tid; k < trial_stride * N_nom_B; k += blockDim.x) FK_B_cur[dbB + k] = FK_B_tr[sbB + k];
        if (KSA && K_sif_A_cur) {
            for (int k = tid; k < N_nom_A; k += blockDim.x) K_sif_A_cur[(size_t)p * N_nom_A + k] = KSA[k];
        }
        if (KSB && K_sif_B_cur) {
            for (int k = tid; k < N_nom_B; k += blockDim.x) K_sif_B_cur[(size_t)p * N_nom_B + k] = KSB[k];
        }
    }
}

__global__ void k_oe_posterior_dualband(
    int Pn, int N_nom_A, int N_nom_B,
    const float* __restrict__ se_A, const float* __restrict__ FK_A, const float* __restrict__ wl_A,
    const int* __restrict__ gpx_idx, const float* __restrict__ nat_wl_A, const int* __restrict__ nat_n_A,
    const float* __restrict__ se_B, const float* __restrict__ FK_B, const float* __restrict__ wl_B,
    const float* __restrict__ nat_wl_B, const int* __restrict__ nat_n_B,
    const float* __restrict__ x_cur, const float* __restrict__ inv_sa,
    float* __restrict__ diag_out, float* __restrict__ cov4x4_out,
    int fit_sif = 0, const float* __restrict__ K_sif_A = nullptr, const float* __restrict__ K_sif_B = nullptr)
{
    constexpr int NS = 11;
    constexpr int NTRI = (NS * (NS + 1)) / 2; // 66
    int p = blockIdx.x; if (p >= Pn) return;
    int tid = threadIdx.x;
    int nA = N_nom_A; const float* wA = wl_A;
    if (nat_wl_A && gpx_idx) { int gx = gpx_idx[p]; nA = nat_n_A[gx]; wA = nat_wl_A + (size_t)gx * N_nom_A; }
    int nB = N_nom_B; const float* wB = wl_B;
    if (nat_wl_B && gpx_idx) { int gx = gpx_idx[p]; nB = nat_n_B[gx]; wB = nat_wl_B + (size_t)gx * N_nom_B; }

    const float *sa = se_A + (size_t)p * N_nom_A, *sb = se_B + (size_t)p * N_nom_B;
    const float *FA = FK_A + (size_t)(p*5+0)*N_nom_A, *KA0 = FK_A + (size_t)(p*5+1)*N_nom_A;
    const float *KA1 = FK_A + (size_t)(p*5+2)*N_nom_A, *KA2 = FK_A + (size_t)(p*5+3)*N_nom_A, *KA3 = FK_A + (size_t)(p*5+4)*N_nom_A;
    const float *FB = FK_B + (size_t)(p*5+0)*N_nom_B, *KB0 = FK_B + (size_t)(p*5+1)*N_nom_B;
    const float *KB1 = FK_B + (size_t)(p*5+2)*N_nom_B, *KB2 = FK_B + (size_t)(p*5+3)*N_nom_B, *KB3 = FK_B + (size_t)(p*5+4)*N_nom_B;
    const float *KSA = (fit_sif >= 2 && K_sif_A) ? (K_sif_A + (size_t)p * N_nom_A) : nullptr;
    const float *KSB = (fit_sif >= 1 && K_sif_B) ? (K_sif_B + (size_t)p * N_nom_B) : nullptr;

    float loc[NTRI] = {0};
    for (int k = tid; k < nA; k += blockDim.x) {
        if (sa[k] > 1e5f) continue;
        float w = 1.0f / fmaxf(1e-12f, sa[k]);
        float dF = eval_dF_dl(FA, wA, k, nA);
        float kv[NS] = {KA0[k], KA1[k], KA2[k], KA3[k], 0.0f, dF, 0.0f, 0.0f, 0.0f, KSA ? KSA[k] : 0.0f, 0.0f};
        int id = 0; for (int i = 0; i < NS; ++i) for (int j = i; j < NS; ++j) loc[id++] += w * kv[i] * kv[j];
    }
    for (int k = tid; k < nB; k += blockDim.x) {
        if (sb[k] > 1e5f) continue;
        float w = 1.0f / fmaxf(1e-12f, sb[k]);
        float uc = (wB[k] - 689.15f) / 3.65f;
        float p2 = 0.5f * (3.0f * uc * uc - 1.0f);
        float dF = eval_dF_dl(FB, wB, k, nB);
        float kv[NS] = {KB0[k], KB1[k], 0.0f, 0.0f, dF, 0.0f, KB2[k], KB3[k], KSB ? KSB[k] : 0.0f, 0.0f, KSB ? (KB2[k] * p2) : 0.0f};
        int id = 0; for (int i = 0; i < NS; ++i) for (int j = i; j < NS; ++j) loc[id++] += w * kv[i] * kv[j];
    }
    __shared__ float sm[128][NTRI];
    for (int c = 0; c < NTRI; ++c) sm[tid][c] = loc[c];
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (tid < s) for (int c = 0; c < NTRI; ++c) sm[tid][c] += sm[tid + s][c]; __syncthreads(); }
    if (tid == 0) {
        double A[NS][NS], Inv[NS][NS]; int id = 0;
        double inv_sa_all[NS];
        for (int i = 0; i < NX; ++i) inv_sa_all[i] = (double)inv_sa[i];
        inv_sa_all[8]  = (fit_sif >= 1) ? (1.0 / 16.0)          : 1.0e12;
        inv_sa_all[9]  = (fit_sif >= 2) ? (1.0 / 16.0)          : 1.0e12;
        inv_sa_all[10] = (fit_sif >= 1) ? (1.0 / (0.04 * 0.04)) : 1.0e12;
        for (int i = 0; i < NS; ++i) {
            for (int j = i; j < NS; ++j) { A[i][j] = sm[0][id]; A[j][i] = sm[0][id]; ++id; }
            for (int j = 0; j < NS; ++j) Inv[i][j] = (i == j) ? 1.0 : 0.0;
            A[i][i] += inv_sa_all[i];
        }
        for (int k = 0; k < NS; ++k) {
            int pr = k; double mx = fabs(A[k][k]);
            for (int r = k + 1; r < NS; ++r) if (fabs(A[r][k]) > mx) { mx = fabs(A[r][k]); pr = r; }
            if (pr != k) {
                for (int c = 0; c < NS; ++c) {
                    double t = A[k][c]; A[k][c] = A[pr][c]; A[pr][c] = t;
                    t = Inv[k][c]; Inv[k][c] = Inv[pr][c]; Inv[pr][c] = t;
                }
            }
            double piv = A[k][k]; if (fabs(piv) < 1e-30) continue;
            double ip = 1.0 / piv;
            for (int c = 0; c < NS; ++c) { A[k][c] *= ip; Inv[k][c] *= ip; }
            for (int r = 0; r < NS; ++r) {
                if (r == k) continue;
                double f = A[r][k];
                for (int c = 0; c < NS; ++c) { A[r][c] -= f * A[k][c]; Inv[r][c] -= f * Inv[k][c]; }
            }
        }
        float aod = expf(x_cur[p*NX+1]);
        diag_out[p*7+0] = (float)sqrt(fmax(0.0, Inv[0][0]));
        diag_out[p*7+1] = aod * (float)sqrt(fmax(0.0, Inv[1][1]));
        diag_out[p*7+2] = (float)sqrt(fmax(0.0, Inv[2][2]));
        diag_out[p*7+3] = (float)sqrt(fmax(0.0, Inv[3][3]));
        diag_out[p*7+4] = (float)fmax(0.0, fmin(1.0, 1.0 - Inv[0][0] * inv_sa_all[0]));
        diag_out[p*7+5] = (float)fmax(0.0, fmin(1.0, 1.0 - Inv[1][1] * inv_sa_all[1]));
        float dfs = 0.0f;
        for (int i : {0, 1, 2, 3, 6, 7}) dfs += (float)fmax(0.0, fmin(1.0, 1.0 - Inv[i][i] * inv_sa_all[i]));
        if (fit_sif >= 1) dfs += (float)fmax(0.0, fmin(1.0, 1.0 - Inv[8][8] * inv_sa_all[8]));
        if (fit_sif >= 2) dfs += (float)fmax(0.0, fmin(1.0, 1.0 - Inv[9][9] * inv_sa_all[9]));
        diag_out[p*7+6] = dfs;
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) cov4x4_out[p*16 + i*4 + j] = (float)Inv[i][j];
    }
}
