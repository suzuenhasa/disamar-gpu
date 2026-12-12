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

// Coupled O2-A + O2-B Rodgers Levenberg-Marquardt proposal kernel
__global__ void k_oe_propose_dualband(
    int n_act, int N_nom_A, int N_nom_B, const int* __restrict__ act_list,
    const float* __restrict__ y_A, const float* __restrict__ se_A, const float* __restrict__ FK_A,
    const float* __restrict__ wl_A, const int* __restrict__ gpx_idx,
    const float* __restrict__ nat_wl_A, const int* __restrict__ nat_n_A,
    const float* __restrict__ y_B, const float* __restrict__ se_B, const float* __restrict__ FK_B,
    const float* __restrict__ wl_B,
    const float* __restrict__ nat_wl_B, const int* __restrict__ nat_n_B,
    const float* __restrict__ x_cur, const float* __restrict__ x_prior, const float* __restrict__ inv_sa, const float* __restrict__ gamma_arr,
    float* __restrict__ cost_cur_out, float* __restrict__ chi2_cur_out, float* __restrict__ x_trial_out)
{
    int ai = blockIdx.x; if (ai >= n_act) return;
    int p = act_list[ai], tid = threadIdx.x;

    int nA = N_nom_A; const float* wA = wl_A;
    if (nat_wl_A && gpx_idx) { int gx = gpx_idx[p]; nA = nat_n_A[gx]; wA = nat_wl_A + (size_t)gx * N_nom_A; }
    int nB = N_nom_B; const float* wB = wl_B;
    if (nat_wl_B && gpx_idx) { int gx = gpx_idx[p]; nB = nat_n_B[gx]; wB = nat_wl_B + (size_t)gx * N_nom_B; }

    const float *ya = y_A + (size_t)p * N_nom_A, *sa = se_A + (size_t)p * N_nom_A;
    const float *FA = FK_A + (size_t)(p*5+0)*N_nom_A, *KA0 = FK_A + (size_t)(p*5+1)*N_nom_A;
    const float *KA1 = FK_A + (size_t)(p*5+2)*N_nom_A, *KA2 = FK_A + (size_t)(p*5+3)*N_nom_A, *KA3 = FK_A + (size_t)(p*5+4)*N_nom_A;

    const float *yb = y_B + (size_t)p * N_nom_B, *sb = se_B + (size_t)p * N_nom_B;
    const float *FB = FK_B + (size_t)(p*5+0)*N_nom_B, *KB0 = FK_B + (size_t)(p*5+1)*N_nom_B;
    const float *KB1 = FK_B + (size_t)(p*5+2)*N_nom_B, *KB2 = FK_B + (size_t)(p*5+3)*N_nom_B, *KB3 = FK_B + (size_t)(p*5+4)*N_nom_B;

    const float dl_B = x_cur[p*NX+4], dl_A = x_cur[p*NX+5];
    float loc[46] = {0};

    // Band 6 (O2-A) contribution
    for (int k = tid; k < nA; k += blockDim.x) {
        if (sa[k] > 1e5f) continue;
        float w = 1.0f / fmaxf(1e-12f, sa[k]);
        float dF = eval_dF_dl(FA, wA, k, nA);
        float r = ya[k] - (FA[k] + dl_A * dF);
        float kv[NX] = {KA0[k], KA1[k], KA2[k], KA3[k], 0.0f, dF, 0.0f, 0.0f};
        loc[0] += w * r * r;
        loc[45] += 1.0f;
        int id = 1;
        for (int i = 0; i < NX; ++i) {
            loc[37 + i] += w * kv[i] * r;
            for (int j = i; j < NX; ++j) loc[id++] += w * kv[i] * kv[j];
        }
    }
    // Band 5 (O2-B) contribution
    for (int k = tid; k < nB; k += blockDim.x) {
        if (sb[k] > 1e5f) continue;
        float w = 1.0f / fmaxf(1e-12f, sb[k]);
        float dF = eval_dF_dl(FB, wB, k, nB);
        float r = yb[k] - (FB[k] + dl_B * dF);
        float kv[NX] = {KB0[k], KB1[k], 0.0f, 0.0f, dF, 0.0f, KB2[k], KB3[k]};
        loc[0] += w * r * r;
        loc[45] += 1.0f;
        int id = 1;
        for (int i = 0; i < NX; ++i) {
            loc[37 + i] += w * kv[i] * r;
            for (int j = i; j < NX; ++j) loc[id++] += w * kv[i] * kv[j];
        }
    }

    __shared__ float sm[128][46];
    for (int c = 0; c < 46; ++c) sm[tid][c] = loc[c];
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (tid < s) for (int c = 0; c < 46; ++c) sm[tid][c] += sm[tid + s][c]; __syncthreads(); }

    if (tid == 0) {
        double H[NX][NX], g[NX], chi2 = sm[0][0], pc = 0, gam = gamma_arr[p];
        float n_eff = fmaxf(1.0f, sm[0][45]);
        int id = 1;
        for (int i = 0; i < NX; ++i) { g[i] = sm[0][37 + i]; for (int j = i; j < NX; ++j) { H[i][j] = sm[0][id]; H[j][i] = sm[0][id]; ++id; } }
        for (int i = 0; i < NX; ++i) {
            double dx = x_cur[p*NX+i] - x_prior[p*NX+i], isa = inv_sa[i];
            pc += isa * dx * dx; g[i] -= isa * dx;
            H[i][i] += isa + gam * fmax(isa, H[i][i]);
        }
        cost_cur_out[p] = (float)(chi2 + pc);
        chi2_cur_out[p] = (float)(chi2 / n_eff);
        double dx[NX] = {0};
        for (int k = 0; k < NX; ++k) {
            int pr = k; double mx = fabs(H[k][k]);
            for (int r = k + 1; r < NX; ++r) if (fabs(H[r][k]) > mx) { mx = fabs(H[r][k]); pr = r; }
            if (pr != k) {
                for (int c = k; c < NX; ++c) { double t = H[k][c]; H[k][c] = H[pr][c]; H[pr][c] = t; }
                double t = g[k]; g[k] = g[pr]; g[pr] = t;
            }
            if (fabs(H[k][k]) < 1e-30) continue;
            for (int r = k + 1; r < NX; ++r) {
                double f = H[r][k] / H[k][k];
                for (int c = k + 1; c < NX; ++c) H[r][c] -= f * H[k][c];
                g[r] -= f * g[k];
            }
        }
        for (int k = NX - 1; k >= 0; --k) {
            double s = g[k]; for (int c = k + 1; c < NX; ++c) s -= H[k][c] * dx[c];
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
        x_trial_out[p*NX+0] = fminf(12.5f, fmaxf(0.10f,  x_cur[p*NX+0] + (float)dx[0]));
        x_trial_out[p*NX+1] = fminf(2.4f,  fmaxf(-3.2f,  x_cur[p*NX+1] + (float)dx[1]));
        x_trial_out[p*NX+2] = fminf(0.95f, fmaxf(0.003f, x_cur[p*NX+2] + (float)dx[2]));
        x_trial_out[p*NX+3] = fminf(0.25f, fmaxf(-0.25f, x_cur[p*NX+3] + (float)dx[3]));
        x_trial_out[p*NX+4] = fminf(0.03f, fmaxf(-0.03f, x_cur[p*NX+4] + (float)dx[4]));
        x_trial_out[p*NX+5] = fminf(0.03f, fmaxf(-0.03f, x_cur[p*NX+5] + (float)dx[5]));
        x_trial_out[p*NX+6] = fminf(0.95f, fmaxf(0.003f, x_cur[p*NX+6] + (float)dx[6]));
        x_trial_out[p*NX+7] = fminf(0.25f, fmaxf(-0.25f, x_cur[p*NX+7] + (float)dx[7]));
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
    const float* __restrict__ cost_cur, float* __restrict__ chi2_out, float* __restrict__ gamma_arr, int* __restrict__ iter_cnt)
{
    int ai = blockIdx.x; if (ai >= n_act) return;
    int p = act_list[ai], tid = threadIdx.x;

    int nA = N_nom_A; const float* wA = wl_A;
    if (nat_wl_A && gpx_idx) { int gx = gpx_idx[p]; nA = nat_n_A[gx]; wA = nat_wl_A + (size_t)gx * N_nom_A; }
    int nB = N_nom_B; const float* wB = wl_B;
    if (nat_wl_B && gpx_idx) { int gx = gpx_idx[p]; nB = nat_n_B[gx]; wB = nat_wl_B + (size_t)gx * N_nom_B; }

    const float *ya = y_A + (size_t)p * N_nom_A, *sa = se_A + (size_t)p * N_nom_A, *FA = FK_A_tr + (size_t)(ai * trial_stride) * N_nom_A;
    const float *yb = y_B + (size_t)p * N_nom_B, *sb = se_B + (size_t)p * N_nom_B, *FB = FK_B_tr + (size_t)(ai * trial_stride) * N_nom_B;
    const float dl_B = x_trial[p*NX+4], dl_A = x_trial[p*NX+5];

    float loc = 0.0f, loc_n = 0.0f;
    for (int k = tid; k < nA; k += blockDim.x) {
        if (sa[k] > 1e5f) continue;
        float r = ya[k] - (FA[k] + dl_A * eval_dF_dl(FA, wA, k, nA));
        loc += r * r / fmaxf(1e-12f, sa[k]); loc_n += 1.0f;
    }
    for (int k = tid; k < nB; k += blockDim.x) {
        if (sb[k] > 1e5f) continue;
        float r = yb[k] - (FB[k] + dl_B * eval_dF_dl(FB, wB, k, nB));
        loc += r * r / fmaxf(1e-12f, sb[k]); loc_n += 1.0f;
    }

    __shared__ float sm[128], sm_n[128]; __shared__ bool accepted;
    sm[tid] = loc; sm_n[tid] = loc_n; __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (tid < s) { sm[tid] += sm[tid + s]; sm_n[tid] += sm_n[tid + s]; } __syncthreads(); }
    if (tid == 0) {
        double c2 = sm[0], pt = 0;
        float n_eff = fmaxf(1.0f, sm_n[0]);
        for (int i = 0; i < NX; ++i) { double dx = x_trial[p*NX+i] - x_prior[p*NX+i]; pt += inv_sa[i] * dx * dx; }
        float ct = (float)(c2 + pt); iter_cnt[p] += 1; accepted = (ct < cost_cur[p]);
        if (accepted) {
            float dz = fabsf(x_trial[p*NX+0] - x_cur[p*NX+0]), da = fabsf(x_trial[p*NX+1] - x_cur[p*NX+1]);
            float d2 = fabsf(x_trial[p*NX+2] - x_cur[p*NX+2]), d6 = fabsf(x_trial[p*NX+6] - x_cur[p*NX+6]);
            for (int i = 0; i < NX; ++i) x_cur[p*NX+i] = x_trial[p*NX+i];
            chi2_out[p] = (float)(c2 / n_eff);
            gamma_arr[p] = fmaxf(1e-3f, gamma_arr[p] * 0.25f);
            if (dz < 0.04f && da < 0.03f && d2 < 3e-3f && d6 < 3e-3f) active_flags[p] = 0;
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
    }
}

__global__ void k_oe_posterior_dualband(
    int Pn, int N_nom_A, int N_nom_B,
    const float* __restrict__ se_A, const float* __restrict__ FK_A, const float* __restrict__ wl_A,
    const int* __restrict__ gpx_idx, const float* __restrict__ nat_wl_A, const int* __restrict__ nat_n_A,
    const float* __restrict__ se_B, const float* __restrict__ FK_B, const float* __restrict__ wl_B,
    const float* __restrict__ nat_wl_B, const int* __restrict__ nat_n_B,
    const float* __restrict__ x_cur, const float* __restrict__ inv_sa,
    float* __restrict__ diag_out, float* __restrict__ cov4x4_out)
{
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

    float loc[36] = {0};
    for (int k = tid; k < nA; k += blockDim.x) {
        if (sa[k] > 1e5f) continue;
        float w = 1.0f / fmaxf(1e-12f, sa[k]);
        float dF = eval_dF_dl(FA, wA, k, nA);
        float kv[NX] = {KA0[k], KA1[k], KA2[k], KA3[k], 0.0f, dF, 0.0f, 0.0f};
        int id = 0; for (int i = 0; i < NX; ++i) for (int j = i; j < NX; ++j) loc[id++] += w * kv[i] * kv[j];
    }
    for (int k = tid; k < nB; k += blockDim.x) {
        if (sb[k] > 1e5f) continue;
        float w = 1.0f / fmaxf(1e-12f, sb[k]);
        float dF = eval_dF_dl(FB, wB, k, nB);
        float kv[NX] = {KB0[k], KB1[k], 0.0f, 0.0f, dF, 0.0f, KB2[k], KB3[k]};
        int id = 0; for (int i = 0; i < NX; ++i) for (int j = i; j < NX; ++j) loc[id++] += w * kv[i] * kv[j];
    }
    __shared__ float sm[128][36];
    for (int c = 0; c < 36; ++c) sm[tid][c] = loc[c];
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (tid < s) for (int c = 0; c < 36; ++c) sm[tid][c] += sm[tid + s][c]; __syncthreads(); }
    if (tid == 0) {
        double A[NX][NX], Inv[NX][NX]; int id = 0;
        for (int i = 0; i < NX; ++i) {
            for (int j = i; j < NX; ++j) { A[i][j] = sm[0][id]; A[j][i] = sm[0][id]; ++id; }
            for (int j = 0; j < NX; ++j) Inv[i][j] = (i == j) ? 1.0 : 0.0;
            A[i][i] += (double)inv_sa[i];
        }
        for (int k = 0; k < NX; ++k) {
            int pr = k; double mx = fabs(A[k][k]);
            for (int r = k + 1; r < NX; ++r) if (fabs(A[r][k]) > mx) { mx = fabs(A[r][k]); pr = r; }
            if (pr != k) {
                for (int c = 0; c < NX; ++c) {
                    double t = A[k][c]; A[k][c] = A[pr][c]; A[pr][c] = t;
                    t = Inv[k][c]; Inv[k][c] = Inv[pr][c]; Inv[pr][c] = t;
                }
            }
            double piv = A[k][k]; if (fabs(piv) < 1e-30) continue;
            double ip = 1.0 / piv;
            for (int c = 0; c < NX; ++c) { A[k][c] *= ip; Inv[k][c] *= ip; }
            for (int r = 0; r < NX; ++r) {
                if (r == k) continue;
                double f = A[r][k];
                for (int c = 0; c < NX; ++c) { A[r][c] -= f * A[k][c]; Inv[r][c] -= f * Inv[k][c]; }
            }
        }
        float aod = expf(x_cur[p*NX+1]);
        diag_out[p*7+0] = (float)sqrt(fmax(0.0, Inv[0][0]));
        diag_out[p*7+1] = aod * (float)sqrt(fmax(0.0, Inv[1][1]));
        diag_out[p*7+2] = (float)sqrt(fmax(0.0, Inv[2][2]));
        diag_out[p*7+3] = (float)sqrt(fmax(0.0, Inv[3][3]));
        diag_out[p*7+4] = (float)fmax(0.0, fmin(1.0, 1.0 - Inv[0][0] * (double)inv_sa[0]));
        diag_out[p*7+5] = (float)fmax(0.0, fmin(1.0, 1.0 - Inv[1][1] * (double)inv_sa[1]));
        float dfs = 0.0f;
        for (int i : {0, 1, 2, 3, 6, 7}) dfs += (float)fmax(0.0, fmin(1.0, 1.0 - Inv[i][i] * (double)inv_sa[i]));
        diag_out[p*7+6] = dfs;
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) cov4x4_out[p*16 + i*4 + j] = (float)Inv[i][j];
    }
}
