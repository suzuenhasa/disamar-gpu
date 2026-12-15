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
    float* __restrict__ x_b5_out,
    const float* __restrict__ extra_x = nullptr, bool clear_uv = false)
{
    int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if (ai >= n_act) return;
    int p = act_list[ai];
    int aer_sp = get_px_species(p);
    constexpr float LN_760_687 = 0.10097455f;
    float alpha = (aer_sp >= 0) ? get_px_angstrom(aer_sp, 1.5f) : (ln_aod_b5_shift / LN_760_687);
    if (clear_uv && extra_x) {
        alpha = fminf(2.4f, fmaxf(-0.2f, alpha + extra_x[p*3 + 2]));
    }
    x_b5_out[p*NX+0] = x_joint[p*NX+0];
    x_b5_out[p*NX+1] = x_joint[p*NX+1] + alpha * LN_760_687;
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
    float alb_b0;
    if (x_prior[p*NX+2] < 0.040f && R_cont < 0.22f) {
        // Ocean pixel (flagged by DEM-aware Band-6 prior): tight physical 687 nm ocean albedo
        alb_b0 = 0.030f;
    } else {
        float aod_c = fminf(1.5f, fmaxf(0.05f, expf(x_prior[p*NX+1])));
        float r_path = 0.014f + 0.032f * aod_c;
        float t_aer  = expf(-0.18f * aod_c);
        alb_b0 = fminf(0.60f, fmaxf(0.030f, (R_cont - r_path) / fmaxf(0.65f, t_aer)));
    }
    x_prior[p*NX+4] = 0.0f;   x_init[p*NX+4] = 0.0f;
    x_prior[p*NX+6] = alb_b0; x_init[p*NX+6] = alb_b0;
    x_prior[p*NX+7] = 0.0f;   x_init[p*NX+7] = 0.0f;
}

// Initialize Clear-Sky UV extra states [A_uv_388, SSA_388, d_alpha] dynamically from live Band-5/6 albedo (ZERO DLER!)
__global__ void k_init_clear_uv_extra(
    int Pn, float uv_ssa_prior,
    const float* __restrict__ x_init,
    float* __restrict__ extra_c, float* __restrict__ extra_p)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= Pn) return;
    int aer_sp = get_px_species(p);
    bool is_ocean = (x_init[p*NX + 2] < 0.040f);
    float alb_b0 = x_init[p*NX + 6];
    float a_uv0 = is_ocean ? 0.045f : fminf(0.18f, fmaxf(0.035f, 0.038f + 0.16f * alb_b0));
    // Species-aware UV SSA prior: mineral dust ~0.905 vs absorbing smoke ~0.880
    float ssa0 = (c_aer_auto_phase != 0) ? ((aer_sp == 0) ? 0.905f : 0.880f) : uv_ssa_prior;
    extra_c[p*3 + 0] = a_uv0;  extra_p[p*3 + 0] = a_uv0;
    extra_c[p*3 + 1] = ssa0;   extra_p[p*3 + 1] = ssa0;
    extra_c[p*3 + 2] = 0.0f;   extra_p[p*3 + 2] = 0.0f;
}

// ============================================================================
// Clear-Sky Exact 5-Wavelength UV Adding-Doubling RT Kernel (354..388 nm)
// Coupled directly into O2-A + O2-B Clear-Sky Optimal Estimation (--clear-uv 1)
// Output FK_uv_out: [n_act, stride, N_UV] where stride = need_jac ? 6 : 1
//   0: R_uv, 1: dR/dz_aer, 2: dR/dln_aod, 3: dR/dA_uv, 4: dR/dSSA_388, 5: dR/d_alpha
// ============================================================================
template<int NG, int M_MODES, bool DO_DELTAM>
__global__ void k_uv5_clearsky_rt(
    int n_act, int N_hr_A, bool need_jac,
    float uv_alpha_def, float uv_aae_def, float thresh_low,
    const int* __restrict__ act_list, const float* __restrict__ state_x, const float* __restrict__ extra_x,
    const float* __restrict__ tau_ray_A, const float* __restrict__ z_lev, const float* __restrict__ chapman_M,
    const float* __restrict__ sza_deg, const float* __restrict__ vza_deg, const float* __restrict__ raa_deg,
    const float* __restrict__ u_arr, const float* __restrict__ dmup, const float* __restrict__ dmum, const uint8_t* __restrict__ dmus,
    const float* __restrict__ pb, const float* __restrict__ mb,
    float* __restrict__ FK_uv_out)
{
    constexpr int N = NG + 2, N2 = N * N;
    int bid = blockIdx.x;
    if (bid >= n_act * N_UV) return;
    int ai = bid / N_UV, iw = bid % N_UV;
    int p = act_list[ai];
    int tid = threadIdx.x;

    const int aer_sp = get_px_species(p);
    const float wl    = c_uv_wl[iw];
    const float rrat  = c_uv_ray_ratio[iw];
    const float beta2 = c_uv_ray_beta2[iw];
    const float alpha_base = get_px_angstrom(aer_sp, uv_alpha_def);
    const float aae_px     = get_px_aae(aer_sp, uv_aae_def);
    const float abs_scale  = powf(388.0f / wl, aae_px);
    const float alb_slope  = (aer_sp == 0) ? 0.0035f : 0.0010f; // Desert sand darkens slightly toward 354 nm

    const float za0      = state_x[p*NX + 0];
    const float la0_v    = state_x[p*NX + 1];
    const float auv0     = fminf(0.40f, fmaxf(0.005f, extra_x[p*3 + 0]));
    const float ssa388_0 = fminf(0.999f, fmaxf(0.68f, extra_x[p*3 + 1]));
    const float alp0     = fminf(2.4f,  fmaxf(-0.2f, alpha_base + extra_x[p*3 + 2]));

    const float mu0 = fmaxf(1e-4f, cosf(sza_deg[p]*DEG2RAD));
    const float muv = fmaxf(1e-4f, cosf(vza_deg[p]*DEG2RAD));
    const float raa_rad = raa_deg[p] * DEG2RAD;
    const float cosT = -muv*mu0 - sqrtf(fmaxf(0.0f,1.0f-muv*muv))*sqrtf(fmaxf(0.0f,1.0f-mu0*mu0))*cosf(raa_rad);
    const float P_ray = 1.0f + beta2 * (1.5f*cosT*cosT - 0.5f);
    const float P_hg_a = eval_aer_phase(cosT, aer_sp);
    float Pp = 1.0f, Pc = cosT, shg_a = 1.0f + 3.0f*get_aer_chi(1, aer_sp)*cosT, sone = 1.0f + 3.0f*cosT;
    for (int l = 2; l < M_MODES; ++l) {
        float Pn_l = ((2*l - 1)*cosT*Pc - (l - 1)*Pp) / (float)l;
        shg_a = fmaf((float)(2*l+1)*get_aer_chi(l, aer_sp), Pn_l, shg_a);
        sone  = fmaf((float)(2*l+1), Pn_l, sone);
        Pp = Pc; Pc = Pn_l;
    }
    const float g_aL = get_aer_chi(M_MODES, aer_sp);

    __shared__ float s_tr[N_LAY], s_ch[N_LAY], s_zl[N_LAY+1];
    if (tid < N_LAY) {
        s_tr[tid] = tau_ray_A[((size_t)p * N_LAY + tid) * N_hr_A + 0] * rrat;
        s_ch[tid] = chapman_M[p * N_LAY + tid];
    }
    if (tid <= N_LAY) s_zl[tid] = z_lev[p * (N_LAY + 1) + tid];
    __syncthreads();

    __shared__ float Rt[N2], Rb[N2], Td[N2], Tu[N2], Ea[N];
    __shared__ float LR[N2], LT[N2], EL[N], D[N2], Q[N2], AB[N2], U[N2], Rn[N2], Tn[N2];
    __shared__ float s_wa[N_LAY];
    __shared__ int s_lu0, s_lu1;
    __shared__ float s_rm_acc, s_rm_m0;

    const float* u_px = u_arr + p * N;

    auto eval_uv_clr = [&](float za, float ln_aod, float auv, float ssa388, float alpha_v, bool only_m0) -> float {
        const float aod_uv = expf(ln_aod) * powf(760.0f / wl, alpha_v);
        const float ssa_uv = fminf(0.9999f, fmaxf(0.50f, 1.0f - (1.0f - ssa388) * abs_scale));
        const float alb_wl = fminf(0.45f, fmaxf(0.005f, auv * (1.0f - alb_slope * (388.0f - wl))));

        if (tid == 0) {
            float dm1[N_LAY], dm2[N_LAY];
            int ia0, ia1;
            compute_aerosol_box(za, AER_DZ_DEF, s_zl, s_wa, dm1, dm2, ia0, ia1);
            s_lu0 = ia0;
            s_lu1 = min(K_TROPO - 1, ia1);
            s_rm_acc = 0.0f;
        }
        __syncthreads();
        const int lu0 = s_lu0, lu1 = s_lu1;

        float tr_bot = 0.0f, ch_bot_num = 0.0f;
        for (int l = 0; l < lu0; ++l) { tr_bot += s_tr[l]; ch_bot_num += s_tr[l] * s_ch[l]; }
        float ch_bot = (tr_bot > 1e-12f) ? (ch_bot_num / tr_bot) : s_ch[0];

        float tr_top = 0.0f, ch_top_num = 0.0f;
        for (int l = lu1 + 1; l < N_LAY; ++l) { tr_top += s_tr[l]; ch_top_num += s_tr[l] * s_ch[l]; }
        float ch_top = (tr_top > 1e-12f) ? (ch_top_num / tr_top) : s_ch[N_LAY - 1];

        const int m_end = only_m0 ? 1 : 3;
        for (int m = 0; m < m_end; ++m) {
            const float *pb_m = pb + (size_t)(p*M_MODES + m)*M_MODES*N;
            const float *mb_m = mb + (size_t)(p*M_MODES + m)*M_MODES*N;

            if (tid < N2) {
                int i = tid / N, j = tid % N;
                float rs = (m == 0) ? (alb_wl * get_w<NG>(i) * get_w<NG>(j)) : 0.0f;
                Rt[tid] = rs; Rb[tid] = rs; Td[tid] = 0.0f; Tu[tid] = 0.0f;
            }
            if (tid < N) Ea[tid] = 0.0f;
            __syncthreads();

            auto stack_slab = [&](float ts, float ss, float af, float ch_l) {
                if (ts <= 1e-9f) return;
                build_layer_rt<NG, M_MODES, DO_DELTAM>(
                    m, ts, ss, af, beta2, thresh_low, u_px, dmup+p*N2, dmum+p*N2, dmus+p*N2,
                    pb_m, mb_m, LR, LT, EL, D, Q, AB, U, Rn, Tn, -1, nullptr, 0.0f, aer_sp);
                if (tid < N) EL[tid] = expf(-fminf(80.0f, ts * ((tid == NG+1) ? ch_l : (1.0f/u_px[tid]))));
                __syncthreads();
                add_ray_inhom<NG>(Rt, Rb, Td, Tu, Ea, LR, LR, LT, LT, EL, Rt, Rb, Td, Tu, Ea, D, Q, AB, U, Rn, Tn);
            };

            stack_slab(tr_bot, 1.0f, 0.0f, ch_bot);
            for (int l = lu0; l <= lu1; ++l) {
                float ta = aod_uv * s_wa[l], tr = s_tr[l];
                float ts, ss, af;
                layer_dm_from_taer<M_MODES, DO_DELTAM>(0.0f, tr, ta, ssa_uv, ts, ss, af, aer_sp);
                stack_slab(ts, ss, af, s_ch[l]);
            }
            stack_slab(tr_top, 1.0f, 0.0f, ch_top);

            if (tid == 0) {
                float wt = (m == 0) ? 1.0f : 2.0f;
                float contrib = wt * Rt[NG * N + (NG + 1)] * cosf((float)m * raa_rad);
                if (m == 0) s_rm_m0 = contrib;
                s_rm_acc += contrib;
            }
            __syncthreads();
        }

        if (!only_m0 && tid == 0) {
            if constexpr (DO_DELTAM) {
                float cve = 0.0f, cse = 0.0f, cvd = 0.0f, csd = 0.0f;
                float re = 0.0f, rd = 0.0f;
                for (int l = N_LAY - 1; l >= 0; --l) {
                    float tr = s_tr[l], ta = aod_uv * s_wa[l];
                    float tsca = tr + ta * ssa_uv;
                    float ttot = tr + ta;
                    float ssa = (ttot > 1e-30f) ? (tsca / ttot) : 0.0f;
                    float af  = (tsca > 1e-30f) ? (ta * ssa_uv / tsca) : 0.0f;
                    float f = af * g_aL;
                    float sc = fmaxf(1e-6f, 1.0f - ssa * f);
                    float ts = sc * ttot, ss = ((1.0f - f) * ssa) / sc;
                    float Pex = (1.0f - af) * P_ray + af * P_hg_a;
                    float Pdm = (f > 0.0f) ? (((1.0f - af) * P_ray + af * shg_a - f * sone) / fmaxf(1e-6f, 1.0f - f)) : P_ray;
                    float Ml = s_ch[l];
                    float inv_ml = 1.0f / muv + Ml;
                    float pref_l = 0.25f / (mu0 * (1.0f + muv * Ml));
                    re += pref_l * ssa * Pex * (-expm1f(-ttot*inv_ml)) * expf(-fminf(80.0f, cve + cse));
                    rd += pref_l * ss  * Pdm * (-expm1f(-ts  *inv_ml)) * expf(-fminf(80.0f, cvd + csd));
                    cve += ttot/muv; cse += ttot*Ml; cvd += ts/muv; csd += ts*Ml;
                }
                s_rm_acc += (re - rd);
            }
        }
        __syncthreads();
        return only_m0 ? s_rm_m0 : s_rm_acc;
    };

    const int stride = need_jac ? 6 : 1;
    float R0 = eval_uv_clr(za0, la0_v, auv0, ssa388_0, alp0, false);
    float m0_base = s_rm_m0;
    if (tid == 0) FK_uv_out[(ai * stride + 0) * N_UV + iw] = R0;
    if (need_jac) {
        const float hz = 5e-3f, ha = 5e-3f, hA = 2e-3f, hs = 2e-3f, halp = 5e-3f;
        float R_za  = eval_uv_clr(za0 + hz, la0_v,      auv0,      ssa388_0, alp0,        false);
        float R_la  = eval_uv_clr(za0,      la0_v + ha, auv0,      ssa388_0, alp0,        false);
        // Lambertian surface albedo only affects m=0!
        float R_m0A = eval_uv_clr(za0,      la0_v,      auv0 + hA, ssa388_0, alp0,        true);
        float R_ssa = eval_uv_clr(za0,      la0_v,      auv0,      fminf(0.9999f, ssa388_0 + hs), alp0, false);
        float R_alp = eval_uv_clr(za0,      la0_v,      auv0,      ssa388_0, alp0 + halp, false);
        if (tid == 0) {
            FK_uv_out[(ai * stride + 1) * N_UV + iw] = (R_za  - R0)      / hz;
            FK_uv_out[(ai * stride + 2) * N_UV + iw] = (R_la  - R0)      / ha;
            FK_uv_out[(ai * stride + 3) * N_UV + iw] = (R_m0A - m0_base) / hA;
            FK_uv_out[(ai * stride + 4) * N_UV + iw] = (R_ssa - R0)      / hs;
            FK_uv_out[(ai * stride + 5) * N_UV + iw] = (R_alp - R0)      / halp;
        }
    }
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

// Coupled O2-A + O2-B (+ optional SIF_687/SIF_760 OR Clear-Sky UV 354-388nm [A_uv, SSA_388, d_alpha]) Rodgers LM kernel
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
    const float* __restrict__ sif_cur = nullptr, float* __restrict__ sif_trial_out = nullptr,
    bool clear_uv = false, const float* __restrict__ y_uv = nullptr, const float* __restrict__ se_uv = nullptr,
    const float* __restrict__ FK_uv = nullptr, const float* __restrict__ extra_prior = nullptr,
    const float* __restrict__ alb_isa_px = nullptr)
{
    constexpr int NS = 11; // 0..7 standard dual-band; 8..10 = [SIF_687, SIF_760, A2_B] OR [A_uv, SSA_388, d_alpha]
    constexpr int NLOC = 1 + (NS * (NS + 1)) / 2 + NS + 1; // 1 + 66 + 11 + 1 = 79
    int ai = blockIdx.x; if (ai >= n_act) return;
    int p = act_list[ai], tid = threadIdx.x;
    const bool do_cuv = clear_uv && (fit_sif == 0) && y_uv && se_uv && FK_uv && sif_cur && extra_prior;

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
    const float ex0   = do_cuv ? sif_cur[p*3+0] : sif_b;
    const float ex1   = do_cuv ? sif_cur[p*3+1] : sif_a;
    const float ex2   = do_cuv ? sif_cur[p*3+2] : a2_b;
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
        float ka2 = KSB ? (KB2[k] * p2) : (do_cuv ? (0.10097455f * KB1[k]) : 0.0f);
        float dF = eval_dF_dl(FB, wB, k, nB);
        if (KSB) dF += sif_b * eval_dF_dl(KSB, wB, k, nB);
        float ksb = KSB ? KSB[k] : 0.0f;
        float r = yb[k] - (FB[k] + sif_b * ksb + (KSB ? (a2_b * ka2) : 0.0f) + dl_B * dF);
        float kv[NS] = {KB0[k], KB1[k], 0.0f, 0.0f, dF, 0.0f, KB2[k], KB3[k], ksb, 0.0f, ka2};
        loc[0] += w * r * r;
        loc[NLOC - 1] += 1.0f;
        int id = 1;
        for (int i = 0; i < NS; ++i) {
            loc[67 + i] += w * kv[i] * r;
            for (int j = i; j < NS; ++j) loc[id++] += w * kv[i] * kv[j];
        }
    }
    // Band 3 (UV 354..388 nm) clear-sky joint contribution
    if (do_cuv) {
        const float *yuv = y_uv + (size_t)p * N_UV, *suv = se_uv + (size_t)p * N_UV;
        const float *Fuv = FK_uv + (size_t)(p*6+0)*N_UV;
        const float *Kuz = FK_uv + (size_t)(p*6+1)*N_UV, *Kua = FK_uv + (size_t)(p*6+2)*N_UV;
        const float *KuA = FK_uv + (size_t)(p*6+3)*N_UV, *Kus = FK_uv + (size_t)(p*6+4)*N_UV;
        const float *Kul = FK_uv + (size_t)(p*6+5)*N_UV;
        for (int k = tid; k < N_UV; k += blockDim.x) {
            if (suv[k] > 1e5f) continue;
            float flr = 0.030f * fmaxf(yuv[k], 0.05f);
            float w = 1.0f / fmaxf(1e-12f, suv[k] + flr * flr);
            float r = yuv[k] - Fuv[k];
            float kv[NS] = {Kuz[k], Kua[k], 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, KuA[k], Kus[k], Kul[k]};
            loc[0] += w * r * r;
            loc[NLOC - 1] += 1.0f;
            int id = 1;
            for (int i = 0; i < NS; ++i) {
                loc[67 + i] += w * kv[i] * r;
                for (int j = i; j < NS; ++j) loc[id++] += w * kv[i] * kv[j];
            }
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
        if (alb_isa_px) inv_sa_all[2] = (double)alb_isa_px[p];
        // Per-pixel ocean-tightened albedo prior when running pure-L1B (no DLER)
        if (x_prior[p*NX + 2] < 0.040f && inv_sa_all[2] < 2000.0) {
            inv_sa_all[2] = 1.0 / (0.018 * 0.018);
            inv_sa_all[6] = 1.0 / (0.020 * 0.020);
        }
        if (do_cuv) {
            inv_sa_all[8]  = (x_prior[p*NX + 2] < 0.040f) ? (1.0 / (0.025 * 0.025)) : (1.0 / (0.06 * 0.06));
            inv_sa_all[9]  = 1.0 / (0.05 * 0.05); // SSA_388 live UV absorption prior
            inv_sa_all[10] = 1.0 / (0.35 * 0.35); // d_alpha live Angstrom offset prior
        } else {
            inv_sa_all[8]  = (fit_sif >= 1) ? (1.0 / (4.0 * 4.0))   : 1.0e12;
            inv_sa_all[9]  = (fit_sif >= 2) ? (1.0 / (4.0 * 4.0))   : 1.0e12;
            inv_sa_all[10] = (fit_sif >= 1) ? (1.0 / (0.04 * 0.04)) : 1.0e12;
        }
        double xc_all[NS], xp_all[NS];
        for (int i = 0; i < NX; ++i) { xc_all[i] = x_cur[p*NX+i]; xp_all[i] = x_prior[p*NX+i]; }
        xc_all[8]  = ex0; xp_all[8]  = do_cuv ? extra_prior[p*3+0] : 0.0;
        xc_all[9]  = ex1; xp_all[9]  = do_cuv ? extra_prior[p*3+1] : 0.0;
        xc_all[10] = ex2; xp_all[10] = do_cuv ? extra_prior[p*3+2] : 0.0;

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
        if (do_cuv) {
            dx[8]  = fmax(-0.08, fmin(0.08, dx[8]));
            dx[9]  = fmax(-0.05, fmin(0.05, dx[9]));
            dx[10] = fmax(-0.35, fmin(0.35, dx[10]));
        } else {
            dx[8]  = fmax(-3.0,  fmin(3.0,  dx[8]));
            dx[9]  = fmax(-3.0,  fmin(3.0,  dx[9]));
            dx[10] = fmax(-0.05, fmin(0.05, dx[10]));
        }
        x_trial_out[p*NX+0] = fminf(12.5f, fmaxf(0.10f,  x_cur[p*NX+0] + (float)dx[0]));
        x_trial_out[p*NX+1] = fminf(2.4f,  fmaxf(-3.2f,  x_cur[p*NX+1] + (float)dx[1]));
        x_trial_out[p*NX+2] = fminf(0.95f, fmaxf(0.003f, x_cur[p*NX+2] + (float)dx[2]));
        x_trial_out[p*NX+3] = fminf(0.25f, fmaxf(-0.25f, x_cur[p*NX+3] + (float)dx[3]));
        x_trial_out[p*NX+4] = fminf(0.03f, fmaxf(-0.03f, x_cur[p*NX+4] + (float)dx[4]));
        x_trial_out[p*NX+5] = fminf(0.03f, fmaxf(-0.03f, x_cur[p*NX+5] + (float)dx[5]));
        x_trial_out[p*NX+6] = fminf(0.95f, fmaxf(0.003f, x_cur[p*NX+6] + (float)dx[6]));
        x_trial_out[p*NX+7] = fminf(0.25f, fmaxf(-0.25f, x_cur[p*NX+7] + (float)dx[7]));
        if (sif_trial_out) {
            if (do_cuv) {
                sif_trial_out[p*3+0] = fminf(0.35f,  fmaxf(0.01f,  ex0 + (float)dx[8]));
                sif_trial_out[p*3+1] = fminf(0.995f, fmaxf(0.72f,  ex1 + (float)dx[9]));
                sif_trial_out[p*3+2] = fminf(0.80f,  fmaxf(-0.80f, ex2 + (float)dx[10]));
            } else {
                sif_trial_out[p*3+0] = (fit_sif >= 1) ? fminf(12.0f, fmaxf(-4.0f, sif_b + (float)dx[8])) : 0.0f;
                sif_trial_out[p*3+1] = (fit_sif >= 2) ? fminf(12.0f, fmaxf(-4.0f, sif_a + (float)dx[9])) : 0.0f;
                sif_trial_out[p*3+2] = (fit_sif >= 1) ? fminf(0.15f, fmaxf(-0.15f, a2_b + (float)dx[10])) : 0.0f;
            }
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
    float* __restrict__ sif_cur = nullptr, const float* __restrict__ sif_trial = nullptr,
    bool clear_uv = false, int uv_tr_stride = 1,
    const float* __restrict__ y_uv = nullptr, const float* __restrict__ se_uv = nullptr,
    float* __restrict__ FK_uv_cur = nullptr, const float* __restrict__ FK_uv_tr = nullptr,
    const float* __restrict__ extra_prior = nullptr,
    const float* __restrict__ alb_isa_px = nullptr)
{
    int ai = blockIdx.x; if (ai >= n_act) return;
    int p = act_list[ai], tid = threadIdx.x;
    const bool do_cuv = clear_uv && (fit_sif == 0) && y_uv && se_uv && FK_uv_cur && FK_uv_tr && sif_cur && sif_trial && extra_prior;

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
    if (do_cuv) {
        const float *yuv = y_uv + (size_t)p * N_UV, *suv = se_uv + (size_t)p * N_UV;
        const float *Fuv = FK_uv_tr + (size_t)(ai * uv_tr_stride) * N_UV;
        for (int k = tid; k < N_UV; k += blockDim.x) {
            if (suv[k] > 1e5f) continue;
            float flr = 0.030f * fmaxf(yuv[k], 0.05f);
            float r = yuv[k] - Fuv[k];
            loc += r * r / fmaxf(1e-12f, suv[k] + flr * flr); loc_n += 1.0f;
        }
    }

    __shared__ float sm[128], sm_n[128]; __shared__ bool accepted;
    sm[tid] = loc; sm_n[tid] = loc_n; __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (tid < s) { sm[tid] += sm[tid + s]; sm_n[tid] += sm_n[tid + s]; } __syncthreads(); }
    if (tid == 0) {
        double c2 = sm[0], pt = 0;
        float n_eff = fmaxf(1.0f, sm_n[0]);
        bool is_ocn = (x_prior[p*NX + 2] < 0.040f);
        for (int i = 0; i < NX; ++i) {
            double isa = (i == 2 && alb_isa_px) ? (double)alb_isa_px[p] : (double)inv_sa[i];
            if (is_ocn && isa < 2000.0) {
                if (i == 2) isa = 1.0 / (0.018 * 0.018);
                if (i == 6) isa = 1.0 / (0.020 * 0.020);
            }
            double dx = x_trial[p*NX+i] - x_prior[p*NX+i]; pt += isa * dx * dx;
        }
        if (do_cuv) {
            double d0 = sif_trial[p*3+0] - extra_prior[p*3+0];
            double d1 = sif_trial[p*3+1] - extra_prior[p*3+1];
            double d2 = sif_trial[p*3+2] - extra_prior[p*3+2];
            double isa8 = is_ocn ? (1.0 / (0.025 * 0.025)) : (1.0 / (0.06 * 0.06));
            pt += isa8 * d0 * d0 + (1.0 / (0.05 * 0.05)) * d1 * d1 + (1.0 / (0.35 * 0.35)) * d2 * d2;
        } else {
            if (fit_sif >= 1) pt += (1.0 / 16.0) * (double)sif_b * (double)sif_b + (1.0 / (0.04 * 0.04)) * (double)a2_b * (double)a2_b;
            if (fit_sif >= 2) pt += (1.0 / 16.0) * (double)sif_a * (double)sif_a;
        }
        float ct = (float)(c2 + pt); iter_cnt[p] += 1; accepted = (ct < cost_cur[p]);
        if (accepted) {
            float dz = fabsf(x_trial[p*NX+0] - x_cur[p*NX+0]), da = fabsf(x_trial[p*NX+1] - x_cur[p*NX+1]);
            float d2 = fabsf(x_trial[p*NX+2] - x_cur[p*NX+2]), d6 = fabsf(x_trial[p*NX+6] - x_cur[p*NX+6]);
            float dsif = (fit_sif >= 1 && sif_cur && sif_trial) ? fabsf(sif_trial[p*3+0] - sif_cur[p*3+0]) : 0.0f;
            float dcuv = do_cuv ? fmaxf(fabsf(sif_trial[p*3+0] - sif_cur[p*3+0]), fabsf(sif_trial[p*3+1] - sif_cur[p*3+1])) : 0.0f;
            for (int i = 0; i < NX; ++i) x_cur[p*NX+i] = x_trial[p*NX+i];
            if (sif_cur && sif_trial) { sif_cur[p*3+0] = sif_trial[p*3+0]; sif_cur[p*3+1] = sif_trial[p*3+1]; sif_cur[p*3+2] = sif_trial[p*3+2]; }
            chi2_out[p] = (float)(c2 / n_eff);
            gamma_arr[p] = fmaxf(1e-3f, gamma_arr[p] * 0.25f);
            if (dz < 0.04f && da < 0.03f && d2 < 3e-3f && d6 < 3e-3f && dsif < 0.08f && dcuv < 3e-3f) active_flags[p] = 0;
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
        if (do_cuv) {
            size_t dbU = (size_t)p * 6 * N_UV, sbU = (size_t)ai * uv_tr_stride * N_UV;
            for (int k = tid; k < uv_tr_stride * N_UV; k += blockDim.x) FK_uv_cur[dbU + k] = FK_uv_tr[sbU + k];
        }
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
    int fit_sif = 0, const float* __restrict__ K_sif_A = nullptr, const float* __restrict__ K_sif_B = nullptr,
    bool clear_uv = false, const float* __restrict__ y_uv = nullptr, const float* __restrict__ se_uv = nullptr,
    const float* __restrict__ FK_uv = nullptr, const float* __restrict__ alb_isa_px = nullptr)
{
    constexpr int NS = 11;
    constexpr int NTRI = (NS * (NS + 1)) / 2; // 66
    int p = blockIdx.x; if (p >= Pn) return;
    int tid = threadIdx.x;
    const bool do_cuv = clear_uv && (fit_sif == 0) && y_uv && se_uv && FK_uv;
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
        float k10 = KSB ? (KB2[k] * p2) : (do_cuv ? (0.10097455f * KB1[k]) : 0.0f);
        float kv[NS] = {KB0[k], KB1[k], 0.0f, 0.0f, dF, 0.0f, KB2[k], KB3[k], KSB ? KSB[k] : 0.0f, 0.0f, k10};
        int id = 0; for (int i = 0; i < NS; ++i) for (int j = i; j < NS; ++j) loc[id++] += w * kv[i] * kv[j];
    }
    if (do_cuv) {
        const float *yuv = y_uv + (size_t)p * N_UV, *suv = se_uv + (size_t)p * N_UV;
        const float *Kuz = FK_uv + (size_t)(p*6+1)*N_UV, *Kua = FK_uv + (size_t)(p*6+2)*N_UV;
        const float *KuA = FK_uv + (size_t)(p*6+3)*N_UV, *Kus = FK_uv + (size_t)(p*6+4)*N_UV;
        const float *Kul = FK_uv + (size_t)(p*6+5)*N_UV;
        for (int k = tid; k < N_UV; k += blockDim.x) {
            if (suv[k] > 1e5f) continue;
            float flr = 0.030f * fmaxf(yuv[k], 0.05f);
            float w = 1.0f / fmaxf(1e-12f, suv[k] + flr * flr);
            float kv[NS] = {Kuz[k], Kua[k], 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, KuA[k], Kus[k], Kul[k]};
            int id = 0; for (int i = 0; i < NS; ++i) for (int j = i; j < NS; ++j) loc[id++] += w * kv[i] * kv[j];
        }
    }
    __shared__ float sm[128][NTRI];
    for (int c = 0; c < NTRI; ++c) sm[tid][c] = loc[c];
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (tid < s) for (int c = 0; c < NTRI; ++c) sm[tid][c] += sm[tid + s][c]; __syncthreads(); }
    if (tid == 0) {
        double A[NS][NS], Inv[NS][NS]; int id = 0;
        double inv_sa_all[NS];
        for (int i = 0; i < NX; ++i) inv_sa_all[i] = (double)inv_sa[i];
        if (alb_isa_px) inv_sa_all[2] = (double)alb_isa_px[p];
        if (do_cuv) {
            inv_sa_all[8]  = 1.0 / (0.06 * 0.06);
            inv_sa_all[9]  = 1.0 / (0.06 * 0.06);
            inv_sa_all[10] = 1.0 / (0.35 * 0.35);
        } else {
            inv_sa_all[8]  = (fit_sif >= 1) ? (1.0 / 16.0)          : 1.0e12;
            inv_sa_all[9]  = (fit_sif >= 2) ? (1.0 / 16.0)          : 1.0e12;
            inv_sa_all[10] = (fit_sif >= 1) ? (1.0 / (0.04 * 0.04)) : 1.0e12;
        }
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
        if (do_cuv) {
            for (int i : {8, 9, 10}) dfs += (float)fmax(0.0, fmin(1.0, 1.0 - Inv[i][i] * inv_sa_all[i]));
        } else {
            if (fit_sif >= 1) dfs += (float)fmax(0.0, fmin(1.0, 1.0 - Inv[8][8] * inv_sa_all[8]));
            if (fit_sif >= 2) dfs += (float)fmax(0.0, fmin(1.0, 1.0 - Inv[9][9] * inv_sa_all[9]));
        }
        diag_out[p*7+6] = dfs;
        for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) cov4x4_out[p*16 + i*4 + j] = (float)Inv[i][j];
    }
}
