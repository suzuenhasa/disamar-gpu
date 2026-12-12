#pragma once
// ============================================================================
// Multi-Band Bi-Layer Aerosol-Above-Cloud (O2-A + O2-B + UV-in-OE)
// (swath_v2/cuda/bilayer_multiband.cuh)
//
// Supports:
//   Config 3: O2-A (Band 6) + O2-B (Band 5) coupled bi-layer OE
//   Config 4: O2-A (Band 6) + O2-B (Band 5) + UV (Band 3: 354..388 nm) directly in OE
//
// Joint 8-state vector (reusing NX = 8):
//   x[0] = z_aer (km AGL)        [shared across O2-A, O2-B, UV]
//   x[1] = ln(AOD_760)           [shared; O2-B & UV scaled by Angstrom alpha]
//   x[2] = A0_A (764 nm albedo)  [tightly anchored beneath thick clouds]
//   x[3] = SSA_388 (if UV active) OR A0_B (691 nm albedo, if O2-A+O2-B only)
//   x[4] = dl_B (O2-B shift, nm)
//   x[5] = dl_A (O2-A shift, nm)
//   x[6] = z_cld (km AGL)        [shared across O2-A, O2-B, UV]
//   x[7] = ln(COD)               [shared; liquid clouds spectrally grey]
// ============================================================================

static constexpr int N_UV = 5;
__constant__ float c_uv_wl[N_UV]        = {354.0f, 367.0f, 374.0f, 380.0f, 388.0f};
// Exact Bodhaine (1999) Rayleigh cross-section ratios vs o2a_static_bundle wl_hr[0]=757.2406 nm
__constant__ float c_uv_ray_ratio[N_UV] = {22.67018f, 19.47940f, 17.99553f, 16.83564f, 15.43194f};
__constant__ float c_uv_ray_beta2[N_UV] = {0.477378f, 0.477605f, 0.477714f, 0.477802f, 0.477911f};

__global__ void k_pack_bl_b6(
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
    x_b6_out[p*NX+3] = 0.0f;
    x_b6_out[p*NX+4] = 0.0f;
    x_b6_out[p*NX+5] = x_joint[p*NX+5];
    x_b6_out[p*NX+6] = x_joint[p*NX+6];
    x_b6_out[p*NX+7] = x_joint[p*NX+7];
}

__global__ void k_pack_bl_b5(
    int n_act, const int* __restrict__ act_list,
    const float* __restrict__ x_joint, float ln_aod_b5_shift, bool has_uv,
    float* __restrict__ x_b5_out)
{
    int ai = blockIdx.x * blockDim.x + threadIdx.x;
    if (ai >= n_act) return;
    int p = act_list[ai];
    x_b5_out[p*NX+0] = x_joint[p*NX+0];
    x_b5_out[p*NX+1] = x_joint[p*NX+1] + ln_aod_b5_shift;
    x_b5_out[p*NX+2] = has_uv ? x_joint[p*NX+2] : x_joint[p*NX+3];
    x_b5_out[p*NX+3] = 0.0f;
    x_b5_out[p*NX+4] = 0.0f;
    x_b5_out[p*NX+5] = x_joint[p*NX+4];
    x_b5_out[p*NX+6] = x_joint[p*NX+6];
    x_b5_out[p*NX+7] = x_joint[p*NX+7];
}

__global__ void k_init_bl_multiband(
    int Pn, bool has_uv, float uv_ssa_prior,
    float* __restrict__ x_init, float* __restrict__ x_prior)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= Pn) return;
    // Neutral low-AOD prior so UV-in-OE can push clean clouds down to AOD ~ 0 and smoke up to AOD ~ 1-3
    if (has_uv) {
        x_prior[p*NX+1] = logf(0.15f); x_init[p*NX+1] = logf(0.25f);
        x_prior[p*NX+3] = uv_ssa_prior; x_init[p*NX+3] = uv_ssa_prior;
    } else {
        x_prior[p*NX+3] = 0.06f; x_init[p*NX+3] = 0.06f;
    }
    x_prior[p*NX+4] = 0.0f; x_init[p*NX+4] = 0.0f;
    x_prior[p*NX+5] = 0.0f; x_init[p*NX+5] = 0.0f;
}

// ============================================================================
// Exact 5-Wavelength UV Adding-Doubling RT Kernel (354, 367, 374, 380, 388 nm)
// Uses exact 6-stream multiple scattering (m=0,1,2) + exact TMS single-scattering
// across all 37 hydrostatic atmospheric layers (zero narrow gas lines in 354..388 nm).
// Launch: <<<n_act * N_UV, BLK_RT>>>
// Output FK_uv_out: [n_act, stride_uv, N_UV] where stride_uv = need_jac ? 6 : 1
//   0: R_uv, 1: dR/dz_aer, 2: dR/dln_aod, 3: dR/dz_cld, 4: dR/dln_cod, 5: dR/dssa_388
// ============================================================================
template<int NG, int M_MODES, bool DO_DELTAM>
__global__ void k_uv5_bilayer_rt(
    int n_act, int N_hr_A, bool need_jac, bool fit_uv_ssa,
    float uv_alpha, float uv_ssa_prior, float uv_aae, float uv_surf_alb, float thresh_low,
    const int* __restrict__ act_list, const float* __restrict__ state_x,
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

    const float wl    = c_uv_wl[iw];
    const float rrat  = c_uv_ray_ratio[iw];
    const float beta2 = c_uv_ray_beta2[iw];
    const float aod_scale = powf(760.0f / wl, uv_alpha);
    const float abs_scale = powf(388.0f / wl, uv_aae);

    const float za0 = state_x[p*NX+0];
    const float la0_v = state_x[p*NX+1];
    const float ssa388_0 = fit_uv_ssa ? fminf(0.999f, fmaxf(0.70f, state_x[p*NX+3])) : uv_ssa_prior;
    const float zc0 = state_x[p*NX+6];
    const float lc0_v = state_x[p*NX+7];

    const float mu0 = fmaxf(1e-4f, cosf(sza_deg[p]*DEG2RAD));
    const float muv = fmaxf(1e-4f, cosf(vza_deg[p]*DEG2RAD));
    const float raa_rad = raa_deg[p] * DEG2RAD;
    const float cosT = -muv*mu0 - sqrtf(fmaxf(0.0f,1.0f-muv*muv))*sqrtf(fmaxf(0.0f,1.0f-mu0*mu0))*cosf(raa_rad);
    const float P_ray = 1.0f + beta2 * (1.5f*cosT*cosT - 0.5f);
    const float dhg_a = 1.0f + AER_G*AER_G - 2.0f*AER_G*cosT, P_hg_a = (1.0f - AER_G*AER_G)/(dhg_a*sqrtf(dhg_a));
    const float dhg_c = 1.0f + CLD_G*CLD_G - 2.0f*CLD_G*cosT, P_hg_c = (1.0f - CLD_G*CLD_G)/(dhg_c*sqrtf(dhg_c));
    float Pp = 1.0f, Pc = cosT, shg_a = 1.0f + 3.0f*AER_G*cosT, shg_c = 1.0f + 3.0f*CLD_G*cosT, sone = 1.0f + 3.0f*cosT;
    for (int l = 2; l < M_MODES; ++l) {
        float Pn_l = ((2*l - 1)*cosT*Pc - (l - 1)*Pp) / (float)l;
        shg_a = fmaf((float)(2*l+1)*c_hg_chi[l],  Pn_l, shg_a);
        shg_c = fmaf((float)(2*l+1)*c_cld_chi[l], Pn_l, shg_c);
        sone  = fmaf((float)(2*l+1),              Pn_l, sone);
        Pp = Pc; Pc = Pn_l;
    }
    const float inv_m = 1.0f/muv + 1.0f/mu0, pref = 0.25f/(muv + mu0);

    // Load exact per-pixel hydrostatic Rayleigh optical depths scaled to UV wavelength wl
    __shared__ float s_tr[N_LAY], s_ch[N_LAY], s_zl[N_LAY+1];
    if (tid < N_LAY) {
        s_tr[tid] = tau_ray_A[((size_t)p * N_LAY + tid) * N_hr_A + 0] * rrat;
        s_ch[tid] = chapman_M[p * N_LAY + tid];
    }
    if (tid <= N_LAY) s_zl[tid] = z_lev[p * (N_LAY + 1) + tid];
    __syncthreads();

    __shared__ float Rt[N2], Rb[N2], Td[N2], Tu[N2], Ea[N];
    __shared__ float LR[N2], LT[N2], EL[N], D[N2], Q[N2], AB[N2], U[N2], Rn[N2], Tn[N2];
    __shared__ float s_wa[N_LAY], s_wc[N_LAY];
    __shared__ int s_lu0, s_lu1;
    __shared__ float s_rm_acc;

    const float* u_px = u_arr + p * N;

    auto eval_uv_point = [&](float za, float ln_aod, float ssa388, float zc, float ln_cod) -> float {
        const float aod_uv = expf(ln_aod) * aod_scale;
        const float cod_uv = expf(ln_cod);
        const float ssa_uv = fminf(0.9999f, fmaxf(0.50f, 1.0f - (1.0f - ssa388) * abs_scale));

        if (tid == 0) {
            float dm1[N_LAY], dm2[N_LAY];
            int ia0, ia1, ic0, ic1;
            compute_aerosol_box(za, AER_DZ_DEF, s_zl, s_wa, dm1, dm2, ia0, ia1);
            compute_aerosol_box(zc, CLD_DZ,     s_zl, s_wc, dm1, dm2, ic0, ic1);
            s_lu0 = min(ia0, ic0);
            s_lu1 = min(K_TROPO - 1, max(ia1, ic1));
            s_rm_acc = 0.0f;
        }
        __syncthreads();
        const int lu0 = s_lu0, lu1 = s_lu1;

        // Precompute Rayleigh totals below lu0 and above lu1 (exact for homogeneous pure Rayleigh!)
        float tr_bot = 0.0f, ch_bot_num = 0.0f;
        for (int l = 0; l < lu0; ++l) { tr_bot += s_tr[l]; ch_bot_num += s_tr[l] * s_ch[l]; }
        float ch_bot = (tr_bot > 1e-12f) ? (ch_bot_num / tr_bot) : s_ch[0];

        float tr_top = 0.0f, ch_top_num = 0.0f;
        for (int l = lu1 + 1; l < N_LAY; ++l) { tr_top += s_tr[l]; ch_top_num += s_tr[l] * s_ch[l]; }
        float ch_top = (tr_top > 1e-12f) ? (ch_top_num / tr_top) : s_ch[N_LAY - 1];

        for (int m = 0; m < 3; ++m) {
            const float *pb_m = pb + (size_t)(p*M_MODES + m)*M_MODES*N;
            const float *mb_m = mb + (size_t)(p*M_MODES + m)*M_MODES*N;

            // 1. Initialize bottom stack with Lambertian UV surface (m == 0 only)
            if (tid < N2) {
                int i = tid / N, j = tid % N;
                float rs = (m == 0) ? (uv_surf_alb * get_w<NG>(i) * get_w<NG>(j)) : 0.0f;
                Rt[tid] = rs; Rb[tid] = rs; Td[tid] = 0.0f; Tu[tid] = 0.0f;
            }
            if (tid < N) Ea[tid] = 0.0f;
            __syncthreads();

            auto stack_slab = [&](float ts, float ss, float af, float cf, float ch_l) {
                if (ts <= 1e-9f) return;
                build_layer_rt<NG, M_MODES, DO_DELTAM>(
                    m, ts, ss, af, beta2, thresh_low, u_px, dmup+p*N2, dmum+p*N2, dmus+p*N2,
                    pb_m, mb_m, LR, LT, EL, D, Q, AB, U, Rn, Tn, -1, nullptr, cf);
                if (tid < N) EL[tid] = expf(-fminf(80.0f, ts * ((tid == NG+1) ? ch_l : (1.0f/u_px[tid]))));
                __syncthreads();
                // Stack slab (LR, LT, EL) ABOVE existing bottom stack (Rt, Rb, Td, Tu, Ea)
                add_ray_inhom<NG>(Rt, Rb, Td, Tu, Ea, LR, LR, LT, LT, EL, Rt, Rb, Td, Tu, Ea, D, Q, AB, U, Rn, Tn);
            };

            // 2. Pure-Rayleigh bottom slab [0 .. lu0-1]
            stack_slab(tr_bot, 1.0f, 0.0f, 0.0f, ch_bot);

            // 3. Active cloud/aerosol region [lu0 .. lu1] (collapse any contiguous pure-Rayleigh gap in the middle!)
            int l = lu0;
            while (l <= lu1) {
                if (s_wa[l] == 0.0f && s_wc[l] == 0.0f) {
                    float tr_gap = 0.0f, ch_gnum = 0.0f;
                    while (l <= lu1 && s_wa[l] == 0.0f && s_wc[l] == 0.0f) {
                        tr_gap += s_tr[l]; ch_gnum += s_tr[l] * s_ch[l]; ++l;
                    }
                    stack_slab(tr_gap, 1.0f, 0.0f, 0.0f, (tr_gap > 1e-12f) ? (ch_gnum / tr_gap) : s_ch[lu0]);
                } else {
                    float ta = aod_uv * s_wa[l], tc = cod_uv * s_wc[l], tr = s_tr[l];
                    float ts, ss, af, cf;
                    layer_dm_bilayer<M_MODES, DO_DELTAM>(0.0f, tr, ta, tc, ssa_uv, ts, ss, af, cf);
                    stack_slab(ts, ss, af, cf, s_ch[l]);
                    ++l;
                }
            }

            // 4. Pure-Rayleigh top slab [lu1+1 .. N_LAY-1]
            stack_slab(tr_top, 1.0f, 0.0f, 0.0f, ch_top);

            if (tid == 0) {
                float wt = (m == 0) ? 1.0f : 2.0f;
                s_rm_acc += wt * Rt[NG * N + (NG + 1)] * cosf((float)m * raa_rad);
            }
            __syncthreads();
        }

        // Exact TMS single-scattering correction across all 37 layers (thread 0)
        if (tid == 0) {
            if constexpr (DO_DELTAM) {
                float cve = 0.0f, cse = 0.0f, cvd = 0.0f, csd = 0.0f;
                float re = 0.0f, rd = 0.0f;
                for (int l = N_LAY - 1; l >= 0; --l) {
                    float tr = s_tr[l], ta = aod_uv * s_wa[l], tc = cod_uv * s_wc[l];
                    float tsca = tr + ta * ssa_uv + tc * CLD_SSA;
                    float ttot = tr + ta + tc;
                    float ssa = (ttot > 1e-30f) ? (tsca / ttot) : 0.0f;
                    float af  = (tsca > 1e-30f) ? (ta * ssa_uv / tsca) : 0.0f;
                    float cf  = (tsca > 1e-30f) ? (tc * CLD_SSA / tsca) : 0.0f;
                    float f = af * c_hg_chi[M_MODES] + cf * c_cld_chi[M_MODES];
                    float sc = fmaxf(1e-6f, 1.0f - ssa * f);
                    float ts = sc * ttot, ss = ((1.0f - f) * ssa) / sc;
                    float Pex = (1.0f - af - cf)*P_ray + af*P_hg_a + cf*P_hg_c;
                    float Pdm = (f > 0.0f) ? (((1.0f - af - cf)*P_ray + af*shg_a + cf*shg_c - f*sone) / fmaxf(1e-6f, 1.0f - f)) : P_ray;
                    re += pref * ssa * Pex * (-expm1f(-ttot*inv_m)) * expf(-fminf(80.0f, cve + cse));
                    rd += pref * ss  * Pdm * (-expm1f(-ts  *inv_m)) * expf(-fminf(80.0f, cvd + csd));
                    float Ml = s_ch[l];
                    cve += ttot/muv; cse += ttot*Ml; cvd += ts/muv; csd += ts*Ml;
                }
                s_rm_acc += (re - rd);
            }
        }
        __syncthreads();
        return s_rm_acc;
    };

    const int stride = need_jac ? 6 : 1;
    float R0 = eval_uv_point(za0, la0_v, ssa388_0, zc0, lc0_v);
    if (tid == 0) FK_uv_out[(ai * stride + 0) * N_UV + iw] = R0;
    if (need_jac) {
        const float hz = 5e-3f, ha = 5e-3f, hs = 2e-3f;
        float R_za  = eval_uv_point(za0 + hz, la0_v,      ssa388_0, zc0,      lc0_v);
        float R_la  = eval_uv_point(za0,      la0_v + ha, ssa388_0, zc0,      lc0_v);
        float R_zc  = eval_uv_point(za0,      la0_v,      ssa388_0, zc0 + hz, lc0_v);
        float R_lc  = eval_uv_point(za0,      la0_v,      ssa388_0, zc0,      lc0_v + ha);
        float R_ssa = fit_uv_ssa ? eval_uv_point(za0, la0_v, fminf(0.9999f, ssa388_0 + hs), zc0, lc0_v) : R0;
        if (tid == 0) {
            FK_uv_out[(ai * stride + 1) * N_UV + iw] = (R_za  - R0) / hz;
            FK_uv_out[(ai * stride + 2) * N_UV + iw] = (R_la  - R0) / ha;
            FK_uv_out[(ai * stride + 3) * N_UV + iw] = (R_zc  - R0) / hz;
            FK_uv_out[(ai * stride + 4) * N_UV + iw] = (R_lc  - R0) / ha;
            FK_uv_out[(ai * stride + 5) * N_UV + iw] = fit_uv_ssa ? ((R_ssa - R0) / hs) : 0.0f;
        }
    }
}

// ============================================================================
// Coupled Multi-Band Bi-Layer Rodgers Levenberg-Marquardt OE Kernels
// Handles BOTH Config 3 (O2-A + O2-B) AND Config 4 (O2-A + O2-B + UV-in-OE)
// ============================================================================
__global__ void k_oe_propose_bl_mb(
    int n_act, int N_nom_A, int N_nom_B, bool has_b5, bool has_uv, bool fit_uv_ssa,
    const int* __restrict__ act_list,
    const float* __restrict__ y_A, const float* __restrict__ se_A, const float* __restrict__ FK_A,
    const float* __restrict__ wl_A, const int* __restrict__ gpx_idx,
    const float* __restrict__ nat_wl_A, const int* __restrict__ nat_n_A,
    const float* __restrict__ y_B, const float* __restrict__ se_B, const float* __restrict__ FK_B,
    const float* __restrict__ wl_B, const float* __restrict__ nat_wl_B, const int* __restrict__ nat_n_B,
    const float* __restrict__ y_uv, const float* __restrict__ se_uv, const float* __restrict__ FK_uv,
    const float* __restrict__ x_cur, const float* __restrict__ x_prior, const float* __restrict__ inv_sa, const float* __restrict__ gamma_arr,
    float* __restrict__ cost_cur_out, float* __restrict__ chi2_cur_out, float* __restrict__ x_trial_out)
{
    int ai = blockIdx.x; if (ai >= n_act) return;
    int p = act_list[ai], tid = threadIdx.x;

    int nA = N_nom_A; const float* wA = wl_A;
    if (nat_wl_A && gpx_idx) { int gx = gpx_idx[p]; nA = nat_n_A[gx]; wA = nat_wl_A + (size_t)gx * N_nom_A; }
    int nB = N_nom_B; const float* wB = wl_B;
    if (has_b5 && nat_wl_B && gpx_idx) { int gx = gpx_idx[p]; nB = nat_n_B[gx]; wB = nat_wl_B + (size_t)gx * N_nom_B; }

    const float *ya = y_A + (size_t)p * N_nom_A, *sa = se_A + (size_t)p * N_nom_A;
    const float *FA = FK_A + (size_t)(p*7+0)*N_nom_A, *KA_za = FK_A + (size_t)(p*7+1)*N_nom_A;
    const float *KA_la = FK_A + (size_t)(p*7+2)*N_nom_A, *KA_A0 = FK_A + (size_t)(p*7+3)*N_nom_A;
    const float *KA_zc = FK_A + (size_t)(p*7+5)*N_nom_A, *KA_lc = FK_A + (size_t)(p*7+6)*N_nom_A;

    const float dl_B = x_cur[p*NX+4], dl_A = x_cur[p*NX+5];
    float loc[46] = {0};

    // 1. Band-6 (O2-A) contribution
    for (int k = tid; k < nA; k += blockDim.x) {
        if (sa[k] > 1e5f) continue;
        float w = 1.0f / fmaxf(1e-12f, sa[k]);
        float dF = eval_dF_dl(FA, wA, k, nA);
        float r = ya[k] - (FA[k] + dl_A * dF);
        float kv[NX] = {KA_za[k], KA_la[k], KA_A0[k], 0.0f, 0.0f, dF, KA_zc[k], KA_lc[k]};
        loc[0] += w * r * r; loc[45] += 1.0f;
        int id = 1;
        for (int i = 0; i < NX; ++i) {
            loc[37 + i] += w * kv[i] * r;
            for (int j = i; j < NX; ++j) loc[id++] += w * kv[i] * kv[j];
        }
    }
    // 2. Band-5 (O2-B) contribution
    if (has_b5 && FK_B) {
        const float *yb = y_B + (size_t)p * N_nom_B, *sb = se_B + (size_t)p * N_nom_B;
        const float *FB = FK_B + (size_t)(p*7+0)*N_nom_B, *KB_za = FK_B + (size_t)(p*7+1)*N_nom_B;
        const float *KB_la = FK_B + (size_t)(p*7+2)*N_nom_B, *KB_A0 = FK_B + (size_t)(p*7+3)*N_nom_B;
        const float *KB_zc = FK_B + (size_t)(p*7+5)*N_nom_B, *KB_lc = FK_B + (size_t)(p*7+6)*N_nom_B;
        for (int k = tid; k < nB; k += blockDim.x) {
            if (sb[k] > 1e5f) continue;
            float w = 1.0f / fmaxf(1e-12f, sb[k]);
            float dF = eval_dF_dl(FB, wB, k, nB);
            float r = yb[k] - (FB[k] + dl_B * dF);
            float k2 = has_uv ? KB_A0[k] : 0.0f;
            float k3 = has_uv ? 0.0f     : KB_A0[k];
            float kv[NX] = {KB_za[k], KB_la[k], k2, k3, dF, 0.0f, KB_zc[k], KB_lc[k]};
            loc[0] += w * r * r; loc[45] += 1.0f;
            int id = 1;
            for (int i = 0; i < NX; ++i) {
                loc[37 + i] += w * kv[i] * r;
                for (int j = i; j < NX; ++j) loc[id++] += w * kv[i] * kv[j];
            }
        }
    }
    // 3. Band-3 UV (354..388 nm) direct OE contribution (5 channels)
    if (has_uv && FK_uv && tid < N_UV) {
        const float *yu = y_uv + (size_t)p * N_UV, *su = se_uv + (size_t)p * N_UV;
        if (su[tid] < 1e5f) {
            const float *FU = FK_uv + (size_t)(p*6+0)*N_UV;
            const float *KU_za = FK_uv + (size_t)(p*6+1)*N_UV, *KU_la = FK_uv + (size_t)(p*6+2)*N_UV;
            const float *KU_zc = FK_uv + (size_t)(p*6+3)*N_UV, *KU_lc = FK_uv + (size_t)(p*6+4)*N_UV;
            const float *KU_ss = FK_uv + (size_t)(p*6+5)*N_UV;
            float w = 1.0f / fmaxf(1e-12f, su[tid]);
            float r = yu[tid] - FU[tid];
            float kv[NX] = {KU_za[tid], KU_la[tid], 0.0f, fit_uv_ssa ? KU_ss[tid] : 0.0f, 0.0f, 0.0f, KU_zc[tid], KU_lc[tid]};
            loc[0] += w * r * r; loc[45] += 1.0f;
            int id = 1;
            for (int i = 0; i < NX; ++i) {
                loc[37 + i] += w * kv[i] * r;
                for (int j = i; j < NX; ++j) loc[id++] += w * kv[i] * kv[j];
            }
        }
    }

    __shared__ float sm[128][46];
    for (int c = 0; c < 46; ++c) sm[tid][c] = loc[c];
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (tid < s) for (int c = 0; c < 46; ++c) sm[tid][c] += sm[tid + s][c]; __syncthreads(); }

    if (tid == 0) {
        double H[NX][NX], g[NX], chi2 = sm[0][0], pc = 0.0, gam = gamma_arr[p];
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
        dx[0] = fmax(-2.5,  fmin(2.5,  dx[0]));
        dx[1] = fmax(-1.8,  fmin(1.8,  dx[1]));
        dx[2] = fmax(-0.15, fmin(0.15, dx[2]));
        dx[3] = has_uv ? fmax(-0.06, fmin(0.06, dx[3])) : fmax(-0.15, fmin(0.15, dx[3]));
        dx[4] = fmax(-0.015, fmin(0.015, dx[4]));
        dx[5] = fmax(-0.015, fmin(0.015, dx[5]));
        dx[6] = fmax(-2.0,  fmin(2.0,  dx[6]));
        dx[7] = fmax(-1.2,  fmin(1.2,  dx[7]));

        float zc_new = fminf(9.5f,  fmaxf(0.15f, x_cur[p*NX+6] + (float)dx[6]));
        float za_new = fminf(12.5f, fmaxf(zc_new + 0.50f, x_cur[p*NX+0] + (float)dx[0]));
        x_trial_out[p*NX+0] = za_new;
        x_trial_out[p*NX+1] = fminf(2.4f,  fmaxf(-6.5f, x_cur[p*NX+1] + (float)dx[1]));
        x_trial_out[p*NX+2] = fminf(0.95f, fmaxf(0.005f, x_cur[p*NX+2] + (float)dx[2]));
        x_trial_out[p*NX+3] = has_uv ? fminf(0.999f, fmaxf(0.72f, x_cur[p*NX+3] + (float)dx[3]))
                                     : fminf(0.95f,  fmaxf(0.005f, x_cur[p*NX+3] + (float)dx[3]));
        x_trial_out[p*NX+4] = fminf(0.03f, fmaxf(-0.03f, x_cur[p*NX+4] + (float)dx[4]));
        x_trial_out[p*NX+5] = fminf(0.03f, fmaxf(-0.03f, x_cur[p*NX+5] + (float)dx[5]));
        x_trial_out[p*NX+6] = zc_new;
        x_trial_out[p*NX+7] = fminf(4.4f,  fmaxf(-0.7f,  x_cur[p*NX+7] + (float)dx[7]));
    }
}

__global__ void k_oe_accept_bl_mb(
    int n_act, int N_nom_A, int N_nom_B, int trial_stA, int trial_stU, bool has_b5, bool has_uv,
    const int* __restrict__ act_list, uint8_t* __restrict__ active_flags,
    const float* __restrict__ y_A, const float* __restrict__ se_A, const float* __restrict__ wl_A,
    const int* __restrict__ gpx_idx, const float* __restrict__ nat_wl_A, const int* __restrict__ nat_n_A,
    float* __restrict__ FK_A_cur, const float* __restrict__ FK_A_tr,
    const float* __restrict__ y_B, const float* __restrict__ se_B, const float* __restrict__ wl_B,
    const float* __restrict__ nat_wl_B, const int* __restrict__ nat_n_B,
    float* __restrict__ FK_B_cur, const float* __restrict__ FK_B_tr,
    const float* __restrict__ y_uv, const float* __restrict__ se_uv,
    float* __restrict__ FK_uv_cur, const float* __restrict__ FK_uv_tr,
    float* __restrict__ x_cur, const float* __restrict__ x_trial,
    const float* __restrict__ x_prior, const float* __restrict__ inv_sa,
    const float* __restrict__ cost_cur, float* __restrict__ chi2_out, float* __restrict__ gamma_arr, int* __restrict__ iter_cnt)
{
    int ai = blockIdx.x; if (ai >= n_act) return;
    int p = act_list[ai], tid = threadIdx.x;

    int nA = N_nom_A; const float* wA = wl_A;
    if (nat_wl_A && gpx_idx) { int gx = gpx_idx[p]; nA = nat_n_A[gx]; wA = nat_wl_A + (size_t)gx * N_nom_A; }
    int nB = N_nom_B; const float* wB = wl_B;
    if (has_b5 && nat_wl_B && gpx_idx) { int gx = gpx_idx[p]; nB = nat_n_B[gx]; wB = nat_wl_B + (size_t)gx * N_nom_B; }

    const float *ya = y_A + (size_t)p * N_nom_A, *sa = se_A + (size_t)p * N_nom_A, *FA = FK_A_tr + (size_t)(ai * trial_stA) * N_nom_A;
    const float dl_B = x_trial[p*NX+4], dl_A = x_trial[p*NX+5];

    float loc = 0.0f, loc_n = 0.0f;
    for (int k = tid; k < nA; k += blockDim.x) {
        if (sa[k] > 1e5f) continue;
        float r = ya[k] - (FA[k] + dl_A * eval_dF_dl(FA, wA, k, nA));
        loc += r * r / fmaxf(1e-12f, sa[k]); loc_n += 1.0f;
    }
    if (has_b5 && FK_B_tr) {
        const float *yb = y_B + (size_t)p * N_nom_B, *sb = se_B + (size_t)p * N_nom_B, *FB = FK_B_tr + (size_t)(ai * trial_stA) * N_nom_B;
        for (int k = tid; k < nB; k += blockDim.x) {
            if (sb[k] > 1e5f) continue;
            float r = yb[k] - (FB[k] + dl_B * eval_dF_dl(FB, wB, k, nB));
            loc += r * r / fmaxf(1e-12f, sb[k]); loc_n += 1.0f;
        }
    }
    if (has_uv && FK_uv_tr && tid < N_UV) {
        const float *yu = y_uv + (size_t)p * N_UV, *su = se_uv + (size_t)p * N_UV, *FU = FK_uv_tr + (size_t)(ai * trial_stU) * N_UV;
        if (su[tid] < 1e5f) {
            float r = yu[tid] - FU[tid];
            loc += r * r / fmaxf(1e-12f, su[tid]); loc_n += 1.0f;
        }
    }

    __shared__ float sm[128], sm_n[128]; __shared__ bool accepted;
    sm[tid] = loc; sm_n[tid] = loc_n; __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (tid < s) { sm[tid] += sm[tid + s]; sm_n[tid] += sm_n[tid + s]; } __syncthreads(); }
    if (tid == 0) {
        double c2 = sm[0], pt = 0.0;
        float n_eff = fmaxf(1.0f, sm_n[0]);
        for (int i = 0; i < NX; ++i) { double dx = x_trial[p*NX+i] - x_prior[p*NX+i]; pt += inv_sa[i] * dx * dx; }
        float ct = (float)(c2 + pt); iter_cnt[p] += 1; accepted = (ct < cost_cur[p]);
        if (accepted) {
            float dza = fabsf(x_trial[p*NX+0] - x_cur[p*NX+0]), dla = fabsf(x_trial[p*NX+1] - x_cur[p*NX+1]);
            float dzc = fabsf(x_trial[p*NX+6] - x_cur[p*NX+6]), dlc = fabsf(x_trial[p*NX+7] - x_cur[p*NX+7]);
            for (int i = 0; i < NX; ++i) x_cur[p*NX+i] = x_trial[p*NX+i];
            chi2_out[p] = (float)(c2 / n_eff);
            gamma_arr[p] = fmaxf(1e-3f, gamma_arr[p] * 0.25f);
            if (dza < 0.05f && dla < 0.04f && dzc < 0.05f && dlc < 0.04f) active_flags[p] = 0;
        } else {
            gamma_arr[p] = fminf(1e4f, gamma_arr[p] * 6.0f);
            if (gamma_arr[p] >= 2e2f) active_flags[p] = 0;
        }
    }
    __syncthreads();
    if (accepted) {
        size_t dbA = (size_t)p * 7 * N_nom_A, sbA = (size_t)ai * trial_stA * N_nom_A;
        for (int k = tid; k < trial_stA * N_nom_A; k += blockDim.x) FK_A_cur[dbA + k] = FK_A_tr[sbA + k];
        if (has_b5 && FK_B_cur && FK_B_tr) {
            size_t dbB = (size_t)p * 7 * N_nom_B, sbB = (size_t)ai * trial_stA * N_nom_B;
            for (int k = tid; k < trial_stA * N_nom_B; k += blockDim.x) FK_B_cur[dbB + k] = FK_B_tr[sbB + k];
        }
        if (has_uv && FK_uv_cur && FK_uv_tr) {
            size_t dbU = (size_t)p * 6 * N_UV, sbU = (size_t)ai * trial_stU * N_UV;
            for (int k = tid; k < trial_stU * N_UV; k += blockDim.x) FK_uv_cur[dbU + k] = FK_uv_tr[sbU + k];
        }
    }
}

__global__ void k_oe_posterior_bl_mb(
    int Pn, int N_nom_A, int N_nom_B, bool has_b5, bool has_uv, bool fit_uv_ssa,
    const float* __restrict__ se_A, const float* __restrict__ FK_A, const float* __restrict__ wl_A,
    const int* __restrict__ gpx_idx, const float* __restrict__ nat_wl_A, const int* __restrict__ nat_n_A,
    const float* __restrict__ se_B, const float* __restrict__ FK_B, const float* __restrict__ wl_B,
    const float* __restrict__ nat_wl_B, const int* __restrict__ nat_n_B,
    const float* __restrict__ se_uv, const float* __restrict__ FK_uv,
    const float* __restrict__ x_cur, const float* __restrict__ inv_sa,
    float* __restrict__ diag_out, float* __restrict__ cov4x4_out)
{
    int p = blockIdx.x; if (p >= Pn) return;
    int tid = threadIdx.x;
    int nA = N_nom_A; const float* wA = wl_A;
    if (nat_wl_A && gpx_idx) { int gx = gpx_idx[p]; nA = nat_n_A[gx]; wA = nat_wl_A + (size_t)gx * N_nom_A; }
    int nB = N_nom_B; const float* wB = wl_B;
    if (has_b5 && nat_wl_B && gpx_idx) { int gx = gpx_idx[p]; nB = nat_n_B[gx]; wB = nat_wl_B + (size_t)gx * N_nom_B; }

    float loc[36] = {0};
    const float *sa = se_A + (size_t)p * N_nom_A;
    const float *FA = FK_A + (size_t)(p*7+0)*N_nom_A, *KA_za = FK_A + (size_t)(p*7+1)*N_nom_A;
    const float *KA_la = FK_A + (size_t)(p*7+2)*N_nom_A, *KA_A0 = FK_A + (size_t)(p*7+3)*N_nom_A;
    const float *KA_zc = FK_A + (size_t)(p*7+5)*N_nom_A, *KA_lc = FK_A + (size_t)(p*7+6)*N_nom_A;
    for (int k = tid; k < nA; k += blockDim.x) {
        if (sa[k] > 1e5f) continue;
        float w = 1.0f / fmaxf(1e-12f, sa[k]);
        float dF = eval_dF_dl(FA, wA, k, nA);
        float kv[NX] = {KA_za[k], KA_la[k], KA_A0[k], 0.0f, 0.0f, dF, KA_zc[k], KA_lc[k]};
        int id = 0; for (int i = 0; i < NX; ++i) for (int j = i; j < NX; ++j) loc[id++] += w * kv[i] * kv[j];
    }
    if (has_b5 && FK_B) {
        const float *sb = se_B + (size_t)p * N_nom_B;
        const float *FB = FK_B + (size_t)(p*7+0)*N_nom_B, *KB_za = FK_B + (size_t)(p*7+1)*N_nom_B;
        const float *KB_la = FK_B + (size_t)(p*7+2)*N_nom_B, *KB_A0 = FK_B + (size_t)(p*7+3)*N_nom_B;
        const float *KB_zc = FK_B + (size_t)(p*7+5)*N_nom_B, *KB_lc = FK_B + (size_t)(p*7+6)*N_nom_B;
        for (int k = tid; k < nB; k += blockDim.x) {
            if (sb[k] > 1e5f) continue;
            float w = 1.0f / fmaxf(1e-12f, sb[k]);
            float dF = eval_dF_dl(FB, wB, k, nB);
            float kv[NX] = {KB_za[k], KB_la[k], has_uv ? KB_A0[k] : 0.0f, has_uv ? 0.0f : KB_A0[k], dF, 0.0f, KB_zc[k], KB_lc[k]};
            int id = 0; for (int i = 0; i < NX; ++i) for (int j = i; j < NX; ++j) loc[id++] += w * kv[i] * kv[j];
        }
    }
    if (has_uv && FK_uv && tid < N_UV) {
        const float *su = se_uv + (size_t)p * N_UV;
        if (su[tid] < 1e5f) {
            const float *KU_za = FK_uv + (size_t)(p*6+1)*N_UV, *KU_la = FK_uv + (size_t)(p*6+2)*N_UV;
            const float *KU_zc = FK_uv + (size_t)(p*6+3)*N_UV, *KU_lc = FK_uv + (size_t)(p*6+4)*N_UV;
            const float *KU_ss = FK_uv + (size_t)(p*6+5)*N_UV;
            float w = 1.0f / fmaxf(1e-12f, su[tid]);
            float kv[NX] = {KU_za[tid], KU_la[tid], 0.0f, fit_uv_ssa ? KU_ss[tid] : 0.0f, 0.0f, 0.0f, KU_zc[tid], KU_lc[tid]};
            int id = 0; for (int i = 0; i < NX; ++i) for (int j = i; j < NX; ++j) loc[id++] += w * kv[i] * kv[j];
        }
    }
    __shared__ float sm[128][36];
    for (int c = 0; c < 36; ++c) sm[tid][c] = loc[c];
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) { if (tid < s) for (int c = 0; c < 36; ++c) sm[tid][c] += sm[tid + s][c]; __syncthreads(); }

    if (tid == 0) {
        double H[NX][NX], Inv[NX][NX];
        int id = 0;
        for (int i = 0; i < NX; ++i) {
            for (int j = i; j < NX; ++j) { H[i][j] = sm[0][id]; H[j][i] = sm[0][id]; ++id; }
        }
        for (int i = 0; i < NX; ++i) {
            H[i][i] += inv_sa[i];
            for (int j = 0; j < NX; ++j) Inv[i][j] = (i == j) ? 1.0 : 0.0;
        }
        for (int k = 0; k < NX; ++k) {
            int pr = k; double mx = fabs(H[k][k]);
            for (int r = k + 1; r < NX; ++r) if (fabs(H[r][k]) > mx) { mx = fabs(H[r][k]); pr = r; }
            if (pr != k) {
                for (int c = 0; c < NX; ++c) {
                    double t = H[k][c]; H[k][c] = H[pr][c]; H[pr][c] = t;
                    t = Inv[k][c]; Inv[k][c] = Inv[pr][c]; Inv[pr][c] = t;
                }
            }
            double piv = H[k][k];
            if (fabs(piv) < 1e-30) continue;
            for (int c = 0; c < NX; ++c) { H[k][c] /= piv; Inv[k][c] /= piv; }
            for (int r = 0; r < NX; ++r) {
                if (r == k) continue;
                double f = H[r][k];
                for (int c = 0; c < NX; ++c) { H[r][c] -= f * H[k][c]; Inv[r][c] -= f * Inv[k][c]; }
            }
        }
        double aod_v = exp((double)x_cur[p*NX+1]);
        diag_out[p*7+0] = (float)sqrt(fmax(0.0, Inv[0][0]));
        diag_out[p*7+1] = (float)(aod_v * sqrt(fmax(0.0, Inv[1][1])));
        diag_out[p*7+2] = (float)sqrt(fmax(0.0, Inv[2][2]));
        diag_out[p*7+3] = (float)sqrt(fmax(0.0, Inv[6][6])); // sig_z_cld
        double dfs = 0.0;
        for (int i = 0; i < NX; ++i) {
            if (inv_sa[i] < 1e10f) dfs += fmax(0.0, 1.0 - Inv[i][i] * inv_sa[i]);
        }
        diag_out[p*7+4] = (float)fmax(0.0, 1.0 - Inv[0][0] * inv_sa[0]);
        diag_out[p*7+5] = (float)fmax(0.0, 1.0 - Inv[1][1] * inv_sa[1]);
        diag_out[p*7+6] = (float)dfs;
        // Store 4x4 covariance of (z_aer, ln_aod, z_cld, ln_cod) -> indices {0, 1, 6, 7}
        const int idx4[4] = {0, 1, 6, 7};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                cov4x4_out[p*16 + i*4 + j] = (float)Inv[idx4[i]][idx4[j]];
    }
}
