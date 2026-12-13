#pragma once
// ============================================================================
// 6-Regime GPU Synthetic Identifiability Sweep (OSSE)
// (swath_v2/cuda/osse_identifiability.cuh)
//
// Sweeps all 6 cloudy atmospheric regimes across viewing geometry, cloud
// altitude/COD, aerosol altitude/AOD/SSA/Angstrom, cirrus optical depth, and
// realistic TROPOMI SNR noise, then evaluates all 4 retrieval configurations:
//   Config 1: O2-A alone
//   Config 2: O2-A + UV AAI gating (post-retrieval filter on exact synthetic AAI)
//   Config 3: O2-A + O2-B
//   Config 4: O2-A + O2-B + UV (354..388 nm) directly inside Optimal Estimation
//             (both fixed absorbing-smoke SSA_388=0.87 and free SSA_388!)
//
// Zero "inverse crime": truth generator uses full 3-layer (water cloud + aerosol
// + upper ice cirrus) 6-stream adding-doubling with species-specific phase
// functions (g_cld=0.85, g_cir=0.78, g_dust=0.74, g_smoke=0.70) and spectral
// SSA/Angstrom laws, while retrievals use the generic bi-layer forward model.
// ============================================================================

struct OsseTruth {
    int   regime;      // 0..5
    float sza, vza, raa, surf_p;
    float alb_a, alb_b, alb_uv;
    float z_cld, cod;
    float z_aer, aod_760, g_aer, ssa_760, ssa_687, ssa_388, alpha, aae;
    float z_cir, tau_cir;
};

static constexpr float CIR_G   = 0.78f;
static constexpr float CIR_SSA = 0.9999f;
static constexpr float CIR_DZ  = 0.80f;

// General 3-component (Rayleigh + Aerosol + Water Cloud + Ice Cirrus) single-layer doubling
// Matches build_layer_rt() bit-for-bit (including Wiscombe/de Haan flux renormalization & dmup/dmum)!
template<int NG, int M_MODES, bool DO_DELTAM>
__device__ void build_layer_rt_trilayer(
    int mode, float tau, float ssa, float af, float cf, float cif,
    float g_aer, float ray_beta2, float thresh,
    const float* u_px, const float* dmup, const float* dmum, const uint8_t* dmus,
    const float* pb_m, const float* mb_m,
    float* R, float* Tm, float* E, float* D, float* Q, float* AB, float* U, float* Rn, float* Tn)
{
    constexpr int N = NG + 2, N2 = N * N;
    const int tid = threadIdx.x;
    const int max_l = ((af > 0.0f || cf > 0.0f || cif > 0.0f) ? (M_MODES - 1) : 2);
    if (tau <= 1e-12f || ssa <= 1e-12f || mode > max_l) {
        if (tid < N2) { R[tid] = 0.0f; Tm[tid] = 0.0f; }
        if (tid < N)  { E[tid] = expf(-fminf(80.0f, tau / u_px[tid])); }
        __syncthreads();
        return;
    }
    float f_a = 1.0f, f_c = 1.0f, f_i = 1.0f;
    for (int l = 0; l < M_MODES; ++l) { f_a *= g_aer; f_c *= CLD_G; f_i *= CIR_G; }
    const float f_tr = DO_DELTAM ? (af * f_a + cf * f_c + cif * f_i) : 0.0f;
    const float inv_1mf = 1.0f / fmaxf(1e-6f, 1.0f - f_tr);

    __shared__ float sh_beta[M_MODES];
    if (tid == 0) {
        float ga_p = 1.0f, gc_p = 1.0f, gi_p = 1.0f;
        for (int l = 0; l < M_MODES; ++l) {
            float chi_r = (l == 0) ? 1.0f : ((l == 2) ? (ray_beta2 * 0.2f) : 0.0f);
            float chi = (1.0f - af - cf - cif) * chi_r + af * ga_p + cf * gc_p + cif * gi_p;
            sh_beta[l] = (float)(2 * l + 1) * ((DO_DELTAM && f_tr > 0.0f) ? ((chi - f_tr) * inv_1mf) : chi);
            ga_p *= g_aer; gc_p *= CLD_G; gi_p *= CIR_G;
        }
    }
    __syncthreads();

    __shared__ uint32_t sh_nd; __shared__ float sh_bs; __shared__ bool sh_qz;
    if (tid == 0) {
        uint32_t nd = 0; float bs = tau;
        float mbe = 0.0f;
        for (int l = mode; l <= max_l; ++l) mbe = fmaxf(mbe, fabsf(sh_beta[l]) / (float)(2 * l + 1));
        float aeff = ssa * mbe;
        if (aeff * tau > thresh) { while (aeff * bs >= thresh && nd < 30) { bs *= 0.5f; ++nd; } }
        sh_nd = nd; sh_bs = bs;
    }
    __syncthreads();
    const uint32_t nd = sh_nd; const float bs = sh_bs;

    if (tid < N2) {
        int i = tid / N, j = tid % N; float zp = 0.0f, zm = 0.0f;
        for (int l = mode; l <= max_l; ++l) {
            float bl = sh_beta[l]; if (bl == 0.0f) continue;
            zp = fmaf(bl, pb_m[l * N + i] * pb_m[l * N + j], zp);
            zm = fmaf(bl, mb_m[l * N + i] * pb_m[l * N + j], zm);
        }
        Tm[tid] = zp; R[tid] = zm;
    }
    __syncthreads();

    if (mode == 0 && nd > 0) {
        if (tid < N2) { int i = tid / N, j = tid % N; AB[tid] = Tm[tid] / (get_w<NG>(i) * get_w<NG>(j)); }
        __syncthreads();
        if (tid < NG) {
            int j = tid; float cw = get_w<NG>(j); df64 integ(0, 0);
            for (int i = 0; i < NG; ++i) integ = df_fma(df64(get_wg<NG>(i)), df_add(df64(AB[i*N+j]), df_div(df64(R[i*N+j]), df64(get_w<NG>(i)*cw))), integ);
            df64 dn = df_mul(df64(AB[j*N+j]), df64(get_wg<NG>(j)));
            if (fabsf(dn.hi) > 1e-30f) AB[j*N+j] = df_mul(df64(AB[j*N+j]), df_add(df64(1, 0), df_div(df_sub(df64(2, 0), integ), dn))).hi;
        }
        __syncthreads();
        if (tid < 2) {
            int j = NG + tid; float tmu = u_px[j], cw = get_w<NG>(j); df64 integ(0, 0);
            for (int i = 0; i < NG; ++i) integ = df_fma(df64(get_wg<NG>(i)), df_add(df64(AB[i*N+j]), df_div(df64(R[i*N+j]), df64(get_w<NG>(i)*cw))), integ);
            df64 delta = df_sub(df64(2, 0), integ);
            if (tmu > get_ug<NG>(0) && tmu < get_ug<NG>(NG - 1)) {
                int lo = 0; while (lo + 1 < NG && get_ug<NG>(lo + 1) < tmu) ++lo; if (lo > NG - 2) lo = NG - 2; int hi = lo + 1;
                float sp = get_ug<NG>(hi) - get_ug<NG>(lo), lw = (tmu - get_ug<NG>(lo)) / sp, hw = (get_ug<NG>(hi) - tmu) / sp;
                df64 ld = df_mul(df64(AB[j*N+lo]), df64(get_wg<NG>(lo))), hd = df_mul(df64(AB[j*N+hi]), df64(get_wg<NG>(hi)));
                if (fabsf(ld.hi) > 1e-30f) { float nv = df_mul(df64(AB[j*N+lo]), df_add(df64(1, 0), df_div(df_mul(df64(lw), delta), ld))).hi; AB[j*N+lo] = nv; AB[lo*N+j] = nv; }
                if (fabsf(hd.hi) > 1e-30f) { float nv = df_mul(df64(AB[j*N+hi]), df_add(df64(1, 0), df_div(df_mul(df64(hw), delta), hd))).hi; AB[j*N+hi] = nv; AB[hi*N+j] = nv; }
            } else {
                int e = (tmu < get_ug<NG>(0)) ? 0 : (NG - 1); df64 ed = df_mul(df64(AB[j*N+e]), df64(get_wg<NG>(e)));
                if (fabsf(ed.hi) > 1e-30f) { float nv = df_mul(df64(AB[j*N+e]), df_add(df64(1, 0), df_div(delta, ed))).hi; AB[j*N+e] = nv; AB[e*N+j] = nv; }
            }
        }
        __syncthreads();
        if (tid < N2) { int i = tid / N, j = tid % N; Tm[tid] = AB[tid] * get_w<NG>(i) * get_w<NG>(j); }
        __syncthreads();
    }

    if (tid < N) E[tid] = expf(-bs / u_px[tid]);
    __syncthreads();
    if (tid < N2) {
        int i = tid / N, j = tid % N;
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
        if (tid == 0) { float tr = 0.0f; for (int i = 0; i < NG; ++i) tr += R[i*N+i]; sh_qz = fabsf(tr*tr) <= 1e-8f; }
        __syncthreads();
        if (sh_qz) {
            if (tid < N2) D[tid] = Tm[tid];
            __syncthreads();
        } else {
            if (tid < N2) { int i = tid / N, j = tid % N; float s = 0.0f; for (int k = 0; k < NG; ++k) s = fmaf(R[i*N+k], R[k*N+j], s); AB[tid] = s; }
            __syncthreads();
            qseries_pivotfree<NG>(AB, Q);
            if (tid < N2) { int i = tid / N, j = tid % N; float s = 0.0f; for (int k = 0; k < NG; ++k) s = fmaf(Q[i*N+k], Tm[k*N+j], s); D[tid] = Tm[tid] + Q[tid] * E[j] + s; }
            __syncthreads();
        }
        if (tid < N2) { int i = tid / N, j = tid % N; float s = 0.0f; for (int k = 0; k < NG; ++k) s = fmaf(R[i*N+k], D[k*N+j], s); U[tid] = R[tid] * E[j] + s; }
        __syncthreads();
        if (tid < N2) {
            int i = tid / N, j = tid % N; float sr = 0.0f, st = 0.0f;
            for (int k = 0; k < NG; ++k) { sr = fmaf(Tm[i*N+k], U[k*N+j], sr); st = fmaf(Tm[i*N+k], D[k*N+j], st); }
            Rn[tid] = R[tid] + E[i] * U[tid] + sr;
            Tn[tid] = Tm[tid] * E[j] + E[i] * D[tid] + st;
        }
        __syncthreads();
        bc *= 2.0f;
        if (tid < N2) { R[tid] = Rn[tid]; Tm[tid] = Tn[tid]; }
        if (tid < N)  { E[tid] = expf(-fminf(80.0f, bc / u_px[tid])); }
        __syncthreads();
    }
}

// Evaluate exact 3-layer (Water Cloud + Aerosol + Ice Cirrus) TOA reflectance on all 16 FPS anchors
// for O2-A (band_id=0) or O2-B (band_id=1), then solve 4D RBF -> N_hr -> ISRF!
// Launch: <<<Pn * N_ANC, BLK_RT>>>
template<int NG, int M_MODES, int N_ANC, bool DO_DELTAM>
__global__ void k_trilayer_truth_anchors(
    int Pn, int N_hr, int band_id, float thresh_low,
    const OsseTruth* __restrict__ truths, const int* __restrict__ anc_wl,
    const float* __restrict__ tau_gas_all, const float* __restrict__ tau_ray_all, const float* __restrict__ ray_beta2,
    const float* __restrict__ z_lev, const float* __restrict__ chapman_M,
    const float* __restrict__ u_arr, const float* __restrict__ dmup, const float* __restrict__ dmum, const uint8_t* __restrict__ dmus,
    const float* __restrict__ pb, const float* __restrict__ mb,
    float* __restrict__ Ra_out)
{
    constexpr int N = NG + 2, N2 = N * N;
    int bid = blockIdx.x;
    if (bid >= Pn * N_ANC) return;
    int p = bid / N_ANC, a = bid % N_ANC, pa = p * N_ANC + a;
    int wl = anc_wl[pa], tid = threadIdx.x;

    const OsseTruth tr_p = truths[p];
    const float aod_b = (band_id == 0) ? tr_p.aod_760 : (tr_p.aod_760 * powf(760.0f / 691.0f, tr_p.alpha));
    const float ssa_b = (band_id == 0) ? tr_p.ssa_760 : tr_p.ssa_687;
    const float alb_b = (band_id == 0) ? tr_p.alb_a   : tr_p.alb_b;
    const float beta2 = ray_beta2[wl];
    const float mu0 = fmaxf(1e-4f, cosf(tr_p.sza * DEG2RAD));
    const float muv = fmaxf(1e-4f, cosf(tr_p.vza * DEG2RAD));
    const float raa_rad = tr_p.raa * DEG2RAD;
    const float cosT = -muv*mu0 - sqrtf(fmaxf(0.0f,1.0f-muv*muv))*sqrtf(fmaxf(0.0f,1.0f-mu0*mu0))*cosf(raa_rad);

    __shared__ float s_tg[N_LAY], s_tr[N_LAY], s_ch[N_LAY], s_zl[N_LAY+1];
    __shared__ float s_wa[N_LAY], s_wc[N_LAY], s_wi[N_LAY];
    if (tid < N_LAY) {
        size_t gi = ((size_t)p * N_LAY + tid) * N_hr + wl;
        s_tg[tid] = tau_gas_all[gi];
        s_tr[tid] = tau_ray_all[gi];
        s_ch[tid] = chapman_M[p * N_LAY + tid];
    }
    if (tid <= N_LAY) s_zl[tid] = z_lev[p * (N_LAY + 1) + tid];
    __syncthreads();

    if (tid == 0) {
        float d1[N_LAY], d2[N_LAY]; int q0, q1;
        for (int l = 0; l < N_LAY; ++l) { s_wa[l] = 0.0f; s_wc[l] = 0.0f; s_wi[l] = 0.0f; }
        if (aod_b > 1e-6f)        compute_aerosol_box(tr_p.z_aer, AER_DZ_DEF, s_zl, s_wa, d1, d2, q0, q1);
        if (tr_p.cod > 1e-6f)     compute_aerosol_box(tr_p.z_cld, CLD_DZ,     s_zl, s_wc, d1, d2, q0, q1);
        if (tr_p.tau_cir > 1e-6f) compute_aerosol_box(tr_p.z_cir, CIR_DZ,     s_zl, s_wi, d1, d2, q0, q1);
    }
    __syncthreads();

    __shared__ float Rt[N2], Rb[N2], Td[N2], Tu[N2], Ea[N];
    __shared__ float LR[N2], LT[N2], EL[N], D[N2], Q[N2], AB[N2], U[N2], Rn[N2], Tn[N2];
    __shared__ float s_acc;
    if (tid == 0) s_acc = 0.0f;
    __syncthreads();

    const float* u_px = u_arr + p * N;
    for (int m = 0; m < 3; ++m) {
        const float *pb_m = pb + (size_t)(p*M_MODES + m)*M_MODES*N;
        const float *mb_m = mb + (size_t)(p*M_MODES + m)*M_MODES*N;
        if (tid < N2) {
            int i = tid / N, j = tid % N;
            float rs = (m == 0) ? (alb_b * get_w<NG>(i) * get_w<NG>(j)) : 0.0f;
            Rt[tid] = rs; Rb[tid] = rs; Td[tid] = 0.0f; Tu[tid] = 0.0f;
        }
        if (tid < N) Ea[tid] = 0.0f;
        __syncthreads();

        for (int l = 0; l < N_LAY; ++l) {
            float tg = s_tg[l], tr = s_tr[l];
            float ta = aod_b * s_wa[l], tc = tr_p.cod * s_wc[l], ti = tr_p.tau_cir * s_wi[l];
            float tsca = tr + ta * ssa_b + tc * CLD_SSA + ti * CIR_SSA;
            float ttot = tg + tr + ta + tc + ti;
            if (ttot <= 1e-12f) continue;
            float ssa = tsca / ttot;
            float af  = (tsca > 1e-30f) ? (ta * ssa_b / tsca) : 0.0f;
            float cf  = (tsca > 1e-30f) ? (tc * CLD_SSA / tsca) : 0.0f;
            float cif = (tsca > 1e-30f) ? (ti * CIR_SSA / tsca) : 0.0f;
            float f_a = 1.0f, f_c = 1.0f, f_i = 1.0f;
            for (int k = 0; k < M_MODES; ++k) { f_a *= tr_p.g_aer; f_c *= CLD_G; f_i *= CIR_G; }
            float f_tr = DO_DELTAM ? (af * f_a + cf * f_c + cif * f_i) : 0.0f;
            float sc = fmaxf(1e-6f, 1.0f - ssa * f_tr);
            float ts = sc * ttot, ss = ((1.0f - f_tr) * ssa) / sc;
            build_layer_rt_trilayer<NG, M_MODES, DO_DELTAM>(
                m, ts, ss, af, cf, cif, tr_p.g_aer, beta2, thresh_low,
                u_px, dmup+p*N2, dmum+p*N2, dmus+p*N2, pb_m, mb_m, LR, LT, EL, D, Q, AB, U, Rn, Tn);
            if (tid < N) EL[tid] = expf(-fminf(80.0f, ts * ((tid == NG+1) ? s_ch[l] : (1.0f/u_px[tid]))));
            __syncthreads();
            add_ray_inhom<NG>(Rt, Rb, Td, Tu, Ea, LR, LR, LT, LT, EL, Rt, Rb, Td, Tu, Ea, D, Q, AB, U, Rn, Tn);
        }
        if (tid == 0) s_acc += ((m == 0) ? 1.0f : 2.0f) * Rt[NG*N + (NG+1)] * cosf((float)m * raa_rad);
        __syncthreads();
    }

    // Exact TMS single-scattering correction across all 37 layers (handles exact g_aer, g_cld, g_cir!)
    if (tid == 0) {
        if constexpr (DO_DELTAM) {
            const float P_ray = 1.0f + beta2 * (1.5f*cosT*cosT - 0.5f);
            const float ga = tr_p.g_aer;
            const float dhg_a = 1.0f + ga*ga - 2.0f*ga*cosT, P_hg_a = (1.0f - ga*ga)/(dhg_a*sqrtf(dhg_a));
            const float dhg_c = 1.0f + CLD_G*CLD_G - 2.0f*CLD_G*cosT, P_hg_c = (1.0f - CLD_G*CLD_G)/(dhg_c*sqrtf(dhg_c));
            const float dhg_i = 1.0f + CIR_G*CIR_G - 2.0f*CIR_G*cosT, P_hg_i = (1.0f - CIR_G*CIR_G)/(dhg_i*sqrtf(dhg_i));
            float Pp = 1.0f, Pc = cosT, shg_a = 1.0f+3*ga*cosT, shg_c = 1.0f+3*CLD_G*cosT, shg_i = 1.0f+3*CIR_G*cosT, sone = 1.0f+3*cosT;
            float ga_p = ga*ga, gc_p = CLD_G*CLD_G, gi_p = CIR_G*CIR_G;
            for (int l = 2; l < M_MODES; ++l) {
                float Pn_l = ((2*l-1)*cosT*Pc - (l-1)*Pp) / (float)l;
                shg_a = fmaf((float)(2*l+1)*ga_p, Pn_l, shg_a);
                shg_c = fmaf((float)(2*l+1)*gc_p, Pn_l, shg_c);
                shg_i = fmaf((float)(2*l+1)*gi_p, Pn_l, shg_i);
                sone  = fmaf((float)(2*l+1),      Pn_l, sone);
                Pp = Pc; Pc = Pn_l; ga_p *= ga; gc_p *= CLD_G; gi_p *= CIR_G;
            }
            const float inv_m = 1.0f/muv + 1.0f/mu0, pref = 0.25f/(muv + mu0);
            float cve=0, cse=0, cvd=0, csd=0, re=0, rd=0;
            for (int l = N_LAY - 1; l >= 0; --l) {
                float tg = s_tg[l], tr = s_tr[l];
                float ta = aod_b * s_wa[l], tc = tr_p.cod * s_wc[l], ti = tr_p.tau_cir * s_wi[l];
                float tsca = tr + ta*ssa_b + tc*CLD_SSA + ti*CIR_SSA;
                float ttot = tg + tr + ta + tc + ti;
                float ssa = (ttot>1e-30f)?(tsca/ttot):0.0f;
                float af  = (tsca>1e-30f)?(ta*ssa_b/tsca):0.0f;
                float cf  = (tsca>1e-30f)?(tc*CLD_SSA/tsca):0.0f;
                float cif = (tsca>1e-30f)?(ti*CIR_SSA/tsca):0.0f;
                float f = af*ga_p + cf*gc_p + cif*gi_p;
                float sc = fmaxf(1e-6f, 1.0f - ssa*f);
                float ts = sc*ttot, ss = ((1.0f-f)*ssa)/sc;
                float Pex = (1.0f-af-cf-cif)*P_ray + af*P_hg_a + cf*P_hg_c + cif*P_hg_i;
                float Pdm = (f>0.0f)?(((1.0f-af-cf-cif)*P_ray + af*shg_a + cf*shg_c + cif*shg_i - f*sone)/fmaxf(1e-6f,1.0f-f)):P_ray;
                re += pref*ssa*Pex*(-expm1f(-ttot*inv_m))*expf(-fminf(80.0f,cve+cse));
                rd += pref*ss *Pdm*(-expm1f(-ts  *inv_m))*expf(-fminf(80.0f,cvd+csd));
                float Ml = s_ch[l]; cve+=ttot/muv; cse+=ttot*Ml; cvd+=ts/muv; csd+=ts*Ml;
            }
            s_acc += (re - rd);
        }
        Ra_out[pa] = fmaxf(1e-4f, s_acc);
    }
}

// 3-layer 2-stream + exact single-scattering all-wavelength baseline for RBF interpolation of truth spectra!
__global__ void k_trilayer_truth_base(
    int Pn, int N_hr, int band_id,
    const OsseTruth* __restrict__ truths,
    const float* __restrict__ tau_gas_all, const float* __restrict__ tau_ray_all, const float* __restrict__ strat_2s,
    const float* __restrict__ z_lev, const float* __restrict__ chapman_M, const float* __restrict__ ray_beta2,
    float* __restrict__ r_base_out)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)Pn * N_hr) return;
    int p = (int)(idx / N_hr), wl = (int)(idx % N_hr);
    const OsseTruth tp = truths[p];
    const float aod_b = (band_id == 0) ? tp.aod_760 : (tp.aod_760 * powf(760.0f / 691.0f, tp.alpha));
    const float ssa_b = (band_id == 0) ? tp.ssa_760 : tp.ssa_687;
    const float alb_b = (band_id == 0) ? tp.alb_a   : tp.alb_b;
    const float mu0 = fmaxf(1e-4f, cosf(tp.sza*DEG2RAD)), muv = fmaxf(1e-4f, cosf(tp.vza*DEG2RAD));
    const float cosT = -muv*mu0 - sqrtf(fmaxf(0.0f,1.0f-muv*muv))*sqrtf(fmaxf(0.0f,1.0f-mu0*mu0))*cosf(tp.raa*DEG2RAD);
    const float P_ray = 1.0f + ray_beta2[wl]*(1.5f*cosT*cosT - 0.5f);
    const float ga = tp.g_aer;
    const float dhg_a = 1.0f+ga*ga-2*ga*cosT, P_hg_a = (1.0f-ga*ga)/(dhg_a*sqrtf(dhg_a));
    const float dhg_c = 1.0f+CLD_G*CLD_G-2*CLD_G*cosT, P_hg_c = (1.0f-CLD_G*CLD_G)/(dhg_c*sqrtf(dhg_c));
    const float dhg_i = 1.0f+CIR_G*CIR_G-2*CIR_G*cosT, P_hg_i = (1.0f-CIR_G*CIR_G)/(dhg_i*sqrtf(dhg_i));
    const float inv_m = 1.0f/muv + 1.0f/mu0, pref = 0.25f/(muv + mu0);

    const float *zl = z_lev + p*(N_LAY+1), *ch = chapman_M + p*N_LAY;
    const size_t pbase = (size_t)p * N_LAY * N_hr + wl;
    float wa[N_LAY], wc[N_LAY], wi[N_LAY], d1[N_LAY], d2[N_LAY]; int q0, q1;
    for (int l = 0; l < N_LAY; ++l) { wa[l]=0; wc[l]=0; wi[l]=0; }
    if (aod_b > 1e-6f)      compute_aerosol_box(tp.z_aer, AER_DZ_DEF, zl, wa, d1, d2, q0, q1);
    if (tp.cod > 1e-6f)     compute_aerosol_box(tp.z_cld, CLD_DZ,     zl, wc, d1, d2, q0, q1);
    if (tp.tau_cir > 1e-6f) compute_aerosol_box(tp.z_cir, CIR_DZ,     zl, wi, d1, d2, q0, q1);

    float Rd = alb_b, R0 = alb_b;
    for (int l = 0; l < N_LAY; ++l) {
        float tg = tau_gas_all[pbase + (size_t)l*N_hr], tr = tau_ray_all[pbase + (size_t)l*N_hr];
        float ta = aod_b*wa[l], tc = tp.cod*wc[l], ti = tp.tau_cir*wi[l];
        float tsca = tr + ta*ssa_b + tc*CLD_SSA + ti*CIR_SSA;
        float tt = tg + tr + ta + tc + ti;
        float ssa = (tt>1e-30f)?(tsca/tt):0.0f;
        float af = (tsca>1e-30f)?(ta*ssa_b/tsca):0.0f, cf = (tsca>1e-30f)?(tc*CLD_SSA/tsca):0.0f, cif = (tsca>1e-30f)?(ti*CIR_SSA/tsca):0.0f;
        float rd, td, r0, t0, e0;
        delta_eddington_2s(tt, ssa, af*ga + cf*CLD_G + cif*CIR_G, 1.0f/ch[l], rd, td, r0, t0, e0);
        float q = 1.0f/fmaxf(1e-6f, 1.0f - rd*Rd);
        R0 = r0 + td*q*(e0*R0 + t0*Rd);
        Rd = rd + td*td*q*Rd;
    }
    float cv = 0.0f, cs = 0.0f, rss = 0.0f;
    for (int l = N_LAY - 1; l >= 0; --l) {
        float tg = tau_gas_all[pbase + (size_t)l*N_hr], tr = tau_ray_all[pbase + (size_t)l*N_hr];
        float ta = aod_b*wa[l], tc = tp.cod*wc[l], ti = tp.tau_cir*wi[l];
        float tsca = tr + ta*ssa_b + tc*CLD_SSA + ti*CIR_SSA;
        float tt = tg + tr + ta + tc + ti;
        float ssa = (tt>1e-30f)?(tsca/tt):0.0f;
        float af = (tsca>1e-30f)?(ta*ssa_b/tsca):0.0f, cf = (tsca>1e-30f)?(tc*CLD_SSA/tsca):0.0f, cif = (tsca>1e-30f)?(ti*CIR_SSA/tsca):0.0f;
        float Pex = (1.0f-af-cf-cif)*P_ray + af*P_hg_a + cf*P_hg_c + cif*P_hg_i;
        rss += pref*ssa*Pex*(-expm1f(-tt*inv_m))*expf(-fminf(80.0f, cv+cs));
        cv += tt/muv; cs += tt*ch[l];
    }
    r_base_out[idx] = rss + R0;
}

// Exact 3-layer UV truth (5 channels: 354, 367, 374, 380, 388 nm) + exact synthetic TROPOMI UV AAI!
// Launch: <<<Pn * N_UV, BLK_RT>>>
template<int NG, int M_MODES, bool DO_DELTAM>
__global__ void k_trilayer_truth_uv5(
    int Pn, int N_hr_A, uint32_t seed_base, float snr_uv, float thresh_low,
    const OsseTruth* __restrict__ truths, const float* __restrict__ tau_ray_A,
    const float* __restrict__ z_lev, const float* __restrict__ chapman_M,
    const float* __restrict__ u_arr, const float* __restrict__ dmup, const float* __restrict__ dmum, const uint8_t* __restrict__ dmus,
    const float* __restrict__ pb, const float* __restrict__ mb,
    float* __restrict__ y_uv_out, float* __restrict__ se_uv_out,
    float* __restrict__ ray_ler_params) // [Pn, 2, 3] = {R0, T_tot, s_b} at 354 nm (idx 0) and 388 nm (idx 1)
{
    constexpr int N = NG + 2, N2 = N * N;
    int bid = blockIdx.x;
    if (bid >= Pn * N_UV) return;
    int p = bid / N_UV, iw = bid % N_UV, tid = threadIdx.x;

    const OsseTruth tp = truths[p];
    const float wl = c_uv_wl[iw], rrat = c_uv_ray_ratio[iw], beta2 = c_uv_ray_beta2[iw];
    const float aod_uv = tp.aod_760 * powf(760.0f / wl, tp.alpha);
    const float ssa_uv = fminf(0.9999f, fmaxf(0.50f, 1.0f - (1.0f - tp.ssa_388) * powf(388.0f / wl, tp.aae)));
    const float mu0 = fmaxf(1e-4f, cosf(tp.sza*DEG2RAD)), muv = fmaxf(1e-4f, cosf(tp.vza*DEG2RAD));
    const float raa_rad = tp.raa * DEG2RAD;
    const float cosT = -muv*mu0 - sqrtf(fmaxf(0.0f,1.0f-muv*muv))*sqrtf(fmaxf(0.0f,1.0f-mu0*mu0))*cosf(raa_rad);

    __shared__ float s_tr[N_LAY], s_ch[N_LAY], s_zl[N_LAY+1], s_wa[N_LAY], s_wc[N_LAY], s_wi[N_LAY];
    if (tid < N_LAY) {
        s_tr[tid] = tau_ray_A[((size_t)p * N_LAY + tid) * N_hr_A + 0] * rrat;
        s_ch[tid] = chapman_M[p * N_LAY + tid];
    }
    if (tid <= N_LAY) s_zl[tid] = z_lev[p * (N_LAY + 1) + tid];
    __syncthreads();
    if (tid == 0) {
        float d1[N_LAY], d2[N_LAY]; int q0, q1;
        for (int l = 0; l < N_LAY; ++l) { s_wa[l]=0; s_wc[l]=0; s_wi[l]=0; }
        if (aod_uv > 1e-6f)     compute_aerosol_box(tp.z_aer, AER_DZ_DEF, s_zl, s_wa, d1, d2, q0, q1);
        if (tp.cod > 1e-6f)     compute_aerosol_box(tp.z_cld, CLD_DZ,     s_zl, s_wc, d1, d2, q0, q1);
        if (tp.tau_cir > 1e-6f) compute_aerosol_box(tp.z_cir, CIR_DZ,     s_zl, s_wi, d1, d2, q0, q1);
    }
    __syncthreads();

    __shared__ float Rt[N2], Rb[N2], Td[N2], Tu[N2], Ea[N];
    __shared__ float LR[N2], LT[N2], EL[N], D[N2], Q[N2], AB[N2], U[N2], Rn[N2], Tn[N2];
    __shared__ float s_acc;
    if (tid == 0) s_acc = 0.0f;
    __syncthreads();
    const float* u_px = u_arr + p * N;

    for (int m = 0; m < 3; ++m) {
        const float *pb_m = pb + (size_t)(p*M_MODES + m)*M_MODES*N;
        const float *mb_m = mb + (size_t)(p*M_MODES + m)*M_MODES*N;
        if (tid < N2) {
            int i = tid / N, j = tid % N;
            float rs = (m == 0) ? (tp.alb_uv * get_w<NG>(i) * get_w<NG>(j)) : 0.0f;
            Rt[tid] = rs; Rb[tid] = rs; Td[tid] = 0.0f; Tu[tid] = 0.0f;
        }
        if (tid < N) Ea[tid] = 0.0f;
        __syncthreads();

        int l = 0;
        while (l < N_LAY) {
            if (s_wa[l] == 0.0f && s_wc[l] == 0.0f && s_wi[l] == 0.0f) {
                float tr_s = 0.0f, ch_n = 0.0f;
                while (l < N_LAY && s_wa[l] == 0.0f && s_wc[l] == 0.0f && s_wi[l] == 0.0f) {
                    tr_s += s_tr[l]; ch_n += s_tr[l] * s_ch[l]; ++l;
                }
                if (tr_s > 1e-9f) {
                    float chl = ch_n / tr_s;
                    build_layer_rt_trilayer<NG, M_MODES, DO_DELTAM>(m, tr_s, 1.0f, 0,0,0, tp.g_aer, beta2, thresh_low, u_px, dmup+p*N2, dmum+p*N2, dmus+p*N2, pb_m, mb_m, LR, LT, EL, D, Q, AB, U, Rn, Tn);
                    if (tid < N) EL[tid] = expf(-fminf(80.0f, tr_s * ((tid==NG+1)?chl:(1.0f/u_px[tid]))));
                    __syncthreads();
                    add_ray_inhom<NG>(Rt, Rb, Td, Tu, Ea, LR, LR, LT, LT, EL, Rt, Rb, Td, Tu, Ea, D, Q, AB, U, Rn, Tn);
                }
            } else {
                float tr = s_tr[l], ta = aod_uv*s_wa[l], tc = tp.cod*s_wc[l], ti = tp.tau_cir*s_wi[l];
                float tsca = tr + ta*ssa_uv + tc*CLD_SSA + ti*CIR_SSA;
                float ttot = tr + ta + tc + ti;
                float ssa = (ttot>1e-30f)?(tsca/ttot):0.0f;
                float af = (tsca>1e-30f)?(ta*ssa_uv/tsca):0.0f, cf = (tsca>1e-30f)?(tc*CLD_SSA/tsca):0.0f, cif = (tsca>1e-30f)?(ti*CIR_SSA/tsca):0.0f;
                float fa=1, fc=1, fi=1; for (int k=0;k<M_MODES;++k){fa*=tp.g_aer; fc*=CLD_G; fi*=CIR_G;}
                float ftr = DO_DELTAM ? (af*fa + cf*fc + cif*fi) : 0.0f;
                float sc = fmaxf(1e-6f, 1.0f - ssa*ftr);
                float ts = sc*ttot, ss = ((1.0f-ftr)*ssa)/sc;
                build_layer_rt_trilayer<NG, M_MODES, DO_DELTAM>(m, ts, ss, af, cf, cif, tp.g_aer, beta2, thresh_low, u_px, dmup+p*N2, dmum+p*N2, dmus+p*N2, pb_m, mb_m, LR, LT, EL, D, Q, AB, U, Rn, Tn);
                if (tid < N) EL[tid] = expf(-fminf(80.0f, ts * ((tid==NG+1)?s_ch[l]:(1.0f/u_px[tid]))));
                __syncthreads();
                add_ray_inhom<NG>(Rt, Rb, Td, Tu, Ea, LR, LR, LT, LT, EL, Rt, Rb, Td, Tu, Ea, D, Q, AB, U, Rn, Tn);
                ++l;
            }
        }
        if (tid == 0) s_acc += ((m == 0) ? 1.0f : 2.0f) * Rt[NG*N + (NG+1)] * cosf((float)m * raa_rad);
        __syncthreads();
    }

    // Also compute exact pure-Rayleigh LER (R0, T_tot, s_b) at 354 nm (iw==0) and 388 nm (iw==4) for exact synthetic UV AAI!
    if ((iw == 0 || iw == 4) && ray_ler_params) {
        float tr_tot = 0.0f, ch_n = 0.0f;
        for (int l = 0; l < N_LAY; ++l) { tr_tot += s_tr[l]; ch_n += s_tr[l]*s_ch[l]; }
        float chl = (tr_tot > 1e-12f) ? (ch_n / tr_tot) : s_ch[0];
        float r0_acc = 0.0f;
        for (int m = 0; m < 3; ++m) {
            const float *pb_m = pb + (size_t)(p*M_MODES + m)*M_MODES*N;
            const float *mb_m = mb + (size_t)(p*M_MODES + m)*M_MODES*N;
            build_layer_rt_trilayer<NG, M_MODES, DO_DELTAM>(m, tr_tot, 1.0f, 0,0,0, tp.g_aer, beta2, thresh_low, u_px, dmup+p*N2, dmum+p*N2, dmus+p*N2, pb_m, mb_m, LR, LT, EL, D, Q, AB, U, Rn, Tn);
            if (tid < N) EL[tid] = expf(-fminf(80.0f, tr_tot * ((tid==NG+1)?chl:(1.0f/u_px[tid]))));
            __syncthreads();
            if (tid == 0) {
                r0_acc += ((m == 0) ? 1.0f : 2.0f) * LR[NG*N + (NG+1)] * cosf((float)m * raa_rad);
                if (m == 0) {
                    // Exact Chandrasekhar spherical albedo s_b & two-way diffuse+direct transmission T_tot from m=0 slab!
                    float sb = 0.0f, tv = EL[NG], ts = EL[NG+1];
                    for (int i = 0; i < NG; ++i) {
                        float wi = get_w<NG>(i);
                        tv += wi * LT[NG*N + i];
                        ts += wi * LT[i*N + (NG+1)];
                        for (int j = 0; j < NG; ++j) sb += wi * get_w<NG>(j) * LR[i*N + j];
                    }
                    int slot = (iw == 0) ? 0 : 1;
                    ray_ler_params[(p*2 + slot)*3 + 1] = tv * ts;
                    ray_ler_params[(p*2 + slot)*3 + 2] = sb;
                }
            }
            __syncthreads();
        }
        if (tid == 0) ray_ler_params[(p*2 + ((iw==0)?0:1))*3 + 0] = r0_acc;
    }

    if (tid == 0) {
        // Exact TMS single-scattering correction for UV
        if constexpr (DO_DELTAM) {
            const float P_ray = 1.0f + beta2 * (1.5f*cosT*cosT - 0.5f);
            const float ga = tp.g_aer;
            const float dhg_a = 1.0f+ga*ga-2*ga*cosT, P_hg_a = (1.0f-ga*ga)/(dhg_a*sqrtf(dhg_a));
            const float dhg_c = 1.0f+CLD_G*CLD_G-2*CLD_G*cosT, P_hg_c = (1.0f-CLD_G*CLD_G)/(dhg_c*sqrtf(dhg_c));
            const float dhg_i = 1.0f+CIR_G*CIR_G-2*CIR_G*cosT, P_hg_i = (1.0f-CIR_G*CIR_G)/(dhg_i*sqrtf(dhg_i));
            float Pp = 1.0f, Pc = cosT, shg_a = 1.0f+3*ga*cosT, shg_c = 1.0f+3*CLD_G*cosT, shg_i = 1.0f+3*CIR_G*cosT, sone = 1.0f+3*cosT;
            float ga_p = ga*ga, gc_p = CLD_G*CLD_G, gi_p = CIR_G*CIR_G;
            for (int l = 2; l < M_MODES; ++l) {
                float Pn_l = ((2*l-1)*cosT*Pc - (l-1)*Pp) / (float)l;
                shg_a = fmaf((float)(2*l+1)*ga_p, Pn_l, shg_a);
                shg_c = fmaf((float)(2*l+1)*gc_p, Pn_l, shg_c);
                shg_i = fmaf((float)(2*l+1)*gi_p, Pn_l, shg_i);
                sone  = fmaf((float)(2*l+1),      Pn_l, sone);
                Pp = Pc; Pc = Pn_l; ga_p *= ga; gc_p *= CLD_G; gi_p *= CIR_G;
            }
            const float inv_m = 1.0f/muv + 1.0f/mu0, pref = 0.25f/(muv + mu0);
            float cve=0, cse=0, cvd=0, csd=0, re=0, rd=0;
            for (int l = N_LAY - 1; l >= 0; --l) {
                float tr = s_tr[l], ta = aod_uv*s_wa[l], tc = tp.cod*s_wc[l], ti = tp.tau_cir*s_wi[l];
                float tsca = tr + ta*ssa_uv + tc*CLD_SSA + ti*CIR_SSA;
                float ttot = tr + ta + tc + ti;
                float ssa = (ttot>1e-30f)?(tsca/ttot):0.0f;
                float af = (tsca>1e-30f)?(ta*ssa_uv/tsca):0.0f, cf = (tsca>1e-30f)?(tc*CLD_SSA/tsca):0.0f, cif = (tsca>1e-30f)?(ti*CIR_SSA/tsca):0.0f;
                float f = af*ga_p + cf*gc_p + cif*gi_p;
                float sc = fmaxf(1e-6f, 1.0f - ssa*f);
                float ts = sc*ttot, ss = ((1.0f-f)*ssa)/sc;
                float Pex = (1.0f-af-cf-cif)*P_ray + af*P_hg_a + cf*P_hg_c + cif*P_hg_i;
                float Pdm = (f>0.0f)?(((1.0f-af-cf-cif)*P_ray + af*shg_a + cf*shg_c + cif*shg_i - f*sone)/fmaxf(1e-6f,1.0f-f)):P_ray;
                re += pref*ssa*Pex*(-expm1f(-ttot*inv_m))*expf(-fminf(80.0f,cve+cse));
                rd += pref*ss *Pdm*(-expm1f(-ts  *inv_m))*expf(-fminf(80.0f,cvd+csd));
                float Ml = s_ch[l]; cve+=ttot/muv; cse+=ttot*Ml; cvd+=ts/muv; csd+=ts*Ml;
            }
            s_acc += (re - rd);
        }
        float f_val = fmaxf(1e-4f, s_acc);
        float sig_shot = fmaxf(1e-4f, f_val / snr_uv);
        float sig_flr  = 0.01f * fmaxf(f_val, 0.05f);
        uint32_t h1 = (uint32_t)(bid + seed_base) * 747796405u + 2891336453u;
        h1 = ((h1 >> ((h1 >> 28u) + 4u)) ^ h1) * 277803737u; h1 ^= (h1 >> 22u);
        uint32_t h2 = h1 * 747796405u + 2891336453u;
        h2 = ((h2 >> ((h2 >> 28u) + 4u)) ^ h2) * 277803737u; h2 ^= (h2 >> 22u);
        float u1 = fmaxf(1e-6f, (float)(h1 & 0x00FFFFFFu) / 16777216.0f);
        float u2 = (float)(h2 & 0x00FFFFFFu) / 16777216.0f;
        float g  = sqrtf(-2.0f * logf(u1)) * cosf(6.283185307f * u2);
        y_uv_out[bid]  = fmaxf(1e-3f, f_val + g * sig_shot);
        se_uv_out[bid] = sig_shot * sig_shot + sig_flr * sig_flr;
    }
}

// ============================================================================
// Host Driver: 6-Regime GPU Synthetic Identifiability Sweep
// Runs all 4 retrieval configs (C1: O2-A, C3: O2-A+O2-B, C4: O2-A+O2-B+UV fixed,
// C4f: O2-A+O2-B+UV free-SSA) + exact synthetic UV AAI (for C2) on every case!
// ============================================================================
struct OsseOutRecord {
    // 14 truth + AAI fields
    float regime, sza, vza, raa, z_cld, cod, z_aer, aod_760, ssa_760, ssa_388, alpha, z_cir, tau_cir, aai_synth;
    // 4 configs x 9 fields = 36 floats: {z_aer, aod, z_cld, cod, ssa_388, chi2, sig_za, ak_za, dfs}
    float cfg[4][9];
};

template<int NG, int M_MODES, int M_SUM, int M_JAC, int N_ANC, bool DO_DELTAM>
static void run_osse_identifiability_sweep(
    int n_per_regime, const std::string& lut_path, const std::string& lut_b5_path,
    const std::string& osse_out_path, int max_iter, int P_TILE,
    float angstrom_exp, float uv_ssa_prior, float uv_aae, float uv_surf_alb,
    float thresh_low, float thresh_high)
{
    constexpr int N = NG + 2, N2 = N * N, N_HIGH = M_SUM - 3, M_RBF = N_ANC + NP_TREND;
    constexpr int BLK_RT  = (NG == 6) ? 64 : ((NG == 8) ? 128 : 144);
    constexpr int BLK_SOS = (NG == 6) ? 64 : 128;
    const float ln_aod_b5_shift = -angstrom_exp * logf(691.0f / 764.0f);
    const int N_TOTAL = n_per_regime * 6;
    auto t0 = std::chrono::steady_clock::now();

    // Load Band-6 (O2-A) and Band-5 (O2-B) static physics bundles
    auto load_bundle = [](const std::string& path, StaticBundleHeader& bh,
                          std::vector<float>& wl_hr, std::vector<float>& wl_nom, std::vector<float>& sol_nom,
                          std::vector<float>& rsig, std::vector<float>& rb2,
                          std::vector<float>& ca0, std::vector<float>& ca1, std::vector<float>& ca2,
                          std::vector<float>& Clut, std::vector<float>& Wisrf,
                          std::vector<float>* rring, std::vector<float>* zref, std::vector<float>* lnpref, std::vector<float>* Tref) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { fprintf(stderr, "[OSSE] Failed to open bundle: %s\n", path.c_str()); exit(1); }
        if (fread(&bh, sizeof(StaticBundleHeader), 1, f) != 1 || bh.magic != OLUT_MAGIC || bh.version != 1) {
            fprintf(stderr, "[OSSE] Invalid bundle header: %s\n", path.c_str()); exit(1);
        }
        auto rd = [&](size_t n) { std::vector<float> v(n); if (fread(v.data(), 4, n, f) != n) exit(1); return v; };
        wl_hr = rd(bh.N_hr); wl_nom = rd(bh.N_nom); sol_nom = rd(bh.N_nom);
        rsig = rd(bh.N_hr); rb2 = rd(bh.N_hr);
        ca0 = rd(bh.N_hr); ca1 = rd(bh.N_hr); ca2 = rd(bh.N_hr);
        Clut = rd((size_t)bh.K_lut * bh.N_hr); Wisrf = rd((size_t)bh.N_hr * bh.N_nom);
        if (rring) *rring = rd(bh.N_nom);
        if (zref)  *zref  = rd(bh.n_ref);
        if (lnpref) *lnpref = rd(bh.n_ref);
        if (Tref)  *Tref  = rd(bh.n_ref);
        fclose(f);
    };

    StaticBundleHeader bhA{}, bhB{};
    std::vector<float> wl_hr_A, wl_nom_A, sol_nom_A, rsig_A, rb2_A, ca0_A, ca1_A, ca2_A, Clut_A, Wisrf_A, rring_A, z_ref, lnp_ref, T_ref;
    std::vector<float> wl_hr_B, wl_nom_B, sol_nom_B, rsig_B, rb2_B, ca0_B, ca1_B, ca2_B, Clut_B, Wisrf_B;
    load_bundle(lut_path,    bhA, wl_hr_A, wl_nom_A, sol_nom_A, rsig_A, rb2_A, ca0_A, ca1_A, ca2_A, Clut_A, Wisrf_A, &rring_A, &z_ref, &lnp_ref, &T_ref);
    load_bundle(lut_b5_path, bhB, wl_hr_B, wl_nom_B, sol_nom_B, rsig_B, rb2_B, ca0_B, ca1_B, ca2_B, Clut_B, Wisrf_B, nullptr, nullptr, nullptr, nullptr);
    const int N_hr_A = (int)bhA.N_hr, N_nom_A = (int)bhA.N_nom, K_lut_A = (int)bhA.K_lut, n_ref = (int)bhA.n_ref;
    const int N_hr_B = (int)bhB.N_hr, N_nom_B = (int)bhB.N_nom, K_lut_B = (int)bhB.K_lut;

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
    CUDA_CHECK(cudaMemcpyToSymbol(c_zq,      h_zq, sizeof(h_zq)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_dzq,     h_dzq, sizeof(h_dzq)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_z_ref,   z_ref.data(),   n_ref * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_lnp_ref, lnp_ref.data(), n_ref * sizeof(float)));
    CUDA_CHECK(cudaMemcpyToSymbol(c_T_ref,   T_ref.data(),   n_ref * sizeof(float)));

    cublasHandle_t cublas; CUBLAS_CHECK(cublasCreate(&cublas));
    auto up = [](const std::vector<float>& v) { float* d = nullptr; CUDA_CHECK(cudaMalloc(&d, v.size()*4)); CUDA_CHECK(cudaMemcpy(d, v.data(), v.size()*4, cudaMemcpyHostToDevice)); return d; };
    auto al = [](auto** p, size_t n) { CUDA_CHECK(cudaMalloc(p, n * sizeof(**p))); };

    float *d_Clut_A=up(Clut_A), *d_Wisrf_A=up(Wisrf_A), *d_wlhr_A=up(wl_hr_A), *d_wlnom_A=up(wl_nom_A), *d_rring=up(rring_A);
    float *d_rsig_A=up(rsig_A), *d_rb2_A=up(rb2_A), *d_ca0_A=up(ca0_A), *d_ca1_A=up(ca1_A), *d_ca2_A=up(ca2_A);
    float *d_Clut_B=up(Clut_B), *d_Wisrf_B=up(Wisrf_B), *d_wlhr_B=up(wl_hr_B), *d_wlnom_B=up(wl_nom_B);
    float *d_rsig_B=up(rsig_B), *d_rb2_B=up(rb2_B), *d_ca0_B=up(ca0_B), *d_ca1_B=up(ca1_B), *d_ca2_B=up(ca2_B);

    float *d_sza,*d_vza,*d_raa,*d_surfp,*d_zsurfin,*d_Tmet,*d_aodp,*d_albp,*d_zsurf;
    float *d_sp,*d_sT,*d_sdz,*d_sna,*d_zl,*d_chap,*d_u,*d_dp,*d_dm,*d_pb,*d_mb,*d_B;
    uint8_t *d_dmus, *d_af;
    int *d_awl_A, *d_awl_B, *d_bl_bounds, *d_bl_act, *d_al, *d_na, *d_ic;
    float *d_sig_A,*d_tgas_A,*d_tray_A,*d_strat2s_A,*d_f4_A,*d_tgcol_A,*d_Botc_A,*d_BotE_A,*d_Topc_A,*d_TopE_A;
    float *d_sig_B,*d_tgas_B,*d_tray_B,*d_strat2s_B,*d_f4_B,*d_tgcol_B,*d_Botc_B,*d_BotE_B,*d_Topc_B,*d_TopE_B;
    float *d_Midc,*d_MidE,*d_Raer,*d_Taer,*d_dRaer,*d_dTaer,*d_dRssa,*d_dTssa;
    float *d_rb_A,*d_drz_A,*d_dra_A,*d_drA_A,*d_drssa,*d_drddz,*d_rb_B,*d_drz_B,*d_dra_B,*d_drA_B;
    float *d_ta,*d_sa,*d_afa,*d_cfa,*d_wa,*d_dwz,*d_wc,*d_dwcz,*d_alba,*d_tmsa,*d_dtz,*d_dta,*d_dtssa,*d_dtdz;
    df64 *d_rm,*d_drzm,*d_dram,*d_drssam,*d_drdzm2;
    float *d_drA_a,*d_Ra,*d_Ka,*d_rw;
    float *d_FKhr_A,*d_FKnom_A,*d_FKtr_A,*d_y_A,*d_se_A;
    float *d_FKhr_B,*d_FKnom_B,*d_FKtr_B,*d_y_B,*d_se_B;
    float *d_y_uv,*d_se_uv,*d_FKuv,*d_FKuv_tr,*d_rayler;
    float *d_xc,*d_xt,*d_xp,*d_xb,*d_isa,*d_cc,*d_chi2,*d_gam,*d_diag,*d_cov4;
    OsseTruth* d_truths;

    al(&d_truths, P_TILE);
    al(&d_sza,P_TILE); al(&d_vza,P_TILE); al(&d_raa,P_TILE); al(&d_surfp,P_TILE); al(&d_zsurfin,P_TILE);
    al(&d_Tmet,(size_t)P_TILE*N_MET_P); al(&d_aodp,P_TILE); al(&d_albp,P_TILE); al(&d_zsurf,P_TILE);
    al(&d_sp,P_TILE*N_SUB); al(&d_sT,P_TILE*N_SUB); al(&d_sdz,P_TILE*N_SUB); al(&d_sna,P_TILE*N_SUB); al(&d_zl,P_TILE*(N_LAY+1));
    al(&d_chap,P_TILE*N_LAY); al(&d_u,P_TILE*N); al(&d_dp,P_TILE*N2); al(&d_dm,P_TILE*N2); al(&d_dmus,P_TILE*N2);
    al(&d_pb,(size_t)P_TILE*M_MODES*M_MODES*N); al(&d_mb,(size_t)P_TILE*M_MODES*M_MODES*N);
    al(&d_B,(size_t)P_TILE*N_SUB*std::max(K_lut_A, K_lut_B));

    al(&d_sig_A,(size_t)P_TILE*N_SUB*N_hr_A); al(&d_tgas_A,(size_t)P_TILE*N_hr_A*N_LAY); al(&d_tray_A,(size_t)P_TILE*N_hr_A*N_LAY);
    al(&d_strat2s_A,(size_t)P_TILE*9*N_hr_A); al(&d_f4_A,(size_t)P_TILE*N_hr_A*4); al(&d_tgcol_A,(size_t)P_TILE*N_hr_A);
    al(&d_awl_A,P_TILE*N_ANC); al(&d_Botc_A,(size_t)P_TILE*N_ANC*3*K_TROPO*4*N2); al(&d_BotE_A,(size_t)P_TILE*N_ANC*3*K_TROPO*N);
    al(&d_Topc_A,(size_t)P_TILE*N_ANC*3*K_TROPO*4*N2); al(&d_TopE_A,(size_t)P_TILE*N_ANC*3*K_TROPO*N);

    al(&d_sig_B,(size_t)P_TILE*N_SUB*N_hr_B); al(&d_tgas_B,(size_t)P_TILE*N_hr_B*N_LAY); al(&d_tray_B,(size_t)P_TILE*N_hr_B*N_LAY);
    al(&d_strat2s_B,(size_t)P_TILE*9*N_hr_B); al(&d_f4_B,(size_t)P_TILE*N_hr_B*4); al(&d_tgcol_B,(size_t)P_TILE*N_hr_B);
    al(&d_awl_B,P_TILE*N_ANC); al(&d_Botc_B,(size_t)P_TILE*N_ANC*3*K_TROPO*4*N2); al(&d_BotE_B,(size_t)P_TILE*N_ANC*3*K_TROPO*N);
    al(&d_Topc_B,(size_t)P_TILE*N_ANC*3*K_TROPO*4*N2); al(&d_TopE_B,(size_t)P_TILE*N_ANC*3*K_TROPO*N);

    al(&d_Midc,(size_t)P_TILE*N_ANC*3*4*N2); al(&d_MidE,(size_t)P_TILE*N_ANC*3*N);
    al(&d_Raer,(size_t)P_TILE*N_ANC*3*MAX_BL_L*N2); al(&d_Taer,(size_t)P_TILE*N_ANC*3*MAX_BL_L*N2);
    al(&d_dRaer,(size_t)P_TILE*N_ANC*3*MAX_BL_L*N2); al(&d_dTaer,(size_t)P_TILE*N_ANC*3*MAX_BL_L*N2);
    al(&d_dRssa,(size_t)P_TILE*N_ANC*3*MAX_BL_L*N2); al(&d_dTssa,(size_t)P_TILE*N_ANC*3*MAX_BL_L*N2);
    al(&d_rb_A,(size_t)P_TILE*N_hr_A); al(&d_drz_A,(size_t)P_TILE*N_hr_A); al(&d_dra_A,(size_t)P_TILE*N_hr_A); al(&d_drA_A,(size_t)P_TILE*N_hr_A);
    al(&d_drssa,(size_t)P_TILE*N_hr_A); al(&d_drddz,(size_t)P_TILE*N_hr_A);
    al(&d_rb_B,(size_t)P_TILE*N_hr_B); al(&d_drz_B,(size_t)P_TILE*N_hr_B); al(&d_dra_B,(size_t)P_TILE*N_hr_B); al(&d_drA_B,(size_t)P_TILE*N_hr_B);
    al(&d_ta,P_TILE*N_ANC*N_LAY); al(&d_sa,P_TILE*N_ANC*N_LAY); al(&d_afa,P_TILE*N_ANC*N_LAY); al(&d_cfa,P_TILE*N_ANC*N_LAY);
    al(&d_wa,P_TILE*N_LAY); al(&d_dwz,P_TILE*N_LAY); al(&d_wc,P_TILE*N_LAY); al(&d_dwcz,P_TILE*N_LAY);
    al(&d_bl_bounds,P_TILE*4); al(&d_bl_act,P_TILE*5);
    al(&d_alba,P_TILE*N_ANC); al(&d_tmsa,P_TILE*N_ANC); al(&d_dtz,P_TILE*N_ANC); al(&d_dta,P_TILE*N_ANC); al(&d_dtssa,P_TILE*N_ANC); al(&d_dtdz,P_TILE*N_ANC);
    al(&d_rm,(size_t)P_TILE*N_ANC*M_MODES); al(&d_drzm,(size_t)P_TILE*N_ANC*M_MODES); al(&d_dram,(size_t)P_TILE*N_ANC*M_MODES);
    al(&d_drssam,(size_t)P_TILE*N_ANC*M_MODES); al(&d_drdzm2,(size_t)P_TILE*N_ANC*M_MODES);
    al(&d_drA_a,P_TILE*N_ANC); al(&d_Ra,P_TILE*N_ANC); al(&d_Ka,P_TILE*6*N_ANC); al(&d_rw,P_TILE*6*M_RBF);

    al(&d_FKhr_A,(size_t)P_TILE*7*N_hr_A); al(&d_FKnom_A,(size_t)P_TILE*7*N_nom_A); al(&d_FKtr_A,(size_t)P_TILE*7*N_nom_A);
    al(&d_y_A,(size_t)P_TILE*N_nom_A); al(&d_se_A,(size_t)P_TILE*N_nom_A);
    al(&d_FKhr_B,(size_t)P_TILE*7*N_hr_B); al(&d_FKnom_B,(size_t)P_TILE*7*N_nom_B); al(&d_FKtr_B,(size_t)P_TILE*7*N_nom_B);
    al(&d_y_B,(size_t)P_TILE*N_nom_B); al(&d_se_B,(size_t)P_TILE*N_nom_B);
    al(&d_y_uv,(size_t)P_TILE*N_UV); al(&d_se_uv,(size_t)P_TILE*N_UV); al(&d_FKuv,(size_t)P_TILE*6*N_UV); al(&d_FKuv_tr,(size_t)P_TILE*6*N_UV);
    al(&d_rayler,(size_t)P_TILE*6);

    al(&d_xc,P_TILE*NX); al(&d_xt,P_TILE*NX); al(&d_xp,P_TILE*NX); al(&d_xb,P_TILE*NX); al(&d_isa,NX);
    al(&d_cc,P_TILE); al(&d_chi2,P_TILE); al(&d_gam,P_TILE); al(&d_af,P_TILE); al(&d_ic,P_TILE); al(&d_al,P_TILE); al(&d_na,1);
    al(&d_diag,P_TILE*7); al(&d_cov4,P_TILE*16);

    const float one = 1.0f, zero = 0.0f;
    auto eval_bl_band = [&](int band, int n_act, bool need_jac, const float* d_xin, float* d_out) {
        int Nhr = (band == 0) ? N_hr_A : N_hr_B, Nnom = (band == 0) ? N_nom_A : N_nom_B;
        float wref = (band == 0) ? 764.0f : 691.0f;
        float *tg = (band == 0) ? d_tgas_A : d_tgas_B, *tr = (band == 0) ? d_tray_A : d_tray_B;
        float *s2 = (band == 0) ? d_strat2s_A : d_strat2s_B, *rb2 = (band == 0) ? d_rb2_A : d_rb2_B, *wlh = (band == 0) ? d_wlhr_A : d_wlhr_B;
        float *rb = (band == 0) ? d_rb_A : d_rb_B, *drz = (band == 0) ? d_drz_A : d_drz_B, *dra = (band == 0) ? d_dra_A : d_dra_B, *drA = (band == 0) ? d_drA_A : d_drA_B;
        float *f4 = (band == 0) ? d_f4_A : d_f4_B, *Bc = (band == 0) ? d_Botc_A : d_Botc_B, *BE = (band == 0) ? d_BotE_A : d_BotE_B;
        float *Tc = (band == 0) ? d_Topc_A : d_Topc_B, *TE = (band == 0) ? d_TopE_A : d_TopE_B;
        float *FKhr = (band == 0) ? d_FKhr_A : d_FKhr_B, *W = (band == 0) ? d_Wisrf_A : d_Wisrf_B;
        int *awl = (band == 0) ? d_awl_A : d_awl_B;

        k_all_wl_base_bilayer<<<((size_t)n_act*Nhr+255)/256, 256>>>(n_act, Nhr, need_jac, d_al, d_xin, tg, tr, s2, d_zl, d_chap, rb2, wlh, d_sza, d_vza, d_raa, rb, drz, dra, drA, d_drssa, d_drddz, wref);
        k_assemble_anchor_bilayer<M_MODES, N_ANC, DO_DELTAM><<<(n_act*N_ANC+127)/128, 128>>>(n_act, Nhr, need_jac, d_al, awl, d_xin, tg, tr, d_zl, d_chap, rb2, wlh, d_sza, d_vza, d_raa, d_ta, d_sa, d_afa, d_cfa, d_wa, d_dwz, d_wc, d_dwcz, d_bl_bounds, d_bl_act, d_alba, d_tmsa, d_dtz, d_dta, d_dtssa, d_dtdz, wref);
        k_doubling_low_bilayer<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3*MAX_BL_L, BLK_RT>>>(n_act, Nhr, need_jac, thresh_low, d_al, awl, d_bl_act, d_xin, d_wa, d_wc, tg, tr, rb2, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_Raer, d_Taer, d_dRaer, d_dTaer, d_dRssa, d_dTssa);
        k_build_mid_ray_bilayer<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3, BLK_RT>>>(n_act, Nhr, d_al, awl, d_bl_bounds, tg, tr, rb2, d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_Midc, d_MidE);
        k_sos_low_bilayer_adjoint<NG, M_MODES, N_ANC, DO_DELTAM><<<n_act*N_ANC*3, BLK_SOS>>>(n_act, need_jac, d_al, d_bl_bounds, d_bl_act, d_xin, d_wa, d_dwz, d_wc, d_dwcz, d_ta, d_alba, d_chap, d_u, Bc, BE, d_Midc, d_MidE, Tc, TE, d_Raer, d_Taer, d_dRaer, d_dTaer, d_dRssa, d_dTssa, d_rm, d_drA_a, d_drzm, d_dram, d_drssam, d_drdzm2);
        k_rt_high_bilayer_adjoint<NG, M_MODES, M_SUM, M_JAC, N_ANC, DO_DELTAM><<<n_act*N_ANC*N_HIGH, BLK_RT>>>(n_act, Nhr, need_jac, thresh_high, d_al, awl, d_bl_bounds, d_bl_act, d_xin, d_wa, d_dwz, d_wc, d_dwcz, d_ta, d_sa, d_afa, d_cfa, tg, tr, rb2, d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_rm, d_drzm, d_dram, d_drssam, d_drdzm2);
        k_fourier_sum_hyper<M_MODES, M_SUM, M_JAC, N_ANC><<<(n_act*N_ANC+255)/256, 256>>>(n_act, need_jac, true, d_al, awl, wlh, d_raa, d_rm, d_tmsa, d_drzm, d_dtz, d_dram, d_dta, d_drA_a, d_Ra, d_Ka, d_drssam, d_dtssa, d_drdzm2, d_dtdz, wref);
        k_solve_rbf_hyper<N_ANC><<<n_act, 128>>>(n_act, Nhr, need_jac, true, d_al, awl, d_Ra, d_Ka, rb, drz, dra, drA, f4, d_rw, d_drssa, d_drddz);
        k_eval_rbf_hyper<N_ANC><<<dim3((Nhr+255)/256, n_act), 256>>>(n_act, Nhr, need_jac, true, d_al, awl, d_rw, rb, drz, dra, drA, f4, FKhr, d_drssa, d_drddz);
        int st = need_jac ? 7 : 1;
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, Nnom, n_act * st, Nhr, &one, W, Nnom, FKhr, Nhr, &zero, d_out, Nnom));
    };

    std::vector<uint8_t> hf(P_TILE, 1);
    std::vector<float> hgam(P_TILE, 0.02f), h_xo(P_TILE*NX), h_chi(P_TILE), h_diag(P_TILE*7), h_yuv(P_TILE*N_UV), h_rler(P_TILE*6);
    std::vector<int> hic0(P_TILE, 0), hal0(P_TILE);
    for (int i = 0; i < P_TILE; ++i) hal0[i] = i;

    std::mt19937 rng(20250603u);
    auto U = [&](float a, float b) { return a + (b - a) * std::generate_canonical<float, 24>(rng); };
    auto LU = [&](float a, float b) { return expf(U(logf(a), logf(b))); };

    std::vector<OsseOutRecord> results;
    results.reserve(N_TOTAL);
    printf("[OSSE] Running 6-regime GPU identifiability sweep: %d/regime x 6 = %d atmospheres x 4 GPU OE configs (%d total retrievals)...\n",
           n_per_regime, N_TOTAL, N_TOTAL * 4);
    fflush(stdout);

    for (int base = 0; base < N_TOTAL; base += P_TILE) {
        int Pn = std::min(P_TILE, N_TOTAL - base);
        std::vector<OsseTruth> ht(Pn);
        std::vector<float> hsza(Pn), hvza(Pn), hraa(Pn), hsp(Pn), hzs(Pn, 0.0f), haod(Pn, 0.45f), halb(Pn), hTmet(Pn * N_MET_P, 260.0f);
        for (int i = 0; i < Pn; ++i) {
            int gidx = base + i;
            int reg = gidx % 6;
            OsseTruth& t = ht[i];
            t.regime = reg;
            t.sza = U(15.0f, 65.0f); t.vza = U(2.0f, 55.0f); t.raa = U(5.0f, 175.0f); t.surf_p = U(980.0f, 1020.0f);
            t.alb_a = U(0.03f, 0.35f); t.alb_b = U(0.03f, 0.12f); t.alb_uv = uv_surf_alb;
            t.z_cld = U(0.8f, (reg == 0) ? 5.0f : ((reg == 5) ? 3.5f : 4.0f));
            t.cod   = LU(5.0f, (reg == 5) ? 35.0f : 42.0f);
            t.z_aer = 5.0f; t.aod_760 = 0.0f; t.g_aer = 0.70f;
            t.ssa_760 = 0.95f; t.ssa_687 = 0.95f; t.ssa_388 = 0.87f; t.alpha = 1.5f; t.aae = 2.0f;
            t.z_cir = 10.0f; t.tau_cir = 0.0f;
            if (reg == 1) { // Water cloud + cirrus
                t.z_cir = U(8.5f, 11.5f); t.tau_cir = LU(0.3f, 3.0f);
            } else if (reg == 2) { // Water cloud + absorbing smoke
                t.z_aer = U(t.z_cld + 1.2f, 8.5f); t.aod_760 = LU(0.2f, 2.5f);
                t.g_aer = 0.70f; t.ssa_760 = 0.92f; t.ssa_687 = 0.91f; t.ssa_388 = U(0.82f, 0.89f);
                t.alpha = U(1.3f, 1.9f); t.aae = U(1.6f, 2.4f);
            } else if (reg == 3) { // Water cloud + mineral dust
                t.z_aer = U(t.z_cld + 1.2f, 7.5f); t.aod_760 = LU(0.2f, 2.5f);
                t.g_aer = 0.74f; t.ssa_760 = 0.96f; t.ssa_687 = 0.95f; t.ssa_388 = U(0.81f, 0.88f);
                t.alpha = U(0.2f, 0.7f); t.aae = U(2.0f, 3.0f);
            } else if (reg == 4) { // Water cloud + nonabsorbing aerosol
                t.z_aer = U(t.z_cld + 1.2f, 7.5f); t.aod_760 = LU(0.2f, 2.5f);
                t.g_aer = 0.70f; t.ssa_760 = 0.995f; t.ssa_687 = 0.995f; t.ssa_388 = 0.995f;
                t.alpha = U(1.2f, 1.8f); t.aae = 0.0f;
            } else if (reg == 5) { // Water cloud + cirrus + absorbing smoke (3-layer!)
                t.z_aer = U(t.z_cld + 1.2f, 6.5f); t.aod_760 = LU(0.3f, 2.0f);
                t.g_aer = 0.70f; t.ssa_760 = 0.92f; t.ssa_687 = 0.91f; t.ssa_388 = U(0.82f, 0.89f);
                t.alpha = U(1.3f, 1.9f); t.aae = U(1.6f, 2.4f);
                t.z_cir = U(8.5f, 11.5f); t.tau_cir = LU(0.3f, 2.0f);
            }
            hsza[i] = t.sza; hvza[i] = t.vza; hraa[i] = t.raa; hsp[i] = t.surf_p; halb[i] = t.alb_a;
        }

        CUDA_CHECK(cudaMemcpy(d_truths, ht.data(), Pn * sizeof(OsseTruth), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sza, hsza.data(), Pn*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vza, hvza.data(), Pn*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_raa, hraa.data(), Pn*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_surfp, hsp.data(), Pn*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_zsurfin, hzs.data(), Pn*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Tmet, hTmet.data(), (size_t)Pn*N_MET_P*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_aodp, haod.data(), Pn*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_albp, halb.data(), Pn*4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_al, hal0.data(), Pn*4, cudaMemcpyHostToDevice));

        // Precompute atmosphere, geometry, O2-A & O2-B gas/Rayleigh/anchors/composites
        k_build_atmosphere<<<(Pn+63)/64, 64>>>(Pn, n_ref, bhA.P_min, bhA.P_max, bhA.T_min, bhA.T_max, 0.0f, false, AER_SSA_DEF, AER_DZ_DEF, d_surfp, d_zsurfin, d_Tmet, d_aodp, d_albp, d_zsurf, d_sp, d_sT, d_sdz, d_sna, d_zl, d_xc, d_xp);
        k_precompute_chapman_and_geom<NG><<<Pn, BLK_RT>>>(Pn, d_sza, d_vza, d_zl, d_u, d_dp, d_dm, d_dmus, d_chap);
        k_build_plm<NG, M_MODES><<<Pn*M_MODES, N>>>(Pn, d_u, d_pb, d_mb);

        k_legendre_basis<<<(Pn*N_SUB+255)/256, 256>>>(Pn*N_SUB, (int)bhA.nc_T, (int)bhA.nc_p, bhA.lnP_min, bhA.lnP_max, bhA.lnT_min, bhA.lnT_max, d_sp, d_sT, d_B);
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N_hr_A, Pn*N_SUB, K_lut_A, &one, d_Clut_A, N_hr_A, d_B, K_lut_A, &zero, d_sig_A, N_hr_A));
        k_precompute_static_layer_gas<<<((size_t)Pn*N_hr_A+255)/256, 256>>>(Pn, N_hr_A, d_sig_A, d_sT, d_sdz, d_sna, d_zl, d_chap, d_rsig_A, d_rb2_A, d_ca0_A, d_ca1_A, d_ca2_A, d_wlhr_A, d_sza, d_vza, d_raa, d_tgas_A, d_tray_A, d_strat2s_A, d_f4_A, d_tgcol_A);
        k_select_anchors_fps<N_ANC><<<Pn, 256, N_hr_A*4>>>(Pn, N_hr_A, d_f4_A, d_tgcol_A, d_awl_A);
        k_precompute_rayleigh_composites<NG, M_MODES, N_ANC, DO_DELTAM><<<Pn*N_ANC*3, BLK_RT>>>(Pn, N_hr_A, d_awl_A, d_tgas_A, d_tray_A, d_rb2_A, d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_Botc_A, d_BotE_A, d_Topc_A, d_TopE_A);

        k_legendre_basis<<<(Pn*N_SUB+255)/256, 256>>>(Pn*N_SUB, (int)bhB.nc_T, (int)bhB.nc_p, bhB.lnP_min, bhB.lnP_max, bhB.lnT_min, bhB.lnT_max, d_sp, d_sT, d_B);
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N_hr_B, Pn*N_SUB, K_lut_B, &one, d_Clut_B, N_hr_B, d_B, K_lut_B, &zero, d_sig_B, N_hr_B));
        k_precompute_static_layer_gas<<<((size_t)Pn*N_hr_B+255)/256, 256>>>(Pn, N_hr_B, d_sig_B, d_sT, d_sdz, d_sna, d_zl, d_chap, d_rsig_B, d_rb2_B, d_ca0_B, d_ca1_B, d_ca2_B, d_wlhr_B, d_sza, d_vza, d_raa, d_tgas_B, d_tray_B, d_strat2s_B, d_f4_B, d_tgcol_B, 691.0f);
        k_select_anchors_fps<N_ANC><<<Pn, 256, N_hr_B*4>>>(Pn, N_hr_B, d_f4_B, d_tgcol_B, d_awl_B);
        k_precompute_rayleigh_composites<NG, M_MODES, N_ANC, DO_DELTAM><<<Pn*N_ANC*3, BLK_RT>>>(Pn, N_hr_B, d_awl_B, d_tgas_B, d_tray_B, d_rb2_B, d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_Botc_B, d_BotE_B, d_Topc_B, d_TopE_B);

        // Generate exact 3-layer truth observations (y_A, y_B, y_uv) with realistic TROPOMI noise!
        // O2-A truth
        k_trilayer_truth_base<<<((size_t)Pn*N_hr_A+255)/256, 256>>>(Pn, N_hr_A, 0, d_truths, d_tgas_A, d_tray_A, d_strat2s_A, d_zl, d_chap, d_rb2_A, d_rb_A);
        k_trilayer_truth_anchors<NG, M_MODES, N_ANC, DO_DELTAM><<<Pn*N_ANC, BLK_RT>>>(Pn, N_hr_A, 0, thresh_low, d_truths, d_awl_A, d_tgas_A, d_tray_A, d_rb2_A, d_zl, d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_Ra);
        k_solve_rbf_hyper<N_ANC><<<Pn, 128>>>(Pn, N_hr_A, false, false, d_al, d_awl_A, d_Ra, d_Ka, d_rb_A, d_drz_A, d_dra_A, d_drA_A, d_f4_A, d_rw);
        k_eval_rbf_hyper<N_ANC><<<dim3((N_hr_A+255)/256, Pn), 256>>>(Pn, N_hr_A, false, false, d_al, d_awl_A, d_rw, d_rb_A, d_drz_A, d_dra_A, d_drA_A, d_f4_A, d_FKhr_A);
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N_nom_A, Pn, N_hr_A, &one, d_Wisrf_A, N_nom_A, d_FKhr_A, N_hr_A, &zero, d_FKtr_A, N_nom_A));
        k_make_sim_b5_obs<<<((size_t)Pn*N_nom_A+255)/256, 256>>>(Pn, N_nom_A, (uint32_t)base * 131u + 17u, d_FKtr_A, 500.0f, d_y_A, d_se_A);

        // O2-B truth
        k_trilayer_truth_base<<<((size_t)Pn*N_hr_B+255)/256, 256>>>(Pn, N_hr_B, 1, d_truths, d_tgas_B, d_tray_B, d_strat2s_B, d_zl, d_chap, d_rb2_B, d_rb_B);
        k_trilayer_truth_anchors<NG, M_MODES, N_ANC, DO_DELTAM><<<Pn*N_ANC, BLK_RT>>>(Pn, N_hr_B, 1, thresh_low, d_truths, d_awl_B, d_tgas_B, d_tray_B, d_rb2_B, d_zl, d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_Ra);
        k_solve_rbf_hyper<N_ANC><<<Pn, 128>>>(Pn, N_hr_B, false, false, d_al, d_awl_B, d_Ra, d_Ka, d_rb_B, d_drz_B, d_dra_B, d_drA_B, d_f4_B, d_rw);
        k_eval_rbf_hyper<N_ANC><<<dim3((N_hr_B+255)/256, Pn), 256>>>(Pn, N_hr_B, false, false, d_al, d_awl_B, d_rw, d_rb_B, d_drz_B, d_dra_B, d_drA_B, d_f4_B, d_FKhr_B);
        CUBLAS_CHECK(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, N_nom_B, Pn, N_hr_B, &one, d_Wisrf_B, N_nom_B, d_FKhr_B, N_hr_B, &zero, d_FKtr_B, N_nom_B));
        k_make_sim_b5_obs<<<((size_t)Pn*N_nom_B+255)/256, 256>>>(Pn, N_nom_B, (uint32_t)base * 257u + 991u, d_FKtr_B, 500.0f, d_y_B, d_se_B);

        // UV-5 truth + exact synthetic TROPOMI UV AAI (354/388 nm)!
        k_trilayer_truth_uv5<NG, M_MODES, DO_DELTAM><<<Pn*N_UV, BLK_RT>>>(Pn, N_hr_A, (uint32_t)base * 521u + 73u, 300.0f, thresh_low, d_truths, d_tray_A, d_zl, d_chap, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_y_uv, d_se_uv, d_rayler);
        CUDA_CHECK(cudaMemcpy(h_yuv.data(), d_y_uv, (size_t)Pn*N_UV*4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_rler.data(), d_rayler, (size_t)Pn*6*4, cudaMemcpyDeviceToHost));

        std::vector<OsseOutRecord> tile_rec(Pn);
        for (int i = 0; i < Pn; ++i) {
            const OsseTruth& t = ht[i];
            OsseOutRecord& r = tile_rec[i];
            r.regime = (float)t.regime; r.sza = t.sza; r.vza = t.vza; r.raa = t.raa;
            r.z_cld = t.z_cld; r.cod = t.cod; r.z_aer = t.z_aer; r.aod_760 = t.aod_760;
            r.ssa_760 = t.ssa_760; r.ssa_388 = t.ssa_388; r.alpha = t.alpha;
            r.z_cir = t.z_cir; r.tau_cir = t.tau_cir;
            // Solve exact 388 nm LER A_ler from R_388 = R0_388 + T_388 * A / (1 - s_388 * A)
            float R354 = h_yuv[i*N_UV + 0], R388 = h_yuv[i*N_UV + 4];
            float r0_354 = h_rler[i*6 + 0], T_354 = h_rler[i*6 + 1], s_354 = h_rler[i*6 + 2];
            float r0_388 = h_rler[i*6 + 3], T_388 = h_rler[i*6 + 4], s_388 = h_rler[i*6 + 5];
            float d388 = R388 - r0_388;
            float A_ler = d388 / fmaxf(1e-5f, T_388 + s_388 * d388);
            A_ler = fminf(1.05f, fmaxf(-0.05f, A_ler));
            float R354_ler = r0_354 + T_354 * A_ler / fmaxf(0.05f, 1.0f - s_354 * A_ler);
            r.aai_synth = -100.0f * log10f(fmaxf(1e-4f, R354) / fmaxf(1e-4f, R354_ler));
        }

        // Run all 4 GPU OE retrieval configurations on the EXACT SAME noisy tile!
        // cfg_id: 0 = C1 (O2-A), 1 = C3 (O2-A+O2-B), 2 = C4 (O2-A+O2-B+UV fixed SSA), 3 = C4-free (O2-A+O2-B+UV free SSA)
        for (int cid = 0; cid < 4; ++cid) {
            const bool use_b5 = (cid >= 1);
            const bool use_uv = (cid >= 2);
            const bool f_ssa  = (cid == 3);

            float h_isa[NX] = {
                1.0f / (4.0f * 4.0f),
                use_uv ? (1.0f / (2.8f * 2.8f)) : (1.0f / (1.8f * 1.8f)),
                1.0f / (0.08f * 0.08f),
                use_uv ? (f_ssa ? (1.0f / (0.06f * 0.06f)) : 1.0e12f) : (use_b5 ? (1.0f / (0.08f * 0.08f)) : 1.0e12f),
                use_b5 ? (1.0f / (0.012f * 0.012f)) : 1.0e12f,
                1.0f / (0.012f * 0.012f),
                1.0f / (3.0f * 3.0f),
                1.0f / (1.5f * 1.5f),
            };
            CUDA_CHECK(cudaMemcpy(d_isa, h_isa, NX * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_al,  hal0.data(), Pn * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_af,  hf.data(),   Pn,     cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_gam, hgam.data(), Pn * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_ic,  hic0.data(), Pn * 4, cudaMemcpyHostToDevice));

            k_init_bilayer_from_y<<<(Pn+63)/64, 64>>>(Pn, N_nom_A, d_y_A, d_se_A, d_wlnom_A, nullptr, nullptr, nullptr, d_xc, d_xp);
            k_init_bl_multiband<<<(Pn+63)/64, 64>>>(Pn, use_uv, false, uv_ssa_prior, nullptr, nullptr, nullptr, d_xc, d_xp);

            int n_act = Pn;
            k_pack_bl_b6<<<(n_act+63)/64, 64>>>(n_act, d_al, d_xc, d_xb);
            eval_bl_band(0, n_act, true, d_xb, d_FKtr_A);
            k_scatter_fk_nom<<<(n_act*7*N_nom_A+255)/256, 256>>>(n_act, N_nom_A, 7, d_al, d_FKtr_A, d_FKnom_A);
            if (use_b5) {
                k_pack_bl_b5<<<(n_act+63)/64, 64>>>(n_act, d_al, d_xc, ln_aod_b5_shift, use_uv, false, d_xb);
                eval_bl_band(1, n_act, true, d_xb, d_FKtr_B);
                k_scatter_fk_nom<<<(n_act*7*N_nom_B+255)/256, 256>>>(n_act, N_nom_B, 7, d_al, d_FKtr_B, d_FKnom_B);
            }
            if (use_uv) {
                k_uv5_bilayer_rt<NG, M_MODES, DO_DELTAM><<<n_act*N_UV, BLK_RT>>>(n_act, N_hr_A, true, f_ssa, angstrom_exp, uv_ssa_prior, uv_aae, uv_surf_alb, thresh_low, d_al, d_xc, d_tray_A, d_zl, d_chap, d_sza, d_vza, d_raa, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_FKuv_tr);
                k_scatter_fk_nom<<<(n_act*6*N_UV+255)/256, 256>>>(n_act, N_UV, 6, d_al, d_FKuv_tr, d_FKuv);
            }

            for (int it = 0; it < max_iter && n_act > 0; ++it) {
                bool nj = (it + 1 < max_iter);
                k_oe_propose_bl_mb<<<n_act, 128>>>(n_act, N_nom_A, N_nom_B, use_b5, use_uv, f_ssa, d_al, d_y_A, d_se_A, d_FKnom_A, d_wlnom_A, nullptr, nullptr, nullptr, d_y_B, d_se_B, d_FKnom_B, d_wlnom_B, nullptr, nullptr, d_y_uv, d_se_uv, d_FKuv, d_xc, d_xp, d_isa, d_gam, d_cc, d_chi2, d_xt);
                k_pack_bl_b6<<<(n_act+63)/64, 64>>>(n_act, d_al, d_xt, d_xb);
                eval_bl_band(0, n_act, nj, d_xb, d_FKtr_A);
                if (use_b5) {
                    k_pack_bl_b5<<<(n_act+63)/64, 64>>>(n_act, d_al, d_xt, ln_aod_b5_shift, use_uv, false, d_xb);
                    eval_bl_band(1, n_act, nj, d_xb, d_FKtr_B);
                }
                if (use_uv) {
                    k_uv5_bilayer_rt<NG, M_MODES, DO_DELTAM><<<n_act*N_UV, BLK_RT>>>(n_act, N_hr_A, nj, f_ssa, angstrom_exp, uv_ssa_prior, uv_aae, uv_surf_alb, thresh_low, d_al, d_xt, d_tray_A, d_zl, d_chap, d_sza, d_vza, d_raa, d_u, d_dp, d_dm, d_dmus, d_pb, d_mb, d_FKuv_tr);
                }
                k_oe_accept_bl_mb<<<n_act, 128>>>(n_act, N_nom_A, N_nom_B, nj ? 7 : 1, nj ? 6 : 1, use_b5, use_uv, d_al, d_af, d_y_A, d_se_A, d_wlnom_A, nullptr, nullptr, nullptr, d_FKnom_A, d_FKtr_A, d_y_B, d_se_B, d_wlnom_B, nullptr, nullptr, d_FKnom_B, d_FKtr_B, d_y_uv, d_se_uv, d_FKuv, d_FKuv_tr, d_xc, d_xt, d_xp, d_isa, d_cc, d_chi2, d_gam, d_ic);
                k_compact_active<<<1, 1>>>(Pn, d_af, d_al, d_na);
                CUDA_CHECK(cudaMemcpy(&n_act, d_na, 4, cudaMemcpyDeviceToHost));
            }
            k_oe_posterior_bl_mb<<<Pn, 128>>>(Pn, N_nom_A, N_nom_B, use_b5, use_uv, f_ssa, d_se_A, d_FKnom_A, d_wlnom_A, nullptr, nullptr, nullptr, d_se_B, d_FKnom_B, d_wlnom_B, nullptr, nullptr, d_se_uv, d_FKuv, d_xc, d_isa, d_diag, d_cov4);
            CUDA_CHECK(cudaMemcpy(h_xo.data(),   d_xc,   Pn*NX*4, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_chi.data(),  d_chi2, Pn*4,    cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_diag.data(), d_diag, Pn*7*4,  cudaMemcpyDeviceToHost));

            for (int i = 0; i < Pn; ++i) {
                float* c = tile_rec[i].cfg[cid];
                c[0] = h_xo[i*NX+0];
                c[1] = expf(h_xo[i*NX+1]);
                c[2] = h_xo[i*NX+6];
                c[3] = expf(h_xo[i*NX+7]);
                c[4] = use_uv ? h_xo[i*NX+3] : uv_ssa_prior;
                c[5] = h_chi[i];
                c[6] = h_diag[i*7+0];
                c[7] = h_diag[i*7+4];
                c[8] = h_diag[i*7+6];
            }
        }
        results.insert(results.end(), tile_rec.begin(), tile_rec.end());
        if ((base + Pn) % (P_TILE * 16) == 0 || base + Pn == N_TOTAL) {
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            printf("[OSSE] %d / %d atmospheres (%d retrievals) in %.1fs (%.0f retr/s)\n",
                   base + Pn, N_TOTAL, (base + Pn)*4, el, (base + Pn)*4.0 / std::max(1e-3, el));
            fflush(stdout);
        }
    }

    FILE* fo = fopen(osse_out_path.c_str(), "wb");
    if (!fo) { perror("fopen --osse-out"); exit(1); }
    uint32_t hdr[4] = {0x4553534Fu, 1u, (uint32_t)N_TOTAL, (uint32_t)(sizeof(OsseOutRecord)/4)}; // "OSSE"
    fwrite(hdr, 4, 4, fo);
    fwrite(results.data(), sizeof(OsseOutRecord), results.size(), fo);
    fclose(fo);
    double tot = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[OSSE] DONE! Wrote %s (%zu atmospheres = %zu full GPU OE retrievals in %.1fs = %.0f retr/s)\n",
           osse_out_path.c_str(), results.size(), results.size()*4, tot, results.size()*4.0 / std::max(1e-3, tot));

    cublasDestroy(cublas);
    cudaFree(d_truths); cudaFree(d_Clut_A); cudaFree(d_Wisrf_A); cudaFree(d_wlhr_A); cudaFree(d_wlnom_A); cudaFree(d_rring);
    cudaFree(d_rsig_A); cudaFree(d_rb2_A); cudaFree(d_ca0_A); cudaFree(d_ca1_A); cudaFree(d_ca2_A);
    cudaFree(d_Clut_B); cudaFree(d_Wisrf_B); cudaFree(d_wlhr_B); cudaFree(d_wlnom_B);
    cudaFree(d_rsig_B); cudaFree(d_rb2_B); cudaFree(d_ca0_B); cudaFree(d_ca1_B); cudaFree(d_ca2_B);
    cudaFree(d_sza); cudaFree(d_vza); cudaFree(d_raa); cudaFree(d_surfp); cudaFree(d_zsurfin); cudaFree(d_Tmet);
    cudaFree(d_aodp); cudaFree(d_albp); cudaFree(d_zsurf); cudaFree(d_sp); cudaFree(d_sT); cudaFree(d_sdz); cudaFree(d_sna); cudaFree(d_zl);
    cudaFree(d_chap); cudaFree(d_u); cudaFree(d_dp); cudaFree(d_dm); cudaFree(d_dmus); cudaFree(d_pb); cudaFree(d_mb); cudaFree(d_B);
    cudaFree(d_sig_A); cudaFree(d_tgas_A); cudaFree(d_tray_A); cudaFree(d_strat2s_A); cudaFree(d_f4_A); cudaFree(d_tgcol_A);
    cudaFree(d_awl_A); cudaFree(d_Botc_A); cudaFree(d_BotE_A); cudaFree(d_Topc_A); cudaFree(d_TopE_A);
    cudaFree(d_sig_B); cudaFree(d_tgas_B); cudaFree(d_tray_B); cudaFree(d_strat2s_B); cudaFree(d_f4_B); cudaFree(d_tgcol_B);
    cudaFree(d_awl_B); cudaFree(d_Botc_B); cudaFree(d_BotE_B); cudaFree(d_Topc_B); cudaFree(d_TopE_B);
    cudaFree(d_Midc); cudaFree(d_MidE); cudaFree(d_Raer); cudaFree(d_Taer); cudaFree(d_dRaer); cudaFree(d_dTaer); cudaFree(d_dRssa); cudaFree(d_dTssa);
    cudaFree(d_rb_A); cudaFree(d_drz_A); cudaFree(d_dra_A); cudaFree(d_drA_A); cudaFree(d_drssa); cudaFree(d_drddz);
    cudaFree(d_rb_B); cudaFree(d_drz_B); cudaFree(d_dra_B); cudaFree(d_drA_B);
    cudaFree(d_ta); cudaFree(d_sa); cudaFree(d_afa); cudaFree(d_cfa); cudaFree(d_wa); cudaFree(d_dwz); cudaFree(d_wc); cudaFree(d_dwcz);
    cudaFree(d_bl_bounds); cudaFree(d_bl_act); cudaFree(d_alba); cudaFree(d_tmsa); cudaFree(d_dtz); cudaFree(d_dta); cudaFree(d_dtssa); cudaFree(d_dtdz);
    cudaFree(d_rm); cudaFree(d_drzm); cudaFree(d_dram); cudaFree(d_drssam); cudaFree(d_drdzm2);
    cudaFree(d_drA_a); cudaFree(d_Ra); cudaFree(d_Ka); cudaFree(d_rw);
    cudaFree(d_FKhr_A); cudaFree(d_FKnom_A); cudaFree(d_FKtr_A); cudaFree(d_y_A); cudaFree(d_se_A);
    cudaFree(d_FKhr_B); cudaFree(d_FKnom_B); cudaFree(d_FKtr_B); cudaFree(d_y_B); cudaFree(d_se_B);
    cudaFree(d_y_uv); cudaFree(d_se_uv); cudaFree(d_FKuv); cudaFree(d_FKuv_tr); cudaFree(d_rayler);
    cudaFree(d_xc); cudaFree(d_xt); cudaFree(d_xp); cudaFree(d_xb); cudaFree(d_isa);
    cudaFree(d_cc); cudaFree(d_chi2); cudaFree(d_gam); cudaFree(d_af); cudaFree(d_ic); cudaFree(d_al); cudaFree(d_na);
    cudaFree(d_diag); cudaFree(d_cov4);
}
