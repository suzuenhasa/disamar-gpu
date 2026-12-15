#pragma once
// ============================================================================
// Tier 2.4: Aerosol-Above-Cloud (AAC) / Bi-Layer Deterministic RT & Adjoint
// (swath_v2/cuda/bilayer_aac.cuh)
//
// Models a true two-layer heterogeneous atmosphere:
//   [Bot(0..lc0-1), Cloud(lc0..lc1, g=0.85, ssa=0.9999),
//    Mid_Ray(lc1+1..la0-1), Aerosol(la0..la1, g=0.70, ssa=0.95), Top(la1+1..36)]
// Also handles touching/overlapping cloud+aerosol layers seamlessly via exact
// mixed Rayleigh + Aerosol + Liquid-Cloud phase function & delta-M scaling.
//
// State vector (reusing NX=8):
//   x[0] = z_aer (km AGL)      x[1] = ln(AOD)
//   x[2] = A0 (surface alb)    x[3] = A1 (albedo slope)
//   x[4] = c_rrs (Ring)        x[5] = dl_nm (wavelength shift)
//   x[6] = z_cld (km AGL)      x[7] = ln(COD)
// ============================================================================

static constexpr float CLD_G   = 0.85f;
static constexpr float CLD_SSA = 0.9999f;
static constexpr float CLD_DZ  = 0.50f;
static constexpr int   MAX_BL_L = 4; // <= 2 cloud layers + <= 2 aerosol layers

template<int M_MODES, bool DO_DELTAM>
__device__ __forceinline__ void layer_dm_bilayer(
    float tg, float tr, float ta, float tc, float aer_ssa,
    float& ts, float& ss, float& af, float& cf, int aer_sp = -1)
{
    float t_sca = tr + ta * aer_ssa + tc * CLD_SSA;
    float t_tot = tg + tr + ta + tc;
    float ssa = (t_tot > 1e-30f) ? (t_sca / t_tot) : 0.0f;
    af = (t_sca > 1e-30f) ? (ta * aer_ssa / t_sca) : 0.0f;
    cf = (t_sca > 1e-30f) ? (tc * CLD_SSA / t_sca) : 0.0f;
    if constexpr (DO_DELTAM) {
        float f  = af * get_aer_chi(M_MODES, aer_sp) + cf * c_cld_chi[M_MODES];
        float sc = fmaxf(1e-6f, 1.0f - ssa * f);
        ts = sc * t_tot;
        ss = ((1.0f - f) * ssa) / sc;
    } else {
        ts = t_tot;
        ss = ssa;
    }
}

// Smart per-pixel initialization of Bi-Layer (z_aer, ln_aod, z_cld, ln_cod) from Band-6 spectrum y_meas
__global__ void k_init_bilayer_from_y(
    int Pn, int N_nom,
    const float* __restrict__ y_meas, const float* __restrict__ se_meas,
    const float* __restrict__ wl_nom, const int* __restrict__ gpx_idx,
    const float* __restrict__ nat_wl_row, const int* __restrict__ nat_n,
    float* __restrict__ x_init, float* __restrict__ x_prior)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= Pn) return;
    int n_use = N_nom;
    const float* wl_use = wl_nom;
    if (nat_wl_row && gpx_idx) {
        int gx = gpx_idx[p];
        n_use = nat_n[gx];
        wl_use = nat_wl_row + (size_t)gx * N_nom;
    }
    const float* y  = y_meas  + (size_t)p * N_nom;
    const float* se = se_meas + (size_t)p * N_nom;
    float sum_c = 0.0f, min_core = 1e9f;
    int n_c = 0;
    for (int k = 0; k < n_use; ++k) {
        if (se[k] > 1e5f) continue;
        float w = wl_use[k], v = y[k];
        if (w <= 759.2f) { sum_c += v; ++n_c; }
        if (w >= 760.2f && w <= 761.2f && v < min_core) min_core = v;
    }
    float Rc = (n_c > 0) ? (sum_c / (float)n_c) : 0.45f;
    Rc = fminf(0.94f, fmaxf(0.20f, Rc));
    float depth = (min_core < 1e8f) ? (min_core / fmaxf(1e-3f, Rc)) : 0.35f;
    // Two-stream cloud reflectance inversion: R ≈ (0.75*(1-g)*tau) / (1 + 0.75*(1-g)*tau)
    float cod0 = Rc / (fmaxf(0.06f, 1.0f - Rc) * (0.75f * (1.0f - CLD_G)));
    cod0 = fminf(45.0f, fmaxf(1.5f, cod0));
    // O2-A band depth heuristic for cloud deck mid-height
    float zc0 = fminf(6.5f, fmaxf(0.50f, 0.50f + 7.2f * fmaxf(0.0f, depth - 0.16f)));
    float za0 = fminf(10.5f, zc0 + 1.80f);
    float ln_cod0 = logf(cod0);

    x_prior[p*NX+0] = za0;       x_init[p*NX+0] = za0;
    x_prior[p*NX+1] = logf(0.45f); x_init[p*NX+1] = logf(0.45f);
    x_prior[p*NX+2] = 0.08f;     x_init[p*NX+2] = 0.08f;
    x_prior[p*NX+3] = 0.0f;      x_init[p*NX+3] = 0.0f;
    x_prior[p*NX+6] = zc0;       x_init[p*NX+6] = zc0;
    x_prior[p*NX+7] = ln_cod0;   x_init[p*NX+7] = ln_cod0;
}

// All-wavelength 2-stream + exact single-scattering baseline for Bi-Layer Aerosol-Above-Cloud
__global__ void k_all_wl_base_bilayer(
    int n_act, int N_hr, bool need_jac,
    const int* __restrict__ act_list, const float* __restrict__ state_x,
    const float* __restrict__ tau_gas_all, const float* __restrict__ tau_ray_all, const float* __restrict__ strat_2s,
    const float* __restrict__ z_lev, const float* __restrict__ chapman_M,
    const float* __restrict__ ray_beta2, const float* __restrict__ wl_hr_nm,
    const float* __restrict__ sza_deg, const float* __restrict__ vza_deg, const float* __restrict__ raa_deg,
    float* __restrict__ r_base_out, float* __restrict__ dr_dza_out, float* __restrict__ dr_da_out, float* __restrict__ dr_dA_out,
    float* __restrict__ dr_dzc_out, float* __restrict__ dr_dc_out, float wl_ref_nm = 764.0f)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t)n_act * N_hr) return;
    int ai = (int)(idx / N_hr), wl = (int)(idx % N_hr), p = act_list[ai];
    size_t pw = (size_t)p * N_hr + wl;

    const float z_aer = state_x[p*NX+0], ln_aod = state_x[p*NX+1], aod = expf(ln_aod);
    const float z_cld = state_x[p*NX+6], ln_cod = state_x[p*NX+7], cod = expf(ln_cod);
    const float wl_n  = (wl_hr_nm[wl] - wl_ref_nm) / 6.0f;
    const float alb   = fminf(0.99f, fmaxf(0.001f, state_x[p*NX+2] + state_x[p*NX+3] * wl_n));

    const int aer_sp = get_px_species(p);
    const float aer_g1 = get_aer_chi(1, aer_sp);
    const float mu0 = fmaxf(1e-4f, cosf(sza_deg[p]*DEG2RAD)), muv = fmaxf(1e-4f, cosf(vza_deg[p]*DEG2RAD));
    const float cosT = -muv*mu0 - sqrtf(fmaxf(0.0f,1.0f-muv*muv))*sqrtf(fmaxf(0.0f,1.0f-mu0*mu0))*cosf(raa_deg[p]*DEG2RAD);
    const float P_ray = 1.0f + ray_beta2[wl]*(1.5f*cosT*cosT - 0.5f);
    const float P_hg_a = eval_aer_phase(cosT, aer_sp);
    const float dhg_c = 1.0f + CLD_G*CLD_G - 2.0f*CLD_G*cosT;
    const float P_hg_c = (1.0f - CLD_G*CLD_G) / (dhg_c * sqrtf(dhg_c));
    const float inv_m = 1.0f/muv + 1.0f/mu0, pref = 0.25f/(muv + mu0);

    const float *zl = z_lev + p*(N_LAY+1), *ch = chapman_M + p*N_LAY;
    const size_t p_lay_base = (size_t)p * N_LAY * N_hr + wl;
    auto get_tg = [&](int l) { return tau_gas_all[p_lay_base + (size_t)l * N_hr]; };
    auto get_tr = [&](int l) { return tau_ray_all[p_lay_base + (size_t)l * N_hr]; };

    constexpr float hz = 2.0e-3f, ha = 2.0e-3f;
    float wa0[N_LAY], wc0[N_LAY], waz[N_LAY], wcz[N_LAY], dm1[N_LAY], dm2[N_LAY];
    int la0, la1, lc0, lc1, laz0, laz1, lcz0, lcz1;
    compute_aerosol_box(z_aer, AER_DZ_DEF, zl, wa0, dm1, dm2, la0, la1);
    compute_aerosol_box(z_cld, CLD_DZ,     zl, wc0, dm1, dm2, lc0, lc1);
    int lu0 = min(la0, lc0), lu1 = max(la1, lc1);
    if (need_jac) {
        compute_aerosol_box(z_aer + hz, AER_DZ_DEF, zl, waz, dm1, dm2, laz0, laz1);
        compute_aerosol_box(z_cld + hz, CLD_DZ,     zl, wcz, dm1, dm2, lcz0, lcz1);
        lu0 = min(lu0, min(laz0, lcz0));
        lu1 = max(lu1, max(laz1, lcz1));
    }
    if (lu1 >= K_TROPO) lu1 = K_TROPO - 1;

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
            r_ss_below += pref * ssa * P_ray * (-expm1f(-tt*inv_m)) * expf(-fminf(80.0f, cv + cs));
            cv += tt/muv; cs += tt*ch[l];
        }
    }

    size_t sb = (size_t)p * 9 * N_hr + wl;
    float U_rd_top = strat_2s[sb + 0*N_hr], U_rd_bot = strat_2s[sb + 1*N_hr];
    float U_td     = strat_2s[sb + 2*N_hr], U_r0     = strat_2s[sb + 3*N_hr];
    float U_t0     = strat_2s[sb + 4*N_hr], U_e0     = strat_2s[sb + 5*N_hr];
    float r_ss_above = strat_2s[sb + 6*N_hr], cum_ab_v = strat_2s[sb + 7*N_hr], cum_ab_s = strat_2s[sb + 8*N_hr];
    for (int l = K_TROPO - 1; l > lu1; --l) {
        float tg = get_tg(l), tr = get_tr(l), tt = tg + tr, ssa = (tt>1e-30f)?(tr/tt):0.0f;
        r_ss_above += pref * ssa * P_ray * (-expm1f(-tt*inv_m)) * expf(-fminf(80.0f, cum_ab_v + cum_ab_s));
        cum_ab_v += tt/muv; cum_ab_s += tt*ch[l];
        float rd, td, r0, t0, e0;
        delta_eddington_2s_ray(tt, ssa, 1.0f/ch[l], rd, td, r0, t0, e0);
        float q = 1.0f/fmaxf(1e-6f, 1.0f - U_rd_bot*rd);
        float nr0 = U_r0 + U_td*q*(U_e0*r0 + U_t0*rd);
        float nrt = U_rd_top + U_td*U_td*q*rd;
        float nrb = rd + td*td*q*U_rd_bot;
        float ntd = U_td*q*td;
        float nt0 = U_e0*t0 + td*q*(U_t0 + U_rd_bot*U_e0*r0);
        U_r0=nr0; U_rd_top=nrt; U_rd_bot=nrb; U_td=ntd; U_t0=nt0; U_e0*=e0;
    }

    auto eval_slab = [&](const float* wa, float aod_v, const float* wc, float cod_v, bool calc_dA, float& dA_out) -> float {
        float Rd = R_dif_lo, R0 = R_dir_lo, dRd = dR_dif_lo, dR0 = dR_dir_lo;
        float t_sl[K_TROPO], s_sl[K_TROPO], af_sl[K_TROPO], cf_sl[K_TROPO];
        for (int l = lu0; l <= lu1; ++l) {
            float tg = get_tg(l), tr = get_tr(l);
            float ta = aod_v * wa[l], tc = cod_v * wc[l];
            float tsca = tr + ta*AER_SSA_DEF + tc*CLD_SSA;
            float tt   = tg + tr + ta + tc;
            float ssa  = (tt>1e-30f)?(tsca/tt):0.0f;
            float af   = (tsca>1e-30f)?(ta*AER_SSA_DEF/tsca):0.0f;
            float cf   = (tsca>1e-30f)?(tc*CLD_SSA/tsca):0.0f;
            int li = l - lu0;
            t_sl[li]=tt; s_sl[li]=ssa; af_sl[li]=af; cf_sl[li]=cf;
            float rd, td, r0, t0, e0;
            delta_eddington_2s(tt, ssa, af*aer_g1 + cf*CLD_G, 1.0f/ch[l], rd, td, r0, t0, e0);
            float q = 1.0f/fmaxf(1e-6f, 1.0f - rd*Rd), u = e0*R0 + t0*Rd;
            if (calc_dA) { float tdq=td*q; dR0=tdq*(e0*dR0+(t0+rd*q*u)*dRd); dRd=tdq*tdq*dRd; }
            R0 = r0 + td*q*u; Rd = rd + td*td*q*Rd;
        }
        float q = 1.0f/fmaxf(1e-6f, 1.0f - U_rd_bot*Rd), u = U_e0*R0 + U_t0*Rd;
        float R_2s_toa = U_r0 + U_td*q*u;
        if (calc_dA) dA_out = U_td*q*(U_e0*dR0 + (U_t0 + U_rd_bot*q*u)*dRd);

        float cv = cum_ab_v, cs = cum_ab_s, r_ss = r_ss_above;
        for (int l = lu1; l >= lu0; --l) {
            int li = l - lu0;
            float tt=t_sl[li], ssa=s_sl[li], af=af_sl[li], cf=cf_sl[li];
            float Pex = (1.0f - af - cf)*P_ray + af*P_hg_a + cf*P_hg_c;
            r_ss += pref*ssa*Pex*(-expm1f(-tt*inv_m))*expf(-fminf(80.0f, cv+cs));
            cv += tt/muv; cs += tt*ch[l];
        }
        r_ss += r_ss_below * expf(-fminf(80.0f, cv + cs));
        return r_ss + R_2s_toa;
    };

    float dA = 0.0f;
    float r0 = eval_slab(wa0, aod, wc0, cod, need_jac, dA);
    r_base_out[pw] = r0;
    if (need_jac) {
        float dum = 0.0f;
        float rza = eval_slab(waz, aod, wc0, cod, false, dum);
        float ra  = eval_slab(wa0, expf(ln_aod + ha), wc0, cod, false, dum);
        float rzc = eval_slab(wa0, aod, wcz, cod, false, dum);
        float rc  = eval_slab(wa0, aod, wc0, expf(ln_cod + ha), false, dum);
        dr_dza_out[pw] = (rza - r0) / hz;
        dr_da_out[pw]  = (ra  - r0) / ha;
        dr_dA_out[pw]  = dA;
        dr_dzc_out[pw] = (rzc - r0) / hz;
        dr_dc_out[pw]  = (rc  - r0) / ha;
    }
}

// Per-pixel Bi-Layer metadata: bl_meta[p*8 + 0..7] = {lc0, lc1, la0, la1, n_al, act_lay[0..3]?}
// Better: bl_bounds[p*4 + 0..3] = {lc0, lc1, la0, la1}, bl_act[p*5 + 0..4] = {n_al, l0, l1, l2, l3}
template<int M_MODES, int N_ANC, bool DO_DELTAM>
__global__ void k_assemble_anchor_bilayer(
    int n_act, int N_hr, bool need_jac,
    const int* __restrict__ act_list, const int* __restrict__ anc_wl, const float* __restrict__ state_x,
    const float* __restrict__ tau_gas_all, const float* __restrict__ tau_ray_all,
    const float* __restrict__ z_lev, const float* __restrict__ chapman_M,
    const float* __restrict__ ray_beta2, const float* __restrict__ wl_hr_nm,
    const float* __restrict__ sza_deg, const float* __restrict__ vza_deg, const float* __restrict__ raa_deg,
    float* __restrict__ tau_anc, float* __restrict__ ssa_anc, float* __restrict__ af_anc, float* __restrict__ cf_anc,
    float* __restrict__ w_aer_out, float* __restrict__ dw_aer_out,
    float* __restrict__ w_cld_out, float* __restrict__ dw_cld_out,
    int* __restrict__ bl_bounds_out, int* __restrict__ bl_act_out,
    float* __restrict__ alb_anc, float* __restrict__ tms_anc,
    float* __restrict__ dtms_dza_anc, float* __restrict__ dtms_da_anc,
    float* __restrict__ dtms_dzc_anc, float* __restrict__ dtms_dc_anc, float wl_ref_nm = 764.0f)
{
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx >= n_act*N_ANC) return;
    int ai = idx/N_ANC, a = idx%N_ANC, p = act_list[ai], pa = p*N_ANC + a, wl = anc_wl[pa];

    const float z_aer = state_x[p*NX+0], aod = expf(state_x[p*NX+1]);
    const float z_cld = state_x[p*NX+6], cod = expf(state_x[p*NX+7]);
    const float wl_n = (wl_hr_nm[wl] - wl_ref_nm)/6.0f;
    alb_anc[pa] = fminf(0.99f, fmaxf(0.001f, state_x[p*NX+2] + state_x[p*NX+3]*wl_n));

    float wa[N_LAY], dwa[N_LAY], wc[N_LAY], dwc[N_LAY], dm[N_LAY];
    int la0, la1, lc0, lc1;
    compute_aerosol_box(z_aer, AER_DZ_DEF, z_lev + p*(N_LAY+1), wa, dwa, dm, la0, la1);
    compute_aerosol_box(z_cld, CLD_DZ,     z_lev + p*(N_LAY+1), wc, dwc, dm, lc0, lc1);
    if (la1 >= K_TROPO) la1 = K_TROPO - 1;
    if (lc1 >= K_TROPO) lc1 = K_TROPO - 1;
    if (la0 > la1) la0 = la1;
    if (lc0 > lc1) lc0 = lc1;
    if (la1 - la0 >= 2) la1 = la0 + 1;
    if (lc1 - lc0 >= 2) lc1 = lc0 + 1;

    if (a == 0) {
        bl_bounds_out[p*4+0] = lc0; bl_bounds_out[p*4+1] = lc1;
        bl_bounds_out[p*4+2] = la0; bl_bounds_out[p*4+3] = la1;
        int n_al = 0;
        for (int l = lc0; l <= lc1 && n_al < MAX_BL_L; ++l) bl_act_out[p*5 + 1 + (n_al++)] = l;
        for (int l = la0; l <= la1 && n_al < MAX_BL_L; ++l) {
            if (l > lc1) bl_act_out[p*5 + 1 + (n_al++)] = l;
        }
        bl_act_out[p*5 + 0] = n_al;
        for (int l = 0; l < N_LAY; ++l) {
            w_aer_out[p*N_LAY+l]  = wa[l];  dw_aer_out[p*N_LAY+l] = dwa[l];
            w_cld_out[p*N_LAY+l]  = wc[l];  dw_cld_out[p*N_LAY+l] = dwc[l];
        }
    }

    const int aer_sp = get_px_species(p);
    const size_t p_lay_base = (size_t)p * N_LAY * N_hr + wl;
    float pg[N_LAY], pr[N_LAY];
    for (int l = 0; l < N_LAY; ++l) {
        float tg = tau_gas_all[p_lay_base + (size_t)l*N_hr], tr = tau_ray_all[p_lay_base + (size_t)l*N_hr];
        pg[l] = tg; pr[l] = tr;
        float ts, ss, af, cf;
        layer_dm_bilayer<M_MODES, DO_DELTAM>(tg, tr, aod*wa[l], cod*wc[l], AER_SSA_DEF, ts, ss, af, cf, aer_sp);
        size_t oi = (size_t)pa*N_LAY + l;
        tau_anc[oi]=ts; ssa_anc[oi]=ss; af_anc[oi]=af; cf_anc[oi]=cf;
    }

    if constexpr (!DO_DELTAM) {
        tms_anc[pa] = 0;
        if (need_jac) { dtms_dza_anc[pa]=0; dtms_da_anc[pa]=0; dtms_dzc_anc[pa]=0; dtms_dc_anc[pa]=0; }
    } else {
        const float mu0=fmaxf(1e-4f,cosf(sza_deg[p]*DEG2RAD)), muv=fmaxf(1e-4f,cosf(vza_deg[p]*DEG2RAD));
        const float cosT=-muv*mu0-sqrtf(fmaxf(0.0f,1.0f-muv*muv))*sqrtf(fmaxf(0.0f,1.0f-mu0*mu0))*cosf(raa_deg[p]*DEG2RAD);
        const float P_ray=1.0f+ray_beta2[wl]*(1.5f*cosT*cosT-0.5f);
        const float P_hg_a=eval_aer_phase(cosT, aer_sp);
        const float dhg_c=1.0f+CLD_G*CLD_G-2.0f*CLD_G*cosT, P_hg_c=(1.0f-CLD_G*CLD_G)/(dhg_c*sqrtf(dhg_c));
        float Pp=1, Pc=cosT, shg_a=1+3*get_aer_chi(1, aer_sp)*cosT, shg_c=1+3*CLD_G*cosT, sone=1+3*cosT;
        for (int l=2;l<M_MODES;++l) {
            float Pn=((2*l-1)*cosT*Pc-(l-1)*Pp)/(float)l;
            shg_a=fmaf((float)(2*l+1)*get_aer_chi(l, aer_sp), Pn, shg_a);
            shg_c=fmaf((float)(2*l+1)*c_cld_chi[l], Pn, shg_c);
            sone =fmaf((float)(2*l+1), Pn, sone);
            Pp=Pc; Pc=Pn;
        }
        const float g_aL = get_aer_chi(M_MODES, aer_sp);
        const float inv_m=1.0f/muv+1.0f/mu0, pref=0.25f/(muv+mu0);
        auto eval_tms = [&](float za_v, float aod_v, float zc_v, float cod_v) -> float {
            float wwa[N_LAY], wwc[N_LAY], d1[N_LAY], d2[N_LAY]; int q0, q1;
            compute_aerosol_box(za_v, AER_DZ_DEF, z_lev+p*(N_LAY+1), wwa, d1, d2, q0, q1);
            compute_aerosol_box(zc_v, CLD_DZ,     z_lev+p*(N_LAY+1), wwc, d1, d2, q0, q1);
            float cve=0, cse=0, cvd=0, csd=0; df64 re(0,0), rd(0,0);
            for (int l=N_LAY-1;l>=0;--l) {
                float tg=pg[l], tr=pr[l], ta=aod_v*wwa[l], tc=cod_v*wwc[l];
                float tsca=tr+ta*AER_SSA_DEF+tc*CLD_SSA, ttot=tg+tr+ta+tc;
                float ssa=(ttot>1e-30f)?(tsca/ttot):0.0f;
                float af=(tsca>1e-30f)?(ta*AER_SSA_DEF/tsca):0.0f;
                float cf=(tsca>1e-30f)?(tc*CLD_SSA/tsca):0.0f;
                float f=af*g_aL+cf*c_cld_chi[M_MODES], sc=fmaxf(1e-6f,1.0f-ssa*f);
                float ts=sc*ttot, ss=((1.0f-f)*ssa)/sc;
                float Pex=(1.0f-af-cf)*P_ray + af*P_hg_a + cf*P_hg_c;
                float Pdm=(f>0.0f)?(((1.0f-af-cf)*P_ray + af*shg_a + cf*shg_c - f*sone)/fmaxf(1e-6f, 1.0f-f)):P_ray;
                re=df_add_f(re, pref*ssa*Pex*(-expm1f(-ttot*inv_m))*expf(-fminf(80.0f,cve+cse)));
                rd=df_add_f(rd, pref*ss *Pdm*(-expm1f(-ts  *inv_m))*expf(-fminf(80.0f,cvd+csd)));
                float Ml=chapman_M[p*N_LAY+l]; cve+=ttot/muv; cse+=ttot*Ml; cvd+=ts/muv; csd+=ts*Ml;
            }
            return df_sub(re, rd).hi;
        };
        float t0 = eval_tms(z_aer, aod, z_cld, cod);
        tms_anc[pa] = t0;
        if (need_jac) {
            dtms_dza_anc[pa] = (eval_tms(z_aer+2e-3f, aod, z_cld, cod) - t0) / 2e-3f;
            dtms_da_anc[pa]  = (eval_tms(z_aer, aod*expf(2e-3f), z_cld, cod) - t0) / 2e-3f;
            dtms_dzc_anc[pa] = (eval_tms(z_aer, aod, z_cld+2e-3f, cod) - t0) / 2e-3f;
            dtms_dc_anc[pa]  = (eval_tms(z_aer, aod, z_cld, cod*expf(2e-3f)) - t0) / 2e-3f;
        }
    }
}

// Doubling for the <= 4 active cloud/aerosol layers + exact locked-nd derivatives w.r.t. ta and tc
template<int NG, int M_MODES, int N_ANC, bool DO_DELTAM>
__global__ void k_doubling_low_bilayer(
    int n_act, int N_hr, bool need_jac, float thresh_low,
    const int* __restrict__ act_list, const int* __restrict__ anc_wl, const int* __restrict__ bl_act,
    const float* __restrict__ state_x, const float* __restrict__ w_aer_arr, const float* __restrict__ w_cld_arr,
    const float* __restrict__ tau_gas_all, const float* __restrict__ tau_ray_all, const float* __restrict__ ray_beta2,
    const float* __restrict__ u_arr, const float* __restrict__ dmup, const float* __restrict__ dmum, const uint8_t* __restrict__ dmus,
    const float* __restrict__ pb, const float* __restrict__ mb,
    float* __restrict__ R_act_low, float* __restrict__ T_act_low,
    float* __restrict__ dR_da_low, float* __restrict__ dT_da_low,
    float* __restrict__ dR_dc_low, float* __restrict__ dT_dc_low)
{
    constexpr int N = NG + 2, N2 = N * N;
    int bid = blockIdx.x, a_idx = bid % MAX_BL_L, tmp = bid / MAX_BL_L, m = tmp % 3, idx = tmp / 3;
    if (idx >= n_act * N_ANC) return;
    int ai = idx / N_ANC, anc = idx % N_ANC, p = act_list[ai];
    int n_al = bl_act[p*5 + 0];
    if (a_idx >= n_al) return;
    int l = bl_act[p*5 + 1 + a_idx];
    int pa = p * N_ANC + anc, wl = anc_wl[pa];
    size_t goi = ((size_t)p * N_LAY + l) * N_hr + wl;
    float tg = tau_gas_all[goi], tr = tau_ray_all[goi];
    float wa = w_aer_arr[p*N_LAY+l], wc = w_cld_arr[p*N_LAY+l];
    const int aer_sp = get_px_species(p);
    float ta = expf(state_x[p*NX+1]) * wa, tc = expf(state_x[p*NX+7]) * wc;
    float ts, ss, af, cf;
    layer_dm_bilayer<M_MODES, DO_DELTAM>(tg, tr, ta, tc, AER_SSA_DEF, ts, ss, af, cf, aer_sp);

    __shared__ float R[N2], Tm[N2], R0[N2], T0[N2], E[N], D[N2], Q[N2], AB[N2], U[N2], Rn[N2], Tn[N2];
    __shared__ int base_nd;
    const float *pb_m = pb + (size_t)(p*M_MODES+m)*M_MODES*N, *mb_m = mb + (size_t)(p*M_MODES+m)*M_MODES*N;
    build_layer_rt<NG, M_MODES, DO_DELTAM>(m, ts, ss, af, ray_beta2[wl], thresh_low, u_arr+p*N, dmup+p*N2, dmum+p*N2, dmus+p*N2, pb_m, mb_m, R, Tm, E, D, Q, AB, U, Rn, Tn, -1, &base_nd, cf, aer_sp);
    size_t doff = ((size_t)(pa*3+m)*MAX_BL_L + a_idx)*N2 + threadIdx.x;
    if (threadIdx.x < N2) { R_act_low[doff]=R[threadIdx.x]; T_act_low[doff]=Tm[threadIdx.x]; R0[threadIdx.x]=R[threadIdx.x]; T0[threadIdx.x]=Tm[threadIdx.x]; }
    __syncthreads();
    if (need_jac) {
        if (wa > 0.0f) {
            float h = fmaxf(1e-4f, 2.5e-3f*ta), ts_p, ss_p, af_p, cf_p;
            layer_dm_bilayer<M_MODES, DO_DELTAM>(tg, tr, ta+h, tc, AER_SSA_DEF, ts_p, ss_p, af_p, cf_p, aer_sp);
            build_layer_rt<NG, M_MODES, DO_DELTAM>(m, ts_p, ss_p, af_p, ray_beta2[wl], thresh_low, u_arr+p*N, dmup+p*N2, dmum+p*N2, dmus+p*N2, pb_m, mb_m, R, Tm, E, D, Q, AB, U, Rn, Tn, base_nd, nullptr, cf_p, aer_sp);
            if (threadIdx.x < N2) { dR_da_low[doff]=(R[threadIdx.x]-R0[threadIdx.x])/h; dT_da_low[doff]=(Tm[threadIdx.x]-T0[threadIdx.x])/h; }
        } else if (threadIdx.x < N2) { dR_da_low[doff]=0.0f; dT_da_low[doff]=0.0f; }
        __syncthreads();
        if (wc > 0.0f) {
            float h = fmaxf(1e-3f, 2.5e-3f*tc), ts_p, ss_p, af_p, cf_p;
            layer_dm_bilayer<M_MODES, DO_DELTAM>(tg, tr, ta, tc+h, AER_SSA_DEF, ts_p, ss_p, af_p, cf_p, aer_sp);
            build_layer_rt<NG, M_MODES, DO_DELTAM>(m, ts_p, ss_p, af_p, ray_beta2[wl], thresh_low, u_arr+p*N, dmup+p*N2, dmum+p*N2, dmus+p*N2, pb_m, mb_m, R, Tm, E, D, Q, AB, U, Rn, Tn, base_nd, nullptr, cf_p, aer_sp);
            if (threadIdx.x < N2) { dR_dc_low[doff]=(R[threadIdx.x]-R0[threadIdx.x])/h; dT_dc_low[doff]=(Tm[threadIdx.x]-T0[threadIdx.x])/h; }
        } else if (threadIdx.x < N2) { dR_dc_low[doff]=0.0f; dT_dc_low[doff]=0.0f; }
    }
}

// Collapse pure-Rayleigh gap layers [lc1+1 .. la0-1] between cloud deck and elevated aerosol into 1 composite slab!
template<int NG, int M_MODES, int N_ANC, bool DO_DELTAM>
__global__ void k_build_mid_ray_bilayer(
    int n_act, int N_hr,
    const int* __restrict__ act_list, const int* __restrict__ anc_wl, const int* __restrict__ bl_bounds,
    const float* __restrict__ tau_gas_all, const float* __restrict__ tau_ray_all, const float* __restrict__ ray_beta2,
    const float* __restrict__ chapman_M, const float* __restrict__ u_arr,
    const float* __restrict__ dmup, const float* __restrict__ dmum, const uint8_t* __restrict__ dmus,
    const float* __restrict__ pb, const float* __restrict__ mb,
    float* __restrict__ Mid_comp, float* __restrict__ Mid_E)
{
    constexpr int N = NG + 2, N2 = N * N;
    int bid = blockIdx.x, m = bid % 3, idx = bid / 3;
    if (idx >= n_act * N_ANC) return;
    int ai = idx / N_ANC, anc = idx % N_ANC, p = act_list[ai];
    int lc1 = bl_bounds[p*4 + 1], la0 = bl_bounds[p*4 + 2];
    if (la0 <= lc1 + 1) return; // No Rayleigh gap between cloud and aerosol!

    const int tid = threadIdx.x, pa = p * N_ANC + anc, wl = anc_wl[pa];
    const float* u_px = u_arr + p*N;
    const float *pb_m = pb + (size_t)(p*M_MODES+m)*M_MODES*N, *mb_m = mb + (size_t)(p*M_MODES+m)*M_MODES*N;

    __shared__ float Rt[N2], Rb[N2], Td[N2], Tu[N2], Ea[N];
    __shared__ float LR[N2], LT[N2], EL[N], D[N2], Q[N2], AB[N2], U[N2], Rn[N2], Tn[N2];

    if (tid < N2) { Rt[tid]=0; Rb[tid]=0; Td[tid]=0; Tu[tid]=0; }
    if (tid < N)  Ea[tid] = 1.0f;
    __syncthreads();

    for (int l = la0 - 1; l > lc1; --l) {
        size_t goi = ((size_t)p * N_LAY + l) * N_hr + wl;
        float tg = tau_gas_all[goi], tr = tau_ray_all[goi], tt = tg + tr;
        float ss = (tt > 1e-30f) ? (tr / tt) : 0.0f;
        build_layer_rt<NG, M_MODES, DO_DELTAM>(m, tt, ss, 0.0f, ray_beta2[wl], 1e-3f, u_px, dmup+p*N2, dmum+p*N2, dmus+p*N2, pb_m, mb_m, LR, LT, EL, D, Q, AB, U, Rn, Tn);
        if (tid < N) EL[tid] = expf(-fminf(80.0f, tt * ((tid==NG+1) ? chapman_M[p*N_LAY+l] : (1.0f/u_px[tid]))));
        __syncthreads();
        // Top-down adding: layer l (bottom A = LR, LT) added BELOW stack (top B = Rt, Rb, Td, Tu, Ea)!
        add_ray_inhom<NG>(LR, LR, LT, LT, EL, Rt, Rb, Td, Tu, Ea, Rt, Rb, Td, Tu, Ea, D, Q, AB, U, Rn, Tn);
    }
    size_t oc = (size_t)(pa * 3 + m) * 4 * N2;
    size_t oe = (size_t)(pa * 3 + m) * N;
    if (tid < N2) {
        Mid_comp[oc + 0*N2 + tid] = Rt[tid];
        Mid_comp[oc + 1*N2 + tid] = Rb[tid];
        Mid_comp[oc + 2*N2 + tid] = Td[tid];
        Mid_comp[oc + 3*N2 + tid] = Tu[tid];
    }
    if (tid < N) Mid_E[oe + tid] = Ea[tid];
}

// EXACT <= 7-Slab Composite-Stack Bi-Layer SOS + Reciprocal-Column Adjoint (100% SMEM!)
// Stack: [Bot(0..lc0-1), Cld(lc0..lc1), Mid_Ray(lc1+1..la0-1), Aer(max(la0,lc1+1)..la1), Top(la1+1..36)]
template<int NG, int M_MODES, int N_ANC, bool DO_DELTAM>
__global__ void k_sos_low_bilayer_adjoint(
    int n_act, bool need_jac,
    const int* __restrict__ act_list, const int* __restrict__ bl_bounds, const int* __restrict__ bl_act,
    const float* __restrict__ state_x,
    const float* __restrict__ w_aer_arr, const float* __restrict__ dw_aer_arr,
    const float* __restrict__ w_cld_arr, const float* __restrict__ dw_cld_arr,
    const float* __restrict__ tau_anc, const float* __restrict__ alb_anc,
    const float* __restrict__ chapman_M, const float* __restrict__ u_arr,
    const float* __restrict__ Bot_comp, const float* __restrict__ Bot_E,
    const float* __restrict__ Mid_comp, const float* __restrict__ Mid_E,
    const float* __restrict__ Top_comp, const float* __restrict__ Top_E,
    const float* __restrict__ R_act_low, const float* __restrict__ T_act_low,
    const float* __restrict__ dR_da_low, const float* __restrict__ dT_da_low,
    const float* __restrict__ dR_dc_low, const float* __restrict__ dT_dc_low,
    df64* __restrict__ r_modes_out, float* __restrict__ dr_dalb_out,
    df64* __restrict__ dr_dza_modes_out, df64* __restrict__ dr_da_modes_out,
    df64* __restrict__ dr_dzc_modes_out, df64* __restrict__ dr_dc_modes_out)
{
    constexpr int N = NG + 2, N2 = N * N, MAX_SL = MAX_BL_L + 3; // <= 7 slabs
    const int tid = threadIdx.x, bid = blockIdx.x, m = bid % 3, idx = bid / 3;
    if (idx >= n_act * N_ANC) return;
    const int ai = idx / N_ANC, anc = idx % N_ANC, p = act_list[ai], pa = p * N_ANC + anc;
    const float* u_px = u_arr + p * N;

    const int lc0 = bl_bounds[p*4 + 0], lc1 = bl_bounds[p*4 + 1];
    const int la0 = bl_bounds[p*4 + 2], la1 = bl_bounds[p*4 + 3];
    const int nc  = lc1 - lc0 + 1;
    const int n_al = bl_act[p*5 + 0];
    const int na_only = n_al - nc;
    const int has_bot = (lc0 > 0) ? 1 : 0;
    const int has_mid = (la0 > lc1 + 1) ? 1 : 0;
    const int M_L = has_bot + nc + has_mid + na_only + 1; // <= 7
    const int mid_s = has_bot + nc;

    __shared__ float s_Bot[4][N2], s_Mid[4][N2], s_Top[4][N2], s_Ra[MAX_BL_L][N2], s_Ta[MAX_BL_L][N2];
    __shared__ float E_sl[MAX_SL][N], att_s[MAX_SL+1], att_v[MAX_SL+1];
    __shared__ float I_up_s[MAX_SL+1][N], I_dn_s[MAX_SL+1][N], S_up_s[MAX_SL+1][N], S_dn_s[MAX_SL+1][N];
    __shared__ float I_up_v[MAX_SL+1][N], I_dn_v[MAX_SL+1][N], S_up_v[MAX_SL+1][N], S_dn_v[MAX_SL+1][N];
    __shared__ float sh_n0, sh_nk;

    const size_t comp_base = (size_t)(pa*3 + m) * K_TROPO;
    const size_t act_base  = (size_t)(pa*3 + m) * MAX_BL_L * N2;

    if (has_bot) {
        size_t boff = (comp_base + lc0) * 4 * N2;
        for (int k = tid; k < 4*N2; k += blockDim.x) s_Bot[k/N2][k%N2] = Bot_comp[boff + k];
        if (tid < N) E_sl[0][tid] = Bot_E[(comp_base + lc0)*N + tid];
    }
    if (has_mid) {
        size_t moff = (size_t)(pa*3 + m) * 4 * N2;
        for (int k = tid; k < 4*N2; k += blockDim.x) s_Mid[k/N2][k%N2] = Mid_comp[moff + k];
        if (tid < N) E_sl[mid_s][tid] = Mid_E[(size_t)(pa*3 + m)*N + tid];
    }
    {
        size_t toff = (comp_base + la1) * 4 * N2;
        for (int k = tid; k < 4*N2; k += blockDim.x) s_Top[k/N2][k%N2] = Top_comp[toff + k];
        if (tid < N) E_sl[M_L - 1][tid] = Top_E[(comp_base + la1)*N + tid];
    }
    for (int a = 0; a < n_al; ++a) {
        size_t aoff = act_base + (size_t)a * N2;
        for (int k = tid; k < N2; k += blockDim.x) { s_Ra[a][k] = R_act_low[aoff + k]; s_Ta[a][k] = T_act_low[aoff + k]; }
        int s = has_bot + a + ((a >= nc && has_mid) ? 1 : 0);
        if (tid < N) {
            int l = bl_act[p*5 + 1 + a];
            float t = tau_anc[(size_t)pa*N_LAY + l];
            E_sl[s][tid] = expf(-fminf(80.0f, t * ((tid==NG+1) ? chapman_M[p*N_LAY+l] : (1.0f/u_px[tid]))));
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

    auto slab_to_a = [&](int s) -> int {
        int r = s - has_bot;
        return (has_mid && s > mid_s) ? (r - 1) : r;
    };
    auto get_Rt = [&](int s) -> const float* {
        if (has_bot && s == 0)       return s_Bot[0];
        if (has_mid && s == mid_s)   return s_Mid[0];
        if (s == M_L - 1)            return s_Top[0];
        return s_Ra[slab_to_a(s)];
    };
    auto get_Rb = [&](int s) -> const float* {
        if (has_bot && s == 0)       return s_Bot[1];
        if (has_mid && s == mid_s)   return s_Mid[1];
        if (s == M_L - 1)            return s_Top[1];
        return s_Ra[slab_to_a(s)];
    };
    auto get_Td = [&](int s) -> const float* {
        if (has_bot && s == 0)       return s_Bot[2];
        if (has_mid && s == mid_s)   return s_Mid[2];
        if (s == M_L - 1)            return s_Top[2];
        return s_Ta[slab_to_a(s)];
    };
    auto get_Tu = [&](int s) -> const float* {
        if (has_bot && s == 0)       return s_Bot[3];
        if (has_mid && s == mid_s)   return s_Mid[3];
        if (s == M_L - 1)            return s_Top[3];
        return s_Ta[slab_to_a(s)];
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
        for (int iter = 0; iter < 40; ++iter) {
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
        }
        const int aer_sp = get_px_species(p);
        float aod = expf(state_x[p*NX+1]), cod = expf(state_x[p*NX+7]);
        float dts_da = DO_DELTAM ? (1.0f - AER_SSA_DEF * get_aer_chi(M_MODES, aer_sp)) : 1.0f;
        float dts_dc = DO_DELTAM ? (1.0f - CLD_SSA     * c_cld_chi[M_MODES]) : 1.0f;
        df64 dr_dza(0,0), dr_da(0,0), dr_dzc(0,0), dr_dc(0,0);
        for (int a = 0; a < n_al; ++a) {
            int l = bl_act[p*5 + 1 + a];
            int s = has_bot + a + ((a >= nc && has_mid) ? 1 : 0);
            float wa = w_aer_arr[p*N_LAY+l], wc = w_cld_arr[p*N_LAY+l];
            float Ds[N], Us[N], Dv[N], Uv[N];
            for (int i=0;i<NG;++i) { Ds[i]=S_dn_s[s+1][i]; Us[i]=S_up_s[s][i]; Dv[i]=S_dn_v[s+1][i]; Uv[i]=S_up_v[s][i]; }
            Ds[NG]=0; Ds[NG+1]=att_s[s+1]; Us[NG]=0; Us[NG+1]=0; Dv[NG]=att_v[s+1]; Dv[NG+1]=0; Uv[NG]=0; Uv[NG+1]=0;
            float att_d = 0.0f;
            for (int i=0;i<NG;++i) att_d -= (1.0f/u_px[i])*E_sl[s][i]*(S_up_s[s][i]*S_dn_v[s+1][i]+S_dn_s[s+1][i]*S_up_v[s][i]);
            att_d -= (1.0f/u_px[NG])*E_sl[s][NG]*S_up_s[s][NG]*att_v[s+1];
            att_d -= chapman_M[p*N_LAY+l]*E_sl[s][NG+1]*att_s[s+1]*S_up_v[s][NG+1];
            if (wa > 0.0f) {
                const float *dRl = dR_da_low+act_base+(size_t)a*N2, *dTl = dT_da_low+act_base+(size_t)a*N2;
                df64 dR_dt(0,0);
                for (int i=0;i<N;++i) { float dvi=Dv[i],uvi=Uv[i]; if (dvi==0&&uvi==0) continue;
                    for (int j=0;j<N;++j) { float dsj=Ds[j],usj=Us[j]; if (dsj==0&&usj==0) continue;
                        dR_dt=df_add_f(dR_dt, dvi*(dRl[i*N+j]*dsj+dTl[i*N+j]*usj)+uvi*(dRl[i*N+j]*usj+dTl[i*N+j]*dsj)); } }
                dR_dt = df_add_f(dR_dt, att_d * dts_da);
                dr_da  = df_fma(dR_dt, df64(aod * wa), dr_da);
                dr_dza = df_fma(dR_dt, df64(aod * dw_aer_arr[p*N_LAY+l]), dr_dza);
            }
            if (wc > 0.0f) {
                const float *dRl = dR_dc_low+act_base+(size_t)a*N2, *dTl = dT_dc_low+act_base+(size_t)a*N2;
                df64 dR_dt(0,0);
                for (int i=0;i<N;++i) { float dvi=Dv[i],uvi=Uv[i]; if (dvi==0&&uvi==0) continue;
                    for (int j=0;j<N;++j) { float dsj=Ds[j],usj=Us[j]; if (dsj==0&&usj==0) continue;
                        dR_dt=df_add_f(dR_dt, dvi*(dRl[i*N+j]*dsj+dTl[i*N+j]*usj)+uvi*(dRl[i*N+j]*usj+dTl[i*N+j]*dsj)); } }
                dR_dt = df_add_f(dR_dt, att_d * dts_dc);
                dr_dc  = df_fma(dR_dt, df64(cod * wc), dr_dc);
                dr_dzc = df_fma(dR_dt, df64(cod * dw_cld_arr[p*N_LAY+l]), dr_dzc);
            }
        }
        dr_dza_modes_out[pa*M_MODES+m]=dr_dza; dr_da_modes_out[pa*M_MODES+m]=dr_da;
        dr_dzc_modes_out[pa*M_MODES+m]=dr_dzc; dr_dc_modes_out[pa*M_MODES+m]=dr_dc;
    }
}

// High-Fourier-Mode (m >= 3) Bi-Layer SOS + Adjoint (Rayleigh phase is identically 0 for m >= 3!)
template<int NG, int M_MODES, int M_SUM, int M_JAC, int N_ANC, bool DO_DELTAM>
__global__ void k_rt_high_bilayer_adjoint(
    int n_act, int N_hr, bool need_jac, float thresh_high,
    const int* __restrict__ act_list, const int* __restrict__ anc_wl,
    const int* __restrict__ bl_bounds, const int* __restrict__ bl_act,
    const float* __restrict__ state_x,
    const float* __restrict__ w_aer_arr, const float* __restrict__ dw_aer_arr,
    const float* __restrict__ w_cld_arr, const float* __restrict__ dw_cld_arr,
    const float* __restrict__ tau_anc, const float* __restrict__ ssa_anc,
    const float* __restrict__ af_anc, const float* __restrict__ cf_anc,
    const float* __restrict__ tau_gas_all, const float* __restrict__ tau_ray_all, const float* __restrict__ ray_beta2,
    const float* __restrict__ chapman_M, const float* __restrict__ u_arr,
    const float* __restrict__ dmup, const float* __restrict__ dmum, const uint8_t* __restrict__ dmus,
    const float* __restrict__ pb, const float* __restrict__ mb,
    df64* __restrict__ r_modes_out,
    df64* __restrict__ dr_dza_modes_out, df64* __restrict__ dr_da_modes_out,
    df64* __restrict__ dr_dzc_modes_out, df64* __restrict__ dr_dc_modes_out)
{
    constexpr int N = NG + 2, N2 = N * N, N_HIGH = M_SUM - 3, MAX_HI = MAX_BL_L + 1; // <= 5 slabs
    const int tid = threadIdx.x, bid = blockIdx.x, m = 3 + (bid % N_HIGH), idx = bid / N_HIGH;
    if (idx >= n_act * N_ANC) return;
    const bool do_jac = need_jac && (m < M_JAC);
    const int ai = idx / N_ANC, anc = idx % N_ANC, p = act_list[ai], pa = p * N_ANC + anc, wl = anc_wl[pa];
    const float* u_px = u_arr + p * N;

    const int lc0 = bl_bounds[p*4 + 0], lc1 = bl_bounds[p*4 + 1];
    const int la0 = bl_bounds[p*4 + 2], la1 = bl_bounds[p*4 + 3];
    const int nc = lc1 - lc0 + 1, n_al = bl_act[p*5 + 0];
    const int has_mid = (la0 > lc1 + 1) ? 1 : 0;
    const int M_HI = n_al + has_mid;

    __shared__ float R_act[MAX_BL_L][N2], T_act[MAX_BL_L][N2];
    __shared__ float R[N2], Tm[N2], E[N], D[N2], Q[N2], AB[N2], U[N2], Rn[N2], Tn[N2];
    __shared__ float I_up_s[MAX_HI+1][N], I_dn_s[MAX_HI+1][N], S_up_s[MAX_HI+1][N], S_dn_s[MAX_HI+1][N];
    __shared__ float I_up_v[MAX_HI+1][N], I_dn_v[MAX_HI+1][N], S_up_v[MAX_HI+1][N], S_dn_v[MAX_HI+1][N];
    __shared__ float E_sl[MAX_HI][N], att_s[MAX_HI+1], att_v[MAX_HI+1], sh_n0, sh_nk;
    __shared__ int act_nd[MAX_BL_L];

    const int aer_sp = get_px_species(p);
    const float *pb_m = pb+(size_t)(p*M_MODES+m)*M_MODES*N, *mb_m = mb+(size_t)(p*M_MODES+m)*M_MODES*N, rb2 = ray_beta2[wl];
    for (int a = 0; a < n_al; ++a) {
        int l = bl_act[p*5 + 1 + a];
        int s = a + ((a >= nc && has_mid) ? 1 : 0);
        size_t oi = (size_t)pa*N_LAY + l;
        build_layer_rt<NG, M_MODES, DO_DELTAM>(m, tau_anc[oi], ssa_anc[oi], af_anc[oi], rb2, thresh_high,
            u_px, dmup+p*N2, dmum+p*N2, dmus+p*N2, pb_m, mb_m, R, Tm, E, D, Q, AB, U, Rn, Tn, -1, &act_nd[a], cf_anc[oi], aer_sp);
        if (tid < N2) { R_act[a][tid]=R[tid]; T_act[a][tid]=Tm[tid]; }
        if (tid < N) E_sl[s][tid]=expf(-fminf(80.0f, tau_anc[oi]*((tid==NG+1)?chapman_M[p*N_LAY+l]:(1.0f/u_px[tid]))));
        __syncthreads();
    }
    if (has_mid && tid < N) {
        float tm = 0.0f;
        for (int l = lc1 + 1; l < la0; ++l) {
            float t = tau_anc[(size_t)pa*N_LAY + l];
            tm += t * ((tid == NG+1) ? chapman_M[p*N_LAY+l] : (1.0f/u_px[tid]));
        }
        E_sl[nc][tid] = expf(-fminf(80.0f, tm));
    }
    __syncthreads();

    if (tid == 0) {
        float tv=0, ts=0;
        for (int l=la1+1; l<N_LAY; ++l) { float t=tau_anc[(size_t)pa*N_LAY+l]; tv+=t/u_px[NG]; ts+=t*chapman_M[p*N_LAY+l]; }
        att_v[M_HI]=expf(-fminf(80.0f,tv)); att_s[M_HI]=expf(-fminf(80.0f,ts));
        for (int s=M_HI-1; s>=0; --s) { att_v[s]=att_v[s+1]*E_sl[s][NG]; att_s[s]=att_s[s+1]*E_sl[s][NG+1]; }
    }
    __syncthreads();

    for (int k=tid;k<(M_HI+1)*N;k+=blockDim.x) { int lev=k/N,i=k%N; I_up_s[lev][i]=0; I_dn_s[lev][i]=0; I_up_v[lev][i]=0; I_dn_v[lev][i]=0; }
    __syncthreads();
    for (int k=tid;k<M_HI*N;k+=blockDim.x) {
        int s=k/N, i=k%N;
        if (has_mid && s == nc) { I_up_s[s+1][i]=0; I_dn_s[s][i]=0; if (do_jac) { I_up_v[s+1][i]=0; I_dn_v[s][i]=0; } }
        else {
            int a = (has_mid && s > nc) ? (s - 1) : s;
            I_up_s[s+1][i]=R_act[a][i*N+(NG+1)]*att_s[s+1]; I_dn_s[s][i]=T_act[a][i*N+(NG+1)]*att_s[s+1];
            if (do_jac) { I_up_v[s+1][i]=R_act[a][i*N+NG]*att_v[s+1]; I_dn_v[s][i]=T_act[a][i*N+NG]*att_v[s+1]; }
        }
    }
    __syncthreads();
    if (tid < N) {
        for (int s=0;s<M_HI;++s)     { I_up_s[s+1][tid]+=E_sl[s][tid]*I_up_s[s][tid]; if (do_jac) I_up_v[s+1][tid]+=E_sl[s][tid]*I_up_v[s][tid]; }
        for (int s=M_HI-1;s>=0;--s)  { I_dn_s[s][tid]+=E_sl[s][tid]*I_dn_s[s+1][tid]; if (do_jac) I_dn_v[s][tid]+=E_sl[s][tid]*I_dn_v[s+1][tid]; }
    }
    __syncthreads();
    for (int k=tid;k<(M_HI+1)*N;k+=blockDim.x) { int lev=k/N,i=k%N; S_up_s[lev][i]=I_up_s[lev][i]; S_dn_s[lev][i]=I_dn_s[lev][i]; if (do_jac) { S_up_v[lev][i]=I_up_v[lev][i]; S_dn_v[lev][i]=I_dn_v[lev][i]; } }
    __syncthreads();

    df64 r_acc(0,0);
    if (tid == 0) {
        r_acc = df64(I_up_s[M_HI][NG]*att_v[M_HI], 0.0f);
        float n0=0; for (int s=0;s<=M_HI;++s) for (int i=0;i<NG;++i) n0+=I_up_s[s][i]*I_up_s[s][i]+I_dn_s[s][i]*I_dn_s[s][i];
        sh_n0 = sqrtf(n0);
    }
    __syncthreads();
    if (sh_n0 > 1e-30f) {
        for (int it = 0; it < 25; ++it) {
            float us[2], ds[2], uv[2], dv[2]; int cnt=0;
            for (int k=tid;k<M_HI*N;k+=blockDim.x) {
                int s=k/N, i=k%N; float u1=0,d1=0,u2=0,d2=0;
                if (!(has_mid && s == nc)) {
                    int a = (has_mid && s > nc) ? (s - 1) : s;
                    #pragma unroll
                    for (int j=0;j<NG;++j) {
                        float rj=R_act[a][i*N+j], tj=T_act[a][i*N+j];
                        u1=fmaf(rj,I_dn_s[s+1][j],fmaf(tj,I_up_s[s][j],u1)); d1=fmaf(tj,I_dn_s[s+1][j],fmaf(rj,I_up_s[s][j],d1));
                        if (do_jac) { u2=fmaf(rj,I_dn_v[s+1][j],fmaf(tj,I_up_v[s][j],u2)); d2=fmaf(tj,I_dn_v[s+1][j],fmaf(rj,I_up_v[s][j],d2)); }
                    }
                }
                us[cnt]=u1; ds[cnt]=d1; uv[cnt]=u2; dv[cnt]=d2; ++cnt;
            }
            __syncthreads();
            if (tid < N) { I_up_s[0][tid]=0; I_dn_s[M_HI][tid]=0; if (do_jac) { I_up_v[0][tid]=0; I_dn_v[M_HI][tid]=0; } }
            cnt=0;
            for (int k=tid;k<M_HI*N;k+=blockDim.x) { int s=k/N,i=k%N; I_up_s[s+1][i]=us[cnt]; I_dn_s[s][i]=ds[cnt]; if (do_jac) { I_up_v[s+1][i]=uv[cnt]; I_dn_v[s][i]=dv[cnt]; } ++cnt; }
            __syncthreads();
            if (tid < N) {
                for (int s=0;s<M_HI;++s)    { I_up_s[s+1][tid]+=E_sl[s][tid]*I_up_s[s][tid]; if (do_jac) I_up_v[s+1][tid]+=E_sl[s][tid]*I_up_v[s][tid]; }
                for (int s=M_HI-1;s>=0;--s) { I_dn_s[s][tid]+=E_sl[s][tid]*I_dn_s[s+1][tid]; if (do_jac) I_dn_v[s][tid]+=E_sl[s][tid]*I_dn_v[s+1][tid]; }
            }
            __syncthreads();
            for (int k=tid;k<(M_HI+1)*N;k+=blockDim.x) { int lev=k/N,i=k%N; S_up_s[lev][i]+=I_up_s[lev][i]; S_dn_s[lev][i]+=I_dn_s[lev][i]; if (do_jac) { S_up_v[lev][i]+=I_up_v[lev][i]; S_dn_v[lev][i]+=I_dn_v[lev][i]; } }
            if (tid == 0) {
                r_acc = df_add_f(r_acc, I_up_s[M_HI][NG]*att_v[M_HI]);
                float nk=0; for (int s=0;s<=M_HI;++s) for (int i=0;i<NG;++i) nk+=I_up_s[s][i]*I_up_s[s][i]+I_dn_s[s][i]*I_dn_s[s][i];
                sh_nk = sqrtf(nk);
            }
            __syncthreads();
            if (sh_nk <= 1e-5f * sh_n0) break;
        }
    }

    if (tid == 0) r_modes_out[pa*M_MODES + m] = r_acc;
    if (!do_jac) {
        if (tid == 0 && need_jac) {
            dr_dza_modes_out[pa*M_MODES+m]=df64(0,0); dr_da_modes_out[pa*M_MODES+m]=df64(0,0);
            dr_dzc_modes_out[pa*M_MODES+m]=df64(0,0); dr_dc_modes_out[pa*M_MODES+m]=df64(0,0);
        }
        return;
    }

    float aod = expf(state_x[p*NX+1]), cod = expf(state_x[p*NX+7]);
    float dts_da = DO_DELTAM ? (1.0f - AER_SSA_DEF * get_aer_chi(M_MODES, aer_sp)) : 1.0f;
    float dts_dc = DO_DELTAM ? (1.0f - CLD_SSA     * c_cld_chi[M_MODES]) : 1.0f;
    df64 dr_dza(0,0), dr_da(0,0), dr_dzc(0,0), dr_dc(0,0);
    for (int a = 0; a < n_al; ++a) {
        int l = bl_act[p*5 + 1 + a];
        int s = a + ((a >= nc && has_mid) ? 1 : 0);
        size_t goi = ((size_t)p * N_LAY + l) * N_hr + wl;
        float tg=tau_gas_all[goi], tr=tau_ray_all[goi];
        float wa=w_aer_arr[p*N_LAY+l], wc=w_cld_arr[p*N_LAY+l];
        float ta=aod*wa, tc=cod*wc;
        float r0_sav = (tid < N2) ? R_act[a][tid] : 0.0f;
        float t0_sav = (tid < N2) ? T_act[a][tid] : 0.0f;

        if (wa > 0.0f) {
            float h = fmaxf(1e-4f, 2.5e-3f*ta), ts_p, ss_p, af_p, cf_p;
            layer_dm_bilayer<M_MODES, DO_DELTAM>(tg, tr, ta+h, tc, AER_SSA_DEF, ts_p, ss_p, af_p, cf_p, aer_sp);
            build_layer_rt<NG, M_MODES, DO_DELTAM>(m, ts_p, ss_p, af_p, rb2, thresh_high, u_px, dmup+p*N2, dmum+p*N2, dmus+p*N2, pb_m, mb_m, R, Tm, E, D, Q, AB, U, Rn, Tn, act_nd[a], nullptr, cf_p, aer_sp);
            if (tid < N2) { R_act[a][tid]=(R[tid]-r0_sav)/h; T_act[a][tid]=(Tm[tid]-t0_sav)/h; }
            __syncthreads();
            if (tid == 0) {
                float Ds[N], Us[N], Dv[N], Uv[N];
                for (int i=0;i<NG;++i) { Ds[i]=S_dn_s[s+1][i]; Us[i]=S_up_s[s][i]; Dv[i]=S_dn_v[s+1][i]; Uv[i]=S_up_v[s][i]; }
                Ds[NG]=0; Ds[NG+1]=att_s[s+1]; Us[NG]=0; Us[NG+1]=0; Dv[NG]=att_v[s+1]; Dv[NG+1]=0; Uv[NG]=0; Uv[NG+1]=0;
                df64 dR_dt(0,0);
                for (int i=0;i<N;++i) { float dvi=Dv[i],uvi=Uv[i]; if (dvi==0&&uvi==0) continue;
                    for (int j=0;j<N;++j) { float dsj=Ds[j],usj=Us[j]; if (dsj==0&&usj==0) continue;
                        dR_dt=df_add_f(dR_dt, dvi*(R_act[a][i*N+j]*dsj+T_act[a][i*N+j]*usj)+uvi*(R_act[a][i*N+j]*usj+T_act[a][i*N+j]*dsj)); } }
                float att_d=0;
                for (int i=0;i<NG;++i) att_d -= (1.0f/u_px[i])*E_sl[s][i]*(S_up_s[s][i]*S_dn_v[s+1][i]+S_dn_s[s+1][i]*S_up_v[s][i]);
                att_d -= (1.0f/u_px[NG])*E_sl[s][NG]*S_up_s[s][NG]*att_v[s+1];
                att_d -= chapman_M[p*N_LAY+l]*E_sl[s][NG+1]*att_s[s+1]*S_up_v[s][NG+1];
                dR_dt = df_add_f(dR_dt, att_d*dts_da);
                dr_da  = df_fma(dR_dt, df64(ta), dr_da);
                dr_dza = df_fma(dR_dt, df64(aod*dw_aer_arr[p*N_LAY+l]), dr_dza);
            }
            __syncthreads();
        }
        if (wc > 0.0f) {
            float h = fmaxf(1e-3f, 2.5e-3f*tc), ts_p, ss_p, af_p, cf_p;
            layer_dm_bilayer<M_MODES, DO_DELTAM>(tg, tr, ta, tc+h, AER_SSA_DEF, ts_p, ss_p, af_p, cf_p, aer_sp);
            build_layer_rt<NG, M_MODES, DO_DELTAM>(m, ts_p, ss_p, af_p, rb2, thresh_high, u_px, dmup+p*N2, dmum+p*N2, dmus+p*N2, pb_m, mb_m, R, Tm, E, D, Q, AB, U, Rn, Tn, act_nd[a], nullptr, cf_p, aer_sp);
            if (tid < N2) { R_act[a][tid]=(R[tid]-r0_sav)/h; T_act[a][tid]=(Tm[tid]-t0_sav)/h; }
            __syncthreads();
            if (tid == 0) {
                float Ds[N], Us[N], Dv[N], Uv[N];
                for (int i=0;i<NG;++i) { Ds[i]=S_dn_s[s+1][i]; Us[i]=S_up_s[s][i]; Dv[i]=S_dn_v[s+1][i]; Uv[i]=S_up_v[s][i]; }
                Ds[NG]=0; Ds[NG+1]=att_s[s+1]; Us[NG]=0; Us[NG+1]=0; Dv[NG]=att_v[s+1]; Dv[NG+1]=0; Uv[NG]=0; Uv[NG+1]=0;
                df64 dR_dt(0,0);
                for (int i=0;i<N;++i) { float dvi=Dv[i],uvi=Uv[i]; if (dvi==0&&uvi==0) continue;
                    for (int j=0;j<N;++j) { float dsj=Ds[j],usj=Us[j]; if (dsj==0&&usj==0) continue;
                        dR_dt=df_add_f(dR_dt, dvi*(R_act[a][i*N+j]*dsj+T_act[a][i*N+j]*usj)+uvi*(R_act[a][i*N+j]*usj+T_act[a][i*N+j]*dsj)); } }
                float att_d=0;
                for (int i=0;i<NG;++i) att_d -= (1.0f/u_px[i])*E_sl[s][i]*(S_up_s[s][i]*S_dn_v[s+1][i]+S_dn_s[s+1][i]*S_up_v[s][i]);
                att_d -= (1.0f/u_px[NG])*E_sl[s][NG]*S_up_s[s][NG]*att_v[s+1];
                att_d -= chapman_M[p*N_LAY+l]*E_sl[s][NG+1]*att_s[s+1]*S_up_v[s][NG+1];
                dR_dt = df_add_f(dR_dt, att_d*dts_dc);
                dr_dc  = df_fma(dR_dt, df64(tc), dr_dc);
                dr_dzc = df_fma(dR_dt, df64(cod*dw_cld_arr[p*N_LAY+l]), dr_dzc);
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        dr_dza_modes_out[pa*M_MODES+m]=dr_dza; dr_da_modes_out[pa*M_MODES+m]=dr_da;
        dr_dzc_modes_out[pa*M_MODES+m]=dr_dzc; dr_dc_modes_out[pa*M_MODES+m]=dr_dc;
    }
}

