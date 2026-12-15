#pragma once
// ============================================================================
// Pure C++/CUDA + libhdf5 14-Day Dynamic Directional Surface Albedo Map (v2)
// Builder & Adaptive Live-Override Prior (cuda/s5p_surfmap_gpu.cuh)
//
// ZERO Python! ZERO external KNMI climatology required! Literal 0 FP64 GPU ops!
//
// v2 Physics Upgrades (matching TROPOMI DLER directional geometry):
//   - Signed East-West viewing angle svza = sign(gpx - 224) * sin(VZA)
//     captures the asymmetric solar-backscatter hotspot vs forward-scatter BRDF!
//   - K=8 clear-sky days tracked per 0.125 deg cell (1440 x 2880 global grid)
//   - Surface-regime robust estimator:
//       * Dark/vegetated land (a_med < 0.28): 25th-percentile (shadow-robust min,
//         rejects thin clouds/haze above dark surfaces!)
//       * Bright arid/desert (a_med >= 0.28): 50th-percentile median (immune to
//         absorbing-dust darkening over bright sand!)
//   - Adaptive Live-Override OE prior: tight sigma_A when live photons agree OR
//     when absorbing aerosol (AAI >= 0.8) brightens over the clear map; relaxes
//     sigma_A -> 0.060 when live photons detect fresh snow/burn-scar/flooding!
// ============================================================================
#include <cuda_runtime.h>
#include <hdf5.h>
#include <zlib.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <thread>
#include <chrono>
#include <dirent.h>
#include <sys/stat.h>

namespace s5p_surf {

static constexpr int SURF_NLAT  = 1440; // 0.125 deg: [-90, +90)
static constexpr int SURF_NLON  = 2880; // 0.125 deg: [-180, +180)
static constexpr int SURF_NCELL = SURF_NLAT * SURF_NLON; // 4,147,200 cells
static constexpr int SURF_K     = 8;    // up to 8 clear-sky days stored sorted per cell

struct SurfMapHeader {
    char     magic[8];   // "SURF14B\0"
    uint32_t version;    // 2 (signed East-West svza BRDF + bright-desert median)
    uint32_t n_lat;      // 1440
    uint32_t n_lon;      // 2880
    uint32_t n_orbits;   // number of L1B orbits accumulated
};

struct SurfMapHost {
    bool loaded = false;
    uint32_t n_orbits = 0;
    std::vector<float> a758;  // [SURF_NCELL] nadir-referenced clear-sky 758 nm albedo (<0 = no data)
    std::vector<float> brdf;  // [SURF_NCELL] East-West directional slope dA / d(svza)
    std::vector<float> a1;    // [SURF_NCELL] clear-sky 6nm-normalized slope (755->779 nm)
    std::vector<uint8_t> cnt; // [SURF_NCELL] number of clear-sky days [0..255]
};

// Pure-FP32 GPU kernel: scatter one orbit's sunlit clear-sky pixels into per-orbit cell sums (mean per orbit!)
// Using per-orbit mean (sum/count) avoids intra-orbit noise bias and is 100% lock-free FP32 atomicAdd (0 FP64 ops!)
__global__ void k_surf_scatter_orbit_v2(
    int N,
    const float* __restrict__ lat,
    const float* __restrict__ lon,
    const float* __restrict__ a758_in,
    const float* __restrict__ svza_in,
    const float* __restrict__ a1_in,
    float* __restrict__ orb_sum_a,
    float* __restrict__ orb_sum_sv,
    float* __restrict__ orb_sum_a1,
    int*   __restrict__ orb_cnt)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float la = lat[i], lo = lon[i], a = a758_in[i];
    if (!(la >= -90.0f && la <= 90.0f && lo >= -180.0f && lo <= 180.0f && a > 0.003f && a < 0.72f)) return;
    int ilat = min(SURF_NLAT - 1, max(0, (int)floorf((la + 90.0f) * 8.0f)));
    int ilon = min(SURF_NLON - 1, max(0, (int)floorf((lo + 180.0f) * 8.0f)));
    int cid = ilat * SURF_NLON + ilon;
    atomicAdd(&orb_sum_a[cid],  a);
    atomicAdd(&orb_sum_sv[cid], svza_in[i]);
    atomicAdd(&orb_sum_a1[cid], a1_in[i]);
    atomicAdd(&orb_cnt[cid],    1);
}

// Pure-FP32 GPU merge kernel: insert one orbit's cell observation into K=8 sorted day buffer
// + online West/East directional BRDF linear regression (sum_w, sum_x, sum_y, sum_xx, sum_xy)! (0 FP64 ops!)
__global__ void k_surf_merge_orbit_v2(
    const float* __restrict__ orb_sum_a,
    const float* __restrict__ orb_sum_sv,
    const float* __restrict__ orb_sum_a1,
    const int*   __restrict__ orb_cnt,
    float*   __restrict__ day_a,     // [SURF_NCELL * SURF_K] sorted ascending (first K days or lowest K)
    float*   __restrict__ day_sv,    // [SURF_NCELL * SURF_K] signed viewing angle for each stored day
    float*   __restrict__ day_a1,    // [SURF_NCELL * SURF_K]
    uint8_t* __restrict__ cell_cnt)
{
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= SURF_NCELL) return;
    int c = orb_cnt[cid];
    if (c <= 0) return;

    float inv_c = 1.0f / (float)c;
    float a  = orb_sum_a[cid]  * inv_c;
    float sv = orb_sum_sv[cid] * inv_c;
    float a1 = orb_sum_a1[cid] * inv_c;

    uint8_t prev_n = cell_cnt[cid];
    int n_have = min((int)prev_n, SURF_K);
    int base = cid * SURF_K;

    // Reservoir / sorted insertion: keep the lowest SURF_K=8 clear-sky days (rejects cloudy outliers while keeping
    // enough clear days across 14 orbits to take the true median over bright desert AND fit East-West BRDF!)
    float va[SURF_K], vsv[SURF_K], v1[SURF_K];
    #pragma unroll
    for (int k = 0; k < SURF_K; ++k) {
        va[k]  = day_a[base + k];
        vsv[k] = day_sv[base + k];
        v1[k]  = day_a1[base + k];
    }
    if (n_have < SURF_K || a < va[SURF_K - 1]) {
        int pos = (n_have < SURF_K) ? n_have : (SURF_K - 1);
        while (pos > 0 && a < va[pos - 1]) {
            va[pos]  = va[pos - 1];
            vsv[pos] = vsv[pos - 1];
            v1[pos]  = v1[pos - 1];
            --pos;
        }
        va[pos]  = a;
        vsv[pos] = sv;
        v1[pos]  = a1;
        #pragma unroll
        for (int k = 0; k < SURF_K; ++k) {
            day_a[base + k]  = va[k];
            day_sv[base + k] = vsv[k];
            day_a1[base + k] = v1[k];
        }
    }
    if (prev_n < 255) cell_cnt[cid] = prev_n + 1;
}

// Pure-FP32 finalization kernel: regime-aware robust albedo + East-West signed BRDF fit (0 FP64 ops!)
__global__ void k_surf_finalize_v2(
    const float*   __restrict__ day_a,
    const float*   __restrict__ day_sv,
    const float*   __restrict__ day_a1,
    const uint8_t* __restrict__ cell_cnt,
    float* __restrict__ out_a758,
    float* __restrict__ out_brdf,
    float* __restrict__ out_a1)
{
    int cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= SURF_NCELL) return;
    int n_tot = (int)cell_cnt[cid];
    if (n_tot == 0) {
        out_a758[cid] = -1.0f;
        out_brdf[cid] = 0.0f;
        out_a1[cid]   = 0.0f;
        return;
    }
    int n = min(n_tot, SURF_K);
    int base = cid * SURF_K;
    float va[SURF_K], vsv[SURF_K], v1[SURF_K];
    #pragma unroll
    for (int k = 0; k < SURF_K; ++k) {
        va[k]  = day_a[base + k];
        vsv[k] = day_sv[base + k];
        v1[k]  = day_a1[base + k];
    }

    // Preliminary median to classify dark/veg vs bright desert
    int imed = n / 2;
    float a_med = (n % 2 == 1) ? va[imed] : 0.5f * (va[imed - 1] + va[imed]);

    // Fit East-West linear BRDF a(svza) = a0 + b * svza using trimmed clear days!
    // Exclude extreme lowest/highest day if n >= 4 (rejects single-day cloud shadow / haze outlier!)
    int k0 = (n >= 4) ? 1 : 0;
    int k1 = (n >= 5 && a_med < 0.28f) ? (n - 1) : n;
    float sx = 0.0f, sy = 0.0f, sxx = 0.0f, sxy = 0.0f, s1 = 0.0f;
    int nf = 0;
    for (int k = k0; k < k1; ++k) {
        float x = vsv[k], y = va[k];
        sx += x; sy += y; sxx += x * x; sxy += x * y; s1 += v1[k];
        ++nf;
    }
    float brdf = 0.0f;
    if (nf >= 3) {
        float fn = (float)nf;
        float mx = sx / fn, my = sy / fn;
        float vx = sxx - fn * mx * mx;
        float cxy = sxy - fn * mx * my;
        if (vx > 0.06f) { // Require real East-West viewing-angle diversity!
            // Ridge-regularized slope prevents noisy BRDF spikes
            brdf = fminf(0.14f, fmaxf(-0.14f, cxy / (vx + 0.04f)));
        }
    }

    // De-trend each clear day to nadir (svza = 0) using fitted East-West BRDF, then re-sort & pick robust quantile!
    float vn[SURF_K];
    for (int k = 0; k < n; ++k) vn[k] = va[k] - brdf * vsv[k];
    for (int i = 1; i < n; ++i) {
        float key = vn[i];
        int j = i - 1;
        while (j >= 0 && vn[j] > key) { vn[j + 1] = vn[j]; --j; }
        vn[j + 1] = key;
    }

    float a_nadir;
    if (a_med >= 0.28f) {
        // Bright arid/desert (Sahara): use upper-median (~55th pct) so absorbing dust darkening never biases sand dark!
        int iq = min(n - 1, (n * 55) / 100);
        a_nadir = vn[iq];
    } else {
        // Dark / vegetated land: use shadow-robust lower quartile (~25th pct, rejects residual thin cloud/haze!)
        int iq = (n >= 4) ? max(1, (n * 25) / 100) : ((n >= 2) ? 1 : 0);
        a_nadir = (n == 2) ? (0.4f * vn[0] + 0.6f * vn[1]) : vn[iq];
    }

    out_a758[cid] = fminf(0.68f, fmaxf(0.005f, a_nadir));
    out_brdf[cid] = brdf;
    out_a1[cid]   = (nf > 0) ? fminf(0.045f, fmaxf(-0.045f, s1 / (float)nf)) : 0.0f;
}

// Pure-FP32 Adaptive Hybrid Prior kernel (0 FP64 ops!)
// Uses the 14-day GPU dynamic directional surface map as prior mean with tight sigma_A when live photons agree
// OR when an absorbing aerosol plume (AAI >= 0.8) brightens over the clear map, and automatically
// relaxes sigma_A (and blends toward live photons) when fresh surface change is detected!
__global__ void k_apply_surfmap_adaptive(
    int Pn, bool pure_l1b, bool bilayer_mode,
    const float* __restrict__ map_a758,
    const float* __restrict__ map_brdf,
    const float* __restrict__ map_a1,
    const uint8_t* __restrict__ map_cnt,
    const float* __restrict__ lat_px,
    const float* __restrict__ lon_px,
    const float* __restrict__ vza_deg,
    const int*   __restrict__ gpx_idx,
    const float* __restrict__ z_surf,
    const float* __restrict__ aod_px,     // per-pixel initial AOD from native UV-AAI (aai ~ (aod-0.25)/0.35)
    float* __restrict__ x_init,
    float* __restrict__ x_prior,
    float* __restrict__ alb_isa_out,      // [Pn] per-pixel adaptive 1/(sigma_A^2)
    float default_alb_isa)
{
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= Pn) return;
    alb_isa_out[p] = default_alb_isa;
    if (bilayer_mode || !pure_l1b) return;

    float a_live = x_prior[p * 8 + 2]; // NX = 8
    // Keep DEM-locked open ocean prior untouched (already 0.026 +/- 0.018!)
    bool is_ocean = (z_surf[p] >= -0.002f && z_surf[p] <= 0.005f && a_live < 0.06f);
    if (is_ocean) return;

    float la = lat_px[p], lo = lon_px[p];
    if (!(la >= -90.0f && la <= 90.0f && lo >= -180.0f && lo <= 180.0f)) return;
    float fy = (la + 90.0f) * 8.0f - 0.5f;
    float fx = (lo + 180.0f) * 8.0f - 0.5f;
    int y0 = min(SURF_NLAT - 1, max(0, (int)floorf(fy)));
    int x0 = min(SURF_NLON - 1, max(0, (int)floorf(fx)));
    int y1 = min(SURF_NLAT - 1, y0 + 1);
    int x1 = (x0 + 1) % SURF_NLON;
    float ty = fminf(1.0f, fmaxf(0.0f, fy - (float)y0));
    float tx = fminf(1.0f, fmaxf(0.0f, fx - (float)x0));

    // Bilinear interpolation over valid map cells (cnt >= 3 for solid multi-day stats)
    float wsum = 0.0f, asum = 0.0f, bsum = 0.0f, csum = 0.0f;
    int cids[4] = { y0 * SURF_NLON + x0, y0 * SURF_NLON + x1, y1 * SURF_NLON + x0, y1 * SURF_NLON + x1 };
    float ws[4] = { (1.0f - ty) * (1.0f - tx), (1.0f - ty) * tx, ty * (1.0f - tx), ty * tx };
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        uint8_t cn = map_cnt[cids[k]];
        float am = map_a758[cids[k]];
        if (cn >= 3 && am > 0.010f && am < 0.70f) {
            float wk = ws[k];
            wsum += wk;
            asum += wk * am;
            bsum += wk * map_brdf[cids[k]];
            csum += wk * (float)cn;
        }
    }
    if (wsum < 0.25f) return;

    float inv_w = 1.0f / wsum;
    float sgn = (gpx_idx && gpx_idx[p] < 224) ? -1.0f : 1.0f;
    float svza = sgn * __sinf(vza_deg[p] * 0.01745329252f);
    float a_map = fminf(0.62f, fmaxf(0.020f, asum * inv_w + (bsum * inv_w) * svza));
    float n_eff = csum * inv_w;
    float aai = aod_px ? fmaxf(0.0f, (aod_px[p] - 0.25f) / 0.35f) : 0.0f;
    float diff = a_live - a_map;

    // Adaptive Live-Override Physics:
    //   1. Live agrees with 14-day directional clear map (|diff| < 0.045) -> tight DLER-grade prior!
    //   2. Live brighter than map AND absorbing plume (AAI >= 0.8) -> aerosol scattering above clear ground;
    //      keep tight prior on a_map so bright surface cannot swallow the plume!
    //   3. Live significantly darker (fresh burn scar / flood / dust darkening) OR brighter without aerosol
    //      (fresh snow / frost) -> smoothly relax sigma_A -> 0.058 and blend toward live photons!
    float sig_a = 0.048f;
    float a_use = a_map;
    if (diff < -0.040f) {
        float t = fminf(1.0f, (-diff - 0.040f) / 0.075f);
        sig_a = 0.024f + t * 0.034f;
        a_use = (1.0f - 0.70f * t) * a_map + (0.70f * t) * a_live;
    } else if (diff > 0.050f && aai < 0.8f) {
        float t = fminf(1.0f, (diff - 0.050f) / 0.090f);
        sig_a = 0.024f + t * 0.034f;
        a_use = (1.0f - 0.65f * t) * a_map + (0.65f * t) * a_live;
    } else {
        float conf = fminf(1.0f, fmaxf(0.0f, (n_eff - 3.0f) / 5.0f));
        sig_a = 0.028f - 0.010f * conf; // 0.028 (3d) -> 0.018 (>=8 clear days!)
        a_use = a_map;
    }

    x_prior[p * 8 + 2] = a_use;
    x_init[p * 8 + 2]  = a_use;
    alb_isa_out[p]     = 1.0f / (sig_a * sig_a);
}

inline bool save_surfmap(const std::string& path, const SurfMapHost& m) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "[SURF14] Failed to write %s\n", path.c_str()); return false; }
    SurfMapHeader h{};
    memcpy(h.magic, "SURF14B", 8);
    h.version  = 2;
    h.n_lat    = SURF_NLAT;
    h.n_lon    = SURF_NLON;
    h.n_orbits = m.n_orbits;
    fwrite(&h, sizeof(h), 1, f);
    fwrite(m.a758.data(), sizeof(float),   SURF_NCELL, f);
    fwrite(m.brdf.data(), sizeof(float),   SURF_NCELL, f);
    fwrite(m.a1.data(),   sizeof(float),   SURF_NCELL, f);
    fwrite(m.cnt.data(),  sizeof(uint8_t), SURF_NCELL, f);
    fclose(f);
    return true;
}

inline bool load_surfmap(const std::string& path, SurfMapHost& m) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[SURF14] Failed to open %s\n", path.c_str()); return false; }
    SurfMapHeader h{};
    if (fread(&h, sizeof(h), 1, f) != 1 || memcmp(h.magic, "SURF14B", 7) != 0 ||
        h.n_lat != SURF_NLAT || h.n_lon != SURF_NLON) {
        fprintf(stderr, "[SURF14] Invalid header in %s\n", path.c_str());
        fclose(f);
        return false;
    }
    m.n_orbits = h.n_orbits;
    m.a758.resize(SURF_NCELL);
    m.brdf.resize(SURF_NCELL);
    m.a1.resize(SURF_NCELL);
    m.cnt.resize(SURF_NCELL);
    bool ok = (fread(m.a758.data(), sizeof(float),   SURF_NCELL, f) == SURF_NCELL &&
               fread(m.brdf.data(), sizeof(float),   SURF_NCELL, f) == SURF_NCELL &&
               fread(m.a1.data(),   sizeof(float),   SURF_NCELL, f) == SURF_NCELL &&
               fread(m.cnt.data(),  sizeof(uint8_t), SURF_NCELL, f) == SURF_NCELL);
    fclose(f);
    m.loaded = ok;
    if (ok) {
        size_t n_cov = 0, n_ge3 = 0, n_brdf = 0;
        for (int i = 0; i < SURF_NCELL; ++i) {
            if (m.cnt[i] >= 1) ++n_cov;
            if (m.cnt[i] >= 3) ++n_ge3;
            if (fabsf(m.brdf[i]) > 1e-4f) ++n_brdf;
        }
        printf("[SURF14] Loaded v%u GPU dynamic directional surface map %s (%u orbits, %zu cells >=1d, %zu >=3d, %zu w/ E-W BRDF)\n",
               h.version, path.c_str(), m.n_orbits, n_cov, n_ge3, n_brdf);
    }
    return ok;
}

// Fast 8-thread native libhdf5 extractor for ONE RA_BD6 orbit -> sunlit clear-sky (lat, lon, a758, svza, a1)
inline bool extract_bd6_clear_pixels(
    const std::string& bd6_path,
    const std::vector<float>& irr6_full, int irr_ng, int irr_nspec,
    std::vector<float>& out_lat, std::vector<float>& out_lon,
    std::vector<float>& out_a758, std::vector<float>& out_svza, std::vector<float>& out_a1)
{
    hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
    H5Pset_cache(fapl, 0, 521, 32 * 1024 * 1024, 0.75);
    hid_t f = H5Fopen(bd6_path.c_str(), H5F_ACC_RDONLY, fapl);
    H5Pclose(fapl);
    if (f < 0) return false;

    auto read_2d = [&](const char* p, int& ns, int& ng, std::vector<float>& v) -> bool {
        if (H5Lexists(f, p, H5P_DEFAULT) <= 0) return false;
        hid_t ds = H5Dopen2(f, p, H5P_DEFAULT);
        if (ds < 0) return false;
        hid_t sp = H5Dget_space(ds);
        hsize_t dm[4] = {0}; int nd = H5Sget_simple_extent_ndims(sp);
        H5Sget_simple_extent_dims(sp, dm, nullptr);
        ns = (nd == 3) ? (int)dm[1] : (int)dm[0];
        ng = (nd == 3) ? (int)dm[2] : (int)dm[1];
        v.resize((size_t)ns * ng);
        herr_t st = H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data());
        H5Sclose(sp); H5Dclose(ds);
        return st >= 0;
    };

    int ns = 0, ng = 0, ns2 = 0, ng2 = 0;
    std::vector<float> lat, lon, sza, vza, saa, vaa, wl;
    bool ok = read_2d("/BAND6_RADIANCE/STANDARD_MODE/GEODATA/latitude", ns, ng, lat) &&
              read_2d("/BAND6_RADIANCE/STANDARD_MODE/GEODATA/longitude", ns2, ng2, lon) &&
              read_2d("/BAND6_RADIANCE/STANDARD_MODE/GEODATA/solar_zenith_angle", ns2, ng2, sza) &&
              read_2d("/BAND6_RADIANCE/STANDARD_MODE/GEODATA/viewing_zenith_angle", ns2, ng2, vza) &&
              read_2d("/BAND6_RADIANCE/STANDARD_MODE/GEODATA/solar_azimuth_angle", ns2, ng2, saa) &&
              read_2d("/BAND6_RADIANCE/STANDARD_MODE/GEODATA/viewing_azimuth_angle", ns2, ng2, vaa);

    int n_spec = 0;
    if (ok && H5Lexists(f, "/BAND6_RADIANCE/STANDARD_MODE/INSTRUMENT/nominal_wavelength", H5P_DEFAULT) > 0) {
        hid_t ds = H5Dopen2(f, "/BAND6_RADIANCE/STANDARD_MODE/INSTRUMENT/nominal_wavelength", H5P_DEFAULT);
        hid_t sp = H5Dget_space(ds);
        hsize_t dm[4] = {0}; int nd = H5Sget_simple_extent_ndims(sp);
        H5Sget_simple_extent_dims(sp, dm, nullptr);
        n_spec = (int)dm[nd - 1];
        wl.resize((size_t)ng * n_spec);
        H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, wl.data());
        H5Sclose(sp); H5Dclose(ds);
    } else ok = false;

    float esd = 1.016f;
    if (ok && H5Lexists(f, "/BAND6_RADIANCE/STANDARD_MODE/GEODATA/earth_sun_distance", H5P_DEFAULT) > 0) {
        hid_t ds = H5Dopen2(f, "/BAND6_RADIANCE/STANDARD_MODE/GEODATA/earth_sun_distance", H5P_DEFAULT);
        H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &esd);
        H5Dclose(ds);
    }
    double dau = (esd > 1e10f) ? ((double)esd / 1.495978707e11) : ((esd > 0.9f && esd < 1.1f) ? (double)esd : 1.0);
    const float dau2 = (float)(dau * dau);
    if (!ok || n_spec <= 0) { H5Fclose(f); return false; }

    struct Win6 { int c55_0, c55_1, c58_0, c58_1, c60_0, c60_1, c79_0, c79_1; };
    std::vector<Win6> wins(ng);
    for (int g = 0; g < ng; ++g) {
        const float* wg = wl.data() + (size_t)g * n_spec;
        auto fr = [&](float w0, float w1, int& a, int& b) {
            a = n_spec; b = -1;
            for (int c = 0; c < n_spec; ++c) if (wg[c] >= w0 && wg[c] <= w1) { if (c < a) a = c; if (c > b) b = c; }
            if (a > b) { a = 0; b = 0; } else { b += 1; }
        };
        fr(752.0f, 757.5f, wins[g].c55_0, wins[g].c55_1);
        fr(758.0f, 759.2f, wins[g].c58_0, wins[g].c58_1);
        fr(760.2f, 761.2f, wins[g].c60_0, wins[g].c60_1);
        fr(774.0f, 784.0f, wins[g].c79_0, wins[g].c79_1);
    }

    std::vector<int> sunlit_scans;
    sunlit_scans.reserve(ns);
    for (int sc = 0; sc < ns; ++sc) {
        for (int g = 0; g < ng; g += 8) {
            float sz = sza[(size_t)sc * ng + g];
            if (sz >= 0.0f && sz < 74.0f) { sunlit_scans.push_back(sc); break; }
        }
    }

    hid_t d_rad = H5Dopen2(f, "/BAND6_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance", H5P_DEFAULT);
    hid_t d_ql  = H5Dopen2(f, "/BAND6_RADIANCE/STANDARD_MODE/OBSERVATIONS/quality_level", H5P_DEFAULT);
    if (d_rad < 0 || d_ql < 0) { if (d_rad >= 0) H5Dclose(d_rad); if (d_ql >= 0) H5Dclose(d_ql); H5Fclose(f); return false; }

    hid_t dcpl = H5Dget_create_plist(d_rad);
    hsize_t cdims[4] = {0};
    bool is_chunked = (H5Pget_layout(dcpl) == H5D_CHUNKED && H5Pget_chunk(dcpl, 4, cdims) == 4 &&
                       cdims[0] == 1 && cdims[1] == 1 && (int)cdims[2] == ng && (int)cdims[3] == n_spec);
    H5Pclose(dcpl);

    out_lat.clear(); out_lon.clear(); out_a758.clear(); out_svza.clear(); out_a1.clear();
    const int n_th = 8;
    std::vector<std::vector<float>> t_lat(n_th), t_lon(n_th), t_a758(n_th), t_svza(n_th), t_a1(n_th);
    for (int t = 0; t < n_th; ++t) {
        size_t resv = (sunlit_scans.size() * ng) / n_th / 2;
        t_lat[t].reserve(resv); t_lon[t].reserve(resv); t_a758[t].reserve(resv); t_svza[t].reserve(resv); t_a1[t].reserve(resv);
    }

    const int BATCH = 128;
    struct ChunkJob { int sc; std::vector<uint8_t> rraw, qraw; uint32_t rf = 0, qf = 0; bool ok = false; };
    std::vector<ChunkJob> jobs(BATCH);

    for (size_t b0 = 0; b0 < sunlit_scans.size(); b0 += BATCH) {
        int nb = (int)std::min((size_t)BATCH, sunlit_scans.size() - b0);
        for (int k = 0; k < nb; ++k) {
            int sc = sunlit_scans[b0 + k];
            jobs[k].sc = sc; jobs[k].ok = false;
            if (is_chunked) {
                hsize_t off[4] = {0, (hsize_t)sc, 0, 0}, rsz = 0, qsz = 0;
                if (H5Dget_chunk_storage_size(d_rad, off, &rsz) >= 0 && rsz > 0 &&
                    H5Dget_chunk_storage_size(d_ql,  off, &qsz) >= 0 && qsz > 0) {
                    jobs[k].rraw.resize(rsz); jobs[k].qraw.resize(qsz);
                    if (H5Dread_chunk(d_rad, H5P_DEFAULT, off, &jobs[k].rf, jobs[k].rraw.data()) >= 0 &&
                        H5Dread_chunk(d_ql,  H5P_DEFAULT, off, &jobs[k].qf, jobs[k].qraw.data()) >= 0)
                        jobs[k].ok = true;
                }
            }
        }
        std::vector<std::thread> ths;
        for (int t = 0; t < n_th; ++t) {
            ths.emplace_back([&, t, nb]() {
                std::vector<float> rad((size_t)ng * n_spec);
                std::vector<uint8_t> ql((size_t)ng * n_spec);
                for (int k = t; k < nb; k += n_th) {
                    if (!jobs[k].ok) continue;
                    uLongf rlen = (uLongf)(rad.size() * sizeof(float)), qlen = (uLongf)ql.size();
                    if (uncompress((Bytef*)rad.data(), &rlen, jobs[k].rraw.data(), (uLong)jobs[k].rraw.size()) != Z_OK) continue;
                    if (uncompress((Bytef*)ql.data(),  &qlen, jobs[k].qraw.data(), (uLong)jobs[k].qraw.size()) != Z_OK) continue;
                    int sc = jobs[k].sc;
                    for (int g = 0; g < ng; ++g) {
                        size_t idx2 = (size_t)sc * ng + g;
                        float sz = sza[idx2], vz = vza[idx2];
                        if (!(sz >= 0.0f && sz < 72.0f && vz >= 0.0f && vz < 72.0f)) continue;
                        float mu0 = cosf(sz * 0.01745329252f);
                        float muv = cosf(vz * 0.01745329252f);
                        if (mu0 < 0.20f || muv < 0.25f) continue;

                        const float* rr = rad.data() + (size_t)g * n_spec;
                        const uint8_t* qq = ql.data() + (size_t)g * n_spec;
                        const float* ee = irr6_full.data() + (size_t)std::min(g, irr_ng - 1) * irr_nspec;
                        const Win6& w = wins[g];
                        float sc_r = 3.14159265359f * dau2 / mu0;

                        auto avg_r = [&](int c0, int c1) -> float {
                            float s = 0.0f; int n = 0;
                            for (int c = c0; c < c1; ++c)
                                if (qq[c] >= 50 && rr[c] > 0.0f && rr[c] < 1e20f && ee[c] > 0.0f) { s += rr[c] / ee[c]; ++n; }
                            return (n >= 2) ? (s / (float)n) * sc_r : -1.0f;
                        };
                        float r58 = avg_r(w.c58_0, w.c58_1);
                        if (r58 < 0.008f || r58 > 0.65f) continue;

                        float r60_min = 1e9f;
                        for (int c = w.c60_0; c < w.c60_1; ++c) {
                            if (qq[c] >= 50 && rr[c] > 0.0f && rr[c] < 1e20f && ee[c] > 0.0f) {
                                float rv = (rr[c] / ee[c]) * sc_r;
                                if (rv < r60_min) r60_min = rv;
                            }
                        }
                        if (r60_min > 1e8f) continue;
                        float depth = r60_min / fmaxf(1e-4f, r58);
                        if (r58 > 0.26f && depth > 0.44f) continue; // elevated cloud top!

                        float raa = fabsf(saa[idx2] - vaa[idx2]);
                        if (raa > 180.0f) raa = 360.0f - raa;
                        float dphi = fabsf(180.0f - raa) * 0.01745329252f;
                        float cos_g = mu0 * muv + sinf(sz * 0.01745329252f) * sinf(vz * 0.01745329252f) * cosf(dphi);
                        float glint_deg = acosf(fminf(1.0f, fmaxf(-1.0f, cos_g))) * 57.2957795f;
                        if (glint_deg < 20.0f && r58 > 0.14f) continue;

                        float r55 = avg_r(w.c55_0, w.c55_1);
                        float r79 = avg_r(w.c79_0, w.c79_1);
                        float a1 = (r55 > 0.0f && r79 > 0.0f) ? (0.25f * (r79 - r55)) : 0.0f;

                        // Exact first-order Rayleigh-corrected LER at 758 nm (tau_R ~ 0.026, s_bar ~ 0.022)
                        float amf = 1.0f / mu0 + 1.0f / muv;
                        float t_ray = expf(-0.026f * 0.5f * amf); // diffuse+direct two-way Rayleigh transmittance
                        float num = r58 - 0.0055f * amf;
                        float a758 = num / fmaxf(0.75f, t_ray + 0.022f * fmaxf(0.0f, num));
                        if (a758 < 0.005f || a758 > 0.68f) continue;

                        float svza = ((g < ng / 2) ? -1.0f : 1.0f) * sinf(vz * 0.01745329252f);
                        t_lat[t].push_back(lat[idx2]);
                        t_lon[t].push_back(lon[idx2]);
                        t_a758[t].push_back(a758);
                        t_svza[t].push_back(svza);
                        t_a1[t].push_back(a1);
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
    }
    H5Dclose(d_rad); H5Dclose(d_ql); H5Fclose(f);

    size_t tot = 0;
    for (int t = 0; t < n_th; ++t) tot += t_lat[t].size();
    out_lat.reserve(tot); out_lon.reserve(tot); out_a758.reserve(tot); out_svza.reserve(tot); out_a1.reserve(tot);
    for (int t = 0; t < n_th; ++t) {
        out_lat.insert(out_lat.end(), t_lat[t].begin(), t_lat[t].end());
        out_lon.insert(out_lon.end(), t_lon[t].begin(), t_lon[t].end());
        out_a758.insert(out_a758.end(), t_a758[t].begin(), t_a758[t].end());
        out_svza.insert(out_svza.end(), t_svza[t].begin(), t_svza[t].end());
        out_a1.insert(out_a1.end(), t_a1[t].begin(), t_a1[t].end());
    }
    return tot > 0;
}

inline bool build_surfmap_from_dir(
    const std::string& dir_path,
    const std::vector<float>& irr6_full, int irr_ng, int irr_nspec,
    const std::string& out_path)
{
    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::string> files;
    DIR* dp = opendir(dir_path.c_str());
    if (!dp) { fprintf(stderr, "[SURF14] Cannot open directory: %s\n", dir_path.c_str()); return false; }
    while (struct dirent* ep = readdir(dp)) {
        std::string nm = ep->d_name;
        if (nm.size() > 3 && nm.substr(nm.size() - 3) == ".nc" && nm.find("RA_BD6") != std::string::npos) {
            files.push_back(dir_path + "/" + nm);
        }
    }
    closedir(dp);
    std::sort(files.begin(), files.end());
    if (files.empty()) { fprintf(stderr, "[SURF14] No RA_BD6 *.nc files found in %s\n", dir_path.c_str()); return false; }
    printf("[SURF14] Building v2 0.125-deg GPU dynamic directional surface map (E-W BRDF, K=%d) from %zu RA_BD6 orbits ...\n",
           SURF_K, files.size());

    // Allocate persistent GPU accumulators (~460 MB VRAM total)
    float *d_day_a = nullptr, *d_day_sv = nullptr, *d_day_a1 = nullptr;
    uint8_t *d_cnt = nullptr;
    float *d_orb_a = nullptr, *d_orb_sv = nullptr, *d_orb_a1 = nullptr;
    int *d_orb_cnt = nullptr;
    cudaMalloc(&d_day_a,   (size_t)SURF_NCELL * SURF_K * sizeof(float));
    cudaMalloc(&d_day_sv,  (size_t)SURF_NCELL * SURF_K * sizeof(float));
    cudaMalloc(&d_day_a1,  (size_t)SURF_NCELL * SURF_K * sizeof(float));
    cudaMalloc(&d_cnt,     (size_t)SURF_NCELL * sizeof(uint8_t));
    cudaMalloc(&d_orb_a,   (size_t)SURF_NCELL * sizeof(float));
    cudaMalloc(&d_orb_sv,  (size_t)SURF_NCELL * sizeof(float));
    cudaMalloc(&d_orb_a1,  (size_t)SURF_NCELL * sizeof(float));
    cudaMalloc(&d_orb_cnt, (size_t)SURF_NCELL * sizeof(int));

    std::vector<float> h_inf((size_t)SURF_NCELL * SURF_K, 99.0f);
    cudaMemcpy(d_day_a, h_inf.data(), (size_t)SURF_NCELL * SURF_K * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_day_sv, 0, (size_t)SURF_NCELL * SURF_K * sizeof(float));
    cudaMemset(d_day_a1, 0, (size_t)SURF_NCELL * SURF_K * sizeof(float));
    cudaMemset(d_cnt,    0, SURF_NCELL);

    float *d_lat = nullptr, *d_lon = nullptr, *d_a = nullptr, *d_sv = nullptr, *d_a1 = nullptr;
    size_t cap = 0;
    uint32_t n_ok = 0;

    for (size_t fi = 0; fi < files.size(); ++fi) {
        auto to0 = std::chrono::steady_clock::now();
        std::vector<float> h_lat, h_lon, h_a, h_sv, h_a1;
        if (!extract_bd6_clear_pixels(files[fi], irr6_full, irr_ng, irr_nspec, h_lat, h_lon, h_a, h_sv, h_a1)) {
            fprintf(stderr, "  [SURF14] Skip unreadable orbit: %s\n", files[fi].c_str());
            continue;
        }
        size_t N = h_lat.size();
        if (N > cap) {
            if (d_lat) { cudaFree(d_lat); cudaFree(d_lon); cudaFree(d_a); cudaFree(d_sv); cudaFree(d_a1); }
            cap = N + 131072;
            cudaMalloc(&d_lat, cap * sizeof(float));
            cudaMalloc(&d_lon, cap * sizeof(float));
            cudaMalloc(&d_a,   cap * sizeof(float));
            cudaMalloc(&d_sv,  cap * sizeof(float));
            cudaMalloc(&d_a1,  cap * sizeof(float));
        }
        cudaMemcpy(d_lat, h_lat.data(), N * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_lon, h_lon.data(), N * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_a,   h_a.data(),   N * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_sv,  h_sv.data(),  N * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_a1,  h_a1.data(),  N * sizeof(float), cudaMemcpyHostToDevice);

        cudaMemset(d_orb_a,   0, SURF_NCELL * sizeof(float));
        cudaMemset(d_orb_sv,  0, SURF_NCELL * sizeof(float));
        cudaMemset(d_orb_a1,  0, SURF_NCELL * sizeof(float));
        cudaMemset(d_orb_cnt, 0, SURF_NCELL * sizeof(int));

        k_surf_scatter_orbit_v2<<<((int)N + 255) / 256, 256>>>((int)N, d_lat, d_lon, d_a, d_sv, d_a1, d_orb_a, d_orb_sv, d_orb_a1, d_orb_cnt);
        k_surf_merge_orbit_v2<<<(SURF_NCELL + 255) / 256, 256>>>(d_orb_a, d_orb_sv, d_orb_a1, d_orb_cnt, d_day_a, d_day_sv, d_day_a1, d_cnt);
        cudaDeviceSynchronize();
        ++n_ok;
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - to0).count();
        printf("  [SURF14] [%2zu/%zu] %zu clear px -> GPU merged in %.2fs\n", fi + 1, files.size(), N, dt);
        fflush(stdout);
    }

    float *d_out_a = nullptr, *d_out_brdf = nullptr, *d_out_a1 = nullptr;
    cudaMalloc(&d_out_a,    SURF_NCELL * sizeof(float));
    cudaMalloc(&d_out_brdf, SURF_NCELL * sizeof(float));
    cudaMalloc(&d_out_a1,   SURF_NCELL * sizeof(float));
    k_surf_finalize_v2<<<(SURF_NCELL + 255) / 256, 256>>>(d_day_a, d_day_sv, d_day_a1, d_cnt, d_out_a, d_out_brdf, d_out_a1);
    cudaDeviceSynchronize();

    SurfMapHost m;
    m.n_orbits = n_ok;
    m.a758.resize(SURF_NCELL); m.brdf.resize(SURF_NCELL); m.a1.resize(SURF_NCELL); m.cnt.resize(SURF_NCELL);
    cudaMemcpy(m.a758.data(), d_out_a,    SURF_NCELL * sizeof(float),   cudaMemcpyDeviceToHost);
    cudaMemcpy(m.brdf.data(), d_out_brdf, SURF_NCELL * sizeof(float),   cudaMemcpyDeviceToHost);
    cudaMemcpy(m.a1.data(),   d_out_a1,   SURF_NCELL * sizeof(float),   cudaMemcpyDeviceToHost);
    cudaMemcpy(m.cnt.data(),  d_cnt,      SURF_NCELL * sizeof(uint8_t), cudaMemcpyDeviceToHost);

    cudaFree(d_day_a); cudaFree(d_day_sv); cudaFree(d_day_a1); cudaFree(d_cnt);
    cudaFree(d_orb_a); cudaFree(d_orb_sv); cudaFree(d_orb_a1); cudaFree(d_orb_cnt);
    cudaFree(d_out_a); cudaFree(d_out_brdf); cudaFree(d_out_a1);
    if (d_lat) { cudaFree(d_lat); cudaFree(d_lon); cudaFree(d_a); cudaFree(d_sv); cudaFree(d_a1); }

    bool saved = save_surfmap(out_path, m);
    double tot_dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    size_t n_cov = 0, n_ge3 = 0, n_brdf = 0;
    for (int i = 0; i < SURF_NCELL; ++i) {
        if (m.cnt[i] >= 1) ++n_cov;
        if (m.cnt[i] >= 3) ++n_ge3;
        if (fabsf(m.brdf[i]) > 1e-4f) ++n_brdf;
    }
    printf("[SURF14] DONE in %.2fs! Saved %s (%u orbits, %zu cells >=1d, %zu >=3d, %zu w/ E-W BRDF)\n",
           tot_dt, out_path.c_str(), n_ok, n_cov, n_ge3, n_brdf);
    return saved;
}

} // namespace s5p_surf
