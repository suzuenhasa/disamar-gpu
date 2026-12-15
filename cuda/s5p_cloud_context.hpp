#pragma once
// ============================================================================
// Native C++ libhdf5 Sentinel-5P Sub-Pixel Imager (small_pixel_radiance,
// 14 x ~390m along-track strips at 752.4nm & 373.2nm) + Same-Orbit (dt=0.000s)
// 3D Sun-Ray Cloud-Wall & Shadow Context Builder (cuda/s5p_cloud_context.hpp)
//
// ZERO Python! ZERO external satellites! ZERO cloud-advection lag! 100% Global!
// ============================================================================
#include <hdf5.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <thread>

namespace s5p_ctx {

struct SwathCloudContext {
    bool loaded = false;
    int n_scan = 0;
    int n_gpx  = 0;
    // Packed 4 floats per [sc * n_gpx + gx]:
    //   [0] wall_sun  : sunward 3D cloud-shadow proximity [0..1] (scaled by tan(SZA))
    //   [1] wall_anti : antisunward 3D sunlit cloud-wall proximity [0..1]
    //   [2] sub_cv    : 400m sub-pixel broken-cloud heterogeneity [0..1] from small_pixel_radiance
    //   [3] cf_sp     : 400m sub-pixel bright-strip cloud fraction [0..1]
    std::vector<float> ctx4;
};

// Read HDF5 vlen small_pixel_radiance (1, ns, ng) in ONE native C++ H5Dread call,
// calibrate absolute strip reflectance via 98th-percentile bright cloud deck (~0.82),
// and extract exact 14x400m sub-pixel (mean, cv=std/mean, soft_cf [0..1]).
inline bool read_small_pixel_stats(
    const std::string& path, const char* dset_path,
    const std::vector<float>& sza, int sza_ng, int col_off,
    float r_lo, float r_span,
    int& ns_out, int& ng_out,
    std::vector<float>& sp_mean,
    std::vector<float>& sp_cv,
    std::vector<float>& sp_cf)
{
    hid_t f = H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f < 0) return false;
    if (H5Lexists(f, dset_path, H5P_DEFAULT) <= 0) { H5Fclose(f); return false; }

    hid_t ds = H5Dopen2(f, dset_path, H5P_DEFAULT);
    if (ds < 0) { H5Fclose(f); return false; }
    hid_t sp = H5Dget_space(ds);
    hsize_t dims[4] = {0};
    int nd = H5Sget_simple_extent_ndims(sp);
    H5Sget_simple_extent_dims(sp, dims, nullptr);
    int ns = (nd == 3) ? (int)dims[1] : (int)dims[0];
    int ng = (nd == 3) ? (int)dims[2] : (int)dims[1];
    ns_out = ns; ng_out = ng;

    size_t tot = (size_t)ns * ng;
    std::vector<hvl_t> vbuf(tot);
    hid_t vtype = H5Tvlen_create(H5T_NATIVE_FLOAT);
    herr_t st = H5Dread(ds, vtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, vbuf.data());
    if (st < 0) {
        H5Tclose(vtype); H5Sclose(sp); H5Dclose(ds); H5Fclose(f);
        return false;
    }

    // Pass 1: estimate absolute reflectance scale from 98th-percentile sunlit bright cloud deck (R ~ 0.82)
    std::vector<float> norm_samps;
    norm_samps.reserve(tot / 16);
    for (int sc = 0; sc < ns; sc += 4) {
        for (int gx = 0; gx < sza_ng; gx += 4) {
            int g3 = gx + col_off;
            if (g3 < 0 || g3 >= ng) continue;
            float sz = sza[(size_t)sc * sza_ng + gx];
            if (!(sz >= 0.0f && sz < 70.0f)) continue;
            const auto& vb = vbuf[(size_t)sc * ng + g3];
            const float* p = static_cast<const float*>(vb.p);
            if (!p || vb.len < 2) continue;
            float s = 0.0f; int n = 0;
            for (size_t j = 0; j < vb.len; ++j) if (p[j] > 0.0f && p[j] < 1e20f) { s += p[j]; ++n; }
            if (n >= 2 && s > 0.0f) {
                float mu0 = fmaxf(0.15f, cosf(sz * 0.0174532925f));
                norm_samps.push_back((s / (float)n) / mu0);
            }
        }
    }
    float ref_scale = 1.0f;
    if (!norm_samps.empty()) {
        size_t q98 = (size_t)(0.98 * (double)(norm_samps.size() - 1));
        std::nth_element(norm_samps.begin(), norm_samps.begin() + q98, norm_samps.end());
        ref_scale = 0.82f / fmaxf(1e-30f, norm_samps[q98]);
    }

    sp_mean.assign(tot, 0.0f);
    sp_cv.assign(tot, 0.0f);
    sp_cf.assign(tot, -1.0f);

    // Pass 2: 8-thread extraction of per-strip absolute reflectance cloud fraction + heterogeneity!
    {
        const int n_th = 8;
        std::vector<std::thread> ths;
        ths.reserve(n_th);
        for (int t = 0; t < n_th; ++t) {
            int sc0 = ns * t / n_th;
            int sc1 = ns * (t + 1) / n_th;
            ths.emplace_back([&, sc0, sc1]() {
                for (int sc = sc0; sc < sc1; ++sc) {
                    for (int gx = 0; gx < sza_ng; ++gx) {
                        int g3 = gx + col_off;
                        if (g3 < 0 || g3 >= ng) continue;
                        size_t k = (size_t)sc * ng + g3;
                        float sz = sza[(size_t)sc * sza_ng + gx];
                        if (!(sz >= 0.0f && sz < 76.0f)) continue;
                        float inv_mu0 = ref_scale / fmaxf(0.15f, cosf(sz * 0.0174532925f));
                        size_t len = vbuf[k].len;
                        const float* p = static_cast<const float*>(vbuf[k].p);
                        if (!p || len < 2) continue;
                        float sum = 0.0f, cf_sum = 0.0f;
                        int n_ok = 0;
                        for (size_t j = 0; j < len; ++j) {
                            float v = p[j];
                            if (v > 0.0f && v < 1e20f) {
                                sum += v;
                                float r_sub = v * inv_mu0;
                                cf_sum += fminf(1.0f, fmaxf(0.0f, (r_sub - r_lo) / r_span));
                                ++n_ok;
                            }
                        }
                        if (n_ok < 2 || sum <= 0.0f) continue;
                        float mu = sum / (float)n_ok;
                        float vsum = 0.0f;
                        for (size_t j = 0; j < len; ++j) {
                            float v = p[j];
                            if (v > 0.0f && v < 1e20f) { float d = v - mu; vsum += d * d; }
                        }
                        sp_mean[k] = mu * inv_mu0; // calibrated reflectance!
                        sp_cv[k]   = sqrtf(vsum / (float)n_ok) / fmaxf(1e-30f, mu);
                        sp_cf[k]   = cf_sum / (float)n_ok;
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
    }

    H5Dvlen_reclaim(vtype, sp, H5P_DEFAULT, vbuf.data());
    H5Tclose(vtype);
    H5Sclose(sp);
    H5Dclose(ds);
    H5Fclose(f);
    return true;
}

// Helper to read a 2D/3D float geodata array quickly from Band-6 L1B
inline bool read_geo_2d(hid_t f, const char* path, int& ns, int& ng, std::vector<float>& out) {
    if (H5Lexists(f, path, H5P_DEFAULT) <= 0) return false;
    hid_t ds = H5Dopen2(f, path, H5P_DEFAULT);
    if (ds < 0) return false;
    hid_t sp = H5Dget_space(ds);
    hsize_t dims[4] = {0};
    int nd = H5Sget_simple_extent_ndims(sp);
    H5Sget_simple_extent_dims(sp, dims, nullptr);
    ns = (nd == 3) ? (int)dims[1] : (int)dims[0];
    ng = (nd == 3) ? (int)dims[2] : (int)dims[1];
    out.resize((size_t)ns * ng);
    herr_t st = H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
    H5Sclose(sp); H5Dclose(ds);
    return st >= 0;
}

// Build exact same-orbit (dt=0.000s) 3D cloud-wall, cloud-shadow, and 400m sub-pixel heterogeneity map!
// Uses:
//   - Band-6 RA_BD6 small_pixel_radiance (752.4 nm, 14x400m strips) + GEODATA (lat, lon, sza, saa)
//   - Optional Band-3 RA_BD3 small_pixel_radiance (373.2 nm, immune to land/desert texture!)
//   - Optional already-loaded 5-ch UV reflectance grid (388 nm LER proxy, immune to Sahara sand!)
inline SwathCloudContext build_swath_cloud_context(
    const std::string& l1b_b6_path,
    const std::string& l1b_b3_path = "",
    const float* uv5_refl = nullptr, int uv_nscan = 0, int uv_ngpx = 0)
{
    auto t0 = std::chrono::steady_clock::now();
    SwathCloudContext out;

    // Read full-swath Band-6 geolocation & sun angles FIRST (needed for exact solar normalization!)
    hid_t f6 = H5Fopen(l1b_b6_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f6 < 0) return out;
    int ns = 0, ng = 0, gns = 0, gng = 0;
    std::vector<float> lat, lon, sza, saa;
    bool geo_ok = read_geo_2d(f6, "/BAND6_RADIANCE/STANDARD_MODE/GEODATA/latitude", ns, ng, lat) &&
                  read_geo_2d(f6, "/BAND6_RADIANCE/STANDARD_MODE/GEODATA/longitude", gns, gng, lon) &&
                  read_geo_2d(f6, "/BAND6_RADIANCE/STANDARD_MODE/GEODATA/solar_zenith_angle", gns, gng, sza) &&
                  read_geo_2d(f6, "/BAND6_RADIANCE/STANDARD_MODE/GEODATA/solar_azimuth_angle", gns, gng, saa);
    H5Fclose(f6);
    if (!geo_ok || gns != ns || gng != ng) return out;

    int ns6 = 0, ng6 = 0;
    std::vector<float> sp6_refl, sp6_cv, sp6_cf;
    if (!read_small_pixel_stats(l1b_b6_path, "/BAND6_RADIANCE/STANDARD_MODE/OBSERVATIONS/small_pixel_radiance",
                                sza, ng, 0, 0.22f, 0.48f, ns6, ng6, sp6_refl, sp6_cv, sp6_cf) || ns6 != ns || ng6 != ng) {
        fprintf(stderr, "[CLOUD-CTX] Warning: failed to read BD6 small_pixel_radiance from %s\n", l1b_b6_path.c_str());
        return out;
    }

    // Optional Band-3 UV small_pixel_radiance (373.2 nm, immune to land/vegetation/Sahara surface albedo!)
    int ns3 = 0, ng3 = 0, col_off3 = 1;
    std::vector<float> sp3_refl, sp3_cv, sp3_cf;
    bool has_sp3 = false;
    if (!l1b_b3_path.empty()) {
        // Detect Band-3 ng (450 vs 448) so col_off is exact
        hid_t f3 = H5Fopen(l1b_b3_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        if (f3 >= 0) {
            if (H5Lexists(f3, "/BAND3_RADIANCE/STANDARD_MODE/OBSERVATIONS/small_pixel_radiance", H5P_DEFAULT) > 0) {
                hid_t d3 = H5Dopen2(f3, "/BAND3_RADIANCE/STANDARD_MODE/OBSERVATIONS/small_pixel_radiance", H5P_DEFAULT);
                hid_t s3 = H5Dget_space(d3);
                hsize_t dm3[4] = {0}; int nd3 = H5Sget_simple_extent_ndims(s3);
                H5Sget_simple_extent_dims(s3, dm3, nullptr);
                int g3 = (nd3 == 3) ? (int)dm3[2] : (int)dm3[1];
                col_off3 = std::max(0, (g3 - ng) / 2);
                H5Sclose(s3); H5Dclose(d3);
            }
            H5Fclose(f3);
        }
        has_sp3 = read_small_pixel_stats(l1b_b3_path, "/BAND3_RADIANCE/STANDARD_MODE/OBSERVATIONS/small_pixel_radiance",
                                         sza, ng, col_off3, 0.14f, 0.42f, ns3, ng3, sp3_refl, sp3_cv, sp3_cf) && (ns3 == ns && ng3 >= ng);
    }

    size_t tot = (size_t)ns * ng;
    const bool use_uv = (uv5_refl != nullptr && uv_nscan == ns && uv_ngpx == ng);
    std::vector<float> cld_map(tot, 0.0f);
    for (int64_t k = 0; k < (int64_t)tot; ++k) {
        if (!(sza[k] >= 0.0f && sza[k] < 78.0f)) continue;
        if (use_uv) {
            float r388 = uv5_refl[k * 5 + 4];
            if (r388 > 0.0f && r388 < 1.5f) cld_map[k] = fminf(1.0f, fmaxf(0.0f, (r388 - 0.14f) / 0.44f));
        } else if (sp6_cf[k] >= 0.0f) {
            cld_map[k] = sp6_cf[k];
        }
    }

    // Step 2: Exact sunward & antisunward 3D neighbor ray-cast + 400m sub-pixel heterogeneity!
    out.n_scan = ns;
    out.n_gpx  = ng;
    out.ctx4.assign(tot * 4, 0.0f);

    size_t n_sunlit = 0, n_shadow = 0, n_wall = 0, n_broken = 0;
    {
        const int n_th = 8;
        std::vector<size_t> c_sun(n_th, 0), c_shd(n_th, 0), c_wal(n_th, 0), c_brk(n_th, 0);
        std::vector<std::thread> ths;
        ths.reserve(n_th);
        for (int t = 0; t < n_th; ++t) {
            int sc_a = ns * t / n_th;
            int sc_b = ns * (t + 1) / n_th;
            ths.emplace_back([&, t, sc_a, sc_b]() {
                size_t ls = 0, lsh = 0, lw = 0, lb = 0;
                for (int sc = sc_a; sc < sc_b; ++sc) {
                    for (int gx = 0; gx < ng; ++gx) {
                        size_t k = (size_t)sc * ng + gx;
                        float sz = sza[k], sa = saa[k];
                        if (!(sz >= 0.0f && sz < 76.0f)) continue;
                        ++ls;

                        int sc0 = (sc > 0) ? sc - 1 : sc, sc1 = (sc + 1 < ns) ? sc + 1 : sc;
                        int gx0 = (gx > 0) ? gx - 1 : gx, gx1 = (gx + 1 < ng) ? gx + 1 : gx;
                        float clat = fmaxf(0.15f, cosf(lat[k] * 0.0174532925f));
                        float dN_sc = (lat[(size_t)sc1 * ng + gx] - lat[(size_t)sc0 * ng + gx]) / (float)std::max(1, sc1 - sc0);
                        float dE_sc = (lon[(size_t)sc1 * ng + gx] - lon[(size_t)sc0 * ng + gx]) * clat / (float)std::max(1, sc1 - sc0);
                        float dN_gx = (lat[(size_t)sc * ng + gx1] - lat[(size_t)sc * ng + gx0]) / (float)std::max(1, gx1 - gx0);
                        float dE_gx = (lon[(size_t)sc * ng + gx1] - lon[(size_t)sc * ng + gx0]) * clat / (float)std::max(1, gx1 - gx0);

                        float sa_r = sa * 0.0174532925f;
                        float uN = cosf(sa_r), uE = sinf(sa_r);
                        float det = dN_sc * dE_gx - dN_gx * dE_sc;
                        float dsc_s = 0.0f, dgx_s = 1.0f;
                        if (fabsf(det) > 1e-8f) {
                            float a = ( dE_gx * uN - dN_gx * uE) / det;
                            float b = (-dE_sc * uN + dN_sc * uE) / det;
                            float norm = sqrtf(a * a + b * b);
                            if (norm > 1e-6f) { dsc_s = a / norm; dgx_s = b / norm; }
                        }

                        auto sample_cld = [&](float fsc, float fgx) -> float {
                            int isc = std::min(ns - 1, std::max(0, (int)rintf(fsc)));
                            int igx = std::min(ng - 1, std::max(0, (int)rintf(fgx)));
                            return cld_map[(size_t)isc * ng + igx];
                        };

                        float c_s1 = sample_cld((float)sc + 1.0f * dsc_s, (float)gx + 1.0f * dgx_s);
                        float c_s2 = sample_cld((float)sc + 2.0f * dsc_s, (float)gx + 2.0f * dgx_s);
                        float tan_sza = fminf(1.6f, fmaxf(0.35f, tanf(sz * 0.0174532925f)));
                        float w_sun = fminf(1.0f, fmaxf(c_s1, 0.60f * c_s2) * tan_sza);

                        float c_a1 = sample_cld((float)sc - 1.0f * dsc_s, (float)gx - 1.0f * dgx_s);
                        float c_a2 = sample_cld((float)sc - 2.0f * dsc_s, (float)gx - 2.0f * dgx_s);
                        float w_anti = fminf(1.0f, fmaxf(c_a1, 0.55f * c_a2));

                        float sub_cv = 0.0f;
                        float cf_sp  = cld_map[k];
                        if (has_sp3) {
                            size_t k3 = (size_t)sc * ng3 + (gx + col_off3);
                            float cv3 = sp3_cv[k3];
                            float cv6 = sp6_cv[k];
                            float u_sc = fminf(1.0f, fmaxf(0.0f, (cv3 - 0.008f) / 0.040f));
                            float n_sc = fminf(1.0f, fmaxf(0.0f, (cv6 - 0.015f) / 0.070f));
                            sub_cv = sqrtf(u_sc * fmaxf(u_sc, n_sc));
                            if (sp3_cf[k3] >= 0.0f) cf_sp = sp3_cf[k3];
                        } else {
                            float cv6 = sp6_cv[k];
                            sub_cv = fminf(1.0f, fmaxf(0.0f, (cv6 - 0.020f) / 0.080f));
                            if (sp6_cf[k] >= 0.0f) cf_sp = sp6_cf[k];
                        }

                        out.ctx4[k * 4 + 0] = w_sun;
                        out.ctx4[k * 4 + 1] = w_anti;
                        out.ctx4[k * 4 + 2] = sub_cv;
                        out.ctx4[k * 4 + 3] = cf_sp;

                        if (w_sun  > 0.25f) ++lsh;
                        if (w_anti > 0.25f) ++lw;
                        if (sub_cv > 0.20f) ++lb;
                    }
                }
                c_sun[t] = ls; c_shd[t] = lsh; c_wal[t] = lw; c_brk[t] = lb;
            });
        }
        for (auto& th : ths) th.join();
        for (int t = 0; t < n_th; ++t) { n_sunlit += c_sun[t]; n_shadow += c_shd[t]; n_wall += c_wal[t]; n_broken += c_brk[t]; }
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[CLOUD-CTX] Native C++ 14x400m small_pixel_radiance (%s) + %dx%d sun-ray 3D context (dt=0.000s) in %.2fs | sun-shadow=%.1f%%, sunlit-wall=%.1f%%, subpx-broken=%.1f%%\n",
           has_sp3 ? "BD6+BD3" : "BD6", ns, ng, sec,
           n_sunlit ? 100.0 * (double)n_shadow / (double)n_sunlit : 0.0,
           n_sunlit ? 100.0 * (double)n_wall   / (double)n_sunlit : 0.0,
           n_sunlit ? 100.0 * (double)n_broken / (double)n_sunlit : 0.0);
    out.loaded = true;
    return out;
}

} // namespace s5p_ctx
