#pragma once
// ============================================================================
// Native 8-Thread C++ libhdf5 Extractors for Same-Orbit (dt = 0.000 s)
//   - TROPOMI Band-4 (RA_BD4, 400-499 nm): 477 nm O2-O2 (O4) P^2 height probe
//                                          + 440/490 nm blue dust/smoke slope
//   - TROPOMI Band-7 (RA_BD7, 2300-2343 nm): 2.3 um SWIR continuum (cirrus /
//                                            coarse-dust vs fine-smoke breaker)
//                                            + 2324-2334 nm CO/CH4 smoke tracer
//
// ZERO Python! Fast H5Dread_chunk + zlib decompression (~3-5 s per full orbit)!
// ============================================================================
#include <hdf5.h>
#include <zlib.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <thread>
#include <chrono>
#include "s5p_s3_vfd.hpp"

namespace s5p_b47 {

struct Band4Grid {
    bool loaded = false;
    int n_scan = 0, n_gpx = 0;
    // Packed 4 floats per [sc * n_gpx + gx6]:
    //   [0] r440        : 438-444 nm blue reflectance
    //   [1] r490        : 488-494 nm cyan-blue reflectance
    //   [2] blue_ratio  : (r490 - r440) / max(0.02, r440)
    //   [3] tau_o4_477  : AMF-normalized 477 nm O2-O2 (O4) P^2 optical depth (NAN if invalid)
    std::vector<float> feat4;
};

struct Band7Grid {
    bool loaded = false;
    int n_scan = 0, n_gpx = 0;
    // Packed 2 floats per [sc * n_gpx + gx6]:
    //   [0] r2313       : 2311-2316 nm SWIR continuum reflectance (fine smoke is transparent!)
    //   [1] tau_co_2328 : AMF-normalized 2324-2334 nm CO+CH4 absorption depth (NAN if invalid)
    std::vector<float> feat2;
};

inline bool read_nd_f32(hid_t f, const char* path, std::vector<hsize_t>& dims, std::vector<float>& out) {
    if (H5Lexists(f, path, H5P_DEFAULT) <= 0) return false;
    hid_t ds = H5Dopen2(f, path, H5P_DEFAULT);
    if (ds < 0) return false;
    hid_t sp = H5Dget_space(ds);
    int nd = H5Sget_simple_extent_ndims(sp);
    dims.resize(nd);
    H5Sget_simple_extent_dims(sp, dims.data(), nullptr);
    size_t tot = 1;
    for (int i = 0; i < nd; ++i) tot *= (size_t)dims[i];
    out.resize(tot);
    herr_t st = H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
    H5Sclose(sp); H5Dclose(ds);
    return st >= 0;
}

inline bool read_2d_f32(hid_t f, const char* path, int& ns, int& ng, std::vector<float>& out) {
    std::vector<hsize_t> dm;
    if (!read_nd_f32(f, path, dm, out) || dm.size() < 2) return false;
    ns = (dm.size() == 3) ? (int)dm[1] : (int)dm[0];
    ng = (dm.size() == 3) ? (int)dm[2] : (int)dm[1];
    return true;
}

// Helper: build Band-X -> Band-6 column mapping by exact mid-orbit (lat, lon) distance
inline std::vector<int> map_cols_to_b6(
    const std::string& l1b_b6_path,
    int nsx, int ngx, const std::vector<float>& latx, const std::vector<float>& lonx,
    int& ng6_out)
{
    ng6_out = 448;
    std::vector<int> col_map(448, 0);
    for (int g = 0; g < 448; ++g) col_map[g] = std::min(ngx - 1, (int)((double)g * ngx / 448.0));
    if (l1b_b6_path.empty()) return col_map;

    hid_t f6 = s5p_s3::open_h5_readonly(l1b_b6_path, H5P_DEFAULT);
    if (f6 < 0) return col_map;
    int ns6 = 0, ng6 = 0, ns6b = 0, ng6b = 0;
    std::vector<float> lat6, lon6;
    bool ok = read_2d_f32(f6, "/BAND6_RADIANCE/STANDARD_MODE/GEODATA/latitude", ns6, ng6, lat6) &&
              read_2d_f32(f6, "/BAND6_RADIANCE/STANDARD_MODE/GEODATA/longitude", ns6b, ng6b, lon6);
    H5Fclose(f6);
    if (!ok || ng6 <= 0 || ns6 <= 0) return col_map;

    ng6_out = ng6;
    col_map.assign(ng6, 0);
    int sc_t = std::min(std::min(ns6, nsx) - 1, 2000);
    // Pick a sunlit scanline with finite lat/lon
    for (int sc = sc_t; sc >= 0 && sc < std::min(ns6, nsx); sc = (sc < std::min(ns6, nsx) - 50) ? sc + 50 : sc - 50) {
        float la = lat6[(size_t)sc * ng6 + ng6 / 2];
        if (std::isfinite(la) && fabsf(la) <= 85.0f) { sc_t = sc; break; }
    }
    for (int g6 = 0; g6 < ng6; ++g6) {
        float la6 = lat6[(size_t)sc_t * ng6 + g6];
        float lo6 = lon6[(size_t)sc_t * ng6 + g6];
        int best = std::min(ngx - 1, (int)((double)g6 * ngx / (double)ng6));
        if (std::isfinite(la6) && fabsf(la6) <= 90.0f) {
            float bd = 1e30f;
            for (int gx = 0; gx < ngx; ++gx) {
                float lax = latx[(size_t)sc_t * ngx + gx];
                float lox = lonx[(size_t)sc_t * ngx + gx];
                if (!std::isfinite(lax) || fabsf(lax) > 90.0f) continue;
                float dl = la6 - lax;
                float dlo = lo6 - lox;
                if (dlo > 180.0f) dlo -= 360.0f;
                if (dlo < -180.0f) dlo += 360.0f;
                float d2 = dl * dl + dlo * dlo;
                if (d2 < bd) { bd = d2; best = gx; }
            }
        }
        col_map[g6] = best;
    }
    return col_map;
}

// ============================================================================
// 1. Extract Band-4 (400-499 nm): 477 nm O4 P^2 optical depth + 440/490 nm blue
// ============================================================================
inline bool extract_band4_o4(
    const std::string& l1b_b4_path,
    const std::string& ir_uvn_path,
    const std::string& l1b_b6_path,
    Band4Grid& out)
{
    auto t0 = std::chrono::steady_clock::now();
    // 1. Load BAND4_IRRADIANCE from IR_UVN
    hid_t fir = s5p_s3::open_h5_readonly(ir_uvn_path, H5P_DEFAULT);
    if (fir < 0) { fprintf(stderr, "[BD4-O4] Cannot open IR_UVN: %s\n", ir_uvn_path.c_str()); return false; }
    std::vector<hsize_t> di_e, di_w;
    std::vector<float> e_raw, we_raw;
    bool ok_ir = read_nd_f32(fir, "/BAND4_IRRADIANCE/STANDARD_MODE/OBSERVATIONS/irradiance", di_e, e_raw) &&
                 (read_nd_f32(fir, "/BAND4_IRRADIANCE/STANDARD_MODE/INSTRUMENT/calibrated_wavelength", di_w, we_raw) ||
                  read_nd_f32(fir, "/BAND4_IRRADIANCE/STANDARD_MODE/INSTRUMENT/nominal_wavelength", di_w, we_raw));
    H5Fclose(fir);
    if (!ok_ir || di_e.size() < 2) { fprintf(stderr, "[BD4-O4] Missing BAND4_IRRADIANCE\n"); return false; }
    int ir_ng = (int)di_e[di_e.size() - 2], ir_nc = (int)di_e[di_e.size() - 1];

    // 2. Open Band-4 L1B
    hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
    H5Pset_cache(fapl, 0, 521, 64 * 1024 * 1024, 0.75);
    hid_t f4 = s5p_s3::open_h5_readonly(l1b_b4_path, fapl);
    H5Pclose(fapl);
    if (f4 < 0) { fprintf(stderr, "[BD4-O4] Cannot open RA_BD4: %s\n", l1b_b4_path.c_str()); return false; }

    int ns = 0, ng4 = 0, ns2 = 0, ng2 = 0;
    std::vector<hsize_t> dw;
    std::vector<float> w4, lat4, lon4, sza4, vza4;
    bool ok = read_nd_f32(f4, "/BAND4_RADIANCE/STANDARD_MODE/INSTRUMENT/nominal_wavelength", dw, w4) &&
              read_2d_f32(f4, "/BAND4_RADIANCE/STANDARD_MODE/GEODATA/latitude", ns, ng4, lat4) &&
              read_2d_f32(f4, "/BAND4_RADIANCE/STANDARD_MODE/GEODATA/longitude", ns2, ng2, lon4) &&
              read_2d_f32(f4, "/BAND4_RADIANCE/STANDARD_MODE/GEODATA/solar_zenith_angle", ns2, ng2, sza4) &&
              read_2d_f32(f4, "/BAND4_RADIANCE/STANDARD_MODE/GEODATA/viewing_zenith_angle", ns2, ng2, vza4);
    float esd = 1.016f;
    if (ok && H5Lexists(f4, "/BAND4_RADIANCE/STANDARD_MODE/GEODATA/earth_sun_distance", H5P_DEFAULT) > 0) {
        hid_t ds = H5Dopen2(f4, "/BAND4_RADIANCE/STANDARD_MODE/GEODATA/earth_sun_distance", H5P_DEFAULT);
        H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &esd);
        H5Dclose(ds);
    }
    if (!ok || dw.size() < 2) { H5Fclose(f4); return false; }
    int nc4 = (int)dw[dw.size() - 1];
    double dau = (esd > 1e10f) ? ((double)esd / 1.495978707e11) : ((esd > 0.9f && esd < 1.1f) ? (double)esd : 1.0);
    const float dau2 = (float)(dau * dau);

    int ng6 = 448;
    std::vector<int> col_map = map_cols_to_b6(l1b_b6_path, ns, ng4, lat4, lon4, ng6);

    // Interpolate irradiance onto Band-4 nominal_wavelength & locate O4 (477nm) + blue windows
    std::vector<float> e4_interp((size_t)ng4 * nc4, 0.0f);
    struct Win4 { int c440_0, c440_1, c462_0, c462_1, c477_0, c477_1, c492_0, c492_1; };
    std::vector<Win4> wwin(ng4);
    std::vector<float> wx, ex; wx.reserve(ir_nc); ex.reserve(ir_nc);
    for (int g = 0; g < ng4; ++g) {
        const float* wg = w4.data() + (size_t)g * nc4;
        int gir = std::min(ir_ng - 1, g);
        const float* we = we_raw.data() + (size_t)gir * ir_nc;
        const float* ee = e_raw.data()  + (size_t)gir * ir_nc;
        wx.clear(); ex.clear();
        for (int c = 0; c < ir_nc; ++c) {
            if (std::isfinite(we[c]) && std::isfinite(ee[c]) && ee[c] > 0.0f && ee[c] < 1e10f) {
                wx.push_back(we[c]); ex.push_back(ee[c]);
            }
        }
        float* ed = e4_interp.data() + (size_t)g * nc4;
        if (wx.size() >= 2) {
            for (int c = 0; c < nc4; ++c) {
                float w = wg[c];
                if (w <= wx.front()) ed[c] = ex.front();
                else if (w >= wx.back()) ed[c] = ex.back();
                else {
                    auto it = std::lower_bound(wx.begin(), wx.end(), w);
                    size_t i1 = (size_t)(it - wx.begin()), i0 = (i1 > 0) ? (i1 - 1) : 0;
                    float t = (w - wx[i0]) / fmaxf(1e-7f, wx[i1] - wx[i0]);
                    ed[c] = (1.0f - t) * ex[i0] + t * ex[i1];
                }
            }
        }
        auto fr = [&](float a, float b, int& c0, int& c1) {
            c0 = nc4; c1 = -1;
            for (int c = 0; c < nc4; ++c) if (wg[c] >= a && wg[c] <= b) { if (c < c0) c0 = c; if (c > c1) c1 = c; }
            if (c0 > c1) { c0 = 0; c1 = 0; } else c1 += 1;
        };
        fr(438.0f, 444.0f, wwin[g].c440_0, wwin[g].c440_1);
        fr(459.0f, 464.0f, wwin[g].c462_0, wwin[g].c462_1);
        fr(474.5f, 480.5f, wwin[g].c477_0, wwin[g].c477_1);
        fr(489.5f, 495.0f, wwin[g].c492_0, wwin[g].c492_1);
    }

    out.n_scan = ns; out.n_gpx = ng6;
    out.feat4.assign((size_t)ns * ng6 * 4, NAN);

    hid_t d_rad = H5Dopen2(f4, "/BAND4_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance", H5P_DEFAULT);
    hid_t d_ql  = H5Dopen2(f4, "/BAND4_RADIANCE/STANDARD_MODE/OBSERVATIONS/quality_level", H5P_DEFAULT);
    if (d_rad < 0 || d_ql < 0) { if (d_rad >= 0) H5Dclose(d_rad); if (d_ql >= 0) H5Dclose(d_ql); H5Fclose(f4); return false; }

    std::vector<int> sunlit;
    for (int sc = 0; sc < ns; ++sc) {
        for (int g = 0; g < ng4; g += 4) {
            size_t k = (size_t)sc * ng4 + g;
            float sz = sza4[k];
            if (sz >= 0.0f && sz < 78.0f &&
                (!s5p_h5::g_cli_bbox.enabled || s5p_h5::g_cli_bbox.contains(lat4[k], lon4[k], 0.6f))) {
                sunlit.push_back(sc); break;
            }
        }
    }

    const int n_th = 8, BATCH = 128;
    struct Job { int sc; std::vector<uint8_t> rraw, qraw; uint32_t rf = 0, qf = 0; bool ok = false; };
    std::vector<Job> jobs(BATCH);
    size_t n_valid = 0;
    std::vector<size_t> t_cnt(n_th, 0);

    for (size_t b0 = 0; b0 < sunlit.size(); b0 += BATCH) {
        int nb = (int)std::min((size_t)BATCH, sunlit.size() - b0);
        for (int k = 0; k < nb; ++k) {
            int sc = sunlit[b0 + k];
            jobs[k].sc = sc; jobs[k].ok = false;
            hsize_t off[4] = {0, (hsize_t)sc, 0, 0}, rsz = 0, qsz = 0;
            if (H5Dget_chunk_storage_size(d_rad, off, &rsz) >= 0 && rsz > 0 &&
                H5Dget_chunk_storage_size(d_ql,  off, &qsz) >= 0 && qsz > 0) {
                jobs[k].rraw.resize(rsz); jobs[k].qraw.resize(qsz);
                if (H5Dread_chunk(d_rad, H5P_DEFAULT, off, &jobs[k].rf, jobs[k].rraw.data()) >= 0 &&
                    H5Dread_chunk(d_ql,  H5P_DEFAULT, off, &jobs[k].qf, jobs[k].qraw.data()) >= 0)
                    jobs[k].ok = true;
            }
        }
        std::vector<std::thread> ths;
        for (int t = 0; t < n_th; ++t) {
            ths.emplace_back([&, t, nb]() {
                std::vector<float> rad((size_t)ng4 * nc4);
                std::vector<uint8_t> ql((size_t)ng4 * nc4);
                for (int k = t; k < nb; k += n_th) {
                    if (!jobs[k].ok) continue;
                    uLongf rlen = (uLongf)(rad.size() * sizeof(float)), qlen = (uLongf)ql.size();
                    if (uncompress((Bytef*)rad.data(), &rlen, jobs[k].rraw.data(), (uLong)jobs[k].rraw.size()) != Z_OK) continue;
                    if (uncompress((Bytef*)ql.data(),  &qlen, jobs[k].qraw.data(), (uLong)jobs[k].qraw.size()) != Z_OK) continue;
                    int sc = jobs[k].sc;
                    for (int g6 = 0; g6 < ng6; ++g6) {
                        int g = col_map[g6];
                        size_t i4 = (size_t)sc * ng4 + g;
                        float sz = sza4[i4], vz = vza4[i4];
                        if (!(sz >= 0.0f && sz < 76.0f && vz >= 0.0f && vz < 76.0f)) continue;
                        float mu0 = fmaxf(0.15f, cosf(sz * 0.01745329252f));
                        float muv = fmaxf(0.15f, cosf(vz * 0.01745329252f));
                        float amf = 1.0f / mu0 + 1.0f / muv;
                        float sc_r = 3.14159265359f * dau2 / mu0;
                        const float* rr = rad.data() + (size_t)g * nc4;
                        const uint8_t* qq = ql.data() + (size_t)g * nc4;
                        const float* ee = e4_interp.data() + (size_t)g * nc4;
                        const Win4& w = wwin[g];
                        auto avg = [&](int c0, int c1) -> float {
                            float s = 0.0f; int n = 0;
                            for (int c = c0; c < c1; ++c)
                                if (qq[c] >= 50 && rr[c] > 0.0f && rr[c] < 1e20f && ee[c] > 0.0f) { s += rr[c] / ee[c]; ++n; }
                            return (n >= 2) ? (s / (float)n) * sc_r : -1.0f;
                        };
                        float r440 = avg(w.c440_0, w.c440_1);
                        float r462 = avg(w.c462_0, w.c462_1);
                        float r477 = avg(w.c477_0, w.c477_1);
                        float r492 = avg(w.c492_0, w.c492_1);
                        if (r440 > 0.0f && r462 > 0.0f && r477 > 0.0f && r492 > 0.0f) {
                            // Linear baseline at 477.5 nm between 461.5 nm and 492.25 nm (weight 0.520)
                            float r_base = 0.480f * r462 + 0.520f * r492;
                            float tau_o4 = -logf(fminf(1.2f, fmaxf(0.2f, r477 / fmaxf(1e-4f, r_base)))) / amf;
                            float* dst = out.feat4.data() + ((size_t)sc * ng6 + g6) * 4;
                            dst[0] = r440;
                            dst[1] = r492;
                            dst[2] = (r492 - r440) / fmaxf(0.02f, r440);
                            dst[3] = tau_o4;
                            ++t_cnt[t];
                        }
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
    }
    for (int t = 0; t < n_th; ++t) n_valid += t_cnt[t];
    H5Dclose(d_rad); H5Dclose(d_ql); H5Fclose(f4);
    out.loaded = (n_valid > 0);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[BD4-O4] Native 8T C++ extracted %zu sunlit 477nm-O4 + blue pixels (%dx%d -> %d) in %.2fs!\n",
           n_valid, ns, ng4, ng6, dt);
    return out.loaded;
}

// ============================================================================
// 2. Extract Band-7 (2300-2343 nm SWIR): 2.3um continuum + 2324-2334nm CO+CH4
// ============================================================================
inline bool extract_band7_swir(
    const std::string& l1b_b7_path,
    const std::string& ir_sir_path,
    const std::string& l1b_b6_path,
    Band7Grid& out)
{
    auto t0 = std::chrono::steady_clock::now();
    hid_t fir = s5p_s3::open_h5_readonly(ir_sir_path, H5P_DEFAULT);
    if (fir < 0) { fprintf(stderr, "[BD7-SWIR] Cannot open IR_SIR: %s\n", ir_sir_path.c_str()); return false; }
    std::vector<hsize_t> di_e, di_w;
    std::vector<float> e_raw, we_raw;
    bool ok_ir = read_nd_f32(fir, "/BAND7_IRRADIANCE/STANDARD_MODE/OBSERVATIONS/irradiance", di_e, e_raw) &&
                 (read_nd_f32(fir, "/BAND7_IRRADIANCE/STANDARD_MODE/INSTRUMENT/calibrated_wavelength", di_w, we_raw) ||
                  read_nd_f32(fir, "/BAND7_IRRADIANCE/STANDARD_MODE/INSTRUMENT/nominal_wavelength", di_w, we_raw));
    H5Fclose(fir);
    if (!ok_ir || di_e.size() < 2) { fprintf(stderr, "[BD7-SWIR] Missing BAND7_IRRADIANCE\n"); return false; }
    int ir_ng = (int)di_e[di_e.size() - 2], ir_nc = (int)di_e[di_e.size() - 1];

    hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
    H5Pset_cache(fapl, 0, 521, 64 * 1024 * 1024, 0.75);
    hid_t f7 = s5p_s3::open_h5_readonly(l1b_b7_path, fapl);
    H5Pclose(fapl);
    if (f7 < 0) { fprintf(stderr, "[BD7-SWIR] Cannot open RA_BD7: %s\n", l1b_b7_path.c_str()); return false; }

    int ns = 0, ng7 = 0, ns2 = 0, ng2 = 0;
    std::vector<hsize_t> dw;
    std::vector<float> w7, lat7, lon7, sza7, vza7;
    bool ok = read_nd_f32(f7, "/BAND7_RADIANCE/STANDARD_MODE/INSTRUMENT/nominal_wavelength", dw, w7) &&
              read_2d_f32(f7, "/BAND7_RADIANCE/STANDARD_MODE/GEODATA/latitude", ns, ng7, lat7) &&
              read_2d_f32(f7, "/BAND7_RADIANCE/STANDARD_MODE/GEODATA/longitude", ns2, ng2, lon7) &&
              read_2d_f32(f7, "/BAND7_RADIANCE/STANDARD_MODE/GEODATA/solar_zenith_angle", ns2, ng2, sza7) &&
              read_2d_f32(f7, "/BAND7_RADIANCE/STANDARD_MODE/GEODATA/viewing_zenith_angle", ns2, ng2, vza7);
    float esd = 1.016f;
    if (ok && H5Lexists(f7, "/BAND7_RADIANCE/STANDARD_MODE/GEODATA/earth_sun_distance", H5P_DEFAULT) > 0) {
        hid_t ds = H5Dopen2(f7, "/BAND7_RADIANCE/STANDARD_MODE/GEODATA/earth_sun_distance", H5P_DEFAULT);
        H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, &esd);
        H5Dclose(ds);
    }
    if (!ok || dw.size() < 2) { H5Fclose(f7); return false; }
    int nc7 = (int)dw[dw.size() - 1];
    double dau = (esd > 1e10f) ? ((double)esd / 1.495978707e11) : ((esd > 0.9f && esd < 1.1f) ? (double)esd : 1.0);
    const float dau2 = (float)(dau * dau);

    int ng6 = 448;
    std::vector<int> col_map = map_cols_to_b6(l1b_b6_path, ns, ng7, lat7, lon7, ng6);

    // Interpolate irradiance onto Band-7 wavelengths & locate SWIR continuum (2311-2316nm) + CO band (2324-2334nm)
    std::vector<float> e7_interp((size_t)ng7 * nc7, 0.0f);
    struct Win7 { int c13_0, c13_1, cco_0, cco_1; };
    std::vector<Win7> wwin(ng7);
    std::vector<float> wx, ex; wx.reserve(ir_nc); ex.reserve(ir_nc);
    for (int g = 0; g < ng7; ++g) {
        const float* wg = w7.data() + (size_t)g * nc7;
        int gir = std::min(ir_ng - 1, g);
        const float* we = we_raw.data() + (size_t)gir * ir_nc;
        const float* ee = e_raw.data()  + (size_t)gir * ir_nc;
        wx.clear(); ex.clear();
        for (int c = 0; c < ir_nc; ++c) {
            if (std::isfinite(we[c]) && std::isfinite(ee[c]) && ee[c] > 0.0f && ee[c] < 1e10f) {
                wx.push_back(we[c]); ex.push_back(ee[c]);
            }
        }
        float* ed = e7_interp.data() + (size_t)g * nc7;
        if (wx.size() >= 2) {
            for (int c = 0; c < nc7; ++c) {
                float w = wg[c];
                if (w <= wx.front()) ed[c] = ex.front();
                else if (w >= wx.back()) ed[c] = ex.back();
                else {
                    auto it = std::lower_bound(wx.begin(), wx.end(), w);
                    size_t i1 = (size_t)(it - wx.begin()), i0 = (i1 > 0) ? (i1 - 1) : 0;
                    float t = (w - wx[i0]) / fmaxf(1e-7f, wx[i1] - wx[i0]);
                    ed[c] = (1.0f - t) * ex[i0] + t * ex[i1];
                }
            }
        }
        auto fr = [&](float a, float b, int& c0, int& c1) {
            c0 = nc7; c1 = -1;
            for (int c = 0; c < nc7; ++c) if (wg[c] >= a && wg[c] <= b) { if (c < c0) c0 = c; if (c > c1) c1 = c; }
            if (c0 > c1) { c0 = 0; c1 = 0; } else c1 += 1;
        };
        fr(2310.5f, 2315.5f, wwin[g].c13_0, wwin[g].c13_1);
        fr(2324.0f, 2334.0f, wwin[g].cco_0, wwin[g].cco_1);
    }

    out.n_scan = ns; out.n_gpx = ng6;
    out.feat2.assign((size_t)ns * ng6 * 2, NAN);

    hid_t d_rad = H5Dopen2(f7, "/BAND7_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance", H5P_DEFAULT);
    hid_t d_ql  = H5Dopen2(f7, "/BAND7_RADIANCE/STANDARD_MODE/OBSERVATIONS/quality_level", H5P_DEFAULT);
    if (d_rad < 0 || d_ql < 0) { if (d_rad >= 0) H5Dclose(d_rad); if (d_ql >= 0) H5Dclose(d_ql); H5Fclose(f7); return false; }

    std::vector<int> sunlit;
    for (int sc = 0; sc < ns; ++sc) {
        for (int g = 0; g < ng7; g += 4) {
            size_t k = (size_t)sc * ng7 + g;
            float sz = sza7[k];
            if (sz >= 0.0f && sz < 78.0f &&
                (!s5p_h5::g_cli_bbox.enabled || s5p_h5::g_cli_bbox.contains(lat7[k], lon7[k], 0.6f))) {
                sunlit.push_back(sc); break;
            }
        }
    }

    const int n_th = 8, BATCH = 128;
    struct Job { int sc; std::vector<uint8_t> rraw, qraw; uint32_t rf = 0, qf = 0; bool ok = false; };
    std::vector<Job> jobs(BATCH);
    size_t n_valid = 0;
    std::vector<size_t> t_cnt(n_th, 0);

    for (size_t b0 = 0; b0 < sunlit.size(); b0 += BATCH) {
        int nb = (int)std::min((size_t)BATCH, sunlit.size() - b0);
        for (int k = 0; k < nb; ++k) {
            int sc = sunlit[b0 + k];
            jobs[k].sc = sc; jobs[k].ok = false;
            hsize_t off[4] = {0, (hsize_t)sc, 0, 0}, rsz = 0, qsz = 0;
            if (H5Dget_chunk_storage_size(d_rad, off, &rsz) >= 0 && rsz > 0 &&
                H5Dget_chunk_storage_size(d_ql,  off, &qsz) >= 0 && qsz > 0) {
                jobs[k].rraw.resize(rsz); jobs[k].qraw.resize(qsz);
                if (H5Dread_chunk(d_rad, H5P_DEFAULT, off, &jobs[k].rf, jobs[k].rraw.data()) >= 0 &&
                    H5Dread_chunk(d_ql,  H5P_DEFAULT, off, &jobs[k].qf, jobs[k].qraw.data()) >= 0)
                    jobs[k].ok = true;
            }
        }
        std::vector<std::thread> ths;
        for (int t = 0; t < n_th; ++t) {
            ths.emplace_back([&, t, nb]() {
                std::vector<float> rad((size_t)ng7 * nc7);
                std::vector<uint8_t> ql((size_t)ng7 * nc7);
                for (int k = t; k < nb; k += n_th) {
                    if (!jobs[k].ok) continue;
                    uLongf rlen = (uLongf)(rad.size() * sizeof(float)), qlen = (uLongf)ql.size();
                    if (uncompress((Bytef*)rad.data(), &rlen, jobs[k].rraw.data(), (uLong)jobs[k].rraw.size()) != Z_OK) continue;
                    if (uncompress((Bytef*)ql.data(),  &qlen, jobs[k].qraw.data(), (uLong)jobs[k].qraw.size()) != Z_OK) continue;
                    int sc = jobs[k].sc;
                    // Compute per-g7 first (215 cols), then broadcast to mapped g6 (448 cols)
                    float r13_row[256], tco_row[256];
                    for (int g = 0; g < ng7; ++g) {
                        r13_row[g] = NAN; tco_row[g] = NAN;
                        size_t i7 = (size_t)sc * ng7 + g;
                        float sz = sza7[i7], vz = vza7[i7];
                        if (!(sz >= 0.0f && sz < 76.0f && vz >= 0.0f && vz < 76.0f)) continue;
                        float mu0 = fmaxf(0.15f, cosf(sz * 0.01745329252f));
                        float muv = fmaxf(0.15f, cosf(vz * 0.01745329252f));
                        float amf = 1.0f / mu0 + 1.0f / muv;
                        float sc_r = 3.14159265359f * dau2 / mu0;
                        const float* rr = rad.data() + (size_t)g * nc7;
                        const uint8_t* qq = ql.data() + (size_t)g * nc7;
                        const float* ee = e7_interp.data() + (size_t)g * nc7;
                        const Win7& w = wwin[g];
                        // Use upper-75th percentile of 2310.5-2315.5 nm (avoids narrow CH4/H2O lines -> clean SWIR continuum!)
                        float cvals[64]; int nc_ok = 0;
                        for (int c = w.c13_0; c < w.c13_1 && nc_ok < 64; ++c) {
                            if (qq[c] >= 50 && rr[c] > 0.0f && rr[c] < 1e20f && ee[c] > 0.0f)
                                cvals[nc_ok++] = (rr[c] / ee[c]) * sc_r;
                        }
                        if (nc_ok < 3) continue;
                        std::sort(cvals, cvals + nc_ok);
                        float r13 = cvals[(nc_ok * 3) / 4];
                        if (r13 <= 0.001f || r13 > 1.2f) continue;
                        float sum_co = 0.0f; int n_co = 0;
                        for (int c = w.cco_0; c < w.cco_1; ++c) {
                            if (qq[c] >= 50 && rr[c] > 0.0f && rr[c] < 1e20f && ee[c] > 0.0f) {
                                sum_co += (rr[c] / ee[c]) * sc_r; ++n_co;
                            }
                        }
                        r13_row[g] = r13;
                        if (n_co >= 5 && sum_co > 0.0f) {
                            float rco = sum_co / (float)n_co;
                            tco_row[g] = -logf(fminf(1.2f, fmaxf(0.05f, rco / r13))) / amf;
                        }
                    }
                    for (int g6 = 0; g6 < ng6; ++g6) {
                        int g = col_map[g6];
                        if (std::isfinite(r13_row[g])) {
                            float* dst = out.feat2.data() + ((size_t)sc * ng6 + g6) * 2;
                            dst[0] = r13_row[g];
                            dst[1] = tco_row[g];
                            ++t_cnt[t];
                        }
                    }
                }
            });
        }
        for (auto& th : ths) th.join();
    }
    for (int t = 0; t < n_th; ++t) n_valid += t_cnt[t];
    H5Dclose(d_rad); H5Dclose(d_ql); H5Fclose(f7);
    out.loaded = (n_valid > 0);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[BD7-SWIR] Native 8T C++ extracted %zu sunlit 2.3um SWIR + CO pixels (%dx%d -> %d) in %.2fs!\n",
           n_valid, ns, ng7, ng6, dt);
    return out.loaded;
}

} // namespace s5p_b47
