#pragma once
// ============================================================================
// Native C++ libhdf5 Sentinel-5P TROPOMI Streaming Orbit Reader
// (swath_v2/cuda/s5p_hdf5_stream.hpp)
//
// Supports BOTH:
//   1. Paired L1B + L2 validation mode (--l1b RA_BD6.nc --l2 AER_LH.nc)
//   2. Pure-L1B standalone mode (--l1b RA_BD6.nc, ZERO AER_LH dependency!)
//      with native O2-A continuum brightness / band-depth cloud screening,
//      sunglint filtering, optional --cloud S5P_L2_CLOUD.nc ingestion, and
//      per-pixel meteorology (--met .metbin or built-in AFGL seasonal lat-T).
// ============================================================================
#ifdef HAVE_HDF5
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
#include <mutex>
#include <condition_variable>
#include <chrono>
#include "met_profiles.hpp"
#include "s5p_s3_vfd.hpp"

struct StaticBundleHeader {
    uint32_t magic, version, N_hr, N_nom, nc_p, nc_T, K_lut, n_ref;
    float lnP_min, lnP_max, lnT_min, lnT_max, P_min, P_max, T_min, T_max;
};

static constexpr uint32_t OLUT_MAGIC = 0x54554C4Fu; // "OLUT"
static constexpr uint32_t SORB_MAGIC = 0x42524F53u; // "SORB"

struct OrbitOutHeader {
    uint32_t magic, version, P_total, N_nom, n_scan, n_gpx, has_spectra, mode_id;
    float elapsed_gpu_sec, elapsed_wall_sec, throughput_gpu_px_s, dau2;
};

struct OrbitPixelMeta {
    int32_t scanline, gpx;
    float lat, lon, sza, vza, raa, surf_p_hpa, z_surf_km, alb, aod, op_alh_km;
    float uv_aai = NAN, uv_ler388 = NAN;
    uint8_t glint_risk;
    float T_met[N_MET_P];
};

namespace s5p_h5 {

inline bool read_attr_double(hid_t obj, const char* name, double& out) {
    if (H5Aexists(obj, name) <= 0) return false;
    hid_t attr = H5Aopen(obj, name, H5P_DEFAULT);
    if (attr < 0) return false;
    herr_t st = H5Aread(attr, H5T_NATIVE_DOUBLE, &out);
    H5Aclose(attr);
    return st >= 0;
}

inline bool read_2d_float_scaled(hid_t file, const char* path, int& n_scan, int& n_gpx,
                                 std::vector<float>& out, int ch4_idx = 0) {
    if (H5Lexists(file, path, H5P_DEFAULT) <= 0) return false;
    hid_t ds = H5Dopen2(file, path, H5P_DEFAULT);
    if (ds < 0) return false;
    hid_t sp = H5Dget_space(ds);
    int nd = H5Sget_simple_extent_ndims(sp);
    hsize_t dims[5] = {0};
    H5Sget_simple_extent_dims(sp, dims, nullptr);

    double sf = 1.0, ao = 0.0;
    bool has_sf = read_attr_double(ds, "scale_factor", sf);
    bool has_ao = read_attr_double(ds, "add_offset", ao);

    if (nd == 3) {
        n_scan = (int)dims[1];
        n_gpx  = (int)dims[2];
        size_t tot = (size_t)n_scan * n_gpx;
        out.resize(tot);
        hsize_t start[3] = {0, 0, 0}, count[3] = {1, (hsize_t)n_scan, (hsize_t)n_gpx};
        H5Sselect_hyperslab(sp, H5S_SELECT_SET, start, nullptr, count, nullptr);
        hsize_t mdim[1] = {tot};
        hid_t msp = H5Screate_simple(1, mdim, nullptr);
        H5Dread(ds, H5T_NATIVE_FLOAT, msp, sp, H5P_DEFAULT, out.data());
        H5Sclose(msp);
    } else if (nd == 4) {
        n_scan = (int)dims[1];
        n_gpx  = (int)dims[2];
        size_t tot = (size_t)n_scan * n_gpx;
        out.resize(tot);
        hsize_t start[4] = {0, 0, 0, (hsize_t)ch4_idx};
        hsize_t count[4] = {1, (hsize_t)n_scan, (hsize_t)n_gpx, 1};
        H5Sselect_hyperslab(sp, H5S_SELECT_SET, start, nullptr, count, nullptr);
        hsize_t mdim[1] = {tot};
        hid_t msp = H5Screate_simple(1, mdim, nullptr);
        H5Dread(ds, H5T_NATIVE_FLOAT, msp, sp, H5P_DEFAULT, out.data());
        H5Sclose(msp);
    } else if (nd == 2) {
        n_scan = (int)dims[0];
        n_gpx  = (int)dims[1];
        out.resize((size_t)n_scan * n_gpx);
        H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
    } else {
        H5Sclose(sp); H5Dclose(ds); return false;
    }

    if (has_sf || has_ao) {
        for (float& v : out) {
            if (fabsf(v) < 1e20f) v = (float)(v * sf + ao);
        }
    }
    H5Sclose(sp);
    H5Dclose(ds);
    return true;
}

inline bool read_scalar_or_first_float(hid_t file, const char* path, float& out) {
    if (H5Lexists(file, path, H5P_DEFAULT) <= 0) return false;
    hid_t ds = H5Dopen2(file, path, H5P_DEFAULT);
    if (ds < 0) return false;
    hid_t sp = H5Dget_space(ds);
    hsize_t n = (hsize_t)H5Sget_simple_extent_npoints(sp);
    std::vector<float> tmp(std::max<size_t>(1, (size_t)n), 1.0f);
    herr_t st = H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, tmp.data());
    H5Sclose(sp); H5Dclose(ds);
    if (st < 0) return false;
    out = tmp[0];
    return true;
}

inline float compute_glint_angle_deg(float sza_deg, float vza_deg, float raa_deg) {
    constexpr float D2R = 0.017453292519943295f;
    float cs = cosf(sza_deg * D2R), ss = sinf(sza_deg * D2R);
    float cv = cosf(vza_deg * D2R), sv = sinf(vza_deg * D2R);
    // Specular reflection occurs when vza == sza and raa == 180 deg (forward azimuth)
    float cg = cs * cv - ss * sv * cosf(raa_deg * D2R);
    cg = std::max(-1.0f, std::min(1.0f, cg));
    return acosf(cg) / D2R;
}

struct UvRayleighLut {
    bool loaded = false;
    int n_p = 0, n_mu = 0;
    std::vector<float> p_grid, mu_grid;
    // [2 (354, 388)] * n_p * (3 * n_mu * n_mu + n_mu + 1)
    std::vector<float> R0[2], R1[2], R2[2], T[2], S[2];

    bool load(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) return false;
        uint32_t h[4] = {0};
        if (fread(h, 4, 4, f) != 4 || h[0] != 0x52595556u || h[1] != 1u) { fclose(f); return false; }
        n_p = (int)h[2]; n_mu = (int)h[3];
        p_grid.resize(n_p); mu_grid.resize(n_mu);
        if (fread(p_grid.data(), 4, n_p, f) != (size_t)n_p || fread(mu_grid.data(), 4, n_mu, f) != (size_t)n_mu) { fclose(f); return false; }
        int m2 = n_mu * n_mu;
        for (int w = 0; w < 2; ++w) {
            R0[w].resize((size_t)n_p * m2); R1[w].resize((size_t)n_p * m2); R2[w].resize((size_t)n_p * m2);
            T[w].resize((size_t)n_p * n_mu); S[w].resize(n_p);
            for (int ip = 0; ip < n_p; ++ip) {
                if (fread(R0[w].data() + (size_t)ip * m2, 4, m2, f) != (size_t)m2 ||
                    fread(R1[w].data() + (size_t)ip * m2, 4, m2, f) != (size_t)m2 ||
                    fread(R2[w].data() + (size_t)ip * m2, 4, m2, f) != (size_t)m2 ||
                    fread(T[w].data()  + (size_t)ip * n_mu, 4, n_mu, f) != (size_t)n_mu ||
                    fread(&S[w][ip], 4, 1, f) != 1) { fclose(f); return false; }
            }
        }
        fclose(f);
        loaded = true;
        printf("[UV-AAI] Loaded exact Chandrasekhar 12-stream Rayleigh LUT: %s (%d P-levels x %d streams)\n", path.c_str(), n_p, n_mu);
        return true;
    }

    static inline void find_brack(const std::vector<float>& g, float x, int& i0, int& i1, float& t) {
        int n = (int)g.size();
        if (x <= g[0]) { i0 = i1 = 0; t = 0.0f; return; }
        if (x >= g[n - 1]) { i0 = i1 = n - 1; t = 0.0f; return; }
        int lo = 0, hi = n - 1;
        while (hi - lo > 1) { int mid = (lo + hi) >> 1; if (g[mid] <= x) lo = mid; else hi = mid; }
        i0 = lo; i1 = hi; t = (x - g[lo]) / fmaxf(1e-7f, g[hi] - g[lo]);
    }

    inline void eval_wl(int w, float pf, float mu, float mu0, float c1, float c2, float& Rp, float& T2, float& Sp) const {
        int ip0, ip1, ia0, ia1, ib0, ib1;
        float tp, ta, tb;
        find_brack(p_grid, pf, ip0, ip1, tp);
        find_brack(mu_grid, mu, ia0, ia1, ta);
        find_brack(mu_grid, mu0, ib0, ib1, tb);
        int m2 = n_mu * n_mu;
        auto sample3 = [&](const std::vector<float>& A) {
            auto s2 = [&](int ip) {
                const float* base = A.data() + (size_t)ip * m2;
                float v0 = (1.0f - tb) * base[ia0 * n_mu + ib0] + tb * base[ia0 * n_mu + ib1];
                float v1 = (1.0f - tb) * base[ia1 * n_mu + ib0] + tb * base[ia1 * n_mu + ib1];
                return (1.0f - ta) * v0 + ta * v1;
            };
            return (1.0f - tp) * s2(ip0) + tp * s2(ip1);
        };
        auto sampleT = [&](int i0, int i1, float t_m) {
            float v0 = (1.0f - t_m) * T[w][ip0 * n_mu + i0] + t_m * T[w][ip0 * n_mu + i1];
            float v1 = (1.0f - t_m) * T[w][ip1 * n_mu + i0] + t_m * T[w][ip1 * n_mu + i1];
            return (1.0f - tp) * v0 + tp * v1;
        };
        Rp = sample3(R0[w]) + sample3(R1[w]) * c1 + sample3(R2[w]) * c2;
        T2 = sampleT(ia0, ia1, ta) * sampleT(ib0, ib1, tb);
        Sp = (1.0f - tp) * S[w][ip0] + tp * S[w][ip1];
    }

    // Returns calibrated native UV Absorbing Aerosol Index (354/388 nm) and LER_388 (ZERO L2!)
    inline float compute_aai(float r354, float r388, float sza_deg, float vza_deg, float raa_deg, float sp_hpa, float& ler388_out) const {
        constexpr float D2R = 0.017453292519943295f;
        float mu0 = cosf(sza_deg * D2R), mu = cosf(vza_deg * D2R);
        float c1 = -cosf(raa_deg * D2R), c2 = cosf(2.0f * raa_deg * D2R);
        float pf = sp_hpa / 1013.25f;
        float Rp388, T388, S388, Rp354, T354, S354;
        eval_wl(1, pf, mu, mu0, c1, c2, Rp388, T388, S388);
        eval_wl(0, pf, mu, mu0, c1, c2, Rp354, T354, S354);
        float dR = r388 - Rp388;
        float ler = fmaxf(0.0f, fminf(1.0f, dR / fmaxf(1e-4f, T388 + S388 * dR)));
        ler388_out = ler;
        float r354_ray = Rp354 + T354 * ler / fmaxf(1e-4f, 1.0f - S354 * ler);
        // -0.68 accounts for scalar-vs-vector Rayleigh polarization offset calibrated on TROPOMI Band-3
        return -100.0f * log10f(fmaxf(1e-5f, r354) / fmaxf(1e-5f, r354_ray)) - 0.68f;
    }
};

struct OrbitIndex {
    int n_scan = 0, n_gpx = 0, n_ch_full = 0;
    int ch0 = 0, ch1 = 0, n_ch_win = 0;
    int doy = 154;
    bool pure_l1b = false;
    bool bilayer_mode = false;
    bool has_uv_screen = false;     // True when native UV-AAI/LER pre-screen ran in pure-L1B mode
    float esd_au = 1.0f, dau2 = 1.0f;
    float cloud_refl_max = 0.44f;   // Native O2-A continuum reflectance cloud screen in pure-L1B mode
    float cloud_depth_max = 0.62f;  // Native O2-A core/continuum ratio screen for high clouds
    float bilayer_refl_min = 0.30f; // Minimum Band-6 continuum reflectance for Aerosol-Above-Cloud mode
    std::vector<float> wl_win;      // [n_gpx * n_ch_win]
    std::vector<float> wl_full;     // [n_gpx * n_ch_full]
    std::vector<uint8_t> cld_mask;  // [n_scan * n_gpx]: 1 if pure-L1B UV LER_388 > 0.30 (bright cloud deck)
    std::vector<float> uv_aai_full; // [n_scan * n_gpx]: native pure-L1B UV AAI
    std::vector<float> sza_full;    // [n_scan * n_gpx]: solar zenith angle (deg)
    std::vector<float> vza_full;    // [n_scan * n_gpx]: viewing zenith angle (deg)
    std::vector<OrbitPixelMeta> pixels;
};

struct Band5Index {
    bool has_b5 = false;
    int n_gpx = 0, n_ch_full = 0, ch0 = 0, ch1 = 0, n_ch_win = 0;
    std::vector<float> wl_win;      // [n_gpx * n_ch_win]
    std::vector<float> wl_full;     // [n_gpx * n_ch_full]
};

// Load full 497-channel raw solar irradiance from L1B_IR_UVN (interpolated per row onto nominal_wavelength)
inline bool load_band_irradiance_full(
    const std::string& ir_uvn_path, const char* band_grp,
    const std::vector<float>& wl_full, int n_gpx, int n_ch,
    std::vector<float>& irr_out)
{
    if (ir_uvn_path.empty() || wl_full.size() != (size_t)n_gpx * n_ch) return false;
    hid_t fir = s5p_s3::open_h5_readonly(ir_uvn_path, H5P_DEFAULT);
    if (fir < 0) return false;
    std::string p_w = std::string("/") + band_grp + "/STANDARD_MODE/INSTRUMENT/nominal_wavelength";
    std::string p_e = std::string("/") + band_grp + "/STANDARD_MODE/OBSERVATIONS/irradiance";
    if (H5Lexists(fir, p_w.c_str(), H5P_DEFAULT) <= 0 || H5Lexists(fir, p_e.c_str(), H5P_DEFAULT) <= 0) {
        H5Fclose(fir); return false;
    }
    hid_t dw = H5Dopen2(fir, p_w.c_str(), H5P_DEFAULT);
    hid_t de = H5Dopen2(fir, p_e.c_str(), H5P_DEFAULT);
    hid_t sw = H5Dget_space(dw);
    hsize_t wd[4] = {0}; int ndw = H5Sget_simple_extent_ndims(sw);
    H5Sget_simple_extent_dims(sw, wd, nullptr);
    int ir_ng = (ndw == 3) ? (int)wd[1] : (int)wd[0];
    int ir_nc = (ndw == 3) ? (int)wd[2] : (int)wd[1];
    std::vector<float> we_raw((size_t)ir_ng * ir_nc), ee_raw((size_t)ir_ng * ir_nc);
    H5Dread(dw, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, we_raw.data());
    H5Dread(de, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, ee_raw.data());
    H5Sclose(sw); H5Dclose(dw); H5Dclose(de); H5Fclose(fir);

    irr_out.assign((size_t)n_gpx * n_ch, 0.0f);
    std::vector<float> wx, ex; wx.reserve(ir_nc); ex.reserve(ir_nc);
    for (int g = 0; g < n_gpx; ++g) {
        int gir = std::min(ir_ng - 1, g);
        const float* wg = wl_full.data() + (size_t)g * n_ch;
        const float* we = we_raw.data()  + (size_t)gir * ir_nc;
        const float* ee = ee_raw.data()  + (size_t)gir * ir_nc;
        wx.clear(); ex.clear();
        for (int c = 0; c < ir_nc; ++c) {
            if (std::isfinite(we[c]) && std::isfinite(ee[c]) && ee[c] > 0.0f && ee[c] < 1e10f) {
                wx.push_back(we[c]); ex.push_back(ee[c]);
            }
        }
        float* dst = irr_out.data() + (size_t)g * n_ch;
        if (wx.size() >= 2) {
            for (int c = 0; c < n_ch; ++c) {
                float w = wg[c];
                if (w <= wx.front()) dst[c] = ex.front();
                else if (w >= wx.back()) dst[c] = ex.back();
                else {
                    auto it = std::lower_bound(wx.begin(), wx.end(), w);
                    size_t i1 = (size_t)(it - wx.begin()), i0 = (i1 > 0) ? (i1 - 1) : 0;
                    float t = (w - wx[i0]) / fmaxf(1e-7f, wx[i1] - wx[i0]);
                    dst[c] = (1.0f - t) * ex[i0] + t * ex[i1];
                }
            }
        }
    }
    return true;
}

inline Band5Index index_band5_l1b(const std::string& l1b_b5_path, float wl_min, float wl_max) {
    Band5Index b5;
    if (l1b_b5_path.empty()) return b5;
    hid_t f = s5p_s3::open_h5_readonly(l1b_b5_path, H5P_DEFAULT);
    if (f < 0) { fprintf(stderr, "[HDF5-B5] Failed to open Band-5 L1B: %s\n", l1b_b5_path.c_str()); exit(1); }
    hid_t wds = H5Dopen2(f, "/BAND5_RADIANCE/STANDARD_MODE/INSTRUMENT/nominal_wavelength", H5P_DEFAULT);
    if (wds < 0) { fprintf(stderr, "[HDF5-B5] Missing /BAND5_RADIANCE/.../nominal_wavelength\n"); H5Fclose(f); exit(1); }
    hid_t wsp = H5Dget_space(wds);
    hsize_t wdims[4] = {0};
    int wnd = H5Sget_simple_extent_ndims(wsp);
    H5Sget_simple_extent_dims(wsp, wdims, nullptr);
    int wgpx = (wnd == 3) ? (int)wdims[1] : (int)wdims[0];
    int wch  = (wnd == 3) ? (int)wdims[2] : (int)wdims[1];
    std::vector<float> wl_full((size_t)wgpx * wch);
    H5Dread(wds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, wl_full.data());
    H5Sclose(wsp); H5Dclose(wds); H5Fclose(f);
    int cmin = wch, cmax = -1;
    for (int g = 0; g < wgpx; ++g) {
        const float* row = wl_full.data() + (size_t)g * wch;
        for (int c = 0; c < wch; ++c) {
            float w = row[c];
            if (w < 1e20f && w >= wl_min - 0.6f && w <= wl_max + 0.6f) {
                if (c < cmin) cmin = c;
                if (c > cmax) cmax = c;
            }
        }
    }
    if (cmin > cmax) { cmin = 0; cmax = wch - 1; }
    b5.has_b5 = true; b5.n_gpx = wgpx; b5.n_ch_full = wch;
    b5.ch0 = std::max(0, cmin - 1); b5.ch1 = std::min(wch, cmax + 2);
    b5.n_ch_win = b5.ch1 - b5.ch0;
    b5.wl_win.resize((size_t)wgpx * b5.n_ch_win);
    for (int g = 0; g < wgpx; ++g) {
        memcpy(b5.wl_win.data() + (size_t)g * b5.n_ch_win,
               wl_full.data() + (size_t)g * wch + b5.ch0,
               (size_t)b5.n_ch_win * sizeof(float));
    }
    b5.wl_full = std::move(wl_full);
    printf("[S5P-HDF5-B5] Indexed Band-5 L1B: %d gpx, O2-B win [%d..%d) = %d ch from %s\n",
           wgpx, b5.ch0, b5.ch1, b5.n_ch_win, l1b_b5_path.c_str());
    return b5;
}

struct GeoBBox {
    bool enabled = false;
    float lat_min = -90.0f, lat_max = 90.0f;
    float lon_min = -180.0f, lon_max = 180.0f;
    inline bool contains(float lat, float lon, float pad = 0.0f) const {
        if (!enabled) return true;
        if (lat < lat_min - pad || lat > lat_max + pad) return false;
        if (lon_max > 180.0f) {
            float lo = (lon < 0.0f) ? (lon + 360.0f) : lon;
            return (lo >= lon_min - pad && lo <= lon_max + pad);
        }
        return (lon >= lon_min - pad && lon <= lon_max + pad);
    }
};
inline GeoBBox g_cli_bbox;

inline OrbitIndex index_s5p_orbit(
    const std::string& l1b_path, const std::string& l2_path, const std::string& cloud_path,
    const met_prof::MetGrid& met_grid,
    float wl_nom_min, float wl_nom_max, float qa_min, int max_pixels,
    float cloud_refl_max = 0.44f, bool bilayer_mode = false,
    const met_prof::DemGrid* dem_grid = nullptr,
    const UvRayleighLut* uv_lut = nullptr,
    const float* uv5_refl = nullptr, int uv_nscan = 0, int uv_ngpx = 0,
    float aai_min = -999.0f, float uv_ler_max = 0.34f)
{
    OrbitIndex idx;
    idx.pure_l1b = l2_path.empty();
    idx.bilayer_mode = bilayer_mode;
    idx.doy = met_prof::parse_doy_from_path(l1b_path);
    idx.cloud_refl_max = cloud_refl_max;

    // Open L1B RA_BD6.nc first (always required)
    hid_t f1 = s5p_s3::open_h5_readonly(l1b_path, H5P_DEFAULT);
    if (f1 < 0) { fprintf(stderr, "[HDF5] Failed to open L1B: %s\n", l1b_path.c_str()); exit(1); }

    float esd = 1.0f;
    if (read_scalar_or_first_float(f1, "/BAND6_RADIANCE/STANDARD_MODE/GEODATA/earth_sun_distance", esd) &&
        esd > 0.9f && esd < 1.1f) {
        idx.esd_au = esd;
        idx.dau2   = esd * esd;
    }

    hid_t wds = H5Dopen2(f1, "/BAND6_RADIANCE/STANDARD_MODE/INSTRUMENT/nominal_wavelength", H5P_DEFAULT);
    if (wds < 0) { fprintf(stderr, "[HDF5] Missing L1B nominal_wavelength\n"); exit(1); }
    hid_t wsp = H5Dget_space(wds);
    hsize_t wdims[4] = {0};
    int wnd = H5Sget_simple_extent_ndims(wsp);
    H5Sget_simple_extent_dims(wsp, wdims, nullptr);
    int wgpx = (wnd == 3) ? (int)wdims[1] : (int)wdims[0];
    int wch  = (wnd == 3) ? (int)wdims[2] : (int)wdims[1];
    idx.n_ch_full = wch;
    std::vector<float> wl_full((size_t)wgpx * wch);
    H5Dread(wds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, wl_full.data());
    H5Sclose(wsp); H5Dclose(wds);

    int cmin = wch, cmax = -1;
    for (int g = 0; g < wgpx; ++g) {
        const float* row = wl_full.data() + (size_t)g * wch;
        for (int c = 0; c < wch; ++c) {
            float w = row[c];
            if (w < 1e20f && w >= wl_nom_min - 0.6f && w <= wl_nom_max + 0.6f) {
                if (c < cmin) cmin = c;
                if (c > cmax) cmax = c;
            }
        }
    }
    if (cmin > cmax) { cmin = 0; cmax = wch - 1; }
    idx.ch0 = std::max(0, cmin - 1);
    idx.ch1 = std::min(wch, cmax + 2);
    idx.n_ch_win = idx.ch1 - idx.ch0;
    idx.wl_win.resize((size_t)wgpx * idx.n_ch_win);
    for (int g = 0; g < wgpx; ++g) {
        memcpy(idx.wl_win.data() + (size_t)g * idx.n_ch_win,
               wl_full.data() + (size_t)g * wch + idx.ch0,
               (size_t)idx.n_ch_win * sizeof(float));
    }

    idx.wl_full = std::move(wl_full);

    int ns = 0, ng = 0;
    if (!idx.pure_l1b) {
        // ---- Mode A: Paired L1B + L2 AER_LH validation/retrieval ----
        H5Fclose(f1);
        hid_t f2 = s5p_s3::open_h5_readonly(l2_path, H5P_DEFAULT);
        if (f2 < 0) { fprintf(stderr, "[HDF5] Failed to open L2: %s\n", l2_path.c_str()); exit(1); }

        std::vector<float> qa, lat, lon, alh_m, sza, vza, saa, vaa, sp_pa, zsurf_m, alb, aod;
        auto req = [&](const char* p, std::vector<float>& v, int ch4 = 0) {
            if (!read_2d_float_scaled(f2, p, ns, ng, v, ch4)) {
                fprintf(stderr, "[HDF5] Missing required L2 dataset: %s\n", p); exit(1);
            }
        };
        req("/PRODUCT/qa_value", qa);
        req("/PRODUCT/latitude", lat);
        req("/PRODUCT/longitude", lon);
        req("/PRODUCT/aerosol_mid_height", alh_m);
        req("/PRODUCT/SUPPORT_DATA/GEOLOCATIONS/solar_zenith_angle", sza);
        req("/PRODUCT/SUPPORT_DATA/GEOLOCATIONS/viewing_zenith_angle", vza);
        req("/PRODUCT/SUPPORT_DATA/GEOLOCATIONS/solar_azimuth_angle", saa);
        req("/PRODUCT/SUPPORT_DATA/GEOLOCATIONS/viewing_azimuth_angle", vaa);
        req("/PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_pressure", sp_pa);
        bool has_zsurf = read_2d_float_scaled(f2, "/PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_altitude", ns, ng, zsurf_m);
        if (!read_2d_float_scaled(f2, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/surface_albedo", ns, ng, alb, 0)) {
            if (!read_2d_float_scaled(f2, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/surface_albedo_fitted", ns, ng, alb, 0)) {
                req("/PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_albedo", alb, 0);
            }
        }
        req("/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/aerosol_optical_thickness", aod);
        H5Fclose(f2);

        float qa_max = 0.0f;
        for (float q : qa) if (q < 1e10f && q > qa_max) qa_max = q;
        if (qa_max > 1.5f) {
            for (float& q : qa) if (q < 1e10f) q *= 0.01f;
        }

        idx.n_scan = ns; idx.n_gpx = ng;
        idx.pixels.reserve((size_t)ns * ng / 4);
        for (int sc = 0; sc < ns; ++sc) {
            for (int gx = 0; gx < ng; ++gx) {
                size_t k = (size_t)sc * ng + gx;
                if (g_cli_bbox.enabled && !g_cli_bbox.contains(lat[k], lon[k])) continue;
                float qv = qa[k], hm = alh_m[k], sz = sza[k], vz = vza[k], ao = aod[k], al = alb[k], sp = sp_pa[k];
                if (bilayer_mode) {
                    // Recover cloudy/discarded pixels (qa < qa_min) for Aerosol-Above-Cloud bi-layer retrieval!
                    if (qv >= qa_min) continue;
                    if (!(sz >= 0.0f && sz < 75.0f) || !(vz >= 0.0f && vz < 68.0f)) continue;
                    if (!(lat[k] >= -90.0f && lat[k] <= 90.0f) || !(lon[k] >= -180.0f && lon[k] <= 180.0f)) continue;
                    float sp_hpa = (sp > 40000.0f && sp < 110000.0f) ? ((sp > 2000.0f) ? (sp * 0.01f) : sp) : 1013.25f;
                    float raa = fmodf(fabsf(saa[k] - vaa[k]), 360.0f);
                    if (raa > 180.0f) raa = 360.0f - raa;
                    float z_km = (has_zsurf && fabsf(zsurf_m[k]) < 15000.0f) ? (zsurf_m[k] * 1e-3f) : -999.0f;
                    OrbitPixelMeta pm{};
                    pm.scanline = sc; pm.gpx = gx; pm.lat = lat[k]; pm.lon = lon[k];
                    pm.sza = sz; pm.vza = vz; pm.raa = raa;
                    pm.surf_p_hpa = fminf(1050.0f, fmaxf(500.0f, sp_hpa));
                    pm.z_surf_km  = z_km;
                    pm.alb        = (al > 0.005f && al < 0.85f) ? al : 0.08f;
                    pm.aod        = 0.50f;
                    pm.op_alh_km  = NAN; // Discarded by KNMI operational AER_LH!
                    pm.glint_risk = (compute_glint_angle_deg(sz, vz, raa) < 18.0f) ? 1 : 0;
                    met_prof::sample_pixel_met(met_grid, pm.lat, pm.lon, idx.doy, pm.T_met);
                    idx.pixels.push_back(pm);
                    continue;
                }
                if (qv < qa_min || !(hm > 0.0f && hm < 1e20f) || !(sz >= 0.0f && sz < 78.0f) || !(vz >= 0.0f && vz < 70.0f)) continue;
                if (!(ao > 0.05f && ao < 10.0f) || !(al > 0.0f && al < 1.0f) || !(sp > 40000.0f && sp < 110000.0f)) continue;
                float sp_hpa = (sp > 2000.0f) ? (sp * 0.01f) : sp;
                float raa = fmodf(fabsf(saa[k] - vaa[k]), 360.0f);
                if (raa > 180.0f) raa = 360.0f - raa;
                float z_km = (has_zsurf && fabsf(zsurf_m[k]) < 15000.0f) ? (zsurf_m[k] * 1e-3f) : -999.0f;
                OrbitPixelMeta pm{};
                pm.scanline   = sc;
                pm.gpx        = gx;
                pm.lat        = lat[k];
                pm.lon        = lon[k];
                pm.sza        = sz;
                pm.vza        = vz;
                pm.raa        = raa;
                pm.surf_p_hpa = fminf(1050.0f, fmaxf(500.0f, sp_hpa));
                pm.z_surf_km  = z_km;
                pm.alb        = fminf(0.90f, fmaxf(0.005f, al));
                pm.aod        = fminf(6.0f, fmaxf(0.05f, ao));
                pm.op_alh_km  = hm * 1e-3f;
                pm.glint_risk = (compute_glint_angle_deg(sz, vz, raa) < 18.0f) ? 1 : 0;
                met_prof::sample_pixel_met(met_grid, pm.lat, pm.lon, idx.doy, pm.T_met);
                idx.pixels.push_back(pm);
            }
        }
    } else {
        // ---- Mode B: PURE-L1B Standalone Mode (ZERO AER_LH dependency!) ----
        std::vector<float> lat, lon, sza, vza, saa, vaa, cld_frac, cld_sp, cld_zsurf;
        auto req1 = [&](const char* p, std::vector<float>& v) {
            if (!read_2d_float_scaled(f1, p, ns, ng, v)) {
                fprintf(stderr, "[HDF5-L1B] Missing required L1B dataset: %s\n", p); exit(1);
            }
        };
        req1("/BAND6_RADIANCE/STANDARD_MODE/GEODATA/latitude", lat);
        req1("/BAND6_RADIANCE/STANDARD_MODE/GEODATA/longitude", lon);
        req1("/BAND6_RADIANCE/STANDARD_MODE/GEODATA/solar_zenith_angle", sza);
        req1("/BAND6_RADIANCE/STANDARD_MODE/GEODATA/viewing_zenith_angle", vza);
        req1("/BAND6_RADIANCE/STANDARD_MODE/GEODATA/solar_azimuth_angle", saa);
        req1("/BAND6_RADIANCE/STANDARD_MODE/GEODATA/viewing_azimuth_angle", vaa);
        H5Fclose(f1);

        // Optional S5P L2 CLOUD file (--cloud) for independent FRESCO/ROCINN cloud fraction & DEM
        bool has_cloud_file = false, has_cld_sp = false, has_cld_z = false;
        if (!cloud_path.empty()) {
            hid_t fc = s5p_s3::open_h5_readonly(cloud_path, H5P_DEFAULT);
            if (fc >= 0) {
                int cns = 0, cng = 0;
                if (read_2d_float_scaled(fc, "/PRODUCT/cloud_fraction", cns, cng, cld_frac) && cns == ns && cng == ng) {
                    has_cloud_file = true;
                }
                has_cld_sp = read_2d_float_scaled(fc, "/PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_pressure", cns, cng, cld_sp) && cns == ns && cng == ng;
                has_cld_z  = read_2d_float_scaled(fc, "/PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_altitude", cns, cng, cld_zsurf) && cns == ns && cng == ng;
                H5Fclose(fc);
                printf("[S5P-PURE-L1B] Loaded external L2 CLOUD screen: %s\n", cloud_path.c_str());
            }
        }

        idx.n_scan = ns; idx.n_gpx = ng;
        idx.pixels.reserve((size_t)ns * ng / 3);
        const bool use_uv_aai = (uv_lut && uv_lut->loaded && uv5_refl && uv_nscan == ns && uv_ngpx == ng);
        idx.has_uv_screen = use_uv_aai;
        idx.cld_mask.assign((size_t)ns * ng, 0);
        idx.uv_aai_full.assign((size_t)ns * ng, NAN);
        idx.sza_full = sza;
        idx.vza_full = vza;
        if (use_uv_aai) {
            // UV LER_388 separates bright Sahara desert sand (dark in UV!) from white clouds -> relax NIR cap!
            idx.cloud_refl_max = std::max(cloud_refl_max, 0.56f);
        }
        size_t n_uv_cloud = 0, n_uv_clean = 0, n_uv_kept = 0;
        for (int sc = 0; sc < ns; ++sc) {
            for (int gx = 0; gx < ng; ++gx) {
                size_t k = (size_t)sc * ng + gx;
                if (g_cli_bbox.enabled && !g_cli_bbox.contains(lat[k], lon[k])) continue;
                float sz = sza[k], vz = vza[k];
                if (!(sz >= 0.0f && sz < 75.0f) || !(vz >= 0.0f && vz < 68.0f)) continue;
                if (!(lat[k] >= -90.0f && lat[k] <= 90.0f) || !(lon[k] >= -180.0f && lon[k] <= 180.0f)) continue;
                if (has_cloud_file && !bilayer_mode && !(cld_frac[k] >= 0.0f && cld_frac[k] < 0.15f)) continue;
                float raa = fmodf(fabsf(saa[k] - vaa[k]), 360.0f);
                if (raa > 180.0f) raa = 360.0f - raa;
                OrbitPixelMeta pm{};
                pm.scanline = sc;
                pm.gpx      = gx;
                pm.lat      = lat[k];
                pm.lon      = lon[k];
                pm.sza      = sz;
                pm.vza      = vz;
                pm.raa      = raa;
                float met_sp = 1013.25f, met_el = 0.0f;
                met_prof::sample_pixel_met(met_grid, pm.lat, pm.lon, idx.doy, pm.T_met, &met_sp, &met_el, dem_grid);
                if (has_cld_sp && cld_sp[k] > 40000.0f && cld_sp[k] < 110000.0f) {
                    pm.surf_p_hpa = (cld_sp[k] > 2000.0f) ? (cld_sp[k] * 0.01f) : cld_sp[k];
                } else {
                    pm.surf_p_hpa = fminf(1050.0f, fmaxf(450.0f, met_sp));
                }
                if (has_cld_z && fabsf(cld_zsurf[k]) < 15000.0f) pm.z_surf_km = cld_zsurf[k] * 1e-3f;
                else if ((dem_grid && dem_grid->loaded) || met_grid.loaded) pm.z_surf_km = met_el;
                else pm.z_surf_km = -999.0f;

                float aod_init = 0.50f;
                if (use_uv_aai) {
                    const float* uv = uv5_refl + k * 5;
                    float r354 = uv[0], r388 = uv[4];
                    if (!(r354 > 0.01f && r354 < 1.5f && r388 > 0.01f && r388 < 1.5f)) continue;
                    float ler388 = 0.0f;
                    float aai = uv_lut->compute_aai(r354, r388, sz, vz, raa, pm.surf_p_hpa, ler388);
                    pm.uv_aai = aai;
                    pm.uv_ler388 = ler388;
                    idx.uv_aai_full[k] = aai;
                    if (ler388 > 0.30f) idx.cld_mask[k] = 1;
                    if (bilayer_mode) {
                        // Pure-L1B Aerosol-Above-Cloud: require bright UV cloud deck AND real absorbing aerosol above it!
                        if (ler388 < 0.30f) { ++n_uv_cloud; continue; }
                        float aac_thr = (aai_min > -100.0f) ? aai_min : 1.2f;
                        if (aai < aac_thr) { ++n_uv_clean; continue; }
                        aod_init = fminf(2.5f, fmaxf(0.35f, 0.25f + 0.30f * aai));
                    } else {
                        // Pure-L1B Clear-Sky: Adaptive UV LER cloud screen — tight 0.16 on low-AAI sky
                        // (eliminates thin cirrus & broken marine stratus leaks while preserving Sahara sand ~0.10 and
                        //  98.1% of KNMI clear-sky pixels), smoothly relaxing to uv_ler_max (0.34) for AAI >= 0.5 plumes!
                        float ler_lim = (aai >= 0.50f) ? uv_ler_max : fminf(uv_ler_max, 0.16f + fmaxf(0.0f, uv_ler_max - 0.16f) * fmaxf(0.0f, aai / 0.50f));
                        if (ler388 > ler_lim) { ++n_uv_cloud; continue; }
                        if (aai_min > -100.0f && aai < aai_min) { ++n_uv_clean; continue; }
                        aod_init = fminf(2.8f, fmaxf(0.20f, 0.25f + 0.35f * fmaxf(0.0f, aai)));
                    }
                    ++n_uv_kept;
                }
                pm.alb        = 0.12f; // Updated dynamically from Band-6 continuum R_758 in producer!
                pm.aod        = aod_init;
                pm.op_alh_km  = NAN;   // ZERO KNMI L2 reference!
                pm.glint_risk = (compute_glint_angle_deg(sz, vz, raa) < 18.0f) ? 1 : 0;
                idx.pixels.push_back(pm);
            }
        }
        if (use_uv_aai) {
            printf("[PURE-L1B-UV-SCREEN] Native 354/388nm Chandrasekhar AAI gate (aai_min=%.2f, uv_ler_max=%.2f): kept %zu | rejected %zu %s + %zu clean-air px (ZERO L2!)\n",
                   aai_min, uv_ler_max, n_uv_kept, n_uv_cloud, bilayer_mode ? "clear-sky" : "UV-cloudy", n_uv_clean);
        }
    }

    if (max_pixels > 0 && (int)idx.pixels.size() > max_pixels) {
        std::vector<OrbitPixelMeta> sub;
        sub.reserve(max_pixels);
        double step = (double)idx.pixels.size() / (double)max_pixels;
        for (int i = 0; i < max_pixels; ++i) sub.push_back(idx.pixels[(size_t)(i * step)]);
        idx.pixels.swap(sub);
    }
    return idx;
}

// Double-buffered tile slot (pinned host memory allocated by caller)
struct PinnedOrbitTile {
    int count = 0;
    bool eof = false;
    float *sza = nullptr, *vza = nullptr, *raa = nullptr, *surf_p = nullptr, *z_surf_in = nullptr;
    float *aod_p = nullptr, *alb_p = nullptr, *lat = nullptr, *lon = nullptr, *op_alh = nullptr;
    float *uv_aai = nullptr, *uv_ler388 = nullptr;
    float *T_met = nullptr; // [P_TILE * N_MET_P]
    int   *scanline = nullptr, *gpx = nullptr;
    uint8_t *glint_risk = nullptr;
    float *raw_rad = nullptr, *raw_ndb = nullptr;
    uint8_t *raw_ql = nullptr;
    float *raw_rad_b5 = nullptr, *raw_ndb_b5 = nullptr;
    uint8_t *raw_ql_b5 = nullptr;
    float *aux_spec = nullptr; // [P_TILE * 6]: r755, a1_obs(755->779), tau_h2o(725-734), r670, r710, ndvi
};

struct TileRing {
    std::mutex mtx;
    std::condition_variable cv_prod, cv_cons;
    bool ready[2] = {false, false};
    PinnedOrbitTile slots[2];
};

// Helper: inspect HDF5 chunking + filter pipeline for safe multi-threaded H5Dread_chunk + zlib!
struct FastChunkSpec {
    bool ok = false;
    int n_filters = 0;
    H5Z_filter_t filters[4] = {};
    size_t elem_size = 0;
    size_t raw_uncomp_bytes = 0;
};

inline FastChunkSpec inspect_fast_chunk(hid_t dset, int n_gpx, int n_spec, size_t expected_elem_size, H5T_class_t expected_cls) {
    FastChunkSpec s;
    hid_t dcpl = H5Dget_create_plist(dset);
    hid_t dt   = H5Dget_type(dset);
    if (dcpl < 0 || dt < 0) { if (dcpl >= 0) H5Pclose(dcpl); if (dt >= 0) H5Tclose(dt); return s; }
    bool layout_ok = (H5Pget_layout(dcpl) == H5D_CHUNKED);
    hsize_t cdims[4] = {0, 0, 0, 0};
    int nd = layout_ok ? H5Pget_chunk(dcpl, 4, cdims) : -1;
    bool chunk_ok = (nd == 4 && cdims[0] == 1 && cdims[1] == 1 && (int)cdims[2] == n_gpx && (int)cdims[3] == n_spec);
    bool type_ok  = (H5Tget_class(dt) == expected_cls && H5Tget_size(dt) == expected_elem_size && H5Tget_order(dt) == H5T_ORDER_LE);
    if (chunk_ok && type_ok) {
        int nf = H5Pget_nfilters(dcpl);
        bool filt_ok = (nf >= 0 && nf <= 4);
        for (int f = 0; f < nf && filt_ok; ++f) {
            unsigned int flags = 0;
            size_t cd_nelem = 0;
            H5Z_filter_t fid = H5Pget_filter2(dcpl, (unsigned)f, &flags, &cd_nelem, nullptr, 0, nullptr, nullptr);
            if (fid != H5Z_FILTER_DEFLATE && fid != H5Z_FILTER_FLETCHER32 && fid != H5Z_FILTER_SHUFFLE) {
                filt_ok = false;
            }
            s.filters[f] = fid;
        }
        if (filt_ok) {
            s.ok = true;
            s.n_filters = nf;
            s.elem_size = expected_elem_size;
            s.raw_uncomp_bytes = (size_t)n_gpx * (size_t)n_spec * expected_elem_size;
        }
    }
    H5Tclose(dt);
    H5Pclose(dcpl);
    return s;
}

inline bool decompress_chunk_pipeline(
    const FastChunkSpec& spec, uint32_t filter_mask,
    const uint8_t* src, size_t src_len,
    uint8_t* dst, std::vector<uint8_t>& scratch)
{
    const uint8_t* cur = src;
    size_t cur_len = src_len;
    // Apply filters in reverse order (HDF5 storage pipeline inverse)
    for (int f = spec.n_filters - 1; f >= 0; --f) {
        if (filter_mask & (1u << f)) continue; // filter skipped on this chunk
        H5Z_filter_t fid = spec.filters[f];
        if (fid == H5Z_FILTER_FLETCHER32) {
            if (cur_len < 4) return false;
            cur_len -= 4; // strip trailing 4-byte checksum
        } else if (fid == H5Z_FILTER_DEFLATE) {
            uLongf dlen = (uLongf)spec.raw_uncomp_bytes;
            uint8_t* out_ptr = (f == 0) ? dst : scratch.data();
            if (f > 0 && scratch.size() < spec.raw_uncomp_bytes) scratch.resize(spec.raw_uncomp_bytes);
            out_ptr = (f == 0) ? dst : scratch.data();
            int rc = uncompress(out_ptr, &dlen, cur, (uLong)cur_len);
            if (rc != Z_OK || dlen != (uLongf)spec.raw_uncomp_bytes) return false;
            cur = out_ptr;
            cur_len = (size_t)dlen;
        } else if (fid == H5Z_FILTER_SHUFFLE) {
            size_t es = spec.elem_size;
            if (es > 1) {
                size_t n_el = cur_len / es;
                uint8_t* out_ptr = (f == 0) ? dst : (cur == scratch.data() ? dst : scratch.data());
                if (out_ptr == scratch.data() && scratch.size() < cur_len) scratch.resize(cur_len);
                for (size_t i = 0; i < n_el; ++i) {
                    for (size_t b = 0; b < es; ++b) {
                        out_ptr[i * es + b] = cur[b * n_el + i];
                    }
                }
                cur = out_ptr;
            }
        }
    }
    if (cur_len != spec.raw_uncomp_bytes) return false;
    if (cur != dst) memcpy(dst, cur, cur_len);
    return true;
}

// Helper: read an arbitrary-rank float32 HDF5 dataset into a flat vector + dims
inline bool read_nd_float(hid_t file, const char* path, std::vector<hsize_t>& dims_out, std::vector<float>& data_out) {
    if (H5Lexists(file, path, H5P_DEFAULT) <= 0) return false;
    hid_t ds = H5Dopen2(file, path, H5P_DEFAULT);
    if (ds < 0) return false;
    hid_t sp = H5Dget_space(ds);
    int nd = H5Sget_simple_extent_ndims(sp);
    if (nd <= 0 || nd > 6) { H5Sclose(sp); H5Dclose(ds); return false; }
    dims_out.resize(nd);
    H5Sget_simple_extent_dims(sp, dims_out.data(), nullptr);
    size_t tot = 1;
    for (int i = 0; i < nd; ++i) tot *= (size_t)dims_out[i];
    data_out.resize(tot);
    herr_t st = H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, data_out.data());
    H5Sclose(sp);
    H5Dclose(ds);
    return st >= 0;
}

// ============================================================================
// Native C++ Multi-Threaded Band-3 UV Extractor (354, 367, 374, 380, 388 nm)
// Replaces Python extract_uv_band3.py (~70s) with ~6-12s native H5Dread_chunk + zlib!
// ============================================================================
inline bool extract_uv5_from_l1b_cpp(
    const std::string& l1b_b3_path,
    const std::string& ir_uvn_path,
    const std::string& l1b_b6_path,
    int& uv_nscan_out,
    int& uv_ngpx_out,
    std::vector<float>& refl_out,
    std::vector<float>& sig_out,
    const std::string& uv_cache_out = "",
    std::vector<float>* uv_probe_out = nullptr)
{
    constexpr int N_UV_CH = 5;
    static constexpr float UV_WL_TARGETS[N_UV_CH] = {354.0f, 367.0f, 374.0f, 380.0f, 388.0f};
    static constexpr float UV_HALF_WIN_NM = 0.45f;
    static constexpr uint32_t UV5B_MAGIC = 0x42355655u;

    auto t0 = std::chrono::steady_clock::now();

    // 1. Read Band-3 on-orbit solar irradiance [n_gpx3, n_spec] & calibrated_wavelength
    hid_t fir = s5p_s3::open_h5_readonly(ir_uvn_path, H5P_DEFAULT);
    if (fir < 0) { fprintf(stderr, "[UV-BD3-CPP] Failed to open IR_UVN: %s\n", ir_uvn_path.c_str()); return false; }
    std::vector<hsize_t> d_e3, d_we3;
    std::vector<float> e3_raw, we3_raw;
    bool ok_ir = read_nd_float(fir, "/BAND3_IRRADIANCE/STANDARD_MODE/OBSERVATIONS/irradiance", d_e3, e3_raw) &&
                 read_nd_float(fir, "/BAND3_IRRADIANCE/STANDARD_MODE/INSTRUMENT/calibrated_wavelength", d_we3, we3_raw);
    H5Fclose(fir);
    if (!ok_ir || d_e3.size() < 2 || d_we3.size() < 2) {
        fprintf(stderr, "[UV-BD3-CPP] Missing Band-3 irradiance datasets in %s\n", ir_uvn_path.c_str());
        return false;
    }
    const int ir_ngpx = (int)d_e3[d_e3.size() - 2];
    const int ir_nspec = (int)d_e3[d_e3.size() - 1];

    // 2. Open Band-3 L1B with 64 MB chunk cache
    hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
    H5Pset_cache(fapl, 0, 521, 64 * 1024 * 1024, 0.75);
    hid_t f3 = s5p_s3::open_h5_readonly(l1b_b3_path, fapl);
    H5Pclose(fapl);
    if (f3 < 0) { fprintf(stderr, "[UV-BD3-CPP] Failed to open Band-3 L1B: %s\n", l1b_b3_path.c_str()); return false; }

    std::vector<hsize_t> d_w3, d_sza3;
    std::vector<float> w3, sza3, lat3, lon3;
    int n_scan = 0, n_gpx3 = 0, n_gpx3_lat = 0, n_scan_lat = 0;
    bool ok3 = read_nd_float(f3, "/BAND3_RADIANCE/STANDARD_MODE/INSTRUMENT/nominal_wavelength", d_w3, w3) &&
               read_2d_float_scaled(f3, "/BAND3_RADIANCE/STANDARD_MODE/GEODATA/solar_zenith_angle", n_scan, n_gpx3, sza3) &&
               read_2d_float_scaled(f3, "/BAND3_RADIANCE/STANDARD_MODE/GEODATA/latitude", n_scan_lat, n_gpx3_lat, lat3) &&
               read_2d_float_scaled(f3, "/BAND3_RADIANCE/STANDARD_MODE/GEODATA/longitude", n_scan_lat, n_gpx3_lat, lon3);
    if (!ok3 || d_w3.size() < 2) {
        fprintf(stderr, "[UV-BD3-CPP] Missing Band-3 geodata/wavelength in %s\n", l1b_b3_path.c_str());
        H5Fclose(f3);
        return false;
    }
    const int n_spec = (int)d_w3[d_w3.size() - 1];
    float esd = 1.0f;
    read_scalar_or_first_float(f3, "/BAND3_RADIANCE/STANDARD_MODE/GEODATA/earth_sun_distance", esd);
    double dau2_d = (esd > 1e10f) ? ((double)esd / 1.495978707e11) * ((double)esd / 1.495978707e11)
                  : ((esd > 0.9f && esd < 1.1f) ? ((double)esd * (double)esd) : 1.02899);
    const float dau2 = (float)dau2_d;

    // 3. Auto-detect Band-3 -> Band-6 across-track column offset (typically 450 -> 448, col_off = 2)
    int col_off = (n_gpx3 >= 450) ? 2 : 0;
    int n_gpx6  = std::min(448, n_gpx3 - col_off);
    if (!l1b_b6_path.empty()) {
        hid_t f6 = s5p_s3::open_h5_readonly(l1b_b6_path, H5P_DEFAULT);
        if (f6 >= 0) {
            int ns6 = 0, ng6 = 0;
            std::vector<float> lat6, lon6;
            if (read_2d_float_scaled(f6, "/BAND6_RADIANCE/STANDARD_MODE/GEODATA/latitude", ns6, ng6, lat6) &&
                read_2d_float_scaled(f6, "/BAND6_RADIANCE/STANDARD_MODE/GEODATA/longitude", ns6, ng6, lon6) &&
                ng6 <= n_gpx3 && ns6 > 0)
            {
                n_gpx6 = ng6;
                int sc_t = std::min(2200, std::min(n_scan, ns6) - 1);
                double best_med = 1e30;
                int best_o = 0;
                std::vector<double> dists;
                dists.reserve(n_gpx6);
                for (int o = 0; o <= n_gpx3 - n_gpx6; ++o) {
                    dists.clear();
                    for (int g = 0; g < n_gpx6; ++g) {
                        float la6 = lat6[(size_t)sc_t * n_gpx6 + g];
                        float lo6 = lon6[(size_t)sc_t * n_gpx6 + g];
                        float la3 = lat3[(size_t)sc_t * n_gpx3 + (g + o)];
                        float lo3 = lon3[(size_t)sc_t * n_gpx3 + (g + o)];
                        if (std::isfinite(la6) && fabsf(la6) <= 90.0f && std::isfinite(la3) && fabsf(la3) <= 90.0f) {
                            dists.push_back(hypot((double)(la6 - la3), (double)(lo6 - lo3)));
                        }
                    }
                    if (!dists.empty()) {
                        std::nth_element(dists.begin(), dists.begin() + dists.size() / 2, dists.end());
                        double med = dists[dists.size() / 2];
                        if (med < best_med) { best_med = med; best_o = o; }
                    }
                }
                col_off = best_o;
            }
            H5Fclose(f6);
        }
    }

    // 4. Interpolate per-row solar irradiance e3 onto nominal_wavelength w3 & build +/-0.45 nm microwindows
    std::vector<float> e3_sub((size_t)n_gpx6 * n_spec, 0.0f);
    std::vector<int> ch_lo((size_t)n_gpx6 * N_UV_CH, 0);
    std::vector<int> ch_hi((size_t)n_gpx6 * N_UV_CH, 0);
    struct UvProbeWin { int kc0, kc1, kl0, kl1, kr0, kr1, o4c0, o4c1, o4l0, o4l1, o4r0, o4r1; };
    std::vector<UvProbeWin> pwin(n_gpx6);
    std::vector<float> wx_ok, ex_ok;
    wx_ok.reserve(ir_nspec); ex_ok.reserve(ir_nspec);

    for (int g6 = 0; g6 < n_gpx6; ++g6) {
        int g3 = g6 + col_off;
        int gir = std::min(ir_ngpx - 1, g3);
        const float* wg = w3.data() + (size_t)g3 * n_spec;
        const float* we = we3_raw.data() + (size_t)gir * ir_nspec;
        const float* ee = e3_raw.data()  + (size_t)gir * ir_nspec;
        wx_ok.clear(); ex_ok.clear();
        for (int c = 0; c < ir_nspec; ++c) {
            if (std::isfinite(we[c]) && std::isfinite(ee[c]) && ee[c] > 0.0f && ee[c] < 1e10f) {
                wx_ok.push_back(we[c]);
                ex_ok.push_back(ee[c]);
            }
        }
        float* edst = e3_sub.data() + (size_t)g6 * n_spec;
        if (wx_ok.size() >= 2) {
            for (int c = 0; c < n_spec; ++c) {
                float w = wg[c];
                if (w <= wx_ok.front()) edst[c] = ex_ok.front();
                else if (w >= wx_ok.back()) edst[c] = ex_ok.back();
                else {
                    auto it = std::lower_bound(wx_ok.begin(), wx_ok.end(), w);
                    size_t i1 = (size_t)(it - wx_ok.begin());
                    size_t i0 = (i1 > 0) ? (i1 - 1) : 0;
                    float t = (w - wx_ok[i0]) / fmaxf(1e-7f, wx_ok[i1] - wx_ok[i0]);
                    edst[c] = (1.0f - t) * ex_ok[i0] + t * ex_ok[i1];
                }
            }
        }
        for (int iw = 0; iw < N_UV_CH; ++iw) {
            float wt = UV_WL_TARGETS[iw];
            int lo = n_spec, hi = -1, best_c = 0;
            float best_d = 1e30f;
            for (int c = 0; c < n_spec; ++c) {
                float w = wg[c];
                float d = fabsf(w - wt);
                if (d < best_d) { best_d = d; best_c = c; }
                if (w >= wt - UV_HALF_WIN_NM && w <= wt + UV_HALF_WIN_NM) {
                    if (c < lo) lo = c;
                    if (c > hi) hi = c;
                }
            }
            if (lo > hi) { lo = best_c; hi = best_c; }
            ch_lo[(size_t)g6 * N_UV_CH + iw] = lo;
            ch_hi[(size_t)g6 * N_UV_CH + iw] = hi + 1;
        }
        auto find_rng = [&](float w0, float w1, int& a, int& b) {
            a = n_spec; b = -1;
            for (int c = 0; c < n_spec; ++c) if (wg[c] >= w0 && wg[c] <= w1) { if (c < a) a = c; if (c > b) b = c; }
            if (a > b) { a = 0; b = 0; } else { b += 1; }
        };
        auto& pw = pwin[g6];
        find_rng(392.9f, 393.9f, pw.kc0,  pw.kc1);
        find_rng(390.2f, 391.5f, pw.kl0,  pw.kl1);
        find_rng(398.0f, 399.5f, pw.kr0,  pw.kr1);
        find_rng(358.5f, 362.5f, pw.o4c0, pw.o4c1);
        find_rng(352.5f, 355.0f, pw.o4l0, pw.o4l1);
        find_rng(366.5f, 369.0f, pw.o4r0, pw.o4r1);
    }

    // 5. Open Band-3 radiance/noise/quality datasets & stream sunlit chunks across 8 threads
    hid_t d_rad = H5Dopen2(f3, "/BAND3_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance", H5P_DEFAULT);
    hid_t d_ndb = H5Dopen2(f3, "/BAND3_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance_noise", H5P_DEFAULT);
    hid_t d_ql  = H5Dopen2(f3, "/BAND3_RADIANCE/STANDARD_MODE/OBSERVATIONS/quality_level", H5P_DEFAULT);
    if (d_rad < 0 || d_ndb < 0 || d_ql < 0) {
        fprintf(stderr, "[UV-BD3-CPP] Missing Band-3 OBSERVATIONS datasets\n");
        if (d_rad >= 0) H5Dclose(d_rad);
        if (d_ndb >= 0) H5Dclose(d_ndb);
        if (d_ql  >= 0) H5Dclose(d_ql);
        H5Fclose(f3);
        return false;
    }

    FastChunkSpec spc_rad = inspect_fast_chunk(d_rad, n_gpx3, n_spec, 4, H5T_FLOAT);
    FastChunkSpec spc_ndb = inspect_fast_chunk(d_ndb, n_gpx3, n_spec, 1, H5T_INTEGER);
    FastChunkSpec spc_ql  = inspect_fast_chunk(d_ql,  n_gpx3, n_spec, 1, H5T_INTEGER);
    bool use_fast = spc_rad.ok && spc_ndb.ok && spc_ql.ok && (getenv("DISABLE_FAST_CHUNK") == nullptr);

    uv_nscan_out = n_scan;
    uv_ngpx_out  = n_gpx6;
    size_t uv_tot = (size_t)n_scan * n_gpx6 * N_UV_CH;
    refl_out.assign(uv_tot, NAN);
    sig_out.assign(uv_tot, 1.0f);
    if (uv_probe_out) uv_probe_out->assign((size_t)n_scan * n_gpx6 * 2, NAN);

    // Collect sunlit scanlines (any across-track pixel with SZA < 80 deg, filtered by --bbox if set!)
    std::vector<int> sunlit_scans;
    sunlit_scans.reserve(n_scan);
    for (int sc = 0; sc < n_scan; ++sc) {
        const float* sz_row = sza3.data() + (size_t)sc * n_gpx3 + col_off;
        const float* la_row = lat3.data() + (size_t)sc * n_gpx3 + col_off;
        const float* lo_row = lon3.data() + (size_t)sc * n_gpx3 + col_off;
        for (int g = 0; g < n_gpx6; ++g) {
            if (std::isfinite(sz_row[g]) && sz_row[g] >= 0.0f && sz_row[g] < 80.0f &&
                (!g_cli_bbox.enabled || g_cli_bbox.contains(la_row[g], lo_row[g], 0.6f))) {
                sunlit_scans.push_back(sc);
                break;
            }
        }
    }

    // Precompute pow(10, ndb * 0.1) table for all int8 values [-128..127] (eliminates millions of powf calls!)
    float inv_snr_lut[256];
    for (int i = 0; i < 256; ++i) {
        int ndb_v = (int)(int8_t)i;
        float snr = (ndb_v > -127) ? fmaxf(1.0f, powf(10.0f, (float)ndb_v * 0.1f)) : 1.0f;
        inv_snr_lut[i] = 1.0f / snr;
    }

    auto reduce_scanline = [&](int sc, const float* rad_full, const int8_t* ndb_full, const uint8_t* ql_full) {
        const float* sz_row = sza3.data() + (size_t)sc * n_gpx3 + col_off;
        float* dst_r = refl_out.data() + (size_t)sc * n_gpx6 * N_UV_CH;
        float* dst_s = sig_out.data()  + (size_t)sc * n_gpx6 * N_UV_CH;
        float* dst_p = uv_probe_out ? (uv_probe_out->data() + (size_t)sc * n_gpx6 * 2) : nullptr;
        for (int g6 = 0; g6 < n_gpx6; ++g6) {
            float sz = sz_row[g6];
            if (!(std::isfinite(sz) && sz >= 0.0f && sz < 80.0f)) continue;
            float mu0 = fmaxf(0.05f, cosf(sz * 0.017453292519943295f));
            float scale = (3.14159265358979323846f * dau2) / mu0;
            size_t rbase = (size_t)(g6 + col_off) * n_spec;
            size_t ebase = (size_t)g6 * n_spec;
            const float*   rr = rad_full + rbase;
            const int8_t*  rn = ndb_full + rbase;
            const uint8_t* rq = ql_full  + rbase;
            const float*   re = e3_sub.data() + ebase;
            for (int iw = 0; iw < N_UV_CH; ++iw) {
                int c0 = ch_lo[(size_t)g6 * N_UV_CH + iw];
                int c1 = ch_hi[(size_t)g6 * N_UV_CH + iw];
                float sum_r = 0.0f, sum_s2 = 0.0f;
                int cnt = 0;
                for (int c = c0; c < c1; ++c) {
                    float rad = rr[c], e0 = re[c];
                    int8_t ndb = rn[c];
                    uint8_t ql = rq[c];
                    if (rad > 0.0f && rad < 1e20f && ndb > -127 && ql >= 50 && e0 > 0.0f) {
                        float r_ch = rad * (scale / e0);
                        float s_ch = r_ch * inv_snr_lut[(uint8_t)ndb];
                        sum_r  += r_ch;
                        sum_s2 += s_ch * s_ch;
                        ++cnt;
                    }
                }
                if (cnt >= 1) {
                    float rm = sum_r / (float)cnt;
                    float sm = sqrtf(sum_s2) / (float)cnt;
                    sm = hypotf(sm, 0.01f * fmaxf(rm, 0.05f));
                    dst_r[(size_t)g6 * N_UV_CH + iw] = rm;
                    dst_s[(size_t)g6 * N_UV_CH + iw] = sm;
                }
            }
            if (dst_p) {
                const auto& pw = pwin[g6];
                auto mean_r = [&](int a, int b) -> float {
                    float sr = 0.0f; int cn = 0;
                    for (int c = a; c < b; ++c) {
                        if (rr[c] > 0.0f && rr[c] < 1e20f && rq[c] >= 50 && re[c] > 0.0f) { sr += rr[c] * (scale / re[c]); ++cn; }
                    }
                    return (cn > 0) ? (sr / (float)cn) : -1.0f;
                };
                float kmax = -1.0f;
                for (int c = pw.kc0; c < pw.kc1; ++c) {
                    if (rr[c] > 0.0f && rr[c] < 1e20f && rq[c] >= 50 && re[c] > 0.0f) {
                        float v = rr[c] * (scale / re[c]); if (v > kmax) kmax = v;
                    }
                }
                float kl = mean_r(pw.kl0, pw.kl1), kr = mean_r(pw.kr0, pw.kr1);
                if (kmax > 0.0f && kl > 0.0f && kr > 0.0f) {
                    dst_p[(size_t)g6 * 2 + 0] = kmax / (0.5f * (kl + kr)) - 1.0f; // Ca II K 393.4nm Raman Ring ratio
                }
                float o4c = mean_r(pw.o4c0, pw.o4c1), o4l = mean_r(pw.o4l0, pw.o4l1), o4r = mean_r(pw.o4r0, pw.o4r1);
                if (o4c > 0.0f && o4l > 0.0f && o4r > 0.0f) {
                    float o4b = 0.5f * (o4l + o4r);
                    dst_p[(size_t)g6 * 2 + 1] = -logf(fminf(1.5f, fmaxf(0.5f, o4c / fmaxf(1e-4f, o4b))));
                }
            }
        }
    };

    const int n_zthreads = std::max(1, std::min(8, (int)std::thread::hardware_concurrency()));
    constexpr int BATCH_UV = 64;
    struct UvJob {
        int sc = -1;
        bool ok = false;
        uint32_t fm_r = 0, fm_n = 0, fm_q = 0;
        std::vector<uint8_t> zr, zn, zq;
    };

    if (use_fast) {
        std::vector<UvJob> jobs(BATCH_UV);
        for (size_t b0 = 0; b0 < sunlit_scans.size(); b0 += BATCH_UV) {
            int cnt = (int)std::min<size_t>(BATCH_UV, sunlit_scans.size() - b0);
            for (int k = 0; k < cnt; ++k) {
                int sc = sunlit_scans[b0 + k];
                UvJob& jb = jobs[k];
                jb.sc = sc; jb.ok = false;
                hsize_t off[4] = {0, (hsize_t)sc, 0, 0};
                hsize_t sr = 0, sn = 0, sq = 0;
                if (H5Dget_chunk_storage_size(d_rad, off, &sr) >= 0 && sr > 0 &&
                    H5Dget_chunk_storage_size(d_ndb, off, &sn) >= 0 && sn > 0 &&
                    H5Dget_chunk_storage_size(d_ql,  off, &sq) >= 0 && sq > 0)
                {
                    jb.zr.resize((size_t)sr); jb.zn.resize((size_t)sn); jb.zq.resize((size_t)sq);
                    if (H5Dread_chunk(d_rad, H5P_DEFAULT, off, &jb.fm_r, jb.zr.data()) >= 0 &&
                        H5Dread_chunk(d_ndb, H5P_DEFAULT, off, &jb.fm_n, jb.zn.data()) >= 0 &&
                        H5Dread_chunk(d_ql,  H5P_DEFAULT, off, &jb.fm_q, jb.zq.data()) >= 0)
                    {
                        jb.ok = true;
                    }
                }
            }
            int nt = std::min(n_zthreads, cnt);
            std::vector<std::thread> workers;
            workers.reserve(nt);
            for (int t = 0; t < nt; ++t) {
                workers.emplace_back([&, t, nt, cnt]() {
                    std::vector<uint8_t> raw_r(spc_rad.raw_uncomp_bytes);
                    std::vector<uint8_t> raw_n(spc_ndb.raw_uncomp_bytes);
                    std::vector<uint8_t> raw_q(spc_ql.raw_uncomp_bytes);
                    std::vector<uint8_t> scratch;
                    for (int k = t; k < cnt; k += nt) {
                        UvJob& jb = jobs[k];
                        if (!jb.ok) continue;
                        bool ok_r = decompress_chunk_pipeline(spc_rad, jb.fm_r, jb.zr.data(), jb.zr.size(), raw_r.data(), scratch);
                        bool ok_n = decompress_chunk_pipeline(spc_ndb, jb.fm_n, jb.zn.data(), jb.zn.size(), raw_n.data(), scratch);
                        bool ok_q = decompress_chunk_pipeline(spc_ql,  jb.fm_q, jb.zq.data(), jb.zq.size(), raw_q.data(), scratch);
                        if (!ok_r || !ok_n || !ok_q) { jb.ok = false; continue; }
                        reduce_scanline(jb.sc,
                                        reinterpret_cast<const float*>(raw_r.data()),
                                        reinterpret_cast<const int8_t*>(raw_n.data()),
                                        raw_q.data());
                    }
                });
            }
            for (auto& th : workers) th.join();
        }
    } else {
        // Fallback sequential hyperslab reader for non-standard chunking
        hid_t sp_r = H5Dget_space(d_rad), sp_n = H5Dget_space(d_ndb), sp_q = H5Dget_space(d_ql);
        hsize_t md[2] = {(hsize_t)n_gpx3, (hsize_t)n_spec};
        hid_t msp = H5Screate_simple(2, md, nullptr);
        std::vector<float>   buf_r((size_t)n_gpx3 * n_spec);
        std::vector<int8_t>  buf_n((size_t)n_gpx3 * n_spec);
        std::vector<uint8_t> buf_q((size_t)n_gpx3 * n_spec);
        for (int sc : sunlit_scans) {
            hsize_t st[4] = {0, (hsize_t)sc, 0, 0};
            hsize_t ct[4] = {1, 1, (hsize_t)n_gpx3, (hsize_t)n_spec};
            H5Sselect_hyperslab(sp_r, H5S_SELECT_SET, st, nullptr, ct, nullptr);
            H5Sselect_hyperslab(sp_n, H5S_SELECT_SET, st, nullptr, ct, nullptr);
            H5Sselect_hyperslab(sp_q, H5S_SELECT_SET, st, nullptr, ct, nullptr);
            H5Dread(d_rad, H5T_NATIVE_FLOAT, msp, sp_r, H5P_DEFAULT, buf_r.data());
            H5Dread(d_ndb, H5T_NATIVE_INT8,  msp, sp_n, H5P_DEFAULT, buf_n.data());
            H5Dread(d_ql,  H5T_NATIVE_UINT8, msp, sp_q, H5P_DEFAULT, buf_q.data());
            reduce_scanline(sc, buf_r.data(), buf_n.data(), buf_q.data());
        }
        H5Sclose(msp); H5Sclose(sp_r); H5Sclose(sp_n); H5Sclose(sp_q);
    }

    H5Dclose(d_rad); H5Dclose(d_ndb); H5Dclose(d_ql); H5Fclose(f3);

    size_t n_valid = 0;
    for (size_t k = 0; k < (size_t)n_scan * n_gpx6; ++k) {
        if (std::isfinite(refl_out[k * N_UV_CH + 0]) && std::isfinite(refl_out[k * N_UV_CH + 4])) ++n_valid;
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("[UV-BD3-CPP] Native %dT C++ extracted %zu sunlit UV pixels (%dx%d, col_off=%d, dau2=%.5f, fast=%d) in %.2fs!\n",
           n_zthreads, n_valid, n_scan, n_gpx6, col_off, dau2, use_fast ? 1 : 0, sec);

    if (!uv_cache_out.empty()) {
        FILE* fo = fopen(uv_cache_out.c_str(), "wb");
        if (fo) {
            uint32_t hdr[5] = {UV5B_MAGIC, 1u, (uint32_t)n_scan, (uint32_t)n_gpx6, (uint32_t)N_UV_CH};
            fwrite(hdr, 4, 5, fo);
            fwrite(UV_WL_TARGETS, 4, N_UV_CH, fo);
            fwrite(refl_out.data(), 4, uv_tot, fo);
            fwrite(sig_out.data(),  4, uv_tot, fo);
            fclose(fo);
            printf("[UV-BD3-CPP] Cached UV5B binary to %s (%.1f MB)\n",
                   uv_cache_out.c_str(), (double)(20 + 20 + uv_tot * 8) / 1e6);
        }
    }
    return true;
}

inline void producer_stream_l1b(
    const std::string& l1b_path, const OrbitIndex& idx, float solar_758_ref, int P_TILE, TileRing* ring,
    const std::string& l1b_b5_path = "", const Band5Index* b5 = nullptr,
    bool full_spec = false, const std::vector<float>* irr6_full = nullptr, const std::vector<float>* irr5_full = nullptr)
{
    hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
    H5Pset_cache(fapl, 0, 521, 64 * 1024 * 1024, 0.75);
    hid_t f1 = s5p_s3::open_h5_readonly(l1b_path, fapl);
    hid_t f5 = (!l1b_b5_path.empty() && b5 && b5->has_b5) ? s5p_s3::open_h5_readonly(l1b_b5_path, fapl) : -1;
    H5Pclose(fapl);
    if (f1 < 0) { fprintf(stderr, "[HDF5-prod] Failed to reopen L1B: %s\n", l1b_path.c_str()); exit(1); }
    hid_t d_rad = H5Dopen2(f1, "/BAND6_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance", H5P_DEFAULT);
    hid_t d_ndb = H5Dopen2(f1, "/BAND6_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance_noise", H5P_DEFAULT);
    hid_t d_ql  = H5Dopen2(f1, "/BAND6_RADIANCE/STANDARD_MODE/OBSERVATIONS/quality_level", H5P_DEFAULT);
    if (d_rad < 0 || d_ndb < 0 || d_ql < 0) {
        fprintf(stderr, "[HDF5-prod] Missing OBSERVATIONS radiance/radiance_noise/quality_level\n"); exit(1);
    }
    hid_t d5_rad = -1, d5_ndb = -1, d5_ql = -1, sp5_rad = -1, sp5_ndb = -1, sp5_ql = -1, msp5 = -1;
    std::vector<float> b5_rad, b5_ndb;
    std::vector<uint8_t> b5_ql;
    int loaded_sc5 = -1, ncw5 = (b5 && b5->has_b5) ? b5->n_ch_win : 0, ns_spec5 = 0;
    double ndb5_sf = 1.0, ndb5_ao = 0.0;
    bool has_ndb5_sf = false, has_ndb5_ao = false;
    FastChunkSpec spc5_rad, spc5_ndb, spc5_ql;
    bool use_fast_chunk5 = false;
    if (f5 >= 0 && b5 && b5->has_b5) {
        d5_rad = H5Dopen2(f5, "/BAND5_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance", H5P_DEFAULT);
        d5_ndb = H5Dopen2(f5, "/BAND5_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance_noise", H5P_DEFAULT);
        d5_ql  = H5Dopen2(f5, "/BAND5_RADIANCE/STANDARD_MODE/OBSERVATIONS/quality_level", H5P_DEFAULT);
        has_ndb5_sf = read_attr_double(d5_ndb, "scale_factor", ndb5_sf);
        has_ndb5_ao = read_attr_double(d5_ndb, "add_offset", ndb5_ao);
        sp5_rad = H5Dget_space(d5_rad); sp5_ndb = H5Dget_space(d5_ndb); sp5_ql = H5Dget_space(d5_ql);
        hsize_t r5dims[4] = {0, 0, 0, 0};
        H5Sget_simple_extent_dims(sp5_rad, r5dims, nullptr);
        ns_spec5 = (int)r5dims[3];
        spc5_rad = inspect_fast_chunk(d5_rad, b5->n_gpx, ns_spec5, 4, H5T_FLOAT);
        spc5_ndb = inspect_fast_chunk(d5_ndb, b5->n_gpx, ns_spec5, 1, H5T_INTEGER);
        spc5_ql  = inspect_fast_chunk(d5_ql,  b5->n_gpx, ns_spec5, 1, H5T_INTEGER);
        use_fast_chunk5 = spc5_rad.ok && spc5_ndb.ok && spc5_ql.ok && (getenv("DISABLE_FAST_CHUNK") == nullptr);
        hsize_t md5[2] = {(hsize_t)b5->n_gpx, (hsize_t)ncw5};
        msp5 = H5Screate_simple(2, md5, nullptr);
        b5_rad.resize((size_t)b5->n_gpx * ncw5);
        b5_ndb.resize((size_t)b5->n_gpx * ncw5);
        b5_ql.resize((size_t)b5->n_gpx * ncw5);
    }
    auto read_single_fallback5 = [&](int sc, float* dst_r, float* dst_n, uint8_t* dst_q) {
        hsize_t st[4] = {0, (hsize_t)sc, 0, (hsize_t)b5->ch0};
        hsize_t ct[4] = {1, 1, (hsize_t)b5->n_gpx, (hsize_t)ncw5};
        H5Sselect_hyperslab(sp5_rad, H5S_SELECT_SET, st, nullptr, ct, nullptr);
        H5Sselect_hyperslab(sp5_ndb, H5S_SELECT_SET, st, nullptr, ct, nullptr);
        H5Sselect_hyperslab(sp5_ql,  H5S_SELECT_SET, st, nullptr, ct, nullptr);
        H5Dread(d5_rad, H5T_NATIVE_FLOAT, msp5, sp5_rad, H5P_DEFAULT, dst_r);
        H5Dread(d5_ndb, H5T_NATIVE_FLOAT, msp5, sp5_ndb, H5P_DEFAULT, dst_n);
        if (has_ndb5_sf || has_ndb5_ao) {
            size_t tot = (size_t)b5->n_gpx * ncw5;
            for (size_t i = 0; i < tot; ++i) dst_n[i] = (float)(dst_n[i] * ndb5_sf + ndb5_ao);
        }
        H5Dread(d5_ql,  H5T_NATIVE_UINT8, msp5, sp5_ql,  H5P_DEFAULT, dst_q);
    };
    double ndb_sf = 1.0, ndb_ao = 0.0;
    bool has_ndb_sf = read_attr_double(d_ndb, "scale_factor", ndb_sf);
    bool has_ndb_ao = read_attr_double(d_ndb, "add_offset", ndb_ao);

    hid_t sp_rad = H5Dget_space(d_rad);
    hid_t sp_ndb = H5Dget_space(d_ndb);
    hid_t sp_ql  = H5Dget_space(d_ql);

    hsize_t rdims[4] = {0, 0, 0, 0};
    H5Sget_simple_extent_dims(sp_rad, rdims, nullptr);
    const int ng = idx.n_gpx, ns_spec = (int)rdims[3], ncw = idx.n_ch_win, ch0 = idx.ch0;
    FastChunkSpec spc_rad = inspect_fast_chunk(d_rad, ng, ns_spec, 4, H5T_FLOAT);
    FastChunkSpec spc_ndb = inspect_fast_chunk(d_ndb, ng, ns_spec, 1, H5T_INTEGER);
    FastChunkSpec spc_ql  = inspect_fast_chunk(d_ql,  ng, ns_spec, 1, H5T_INTEGER);
    bool use_fast_chunk = spc_rad.ok && spc_ndb.ok && spc_ql.ok && (getenv("DISABLE_FAST_CHUNK") == nullptr);

    // Pre-collect sorted unique scanlines needed so we can prefetch + decompress batches of 32 chunks across CPU threads!
    std::vector<int> uniq_scans;
    uniq_scans.reserve(idx.n_scan);
    for (const auto& pm : idx.pixels) {
        if (uniq_scans.empty() || uniq_scans.back() != pm.scanline) uniq_scans.push_back(pm.scanline);
    }

    constexpr int BATCH_SC = 32;
    const int n_zthreads = std::max(1, std::min(8, (int)std::thread::hardware_concurrency()));
    std::vector<float>   batch_rad((size_t)BATCH_SC * ng * ncw);
    std::vector<float>   batch_ndb((size_t)BATCH_SC * ng * ncw);
    std::vector<uint8_t> batch_ql ((size_t)BATCH_SC * ng * ncw);
    std::vector<float>   batch5_rad(use_fast_chunk5 ? (size_t)BATCH_SC * b5->n_gpx * ncw5 : 0);
    std::vector<float>   batch5_ndb(use_fast_chunk5 ? (size_t)BATCH_SC * b5->n_gpx * ncw5 : 0);
    std::vector<uint8_t> batch5_ql (use_fast_chunk5 ? (size_t)BATCH_SC * b5->n_gpx * ncw5 : 0);

    // Zero-extra-I/O full-spectrum raw-L1B extraction windows (725-734nm H2O, 752-757.5nm & 774-784nm O2-free cont, 665-678nm Red, 705-715nm Red-Edge)
    const bool do_aux6 = full_spec && use_fast_chunk && irr6_full && irr6_full->size() == (size_t)ng * ns_spec && idx.wl_full.size() == (size_t)ng * ns_spec;
    const bool do_aux5 = full_spec && use_fast_chunk5 && irr5_full && b5 && irr5_full->size() == (size_t)b5->n_gpx * ns_spec5 && b5->wl_full.size() == (size_t)b5->n_gpx * ns_spec5;
    struct Aux6Win { int h0, h1, c0, c1, f0, f1; };
    struct Aux5Win { int r0, r1, e0, e1; };
    std::vector<Aux6Win> aux6_win(do_aux6 ? ng : 0);
    std::vector<Aux5Win> aux5_win(do_aux5 ? b5->n_gpx : 0);
    if (do_aux6) {
        for (int g = 0; g < ng; ++g) {
            const float* wg = idx.wl_full.data() + (size_t)g * ns_spec;
            auto fr = [&](float w0, float w1, int& a, int& b_out) {
                a = ns_spec; b_out = -1;
                for (int c = 0; c < ns_spec; ++c) if (wg[c] >= w0 && wg[c] <= w1) { if (c < a) a = c; if (c > b_out) b_out = c; }
                if (a > b_out) { a = 0; b_out = 0; } else { b_out += 1; }
            };
            fr(725.0f, 734.0f, aux6_win[g].h0, aux6_win[g].h1);
            fr(752.0f, 757.5f, aux6_win[g].c0, aux6_win[g].c1);
            fr(774.0f, 784.0f, aux6_win[g].f0, aux6_win[g].f1);
        }
    }
    if (do_aux5) {
        for (int g = 0; g < b5->n_gpx; ++g) {
            const float* wg = b5->wl_full.data() + (size_t)g * ns_spec5;
            auto fr = [&](float w0, float w1, int& a, int& b_out) {
                a = ns_spec5; b_out = -1;
                for (int c = 0; c < ns_spec5; ++c) if (wg[c] >= w0 && wg[c] <= w1) { if (c < a) a = c; if (c > b_out) b_out = c; }
                if (a > b_out) { a = 0; b_out = 0; } else { b_out += 1; }
            };
            fr(665.0f, 678.0f, aux5_win[g].r0, aux5_win[g].r1);
            fr(705.0f, 715.0f, aux5_win[g].e0, aux5_win[g].e1);
        }
    }
    std::vector<float> batch_aux6(do_aux6 ? (size_t)BATCH_SC * ng * 3 : 0, -1.0f);
    std::vector<float> batch_aux5(do_aux5 ? (size_t)BATCH_SC * b5->n_gpx * 2 : 0, -1.0f);
    const float* cur_aux6 = nullptr;
    const float* cur_aux5 = nullptr;
    int batch_sc_ids[BATCH_SC];
    for (int i = 0; i < BATCH_SC; ++i) batch_sc_ids[i] = -1;
    int batch_n = 0;
    size_t uniq_cursor = 0;

    // Raw compressed chunk staging buffers for 1 batch of BATCH_SC scanlines
    struct RawChunkJob {
        int sc = -1;
        uint32_t fm_rad = 0, fm_ndb = 0, fm_ql = 0;
        std::vector<uint8_t> z_rad, z_ndb, z_ql;
        bool ok = false;
        uint32_t fm5_rad = 0, fm5_ndb = 0, fm5_ql = 0;
        std::vector<uint8_t> z5_rad, z5_ndb, z5_ql;
        bool ok5 = false;
    };
    std::vector<RawChunkJob> jobs(BATCH_SC);

    // Fallback single-scanline buffers
    std::vector<float>   blk_rad((size_t)ng * ncw);
    std::vector<float>   blk_ndb((size_t)ng * ncw);
    std::vector<uint8_t> blk_ql ((size_t)ng * ncw);
    hsize_t mdim[1] = {(hsize_t)((size_t)ng * ncw)};
    hid_t msp_1 = H5Screate_simple(1, mdim, nullptr);
    int loaded_sc = -1;

    const float*   cur_rad = blk_rad.data();
    const float*   cur_ndb = blk_ndb.data();
    const uint8_t* cur_ql  = blk_ql.data();
    const float*   cur5_rad = b5_rad.data();
    const float*   cur5_ndb = b5_ndb.data();
    const uint8_t* cur5_ql  = b5_ql.data();

    auto read_single_fallback = [&](int sc, float* dst_r, float* dst_n, uint8_t* dst_q) {
        hsize_t start[4] = {0, (hsize_t)sc, 0, (hsize_t)ch0};
        hsize_t count[4] = {1, 1, (hsize_t)ng, (hsize_t)ncw};
        H5Sselect_hyperslab(sp_rad, H5S_SELECT_SET, start, nullptr, count, nullptr);
        H5Dread(d_rad, H5T_NATIVE_FLOAT, msp_1, sp_rad, H5P_DEFAULT, dst_r);
        H5Sselect_hyperslab(sp_ndb, H5S_SELECT_SET, start, nullptr, count, nullptr);
        H5Dread(d_ndb, H5T_NATIVE_FLOAT, msp_1, sp_ndb, H5P_DEFAULT, dst_n);
        if (has_ndb_sf || has_ndb_ao) {
            size_t tot = (size_t)ng * ncw;
            for (size_t i = 0; i < tot; ++i) dst_n[i] = (float)(dst_n[i] * ndb_sf + ndb_ao);
        }
        H5Sselect_hyperslab(sp_ql, H5S_SELECT_SET, start, nullptr, count, nullptr);
        H5Dread(d_ql, H5T_NATIVE_UINT8, msp_1, sp_ql, H5P_DEFAULT, dst_q);
    };

    auto load_fast_batch = [&](int target_sc) {
        while (uniq_cursor < uniq_scans.size() && uniq_scans[uniq_cursor] < target_sc) ++uniq_cursor;
        int cnt = 0;
        while (cnt < BATCH_SC && uniq_cursor + (size_t)cnt < uniq_scans.size()) {
            int sc = uniq_scans[uniq_cursor + (size_t)cnt];
            batch_sc_ids[cnt] = sc;
            RawChunkJob& jb = jobs[cnt];
            jb.sc = sc;
            jb.ok = false;
            jb.ok5 = false;
            hsize_t off[4] = {0, (hsize_t)sc, 0, 0};
            hsize_t sz_r = 0, sz_n = 0, sz_q = 0;
            if (H5Dget_chunk_storage_size(d_rad, off, &sz_r) >= 0 && sz_r > 0 &&
                H5Dget_chunk_storage_size(d_ndb, off, &sz_n) >= 0 && sz_n > 0 &&
                H5Dget_chunk_storage_size(d_ql,  off, &sz_q) >= 0 && sz_q > 0)
            {
                jb.z_rad.resize((size_t)sz_r);
                jb.z_ndb.resize((size_t)sz_n);
                jb.z_ql.resize ((size_t)sz_q);
                if (H5Dread_chunk(d_rad, H5P_DEFAULT, off, &jb.fm_rad, jb.z_rad.data()) >= 0 &&
                    H5Dread_chunk(d_ndb, H5P_DEFAULT, off, &jb.fm_ndb, jb.z_ndb.data()) >= 0 &&
                    H5Dread_chunk(d_ql,  H5P_DEFAULT, off, &jb.fm_ql,  jb.z_ql.data())  >= 0)
                {
                    jb.ok = true;
                }
            }
            if (use_fast_chunk5) {
                hsize_t s5r = 0, s5n = 0, s5q = 0;
                if (H5Dget_chunk_storage_size(d5_rad, off, &s5r) >= 0 && s5r > 0 &&
                    H5Dget_chunk_storage_size(d5_ndb, off, &s5n) >= 0 && s5n > 0 &&
                    H5Dget_chunk_storage_size(d5_ql,  off, &s5q) >= 0 && s5q > 0)
                {
                    jb.z5_rad.resize((size_t)s5r);
                    jb.z5_ndb.resize((size_t)s5n);
                    jb.z5_ql.resize ((size_t)s5q);
                    if (H5Dread_chunk(d5_rad, H5P_DEFAULT, off, &jb.fm5_rad, jb.z5_rad.data()) >= 0 &&
                        H5Dread_chunk(d5_ndb, H5P_DEFAULT, off, &jb.fm5_ndb, jb.z5_ndb.data()) >= 0 &&
                        H5Dread_chunk(d5_ql,  H5P_DEFAULT, off, &jb.fm5_ql,  jb.z5_ql.data())  >= 0)
                    {
                        jb.ok5 = true;
                    }
                }
            }
            ++cnt;
        }
        batch_n = cnt;
        uniq_cursor += (size_t)cnt;

        // Parallel zlib decompression + window slicing across CPU threads (both Band-6 & Band-5)!
        int nt = std::min(n_zthreads, cnt);
        std::vector<std::thread> workers;
        workers.reserve(nt);
        for (int t = 0; t < nt; ++t) {
            workers.emplace_back([&, t, nt, cnt]() {
                std::vector<uint8_t> raw_r(spc_rad.raw_uncomp_bytes);
                std::vector<uint8_t> raw_n(spc_ndb.raw_uncomp_bytes);
                std::vector<uint8_t> raw_q(spc_ql.raw_uncomp_bytes);
                std::vector<uint8_t> raw5_r(use_fast_chunk5 ? spc5_rad.raw_uncomp_bytes : 0);
                std::vector<uint8_t> raw5_n(use_fast_chunk5 ? spc5_ndb.raw_uncomp_bytes : 0);
                std::vector<uint8_t> raw5_q(use_fast_chunk5 ? spc5_ql.raw_uncomp_bytes  : 0);
                std::vector<uint8_t> scratch;
                for (int k = t; k < cnt; k += nt) {
                    RawChunkJob& jb = jobs[k];
                    if (jb.ok) {
                        bool ok_r = decompress_chunk_pipeline(spc_rad, jb.fm_rad, jb.z_rad.data(), jb.z_rad.size(), raw_r.data(), scratch);
                        bool ok_n = decompress_chunk_pipeline(spc_ndb, jb.fm_ndb, jb.z_ndb.data(), jb.z_ndb.size(), raw_n.data(), scratch);
                        bool ok_q = decompress_chunk_pipeline(spc_ql,  jb.fm_ql,  jb.z_ql.data(),  jb.z_ql.size(),  raw_q.data(), scratch);
                        if (!ok_r || !ok_n || !ok_q) { jb.ok = false; }
                        else {
                            const float*   src_r = reinterpret_cast<const float*>(raw_r.data());
                            const int8_t*  src_n = reinterpret_cast<const int8_t*>(raw_n.data());
                            const uint8_t* src_q = raw_q.data();
                            float*   dst_r = batch_rad.data() + (size_t)k * ng * ncw;
                            float*   dst_n = batch_ndb.data() + (size_t)k * ng * ncw;
                            uint8_t* dst_q = batch_ql.data()  + (size_t)k * ng * ncw;
                            for (int g = 0; g < ng; ++g) {
                                size_t sbase = (size_t)g * ns_spec + ch0;
                                size_t dbase = (size_t)g * ncw;
                                memcpy(dst_r + dbase, src_r + sbase, (size_t)ncw * sizeof(float));
                                memcpy(dst_q + dbase, src_q + sbase, (size_t)ncw * sizeof(uint8_t));
                                if (has_ndb_sf || has_ndb_ao) {
                                    for (int c = 0; c < ncw; ++c)
                                        dst_n[dbase + c] = (float)((double)src_n[sbase + c] * ndb_sf + ndb_ao);
                                } else {
                                    for (int c = 0; c < ncw; ++c)
                                        dst_n[dbase + c] = (float)src_n[sbase + c];
                                }
                                if (do_aux6) {
                                    const float* sr_g = src_r + (size_t)g * ns_spec;
                                    const uint8_t* sq_g = src_q + (size_t)g * ns_spec;
                                    const float* ir_g = irr6_full->data() + (size_t)g * ns_spec;
                                    auto m_ie = [&](int a, int b_end) -> float {
                                        float s = 0.0f; int cn = 0;
                                        for (int c = a; c < b_end; ++c) {
                                            if (sq_g[c] >= 50 && sr_g[c] > 0.0f && sr_g[c] < 1e20f && ir_g[c] > 0.0f) { s += sr_g[c] / ir_g[c]; ++cn; }
                                        }
                                        return (cn > 0) ? (s / (float)cn) : -1.0f;
                                    };
                                    float* adst = batch_aux6.data() + ((size_t)k * ng + g) * 3;
                                    adst[0] = m_ie(aux6_win[g].h0, aux6_win[g].h1); // H2O 725-734nm I/E0
                                    adst[1] = m_ie(aux6_win[g].c0, aux6_win[g].c1); // Cont 752-757.5nm I/E0
                                    adst[2] = m_ie(aux6_win[g].f0, aux6_win[g].f1); // Far-red 774-784nm I/E0
                                }
                            }
                        }
                    }
                    if (use_fast_chunk5 && jb.ok5) {
                        bool ok_r = decompress_chunk_pipeline(spc5_rad, jb.fm5_rad, jb.z5_rad.data(), jb.z5_rad.size(), raw5_r.data(), scratch);
                        bool ok_n = decompress_chunk_pipeline(spc5_ndb, jb.fm5_ndb, jb.z5_ndb.data(), jb.z5_ndb.size(), raw5_n.data(), scratch);
                        bool ok_q = decompress_chunk_pipeline(spc5_ql,  jb.fm5_ql,  jb.z5_ql.data(),  jb.z5_ql.size(),  raw5_q.data(), scratch);
                        if (!ok_r || !ok_n || !ok_q) { jb.ok5 = false; }
                        else {
                            const float*   src_r = reinterpret_cast<const float*>(raw5_r.data());
                            const int8_t*  src_n = reinterpret_cast<const int8_t*>(raw5_n.data());
                            const uint8_t* src_q = raw5_q.data();
                            const int ng5 = b5->n_gpx, ch05 = b5->ch0;
                            float*   dst_r = batch5_rad.data() + (size_t)k * ng5 * ncw5;
                            float*   dst_n = batch5_ndb.data() + (size_t)k * ng5 * ncw5;
                            uint8_t* dst_q = batch5_ql.data()  + (size_t)k * ng5 * ncw5;
                            for (int g = 0; g < ng5; ++g) {
                                size_t sbase = (size_t)g * ns_spec5 + ch05;
                                size_t dbase = (size_t)g * ncw5;
                                memcpy(dst_r + dbase, src_r + sbase, (size_t)ncw5 * sizeof(float));
                                memcpy(dst_q + dbase, src_q + sbase, (size_t)ncw5 * sizeof(uint8_t));
                                if (has_ndb5_sf || has_ndb5_ao) {
                                    for (int c = 0; c < ncw5; ++c)
                                        dst_n[dbase + c] = (float)((double)src_n[sbase + c] * ndb5_sf + ndb5_ao);
                                } else {
                                    for (int c = 0; c < ncw5; ++c)
                                        dst_n[dbase + c] = (float)src_n[sbase + c];
                                }
                                if (do_aux5) {
                                    const float* sr_g = src_r + (size_t)g * ns_spec5;
                                    const uint8_t* sq_g = src_q + (size_t)g * ns_spec5;
                                    const float* ir_g = irr5_full->data() + (size_t)g * ns_spec5;
                                    auto m_ie = [&](int a, int b_end) -> float {
                                        float s = 0.0f; int cn = 0;
                                        for (int c = a; c < b_end; ++c) {
                                            if (sq_g[c] >= 50 && sr_g[c] > 0.0f && sr_g[c] < 1e20f && ir_g[c] > 0.0f) { s += sr_g[c] / ir_g[c]; ++cn; }
                                        }
                                        return (cn > 0) ? (s / (float)cn) : -1.0f;
                                    };
                                    float* adst = batch_aux5.data() + ((size_t)k * ng5 + g) * 2;
                                    adst[0] = m_ie(aux5_win[g].r0, aux5_win[g].r1); // Red 665-678nm I/E0
                                    adst[1] = m_ie(aux5_win[g].e0, aux5_win[g].e1); // Red-Edge 705-715nm I/E0
                                }
                            }
                        }
                    }
                }
            });
        }
        for (auto& th : workers) th.join();

        // Fallback on any unallocated/partial chunk (rare fill scanlines)
        for (int k = 0; k < cnt; ++k) {
            if (!jobs[k].ok) {
                read_single_fallback(jobs[k].sc,
                    batch_rad.data() + (size_t)k * ng * ncw,
                    batch_ndb.data() + (size_t)k * ng * ncw,
                    batch_ql.data()  + (size_t)k * ng * ncw);
            }
            if (use_fast_chunk5 && !jobs[k].ok5) {
                read_single_fallback5(jobs[k].sc,
                    batch5_rad.data() + (size_t)k * b5->n_gpx * ncw5,
                    batch5_ndb.data() + (size_t)k * b5->n_gpx * ncw5,
                    batch5_ql.data()  + (size_t)k * b5->n_gpx * ncw5);
            }
        }
    };

    int batch_pos = 0;
    auto ensure_scan = [&](int sc) {
        if (sc == loaded_sc) return;
        if (use_fast_chunk) {
            // Check if sc is in current batch
            while (batch_pos < batch_n && batch_sc_ids[batch_pos] < sc) ++batch_pos;
            if (batch_pos >= batch_n || batch_sc_ids[batch_pos] != sc) {
                load_fast_batch(sc);
                batch_pos = 0;
                while (batch_pos < batch_n && batch_sc_ids[batch_pos] < sc) ++batch_pos;
            }
            if (batch_pos < batch_n && batch_sc_ids[batch_pos] == sc) {
                size_t boff = (size_t)batch_pos * ng * ncw;
                cur_rad = batch_rad.data() + boff;
                cur_ndb = batch_ndb.data() + boff;
                cur_ql  = batch_ql.data()  + boff;
                cur_aux6 = do_aux6 ? (batch_aux6.data() + (size_t)batch_pos * ng * 3) : nullptr;
                if (use_fast_chunk5) {
                    size_t b5off = (size_t)batch_pos * b5->n_gpx * ncw5;
                    cur5_rad = batch5_rad.data() + b5off;
                    cur5_ndb = batch5_ndb.data() + b5off;
                    cur5_ql  = batch5_ql.data()  + b5off;
                    cur_aux5 = do_aux5 ? (batch_aux5.data() + (size_t)batch_pos * b5->n_gpx * 2) : nullptr;
                    loaded_sc5 = sc;
                }
                loaded_sc = sc;
                return;
            }
        }
        read_single_fallback(sc, blk_rad.data(), blk_ndb.data(), blk_ql.data());
        cur_rad = blk_rad.data();
        cur_ndb = blk_ndb.data();
        cur_ql  = blk_ql.data();
        cur_aux6 = nullptr;
        cur_aux5 = nullptr;
        loaded_sc = sc;
    };
    auto ensure_scan5 = [&](int sc) {
        if (f5 < 0 || sc == loaded_sc5) return;
        read_single_fallback5(sc, b5_rad.data(), b5_ndb.data(), b5_ql.data());
        cur5_rad = b5_rad.data();
        cur5_ndb = b5_ndb.data();
        cur5_ql  = b5_ql.data();
        loaded_sc5 = sc;
    };

    int w = 0;
    size_t idx_pos = 0;
    const size_t P_cand = idx.pixels.size();
    size_t n_screened_cloud = 0, n_screened_glint = 0;

    while (idx_pos < P_cand) {
        {
            std::unique_lock<std::mutex> lk(ring->mtx);
            ring->cv_prod.wait(lk, [&] { return !ring->ready[w]; });
        }
        PinnedOrbitTile& sl = ring->slots[w];
        int filled = 0;
        while (filled < P_TILE && idx_pos < P_cand) {
            const OrbitPixelMeta& pm = idx.pixels[idx_pos++];
            ensure_scan(pm.scanline);
            size_t src_off = (size_t)pm.gpx * ncw;
            const float* r_row   = cur_rad + src_off;
            const uint8_t* q_row = cur_ql  + src_off;
            float alb_use = pm.alb;

            if (idx.bilayer_mode) {
                // Keep bright cloud-deck pixels (758 nm continuum R_cont >= 0.30) for Bi-Layer Aerosol-Above-Cloud!
                const float* w_row = idx.wl_win.data() + (size_t)pm.gpx * ncw;
                float mu0 = fmaxf(0.05f, cosf(pm.sza * 0.01745329252f));
                float rscale = 3.14159265359f * idx.dau2 / (mu0 * fmaxf(1e-30f, solar_758_ref));
                float sum_cont = 0.0f;
                int n_cont = 0, n_good = 0;
                for (int c = 0; c < ncw; ++c) {
                    if (q_row[c] < 50 || !(r_row[c] > 0.0f && r_row[c] < 1e30f)) continue;
                    ++n_good;
                    float wl = w_row[c];
                    if (wl >= 758.0f && wl <= 759.2f) { sum_cont += r_row[c] * rscale; ++n_cont; }
                }
                if (n_good < 40 || n_cont < 2) continue;
                float R_cont = sum_cont / (float)n_cont;
                if (R_cont < idx.bilayer_refl_min || R_cont > 1.15f) {
                    ++n_screened_cloud; continue;
                }
            } else if (idx.pure_l1b) {
                // Native O2-A Band-6 cloud, sunglint & surface-albedo screening (ZERO L2 dependency!)
                const float* w_row = idx.wl_win.data() + (size_t)pm.gpx * ncw;
                float mu0 = fmaxf(0.05f, cosf(pm.sza * 0.01745329252f));
                float rscale = 3.14159265359f * idx.dau2 / (mu0 * fmaxf(1e-30f, solar_758_ref));
                float sum_cont = 0.0f, min_core = 1e9f;
                int n_cont = 0, n_good = 0;
                for (int c = 0; c < ncw; ++c) {
                    if (q_row[c] < 50 || !(r_row[c] > 0.0f && r_row[c] < 1e30f)) continue;
                    ++n_good;
                    float wl = w_row[c];
                    float refl = r_row[c] * rscale;
                    if (wl >= 758.0f && wl <= 759.2f) { sum_cont += refl; ++n_cont; }
                    if (wl >= 760.2f && wl <= 761.2f && refl < min_core) min_core = refl;
                }
                if (n_good < 40 || n_cont < 2) continue;
                float R_cont = sum_cont / (float)n_cont;
                float depth_ratio = min_core / fmaxf(1e-4f, R_cont);
                // Screen thick bright clouds (high continuum or shallow O2-A band depth from high cloud tops)
                if (R_cont > idx.cloud_refl_max || (R_cont > 0.28f && depth_ratio > idx.cloud_depth_max)) {
                    ++n_screened_cloud; continue;
                }
                // Screen strong ocean sunglint
                if (pm.glint_risk && R_cont > 0.22f && pm.z_surf_km < 0.05f) {
                    ++n_screened_glint; continue;
                }
                // Screen ultra-dark/unusable radiances
                if (R_cont < 0.015f) continue;
                // Physics-based first-guess 758 nm surface albedo (ocean DEM-aware + first-order atmospheric correction!)
                bool is_ocean = (pm.z_surf_km >= -0.001f && pm.z_surf_km <= 0.002f && R_cont < 0.22f);
                if (is_ocean) {
                    // Open ocean 758 nm Lambertian albedo is ~0.025 (prevents fake bright ocean swallowing dust plumes!)
                    alb_use = 0.026f;
                } else {
                    float muv = fmaxf(0.15f, cosf(pm.vza * 0.01745329252f));
                    float air_m = 1.0f / mu0 + 1.0f / muv;
                    float aod_c = fminf(1.5f, fmaxf(0.05f, pm.aod));
                    float r_ray = 0.006f * air_m;
                    float r_aer = 0.028f * aod_c * (0.5f * air_m);
                    float t_aer = expf(-0.08f * aod_c * air_m);
                    float a_est = (R_cont - r_ray - r_aer) / fmaxf(0.65f, t_aer);
                    alb_use = fminf(0.58f, fmaxf(0.045f, a_est));
                }
            }

            sl.scanline[filled]   = pm.scanline;
            sl.gpx[filled]        = pm.gpx;
            sl.lat[filled]        = pm.lat;
            sl.lon[filled]        = pm.lon;
            sl.sza[filled]        = pm.sza;
            sl.vza[filled]        = pm.vza;
            sl.raa[filled]        = pm.raa;
            sl.surf_p[filled]     = pm.surf_p_hpa;
            sl.z_surf_in[filled]  = pm.z_surf_km;
            sl.alb_p[filled]      = alb_use;
            sl.aod_p[filled]      = pm.aod;
            sl.op_alh[filled]     = pm.op_alh_km;
            sl.uv_aai[filled]     = pm.uv_aai;
            sl.uv_ler388[filled]  = pm.uv_ler388;
            sl.glint_risk[filled] = pm.glint_risk;
            memcpy(sl.T_met + (size_t)filled * N_MET_P, pm.T_met, N_MET_P * sizeof(float));
            size_t dst_off = (size_t)filled * ncw;
            memcpy(sl.raw_rad + dst_off, cur_rad + src_off, (size_t)ncw * sizeof(float));
            memcpy(sl.raw_ndb + dst_off, cur_ndb + src_off, (size_t)ncw * sizeof(float));
            memcpy(sl.raw_ql  + dst_off, cur_ql  + src_off, (size_t)ncw * sizeof(uint8_t));
            if (f5 >= 0 && sl.raw_rad_b5) {
                ensure_scan5(pm.scanline);
                size_t s5 = (size_t)pm.gpx * ncw5, d5 = (size_t)filled * ncw5;
                memcpy(sl.raw_rad_b5 + d5, cur5_rad + s5, (size_t)ncw5 * sizeof(float));
                memcpy(sl.raw_ndb_b5 + d5, cur5_ndb + s5, (size_t)ncw5 * sizeof(float));
                memcpy(sl.raw_ql_b5  + d5, cur5_ql  + s5, (size_t)ncw5 * sizeof(uint8_t));
            }
            if (sl.aux_spec) {
                float* ax = sl.aux_spec + (size_t)filled * 6;
                ax[0] = -1.0f; ax[1] = 0.0f; ax[2] = -1.0f; ax[3] = -1.0f; ax[4] = -1.0f; ax[5] = -99.0f;
                if (cur_aux6) {
                    float mu0 = fmaxf(0.10f, cosf(pm.sza * 0.01745329252f));
                    float muv = fmaxf(0.15f, cosf(pm.vza * 0.01745329252f));
                    float amf = 1.0f / mu0 + 1.0f / muv;
                    float sc_r = 3.14159265359f * idx.dau2 / mu0;
                    const float* a6 = cur_aux6 + (size_t)pm.gpx * 3;
                    if (a6[1] > 0.0f && a6[2] > 0.0f) {
                        float r729 = a6[0] * sc_r, r755 = a6[1] * sc_r, r779 = a6[2] * sc_r;
                        ax[0] = r755;
                        ax[1] = 0.25f * (r779 - r755); // Exact 6nm-normalized O2-free continuum slope (755->779nm)
                        if (r729 > 0.0f) {
                            ax[2] = -logf(fminf(1.2f, fmaxf(0.05f, r729 / fmaxf(1e-4f, r755)))) / amf; // AMF-norm H2O tau!
                        }
                        if (cur_aux5) {
                            const float* a5 = cur_aux5 + (size_t)pm.gpx * 2;
                            if (a5[0] > 0.0f && a5[1] > 0.0f) {
                                float r670 = a5[0] * sc_r, r710 = a5[1] * sc_r;
                                ax[3] = r670;
                                ax[4] = r710;
                                ax[5] = (r755 - r670) / fmaxf(1e-4f, r755 + r670); // Exact zero-L2 NDVI!
                            }
                        }
                    }
                }
            }
            ++filled;
        }
        if (filled == 0) {
            // No more valid pixels after screening
            sl.count = 0; sl.eof = true;
            { std::lock_guard<std::mutex> lk(ring->mtx); ring->ready[w] = true; }
            ring->cv_cons.notify_one();
            break;
        }
        sl.count = filled;
        sl.eof = false;
        {
            std::lock_guard<std::mutex> lk(ring->mtx);
            ring->ready[w] = true;
        }
        ring->cv_cons.notify_one();
        w ^= 1;
        if (idx_pos >= P_cand) {
            std::unique_lock<std::mutex> lk(ring->mtx);
            ring->cv_prod.wait(lk, [&] { return !ring->ready[w]; });
            ring->slots[w].count = 0;
            ring->slots[w].eof = true;
            ring->ready[w] = true;
            ring->cv_cons.notify_one();
            break;
        }
    }

    if (idx.pure_l1b) {
        printf("[S5P-PURE-L1B] Native O2-A screen rejected %zu cloudy + %zu sunglint pixels\n",
               n_screened_cloud, n_screened_glint);
    }

    if (f5 >= 0) {
        H5Sclose(msp5); H5Sclose(sp5_rad); H5Sclose(sp5_ndb); H5Sclose(sp5_ql);
        H5Dclose(d5_rad); H5Dclose(d5_ndb); H5Dclose(d5_ql); H5Fclose(f5);
    }
    H5Sclose(msp_1);
    H5Sclose(sp_rad); H5Sclose(sp_ndb); H5Sclose(sp_ql);
    H5Dclose(d_rad); H5Dclose(d_ndb); H5Dclose(d_ql);
    H5Fclose(f1);
}

} // namespace s5p_h5
#endif // HAVE_HDF5
