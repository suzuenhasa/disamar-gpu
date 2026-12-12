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
#include "met_profiles.hpp"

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

struct OrbitIndex {
    int n_scan = 0, n_gpx = 0, n_ch_full = 0;
    int ch0 = 0, ch1 = 0, n_ch_win = 0;
    int doy = 154;
    bool pure_l1b = false;
    float esd_au = 1.0f, dau2 = 1.0f;
    float cloud_refl_max = 0.44f;   // Native O2-A continuum reflectance cloud screen in pure-L1B mode
    float cloud_depth_max = 0.62f;  // Native O2-A core/continuum ratio screen for high clouds
    std::vector<float> wl_win;      // [n_gpx * n_ch_win]
    std::vector<OrbitPixelMeta> pixels;
};

inline OrbitIndex index_s5p_orbit(
    const std::string& l1b_path, const std::string& l2_path, const std::string& cloud_path,
    const met_prof::MetGrid& met_grid,
    float wl_nom_min, float wl_nom_max, float qa_min, int max_pixels,
    float cloud_refl_max = 0.44f)
{
    OrbitIndex idx;
    idx.pure_l1b = l2_path.empty();
    idx.doy = met_prof::parse_doy_from_path(l1b_path);
    idx.cloud_refl_max = cloud_refl_max;

    // Open L1B RA_BD6.nc first (always required)
    hid_t f1 = H5Fopen(l1b_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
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

    int ns = 0, ng = 0;
    if (!idx.pure_l1b) {
        // ---- Mode A: Paired L1B + L2 AER_LH validation/retrieval ----
        H5Fclose(f1);
        hid_t f2 = H5Fopen(l2_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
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
                float qv = qa[k], hm = alh_m[k], sz = sza[k], vz = vza[k], ao = aod[k], al = alb[k], sp = sp_pa[k];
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
            hid_t fc = H5Fopen(cloud_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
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
        for (int sc = 0; sc < ns; ++sc) {
            for (int gx = 0; gx < ng; ++gx) {
                size_t k = (size_t)sc * ng + gx;
                float sz = sza[k], vz = vza[k];
                if (!(sz >= 0.0f && sz < 75.0f) || !(vz >= 0.0f && vz < 68.0f)) continue;
                if (!(lat[k] >= -90.0f && lat[k] <= 90.0f) || !(lon[k] >= -180.0f && lon[k] <= 180.0f)) continue;
                if (has_cloud_file && !(cld_frac[k] >= 0.0f && cld_frac[k] < 0.15f)) continue;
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
                met_prof::sample_pixel_met(met_grid, pm.lat, pm.lon, idx.doy, pm.T_met, &met_sp, &met_el);
                if (has_cld_sp && cld_sp[k] > 40000.0f && cld_sp[k] < 110000.0f) {
                    pm.surf_p_hpa = (cld_sp[k] > 2000.0f) ? (cld_sp[k] * 0.01f) : cld_sp[k];
                } else {
                    pm.surf_p_hpa = fminf(1050.0f, fmaxf(500.0f, met_sp));
                }
                if (has_cld_z && fabsf(cld_zsurf[k]) < 15000.0f) pm.z_surf_km = cld_zsurf[k] * 1e-3f;
                else if (met_grid.loaded) pm.z_surf_km = met_el;
                else pm.z_surf_km = -999.0f;
                pm.alb        = 0.12f; // Updated dynamically from Band-6 continuum R_758 in producer!
                pm.aod        = 0.50f; // Neutral prior in pure-L1B mode
                pm.op_alh_km  = NAN;   // No KNMI L2 reference
                pm.glint_risk = (compute_glint_angle_deg(sz, vz, raa) < 18.0f) ? 1 : 0;
                idx.pixels.push_back(pm);
            }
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
    float *T_met = nullptr; // [P_TILE * N_MET_P]
    int   *scanline = nullptr, *gpx = nullptr;
    uint8_t *glint_risk = nullptr;
    float *raw_rad = nullptr, *raw_ndb = nullptr;
    uint8_t *raw_ql = nullptr;
};

struct TileRing {
    std::mutex mtx;
    std::condition_variable cv_prod, cv_cons;
    bool ready[2] = {false, false};
    PinnedOrbitTile slots[2];
};

inline void producer_stream_l1b(
    const std::string& l1b_path, const OrbitIndex& idx, float solar_758_ref, int P_TILE, TileRing* ring)
{
    hid_t fapl = H5Pcreate(H5P_FILE_ACCESS);
    H5Pset_cache(fapl, 0, 521, 64 * 1024 * 1024, 0.75);
    hid_t f1 = H5Fopen(l1b_path.c_str(), H5F_ACC_RDONLY, fapl);
    H5Pclose(fapl);
    if (f1 < 0) { fprintf(stderr, "[HDF5-prod] Failed to reopen L1B: %s\n", l1b_path.c_str()); exit(1); }
    hid_t d_rad = H5Dopen2(f1, "/BAND6_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance", H5P_DEFAULT);
    hid_t d_ndb = H5Dopen2(f1, "/BAND6_RADIANCE/STANDARD_MODE/OBSERVATIONS/radiance_noise", H5P_DEFAULT);
    hid_t d_ql  = H5Dopen2(f1, "/BAND6_RADIANCE/STANDARD_MODE/OBSERVATIONS/quality_level", H5P_DEFAULT);
    if (d_rad < 0 || d_ndb < 0 || d_ql < 0) {
        fprintf(stderr, "[HDF5-prod] Missing OBSERVATIONS radiance/radiance_noise/quality_level\n"); exit(1);
    }
    double ndb_sf = 1.0, ndb_ao = 0.0;
    bool has_ndb_sf = read_attr_double(d_ndb, "scale_factor", ndb_sf);
    bool has_ndb_ao = read_attr_double(d_ndb, "add_offset", ndb_ao);

    hid_t sp_rad = H5Dget_space(d_rad);
    hid_t sp_ndb = H5Dget_space(d_ndb);
    hid_t sp_ql  = H5Dget_space(d_ql);

    const int ng = idx.n_gpx, ncw = idx.n_ch_win, ch0 = idx.ch0;
    std::vector<float>   blk_rad((size_t)ng * ncw);
    std::vector<float>   blk_ndb((size_t)ng * ncw);
    std::vector<uint8_t> blk_ql ((size_t)ng * ncw);
    hsize_t mdim[1] = {(hsize_t)((size_t)ng * ncw)};
    hid_t msp_1 = H5Screate_simple(1, mdim, nullptr);
    int loaded_sc = -1;

    auto ensure_scan = [&](int sc) {
        if (sc == loaded_sc) return;
        hsize_t start[4] = {0, (hsize_t)sc, 0, (hsize_t)ch0};
        hsize_t count[4] = {1, 1, (hsize_t)ng, (hsize_t)ncw};

        H5Sselect_hyperslab(sp_rad, H5S_SELECT_SET, start, nullptr, count, nullptr);
        H5Dread(d_rad, H5T_NATIVE_FLOAT, msp_1, sp_rad, H5P_DEFAULT, blk_rad.data());

        H5Sselect_hyperslab(sp_ndb, H5S_SELECT_SET, start, nullptr, count, nullptr);
        H5Dread(d_ndb, H5T_NATIVE_FLOAT, msp_1, sp_ndb, H5P_DEFAULT, blk_ndb.data());
        if (has_ndb_sf || has_ndb_ao) {
            size_t tot = (size_t)ng * ncw;
            for (size_t i = 0; i < tot; ++i) blk_ndb[i] = (float)(blk_ndb[i] * ndb_sf + ndb_ao);
        }

        H5Sselect_hyperslab(sp_ql, H5S_SELECT_SET, start, nullptr, count, nullptr);
        H5Dread(d_ql, H5T_NATIVE_UINT8, msp_1, sp_ql, H5P_DEFAULT, blk_ql.data());
        loaded_sc = sc;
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
            const float* r_row  = blk_rad.data() + src_off;
            const uint8_t* q_row = blk_ql.data() + src_off;
            float alb_use = pm.alb;

            if (idx.pure_l1b) {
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
                // Physics-based first-guess surface albedo from Band-6 continuum reflectance
                alb_use = fminf(0.45f, fmaxf(0.015f, 0.85f * R_cont));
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
            sl.glint_risk[filled] = pm.glint_risk;
            memcpy(sl.T_met + (size_t)filled * N_MET_P, pm.T_met, N_MET_P * sizeof(float));
            size_t dst_off = (size_t)filled * ncw;
            memcpy(sl.raw_rad + dst_off, blk_rad.data() + src_off, (size_t)ncw * sizeof(float));
            memcpy(sl.raw_ndb + dst_off, blk_ndb.data() + src_off, (size_t)ncw * sizeof(float));
            memcpy(sl.raw_ql  + dst_off, blk_ql.data()  + src_off, (size_t)ncw * sizeof(uint8_t));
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

    H5Sclose(msp_1);
    H5Sclose(sp_rad); H5Sclose(sp_ndb); H5Sclose(sp_ql);
    H5Dclose(d_rad); H5Dclose(d_ndb); H5Dclose(d_ql);
    H5Fclose(f1);
}

} // namespace s5p_h5
#endif // HAVE_HDF5
