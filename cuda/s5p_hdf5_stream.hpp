#pragma once
// ============================================================================
// Native C++ libhdf5 Sentinel-5P TROPOMI Streaming Orbit Reader
// (swath_v2/cuda/s5p_hdf5_stream.hpp)
//
// Reads real S5P L1B RA_BD6.nc + L2 AER_LH.nc directly via libhdf5 with
// scanline-chunked hyperslab reads (16 scanlines per H5Dread), auto-handles
// NetCDF4 scale_factor/add_offset attributes and earth_sun_distance AU, and
// feeds compact raw Band-6 windows into a 2-slot double-buffered pinned host
// ring buffer so HDF5 zlib decompression overlaps 100% with GPU OE retrieval.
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
    float lat, lon, sza, vza, raa, surf_p_hpa, alb, aod, op_alh_km;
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
        // [1, n_scan, n_gpx]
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
        // [1, n_scan, n_gpx, n_wl] -> slice ch4_idx (e.g. 0 = 758 nm)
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

struct OrbitIndex {
    int n_scan = 0, n_gpx = 0, n_ch_full = 0;
    int ch0 = 0, ch1 = 0, n_ch_win = 0;
    float esd_au = 1.0f, dau2 = 1.0f;
    std::vector<float> wl_win;         // [n_gpx * n_ch_win]
    std::vector<OrbitPixelMeta> pixels;
};

inline OrbitIndex index_s5p_orbit(
    const std::string& l1b_path, const std::string& l2_path,
    float wl_nom_min, float wl_nom_max, float qa_min, int max_pixels)
{
    OrbitIndex idx;
    hid_t f2 = H5Fopen(l2_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    if (f2 < 0) { fprintf(stderr, "[HDF5] Failed to open L2: %s\n", l2_path.c_str()); exit(1); }

    int ns = 0, ng = 0;
    std::vector<float> qa, lat, lon, alh_m, sza, vza, saa, vaa, sp_pa, alb, aod;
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
    if (!read_2d_float_scaled(f2, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/surface_albedo", ns, ng, alb, 0)) {
        if (!read_2d_float_scaled(f2, "/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/surface_albedo_fitted", ns, ng, alb, 0)) {
            req("/PRODUCT/SUPPORT_DATA/INPUT_DATA/surface_albedo", alb, 0);
        }
    }
    req("/PRODUCT/SUPPORT_DATA/DETAILED_RESULTS/aerosol_optical_thickness", aod);
    H5Fclose(f2);

    // Handle raw uint8 qa_value (0..100) if NetCDF scale_factor attribute was absent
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
            float sp_hpa = (sp > 2000.0f) ? (sp * 0.01f) : sp; // Pa -> hPa (handles already-hPa too)
            float raa = fabsf(saa[k] - vaa[k]);
            raa = fmodf(raa, 360.0f);
            if (raa > 180.0f) raa = 360.0f - raa;
            idx.pixels.push_back({sc, gx, lat[k], lon[k], sz, vz, raa,
                                  fminf(1050.0f, fmaxf(500.0f, sp_hpa)),
                                  fminf(0.90f, fmaxf(0.005f, al)),
                                  fminf(6.0f, fmaxf(0.05f, ao)),
                                  hm * 1e-3f});
        }
    }
    if (max_pixels > 0 && (int)idx.pixels.size() > max_pixels) {
        std::vector<OrbitPixelMeta> sub;
        sub.reserve(max_pixels);
        double step = (double)idx.pixels.size() / (double)max_pixels;
        for (int i = 0; i < max_pixels; ++i) sub.push_back(idx.pixels[(size_t)(i * step)]);
        idx.pixels.swap(sub);
    }

    // Open L1B RA_BD6.nc to extract nominal_wavelength window & earth_sun_distance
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
    H5Fclose(f1);

    // Find tight channel slice [ch0, ch1) covering [wl_nom_min - 0.6, wl_nom_max + 0.6] across all gpx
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
    return idx;
}

// Double-buffered tile slot (pinned host memory allocated by caller)
struct PinnedOrbitTile {
    int count = 0;
    bool eof = false;
    float *sza = nullptr, *vza = nullptr, *raa = nullptr, *surf_p = nullptr;
    float *aod_p = nullptr, *alb_p = nullptr, *lat = nullptr, *lon = nullptr, *op_alh = nullptr;
    int   *scanline = nullptr, *gpx = nullptr;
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
    const std::string& l1b_path, const OrbitIndex& idx, int P_TILE, TileRing* ring)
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
    // ESA S5P RA_BD6.nc uses native (1, 1, 448, 497) single-scanline chunks:
    // reading 1 scanline at a time skips empty/cloudy scanlines with zero wasted zlib work!
    const int SCAN_BLK = 1;
    std::vector<float>   blk_rad((size_t)SCAN_BLK * ng * ncw);
    std::vector<float>   blk_ndb((size_t)SCAN_BLK * ng * ncw);
    std::vector<uint8_t> blk_ql ((size_t)SCAN_BLK * ng * ncw);
    hsize_t mdim[1] = {(hsize_t)((size_t)ng * ncw)};
    hid_t msp_1 = H5Screate_simple(1, mdim, nullptr);
    int loaded_sc0 = -1, loaded_sc1 = -1;

    auto ensure_scan = [&](int sc) {
        if (sc >= loaded_sc0 && sc < loaded_sc1) return;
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

        loaded_sc0 = sc; loaded_sc1 = sc + 1;
    };

    const size_t P_total = idx.pixels.size();
    int w = 0;
    for (size_t p0 = 0; p0 < P_total; p0 += (size_t)P_TILE) {
        size_t p1 = std::min(P_total, p0 + (size_t)P_TILE);
        int Pn = (int)(p1 - p0);
        {
            std::unique_lock<std::mutex> lk(ring->mtx);
            ring->cv_prod.wait(lk, [&] { return !ring->ready[w]; });
        }
        PinnedOrbitTile& sl = ring->slots[w];
        sl.count = Pn;
        sl.eof = false;
        for (int i = 0; i < Pn; ++i) {
            const OrbitPixelMeta& pm = idx.pixels[p0 + i];
            ensure_scan(pm.scanline);
            sl.scanline[i] = pm.scanline;
            sl.gpx[i]      = pm.gpx;
            sl.lat[i]      = pm.lat;
            sl.lon[i]      = pm.lon;
            sl.sza[i]      = pm.sza;
            sl.vza[i]      = pm.vza;
            sl.raa[i]      = pm.raa;
            sl.surf_p[i]   = pm.surf_p_hpa;
            sl.alb_p[i]    = pm.alb;
            sl.aod_p[i]    = pm.aod;
            sl.op_alh[i]   = pm.op_alh_km;
            size_t src_off = ((size_t)(pm.scanline - loaded_sc0) * ng + pm.gpx) * ncw;
            size_t dst_off = (size_t)i * ncw;
            memcpy(sl.raw_rad + dst_off, blk_rad.data() + src_off, (size_t)ncw * sizeof(float));
            memcpy(sl.raw_ndb + dst_off, blk_ndb.data() + src_off, (size_t)ncw * sizeof(float));
            memcpy(sl.raw_ql  + dst_off, blk_ql.data()  + src_off, (size_t)ncw * sizeof(uint8_t));
        }
        {
            std::lock_guard<std::mutex> lk(ring->mtx);
            ring->ready[w] = true;
        }
        ring->cv_cons.notify_one();
        w ^= 1;
    }

    // Signal EOF slot
    {
        std::unique_lock<std::mutex> lk(ring->mtx);
        ring->cv_prod.wait(lk, [&] { return !ring->ready[w]; });
        ring->slots[w].count = 0;
        ring->slots[w].eof = true;
        ring->ready[w] = true;
    }
    ring->cv_cons.notify_one();

    H5Sclose(msp_1);
    H5Sclose(sp_rad); H5Sclose(sp_ndb); H5Sclose(sp_ql);
    H5Dclose(d_rad); H5Dclose(d_ndb); H5Dclose(d_ql);
    H5Fclose(f1);
}

} // namespace s5p_h5
#endif // HAVE_HDF5
