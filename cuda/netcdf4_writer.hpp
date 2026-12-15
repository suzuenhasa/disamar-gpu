#pragma once
// ============================================================================
// Native CF-1.8 NetCDF4 Level-2 Swath Writer via libhdf5 + libhdf5_hl
// (swath_v2/cuda/netcdf4_writer.hpp)
//
// Writes a standard CF-1.8 / TROPOMI-compatible NetCDF4 (.nc) product with:
//   - Proper HDF5 Dimension Scales (H5DS) so xarray, netCDF4, ncdump, Panoply,
//     and QGIS open it natively with zero extra C library dependencies.
//   - Full Rodgers Optimal Estimation diagnostics per pixel:
//       * aerosol_mid_height & aerosol_mid_height_precision (1-sigma, m)
//       * aerosol_optical_thickness & precision
//       * surface_albedo & precision, wavelength_shift, chi_square
//       * degrees_of_freedom (DFS = tr(A)) & averaging_kernel_alh / aod
//       * posterior covariance_matrix [1, n_scan, n_gpx, 4, 4]
//       * formal qa_value & processing_quality_flags bitmask
// ============================================================================
#ifdef HAVE_HDF5
#include <hdf5.h>
#include <hdf5_hl.h>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

namespace nc4_out {

static constexpr float NC_FILL_F32 = 9.9692099683868690e+36f;

// Processing quality flags (bitmask)
static constexpr uint32_t PQF_SUCCESS          = 0u;
static constexpr uint32_t PQF_MAX_ITER         = 1u << 0;
static constexpr uint32_t PQF_HIGH_CHI2        = 1u << 1;
static constexpr uint32_t PQF_LOW_DFS          = 1u << 2;
static constexpr uint32_t PQF_BOUND_CLIPPED    = 1u << 3;
static constexpr uint32_t PQF_SUNGLINT_RISK    = 1u << 4;
static constexpr uint32_t PQF_PURE_L1B_SCREEN  = 1u << 5;
static constexpr uint32_t PQF_VECTOR_RT        = 1u << 6;
static constexpr uint32_t PQF_BILAYER_AAC      = 1u << 7;
static constexpr uint32_t PQF_CIRRUS_SUSPECT   = 1u << 8;
static constexpr uint32_t PQF_SNOW_ICE         = 1u << 9;
static constexpr uint32_t PQF_CLOUD_ADJ_3D     = 1u << 10;

struct PixelResultRecord {
    int32_t scanline, gpx;
    float lat, lon, z_surf_km, op_alh_km;
    float z_amsl_km, z_agl_km, aod, A0, A1, c_rrs, dl_nm;
    float aer_ssa, aer_dz_km;
    float cld_amsl_km, cld_cod;
    float cld_cf;
    float sif_687_mw, sif_760_mw;
    float chi2_dof;
    int32_t n_iter;
    float sig_alh_km, sig_aod, sig_A0, sig_A1;
    float ak_alh, ak_aod, dfs;
    float cov4x4[16];
    float z_low_km = NAN, tau_low = NAN, z_high_km = NAN, tau_high = NAN;
    float qa_val;
    uint32_t pqf;
};

inline void set_str_attr(hid_t obj, const char* name, const std::string& val) {
    hid_t st = H5Tcopy(H5T_C_S1);
    H5Tset_size(st, val.size() + 1);
    H5Tset_strpad(st, H5T_STR_NULLTERM);
    hid_t sp = H5Screate(H5S_SCALAR);
    hid_t at = H5Acreate2(obj, name, st, sp, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(at, st, val.c_str());
    H5Aclose(at); H5Sclose(sp); H5Tclose(st);
}

inline void set_f32_attr(hid_t obj, const char* name, float val) {
    hid_t sp = H5Screate(H5S_SCALAR);
    hid_t at = H5Acreate2(obj, name, H5T_IEEE_F32LE, sp, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(at, H5T_NATIVE_FLOAT, &val);
    H5Aclose(at); H5Sclose(sp);
}

inline void set_i32_attr(hid_t obj, const char* name, int32_t val) {
    hid_t sp = H5Screate(H5S_SCALAR);
    hid_t at = H5Acreate2(obj, name, H5T_STD_I32LE, sp, H5P_DEFAULT, H5P_DEFAULT);
    H5Awrite(at, H5T_NATIVE_INT32, &val);
    H5Aclose(at); H5Sclose(sp);
}

inline hid_t create_dim_scale_i32(hid_t grp, const char* name, int len, const char* units = nullptr) {
    hsize_t dims[1] = {(hsize_t)len};
    hid_t sp = H5Screate_simple(1, dims, nullptr);
    hid_t ds = H5Dcreate2(grp, name, H5T_STD_I32LE, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    std::vector<int32_t> vals(len);
    for (int i = 0; i < len; ++i) vals[i] = i;
    H5Dwrite(ds, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, vals.data());
    H5DSset_scale(ds, name);
    if (units) set_str_attr(ds, "units", units);
    H5Sclose(sp);
    return ds;
}

inline void write_3d_f32(
    hid_t grp, const char* name, int n_scan, int n_gpx, const std::vector<float>& buf,
    hid_t dim_t, hid_t dim_s, hid_t dim_g,
    const char* units, const char* long_name, const char* std_name = nullptr)
{
    hsize_t dims[3]   = {1, (hsize_t)n_scan, (hsize_t)n_gpx};
    hsize_t chunks[3] = {1, (hsize_t)std::min(64, std::max(1, n_scan)), (hsize_t)std::max(1, n_gpx)};
    hid_t sp = H5Screate_simple(3, dims, nullptr);
    hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
    H5Pset_chunk(dcpl, 3, chunks);
    H5Pset_deflate(dcpl, 3);
    float fv = NC_FILL_F32;
    H5Pset_fill_value(dcpl, H5T_NATIVE_FLOAT, &fv);

    hid_t ds = H5Dcreate2(grp, name, H5T_IEEE_F32LE, sp, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    H5Dwrite(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data());
    H5DSattach_scale(ds, dim_t, 0);
    H5DSattach_scale(ds, dim_s, 1);
    H5DSattach_scale(ds, dim_g, 2);
    set_f32_attr(ds, "_FillValue", NC_FILL_F32);
    if (units) set_str_attr(ds, "units", units);
    if (long_name) set_str_attr(ds, "long_name", long_name);
    if (std_name) set_str_attr(ds, "standard_name", std_name);
    if (strcmp(name, "latitude") != 0 && strcmp(name, "longitude") != 0) {
        set_str_attr(ds, "coordinates", "/PRODUCT/longitude /PRODUCT/latitude");
    }
    H5Dclose(ds); H5Pclose(dcpl); H5Sclose(sp);
}

inline void write_3d_u32(
    hid_t grp, const char* name, int n_scan, int n_gpx, const std::vector<uint32_t>& buf,
    hid_t dim_t, hid_t dim_s, hid_t dim_g, const char* long_name)
{
    hsize_t dims[3]   = {1, (hsize_t)n_scan, (hsize_t)n_gpx};
    hsize_t chunks[3] = {1, (hsize_t)std::min(64, std::max(1, n_scan)), (hsize_t)std::max(1, n_gpx)};
    hid_t sp = H5Screate_simple(3, dims, nullptr);
    hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
    H5Pset_chunk(dcpl, 3, chunks);
    H5Pset_deflate(dcpl, 3);
    hid_t ds = H5Dcreate2(grp, name, H5T_STD_U32LE, sp, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    H5Dwrite(ds, H5T_NATIVE_UINT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data());
    H5DSattach_scale(ds, dim_t, 0);
    H5DSattach_scale(ds, dim_s, 1);
    H5DSattach_scale(ds, dim_g, 2);
    if (long_name) set_str_attr(ds, "long_name", long_name);
    set_str_attr(ds, "coordinates", "/PRODUCT/longitude /PRODUCT/latitude");
    H5Dclose(ds); H5Pclose(dcpl); H5Sclose(sp);
}

inline bool write_cf_netcdf4(
    const std::string& nc_path, int n_scan, int n_gpx,
    const std::vector<PixelResultRecord>& recs,
    const std::string& mode_name, int stokes_dim, const std::string& met_src,
    const std::string& l1b_src, bool pure_l1b,
    double gpu_sec, double wall_sec, float esd_au, bool bilayer_mode = false)
{
    hid_t fcpl = H5Pcreate(H5P_FILE_CREATE);
    H5Pset_link_creation_order(fcpl, H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED);
    H5Pset_attr_creation_order(fcpl, H5P_CRT_ORDER_TRACKED | H5P_CRT_ORDER_INDEXED);
    hid_t f = H5Fcreate(nc_path.c_str(), H5F_ACC_TRUNC, fcpl, H5P_DEFAULT);
    H5Pclose(fcpl);
    if (f < 0) { fprintf(stderr, "[NC4] Failed to create %s\n", nc_path.c_str()); return false; }

    // CF-1.8 Global Attributes
    set_str_attr(f, "Conventions", "CF-1.8");
    set_str_attr(f, "title", "DISAMAR-GPU Swath-Batched O2-A Aerosol Layer Height Level-2 Product");
    set_str_attr(f, "source", "DISAMAR-GPU swath_v2 (C++/CUDA + libhdf5)");
    set_str_attr(f, "rt_mode", mode_name);
    set_i32_attr(f, "stokes_dimension", stokes_dim);
    set_str_attr(f, "meteorology_source", met_src);
    set_str_attr(f, "input_l1b", l1b_src);
    set_i32_attr(f, "pure_l1b_mode", pure_l1b ? 1 : 0);
    set_i32_attr(f, "bilayer_aac_mode", bilayer_mode ? 1 : 0);
    set_i32_attr(f, "retrieved_pixel_count", (int32_t)recs.size());
    set_f32_attr(f, "gpu_elapsed_seconds", (float)gpu_sec);
    set_f32_attr(f, "wall_elapsed_seconds", (float)wall_sec);
    set_f32_attr(f, "earth_sun_distance_au", esd_au);

    hid_t g_prod = H5Gcreate2(f, "/PRODUCT", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    hid_t g_supp = H5Gcreate2(g_prod, "SUPPORT_DATA", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);
    hid_t g_det  = H5Gcreate2(g_supp, "DETAILED_RESULTS", H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT);

    hid_t d_time = create_dim_scale_i32(g_prod, "time", 1, "index");
    hid_t d_scan = create_dim_scale_i32(g_prod, "scanline", n_scan, "1");
    hid_t d_gpx  = create_dim_scale_i32(g_prod, "ground_pixel", n_gpx, "1");
    hid_t d_sdim = create_dim_scale_i32(g_prod, "state_vector_length", 4, "1");

    size_t N2 = (size_t)n_scan * n_gpx;
    std::vector<float> v_lat(N2, NC_FILL_F32), v_lon(N2, NC_FILL_F32), v_zsurf(N2, NC_FILL_F32);
    std::vector<float> v_alh(N2, NC_FILL_F32), v_alh_agl(N2, NC_FILL_F32), v_salh(N2, NC_FILL_F32);
    std::vector<float> v_aod(N2, NC_FILL_F32), v_saod(N2, NC_FILL_F32);
    std::vector<float> v_alb(N2, NC_FILL_F32), v_salb(N2, NC_FILL_F32), v_albs(N2, NC_FILL_F32);
    std::vector<float> v_qa(N2, 0.0f), v_chi2(N2, NC_FILL_F32), v_iter(N2, NC_FILL_F32);
    std::vector<float> v_dfs(N2, NC_FILL_F32), v_akalh(N2, NC_FILL_F32), v_akaod(N2, NC_FILL_F32);
    std::vector<float> v_dl(N2, NC_FILL_F32), v_opalh(N2, NC_FILL_F32);
    std::vector<float> v_ssa(N2, NC_FILL_F32), v_dz(N2, NC_FILL_F32);
    std::vector<float> v_cldh(N2, NC_FILL_F32), v_cod(N2, NC_FILL_F32), v_cf(N2, NC_FILL_F32);
    std::vector<float> v_sif687(N2, NC_FILL_F32), v_sif760(N2, NC_FILL_F32);
    std::vector<float> v_zlow(N2, NC_FILL_F32), v_tlow(N2, NC_FILL_F32), v_zhigh(N2, NC_FILL_F32), v_thigh(N2, NC_FILL_F32);
    std::vector<uint32_t> v_pqf(N2, 0u);
    bool any_sif = false, any_cf = false, any_2l = false;

    for (const auto& r : recs) {
        if (r.scanline < 0 || r.scanline >= n_scan || r.gpx < 0 || r.gpx >= n_gpx) continue;
        size_t k = (size_t)r.scanline * n_gpx + r.gpx;
        v_lat[k]     = r.lat;
        v_lon[k]     = r.lon;
        v_zsurf[k]   = r.z_surf_km * 1000.0f;
        v_alh[k]     = r.z_amsl_km * 1000.0f;
        v_alh_agl[k] = r.z_agl_km  * 1000.0f;
        v_salh[k]    = r.sig_alh_km * 1000.0f;
        v_aod[k]     = r.aod;
        v_saod[k]    = r.sig_aod;
        v_alb[k]     = r.A0;
        v_salb[k]    = r.sig_A0;
        v_albs[k]    = r.A1;
        v_qa[k]      = r.qa_val;
        v_chi2[k]    = r.chi2_dof;
        v_iter[k]    = (float)r.n_iter;
        v_dfs[k]     = r.dfs;
        v_akalh[k]   = r.ak_alh;
        v_akaod[k]   = r.ak_aod;
        v_dl[k]      = r.dl_nm;
        v_ssa[k]     = r.aer_ssa;
        v_dz[k]      = r.aer_dz_km;
        if (bilayer_mode) {
            v_cldh[k] = r.cld_amsl_km * 1000.0f;
            v_cod[k]  = r.cld_cod;
            if (std::isfinite(r.cld_cf) && r.cld_cf > 0.0f && r.cld_cf <= 1.05f) { v_cf[k] = r.cld_cf; any_cf = true; }
        }
        if (std::isfinite(r.sif_687_mw) && fabsf(r.sif_687_mw) < 1e4f) { v_sif687[k] = r.sif_687_mw; any_sif = true; }
        if (std::isfinite(r.sif_760_mw) && fabsf(r.sif_760_mw) < 1e4f) { v_sif760[k] = r.sif_760_mw; any_sif = true; }
        if (std::isfinite(r.z_low_km))  { v_zlow[k]  = r.z_low_km  * 1000.0f; v_tlow[k]  = r.tau_low;  any_2l = true; }
        if (std::isfinite(r.z_high_km)) { v_zhigh[k] = r.z_high_km * 1000.0f; v_thigh[k] = r.tau_high; any_2l = true; }
        if (std::isfinite(r.op_alh_km) && r.op_alh_km > 0.0f) v_opalh[k] = r.op_alh_km * 1000.0f;
        v_pqf[k]     = r.pqf;
    }

    write_3d_f32(g_prod, "latitude",  n_scan, n_gpx, v_lat,  d_time, d_scan, d_gpx, "degrees_north", "pixel center latitude", "latitude");
    write_3d_f32(g_prod, "longitude", n_scan, n_gpx, v_lon,  d_time, d_scan, d_gpx, "degrees_east",  "pixel center longitude", "longitude");
    write_3d_f32(g_prod, "aerosol_mid_height",           n_scan, n_gpx, v_alh,     d_time, d_scan, d_gpx, "m", "Aerosol mid-layer height above mean sea level", "aerosol_layer_height");
    write_3d_f32(g_prod, "aerosol_mid_height_agl",       n_scan, n_gpx, v_alh_agl, d_time, d_scan, d_gpx, "m", "Aerosol mid-layer height above ground level");
    write_3d_f32(g_prod, "aerosol_mid_height_precision", n_scan, n_gpx, v_salh,    d_time, d_scan, d_gpx, "m", "1-sigma posterior uncertainty of aerosol mid-layer height");
    write_3d_f32(g_prod, "aerosol_optical_thickness",           n_scan, n_gpx, v_aod,  d_time, d_scan, d_gpx, "1", "Retrieved 760 nm aerosol optical thickness");
    write_3d_f32(g_prod, "aerosol_optical_thickness_precision", n_scan, n_gpx, v_saod, d_time, d_scan, d_gpx, "1", "1-sigma posterior uncertainty of aerosol optical thickness");
    write_3d_f32(g_prod, "surface_altitude", n_scan, n_gpx, v_zsurf, d_time, d_scan, d_gpx, "m", "Surface elevation above mean sea level", "surface_altitude");
    write_3d_f32(g_prod, "qa_value",         n_scan, n_gpx, v_qa,    d_time, d_scan, d_gpx, "1", "Continuous quality assurance value [0..1]");

    write_3d_f32(g_det, "surface_albedo_758nm",           n_scan, n_gpx, v_alb,   d_time, d_scan, d_gpx, "1", "Retrieved surface albedo at 764 nm reference");
    write_3d_f32(g_det, "surface_albedo_precision",       n_scan, n_gpx, v_salb,  d_time, d_scan, d_gpx, "1", "1-sigma posterior uncertainty of surface albedo");
    write_3d_f32(g_det, "surface_albedo_slope",           n_scan, n_gpx, v_albs,  d_time, d_scan, d_gpx, "1", "Retrieved linear surface albedo slope across O2-A");
    write_3d_f32(g_det, "chi_square",                     n_scan, n_gpx, v_chi2,  d_time, d_scan, d_gpx, "1", "Reduced chi-square per degree of freedom");
    write_3d_f32(g_det, "number_of_iterations",           n_scan, n_gpx, v_iter,  d_time, d_scan, d_gpx, "1", "Number of Rodgers Levenberg-Marquardt iterations");
    write_3d_f32(g_det, "degrees_of_freedom",             n_scan, n_gpx, v_dfs,   d_time, d_scan, d_gpx, "1", "Degrees of freedom for signal tr(A)");
    write_3d_f32(g_det, "averaging_kernel_alh",           n_scan, n_gpx, v_akalh, d_time, d_scan, d_gpx, "1", "Diagonal averaging kernel sensitivity for ALH (A_00)");
    write_3d_f32(g_det, "averaging_kernel_aod",           n_scan, n_gpx, v_akaod, d_time, d_scan, d_gpx, "1", "Diagonal averaging kernel sensitivity for ln(AOD) (A_11)");
    write_3d_f32(g_det, "wavelength_calibration_offset",     n_scan, n_gpx, v_dl,    d_time, d_scan, d_gpx, "nm", "Retrieved per-pixel spectral wavelength shift");
    write_3d_f32(g_det, "aerosol_single_scattering_albedo",  n_scan, n_gpx, v_ssa,   d_time, d_scan, d_gpx, "1",  "Aerosol single-scattering albedo at 760 nm");
    write_3d_f32(g_det, "aerosol_layer_thickness_km",        n_scan, n_gpx, v_dz,    d_time, d_scan, d_gpx, "km", "Aerosol geometric layer thickness");
    if (bilayer_mode) {
        write_3d_f32(g_det, "cloud_mid_height",        n_scan, n_gpx, v_cldh, d_time, d_scan, d_gpx, "m", "Retrieved underlying cloud deck mid-height AMSL (Bi-Layer AAC mode)");
        write_3d_f32(g_det, "cloud_optical_thickness", n_scan, n_gpx, v_cod,  d_time, d_scan, d_gpx, "1", "Retrieved underlying cloud optical depth at 760 nm (Bi-Layer AAC mode)");
        if (any_cf) {
            write_3d_f32(g_det, "cloud_fraction",      n_scan, n_gpx, v_cf,   d_time, d_scan, d_gpx, "1", "Retrieved effective sub-pixel cloud fraction (IPA Bi-Layer AAC mode)");
        }
    }
    if (any_sif) {
        write_3d_f32(g_det, "sif_687_mw", n_scan, n_gpx, v_sif687, d_time, d_scan, d_gpx, "mW m-2 sr-1 nm-1", "Retrieved red solar-induced chlorophyll fluorescence at 687 nm (O2-B)");
        write_3d_f32(g_det, "sif_760_mw", n_scan, n_gpx, v_sif760, d_time, d_scan, d_gpx, "mW m-2 sr-1 nm-1", "Retrieved far-red solar-induced chlorophyll fluorescence at 758 nm (O2-A)");
    }
    if (any_2l) {
        write_3d_f32(g_det, "aerosol_low_height",  n_scan, n_gpx, v_zlow,  d_time, d_scan, d_gpx, "m", "2-peak vertical profile: boundary-layer mode height AMSL");
        write_3d_f32(g_det, "aerosol_low_aod",     n_scan, n_gpx, v_tlow,  d_time, d_scan, d_gpx, "1", "2-peak vertical profile: boundary-layer mode AOD");
        write_3d_f32(g_det, "aerosol_high_height", n_scan, n_gpx, v_zhigh, d_time, d_scan, d_gpx, "m", "2-peak vertical profile: lofted plume mode height AMSL");
        write_3d_f32(g_det, "aerosol_high_aod",    n_scan, n_gpx, v_thigh, d_time, d_scan, d_gpx, "1", "2-peak vertical profile: lofted plume mode AOD");
    }
    write_3d_f32(g_det, "reference_knmi_alh",                n_scan, n_gpx, v_opalh, d_time, d_scan, d_gpx, "m",  "Co-located operational KNMI L2 ALH (when --l2 supplied)");
    write_3d_u32(g_det, "processing_quality_flags",       n_scan, n_gpx, v_pqf,   d_time, d_scan, d_gpx, "Bitmask: b0=max_iter b1=high_chi2 b2=low_dfs b3=clipped b4=glint b5=pure_l1b b6=vector_rt b7=bilayer b8=cirrus_suspect b9=snow_ice b10=cloud_adj_3d");

    // Compact 5D posterior covariance [1, n_scan, n_gpx, 4, 4] (chunked + zlib -> sparse NaNs compress tiny!)
    {
        hsize_t dims[5]   = {1, (hsize_t)n_scan, (hsize_t)n_gpx, 4, 4};
        hsize_t chunks[5] = {1, (hsize_t)std::min(32, std::max(1, n_scan)), (hsize_t)std::max(1, n_gpx), 4, 4};
        std::vector<float> cov_buf(N2 * 16, NC_FILL_F32);
        for (const auto& r : recs) {
            if (r.scanline < 0 || r.scanline >= n_scan || r.gpx < 0 || r.gpx >= n_gpx) continue;
            size_t k = ((size_t)r.scanline * n_gpx + r.gpx) * 16;
            memcpy(cov_buf.data() + k, r.cov4x4, 16 * sizeof(float));
        }
        hid_t sp = H5Screate_simple(5, dims, nullptr);
        hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
        H5Pset_chunk(dcpl, 5, chunks);
        H5Pset_deflate(dcpl, 3);
        float fv = NC_FILL_F32;
        H5Pset_fill_value(dcpl, H5T_NATIVE_FLOAT, &fv);
        hid_t ds = H5Dcreate2(g_det, "covariance_matrix", H5T_IEEE_F32LE, sp, H5P_DEFAULT, dcpl, H5P_DEFAULT);
        H5Dwrite(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, cov_buf.data());
        H5DSattach_scale(ds, d_time, 0);
        H5DSattach_scale(ds, d_scan, 1);
        H5DSattach_scale(ds, d_gpx,  2);
        H5DSattach_scale(ds, d_sdim, 3);
        H5DSattach_scale(ds, d_sdim, 4);
        set_f32_attr(ds, "_FillValue", NC_FILL_F32);
        set_str_attr(ds, "long_name", "Posterior error covariance matrix for [z_agl_km, ln_aod, A0, A1]");
        H5Dclose(ds); H5Pclose(dcpl); H5Sclose(sp);
    }

    H5Dclose(d_time); H5Dclose(d_scan); H5Dclose(d_gpx); H5Dclose(d_sdim);
    H5Gclose(g_det); H5Gclose(g_supp); H5Gclose(g_prod);
    H5Fclose(f);
    printf("[NC4] Wrote CF-1.8 NetCDF4 product: %s (%zu retrieved pixels on %dx%d swath)\n",
           nc_path.c_str(), recs.size(), n_scan, n_gpx);
    return true;
}

} // namespace nc4_out
#endif // HAVE_HDF5
