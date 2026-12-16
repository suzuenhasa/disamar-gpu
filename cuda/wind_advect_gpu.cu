// ============================================================================
// DISAMAR-GPU Native CUDA 3D Lagrangian Wind-Advection Engine
// (swath_v2/cuda/wind_advect_gpu.cu)
//
// Runs 100% on GPU (FP32, 0 FP64 ops) to advect retrieved Sentinel-5P aerosol
// & cloud pixels in 3D along real 4D (time, pressure, lat, lon) ECMWF winds
// (u, v, w) at each pixel's exact retrieved altitude z_ALH / CTH!
//
// Outputs BOTH:
//   1. Cinema Mode cropped equirectangular RGBA texture frames (exact match to
//      viz/globe/atmosphere.js 2048x1024 swath encoding: R=haze, G=ALH/15,
//      B=cloud, A=CTH/18) for <0.2 ms/frame texSubImage2D WebGL2 playback!
//   2. Pinpoint Mode advected 3D particle frames (lat, lon, z_km, aod, aai)
//      for 60 FPS GPU point-cloud animation!
//
// Build:
//   nvcc -O3 -std=c++17 -arch=sm_75 cuda/wind_advect_gpu.cu \
//     -I$HOME/anaconda3/include -L$HOME/anaconda3/lib \
//     -Xlinker -rpath,$HOME/anaconda3/lib -lhdf5 -lz -o bin/wind-advect-gpu
// ============================================================================
#include <cuda_runtime.h>
#include <hdf5.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <sys/stat.h>

#define CUDA_CHECK(x) do { \
    cudaError_t e = (x); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERROR] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

static constexpr uint32_t WBIN_MAGIC = 0x4E494257u; // "WBIN"

struct WindGridHeader {
    uint32_t magic, version, n_h, n_p, n_lat, n_lon;
    float h0, dh, lat0, dlat, lon0, dlon;
};

struct Parcel {
    float lat, lon, z_km;
    float aod, aai, sig_km;
    float qa, t_hr, t_day;
    int day_idx;
};

// Causal asymmetric temporal envelope for multi-day polar-orbit animations:
// - Strictly FORWARD-causal: smoke rides real 3D ERA5 winds for +15h at full strength,
//   then smoothly hands off to Day d+1 over [+15h .. +27h] (zero backward ghosts on yesterday!).
// - Uses unified daily t_day so all 4 orbits of a day transition together (no marching orbit strips!).
__device__ __forceinline__ float causal_env_dev(float t_target, float t_day, float tau_t, int multi_day) {
    if (!multi_day) return 1.0f;
    float dt = t_target - t_day;
    if (dt >= 0.0f) {
        // Forward in time: full strength 0..15h, smooth C1 fade 15..27h
        float t_hold = 1.35f * tau_t; // ~14.85h for tau=11
        float t_end  = 2.45f * tau_t; // ~26.95h for tau=11
        if (dt <= t_hold) return 1.0f;
        if (dt >= t_end)  return 0.0f;
        float u = (t_end - dt) / (t_end - t_hold);
        return u * u * (3.0f - 2.0f * u);
    } else {
        // Backward in time: ONLY gentle assimilation handoff in final 8h before next overpass (NEVER on yesterday!)
        float t_bwd = 0.75f * tau_t; // ~8.25h for tau=11
        float ab = -dt;
        if (ab >= t_bwd) return 0.0f;
        float u = 1.0f - ab / t_bwd;
        return u * u * (3.0f - 2.0f * u);
    }
}

// ---------- Device 4D Wind Trilinear + Time Sampler (0 FP64 ops!) ----------
__device__ __forceinline__ void sample_wind_3d_dev(
    float lat, float lon, float z_km, float t_hr,
    int n_h, int n_p, int n_lat, int n_lon,
    float h0, float inv_dh, float lat0, float inv_dlat, float lon0, float inv_dlon,
    const float* __restrict__ u4d, const float* __restrict__ v4d,
    const float* __restrict__ w4d, const float* __restrict__ z4d,
    float& out_u, float& out_v, float& out_w)
{
    float ft = fminf((float)(n_h - 1) - 1e-4f, fmaxf(0.0f, (t_hr - h0) * inv_dh));
    int it0 = (int)ft;
    float dt = ft - (float)it0;

    float fla = fminf((float)(n_lat - 1) - 1e-4f, fmaxf(0.0f, (lat - lat0) * inv_dlat));
    int ia0 = (int)fla;
    float da = fla - (float)ia0;

    int io0, io1;
    float do_;
    bool wrap_lon = ((float)n_lon / inv_dlon) >= 350.0f;
    if (wrap_lon) {
        float dlon_w = lon - lon0;
        dlon_w -= 360.0f * floorf(dlon_w / 360.0f);
        float flo = dlon_w * inv_dlon;
        io0 = (int)floorf(flo);
        do_ = flo - (float)io0;
        io0 = ((io0 % n_lon) + n_lon) % n_lon;
        io1 = (io0 + 1) % n_lon;
    } else {
        float flo = fminf((float)(n_lon - 1) - 1e-4f, fmaxf(0.0f, (lon - lon0) * inv_dlon));
        io0 = (int)flo;
        io1 = io0 + 1;
        do_ = flo - (float)io0;
    }

    float w00 = (1.0f - da) * (1.0f - do_);
    float w01 = (1.0f - da) * do_;
    float w10 = da * (1.0f - do_);
    float w11 = da * do_;

    const int stride_lat = n_lon;
    const int stride_p   = n_lat * n_lon;
    const int stride_h   = n_p * stride_p;
    const int r0 = ia0 * stride_lat;
    const int r1 = (ia0 + 1) * stride_lat;
    const int b00 = r0 + io0;
    const int b01 = r0 + io1;
    const int b10 = r1 + io0;
    const int b11 = r1 + io1;

    float zp[16], up[16], vp[16], wp[16];
    int np = min(n_p, 16);
    for (int p = 0; p < np; ++p) {
        int off0 = it0 * stride_h + p * stride_p;
        int off1 = off0 + stride_h;
        auto mix4 = [&](const float* arr) {
            float a0 = w00 * arr[off0 + b00] + w01 * arr[off0 + b01] + w10 * arr[off0 + b10] + w11 * arr[off0 + b11];
            float a1 = w00 * arr[off1 + b00] + w01 * arr[off1 + b01] + w10 * arr[off1 + b10] + w11 * arr[off1 + b11];
            return fmaf(dt, a1 - a0, a0);
        };
        zp[p] = mix4(z4d);
        up[p] = mix4(u4d);
        vp[p] = mix4(v4d);
        wp[p] = mix4(w4d);
    }

    float zc = fminf(zp[np - 1] - 1e-4f, fmaxf(zp[0], z_km));
    int k1 = 1;
    while (k1 < np - 1 && zp[k1] < zc) ++k1;
    int k0 = k1 - 1;
    float fz = fminf(1.0f, fmaxf(0.0f, (zc - zp[k0]) / fmaxf(1e-4f, zp[k1] - zp[k0])));
    out_u = fmaf(fz, up[k1] - up[k0], up[k0]);
    out_v = fmaf(fz, vp[k1] - vp[k0], vp[k0]);
    out_w = fmaf(fz, wp[k1] - wp[k0], wp[k0]);
}

__device__ __forceinline__ void advect_rk2_dev(
    float& lat, float& lon, float& z_km, float t0, float t_target, int n_sub,
    int n_h, int n_p, int n_lat, int n_lon,
    float h0, float inv_dh, float lat0, float inv_dlat, float lon0, float inv_dlon,
    const float* __restrict__ u4d, const float* __restrict__ v4d,
    const float* __restrict__ w4d, const float* __restrict__ z4d)
{
    constexpr float INV_RE = 1.0f / 6371000.0f;
    constexpr float RAD2DEG = 57.29577951308232f;
    constexpr float DEG2RAD = 0.017453292519943295f;
    float dt_hr = (t_target - t0) / (float)n_sub;
    float dt_s  = dt_hr * 3600.0f;
    for (int s = 0; s < n_sub; ++s) {
        float tc = t0 + (float)s * dt_hr;
        float u1, v1, w1, u2, v2, w2;
        sample_wind_3d_dev(lat, lon, z_km, tc, n_h, n_p, n_lat, n_lon, h0, inv_dh, lat0, inv_dlat, lon0, inv_dlon, u4d, v4d, w4d, z4d, u1, v1, w1);
        float c1 = fmaxf(0.15f, __cosf(lat * DEG2RAD));
        float lam = lat + 0.5f * (v1 * dt_s * INV_RE) * RAD2DEG;
        float lom = lon + 0.5f * (u1 * dt_s * INV_RE / c1) * RAD2DEG;
        float zm  = fminf(14.5f, fmaxf(0.08f, z_km + 0.5f * w1 * dt_s * 1e-3f));
        sample_wind_3d_dev(lam, lom, zm, tc + 0.5f * dt_hr, n_h, n_p, n_lat, n_lon, h0, inv_dh, lat0, inv_dlat, lon0, inv_dlon, u4d, v4d, w4d, z4d, u2, v2, w2);
        float cm = fmaxf(0.15f, __cosf(lam * DEG2RAD));
        lat  += (v2 * dt_s * INV_RE) * RAD2DEG;
        lon  += (u2 * dt_s * INV_RE / cm) * RAD2DEG;
        if (lon >  180.0f) lon -= 360.0f;
        if (lon < -180.0f) lon += 360.0f;
        lat = fminf(89.5f, fmaxf(-89.5f, lat));
        z_km = fminf(14.5f, fmaxf(0.08f, z_km + w2 * dt_s * 1e-3f));
    }
}

__device__ __forceinline__ float haze_strength_dev(float aod, float aai) {
    return (0.19f + 0.86f * (1.0f - expf(-fmaxf(0.0f, aai) * 0.86f))) *
           (1.0f - expf(-fmaxf(0.0f, aod) * 1.65f));
}

// Kernel 1: Advect aerosols or clouds in 3D and splat into cropped Cinema texture!
// Uses C1 smoothstep temporal envelope + even/odd day parity tracking so consecutive
// days bridge at 100% solid brightness while fading/appearing plumes glide smoothly 0<->1 (zero cliffs!).
__global__ void k_advect_splat_swath(
    int N, int is_cloud, int multi_day, float t_target, float tau_t,
    int W_full, int H_full, int x0, int y0, int cw, int ch,
    int n_h, int n_p, int n_lat, int n_lon,
    float h0, float inv_dh, float lat0, float inv_dlat, float lon0, float inv_dlon,
    const float* __restrict__ u4d, const float* __restrict__ v4d,
    const float* __restrict__ w4d, const float* __restrict__ z4d,
    const Parcel* __restrict__ parcels,
    float* __restrict__ acc_wg, float* __restrict__ acc_w,
    float* __restrict__ acc_s, float* __restrict__ acc_hz,
    int* __restrict__ max_e0, int* __restrict__ max_e1)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    Parcel p = parcels[i];
    float env = causal_env_dev(t_target, p.t_day, tau_t, multi_day);
    if (env <= 1e-4f) return;
    float dt_hr_abs = fabsf(t_target - p.t_hr);
    int n_sub = max(4, min(28, __float2int_rn(dt_hr_abs * 1.5f) + 2));

    float lat = p.lat, lon = p.lon, z = p.z_km;
    advect_rk2_dev(lat, lon, z, p.t_hr, t_target, n_sub,
                   n_h, n_p, n_lat, n_lon, h0, inv_dh, lat0, inv_dlat, lon0, inv_dlon,
                   u4d, v4d, w4d, z4d);

    float strength = is_cloud ? fminf(1.0f, p.aod) : haze_strength_dev(p.aod, p.aai);
    if (!(z > 0.0f && strength > 0.01f)) return;

    // Temporal handoff weight (eliminates double-plume ghosting in overlap zones)
    float dt = (t_target - p.t_hr) / tau_t;
    float wt = env * (expf(-0.5f * dt * dt) + 1e-4f);
    float prec_w = is_cloud ? wt : (wt * p.qa / (p.sig_km * p.sig_km + 0.25f));
    int env_bits = __float_as_int(env);
    int* max_e_parity = ((p.day_idx & 1) == 0) ? max_e0 : max_e1;

    // Exact Cinema atmosphereField() coordinates on equirectangular map!
    float fx = (lon / 360.0f + 0.5f) * (float)W_full - 0.5f;
    float fy = (lat / 180.0f + 0.5f) * (float)H_full - 0.5f;
    int X = (int)floorf(fx), Y = (int)floorf(fy);

    // Scale kernel angularly with texture resolution so 1024x512 and 2048x1024 stay equally crisp!
    float tscale = (float)W_full / 2048.0f;
    float rbase = fmaxf(1.85f, 3.0f * tscale);
    float rad2 = rbase * rbase + (3.5f * tscale * tscale) * fminf(2.0f, dt_hr_abs);
    int rlim = (int)ceilf(sqrtf(rad2));
    for (int dy = -rlim; dy <= rlim + 1; ++dy) {
        int yy = Y + dy;
        int ly = yy - y0;
        if (ly < 0 || ly >= ch || yy < 0 || yy >= H_full) continue;
        float dyf = (float)yy - fy;
        for (int dx = -rlim; dx <= rlim + 1; ++dx) {
            int xx = (X + dx + W_full) % W_full;
            int lx = xx - x0;
            if (lx < 0 || lx >= cw) continue;
            float dxf = (float)(X + dx) - fx;
            float d2 = dxf * dxf + dyf * dyf;
            if (d2 >= rad2) continue;
            float q = 1.0f - d2 / rad2;
            float kg = q * q * q;
            float kw = kg * prec_w;
            int idx = ly * cw + lx;
            atomicAdd(&acc_wg[idx], kg);
            atomicAdd(&acc_w[idx],  kw);
            atomicAdd(&acc_s[idx],  kw * strength);
            atomicAdd(&acc_hz[idx], kw * strength * z);
            if (max_e_parity) atomicMax(&max_e_parity[idx], env_bits);
        }
    }
}

// Kernel 2: Finalize RGBA uint8 cropped Cinema texture (zero hard cliffs: env_tot = min(1, e_even + e_odd)!)
__global__ void k_finalize_swath_rgba(
    int cw, int ch, int multi_day,
    const float* __restrict__ awg_a, const float* __restrict__ aw_a,
    const float* __restrict__ as_a,  const float* __restrict__ ah_a,
    const int*   __restrict__ me0_a, const int*   __restrict__ me1_a,
    const float* __restrict__ awg_c, const float* __restrict__ aw_c,
    const float* __restrict__ as_c,  const float* __restrict__ ah_c,
    const int*   __restrict__ me0_c, const int*   __restrict__ me1_c,
    uint8_t* __restrict__ rgba_out)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= cw * ch) return;
    uint8_t r = 0, g = 0, b = 0, a = 0;
    float wa = aw_a[idx], wga = awg_a[idx];
    if (wa > 1e-8f && wga > 1e-5f) {
        float sa = as_a[idx];
        float dens = wga / (wga + 0.55f);
        float env_a = multi_day ? fminf(1.0f, __int_as_float(me0_a[idx]) + __int_as_float(me1_a[idx])) : 1.0f;
        float val  = (sa / wa) * dens * env_a;
        r = (uint8_t)min(255, max(0, __float2int_rn(255.0f * val)));
        g = (uint8_t)min(255, max(0, __float2int_rn(255.0f * (ah_a[idx] / fmaxf(1e-8f, sa)) / 15.0f)));
    }
    float wc = aw_c[idx], wgc = awg_c[idx];
    if (wc > 1e-8f && wgc > 1e-5f) {
        float sc = as_c[idx];
        float dens = wgc / (wgc + 0.85f);
        float env_c = multi_day ? fminf(1.0f, __int_as_float(me0_c[idx]) + __int_as_float(me1_c[idx])) : 1.0f;
        float val  = (sc / wc) * dens * env_c;
        b = (uint8_t)min(255, max(0, __float2int_rn(255.0f * val)));
        a = (uint8_t)min(255, max(0, __float2int_rn(255.0f * (ah_c[idx] / fmaxf(1e-8f, sc)) / 18.0f)));
    }
    rgba_out[idx * 4 + 0] = r;
    rgba_out[idx * 4 + 1] = g;
    rgba_out[idx * 4 + 2] = b;
    rgba_out[idx * 4 + 3] = a;
}

// Kernel 3: Smooth swath-edge fade (GPU equivalent of atmosphere.js integral-image feathering)
__global__ void k_feather_edges(int cw, int ch, int fstep, const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    int lx = blockIdx.x * blockDim.x + threadIdx.x;
    int ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= cw || ly >= ch) return;
    int idx = (ly * cw + lx) * 4;
    uint8_t r = src[idx], g = src[idx + 1], b = src[idx + 2], a = src[idx + 3];
    if (!(r || b)) {
        dst[idx] = 0; dst[idx + 1] = 0; dst[idx + 2] = 0; dst[idx + 3] = 0;
        return;
    }
    int fspan = 2 * fstep;
    int hit = 0, tot = 0;
    for (int dy = -fspan; dy <= fspan; dy += fstep) {
        int yy = ly + dy;
        for (int dx = -fspan; dx <= fspan; dx += fstep) {
            int xx = lx + dx;
            ++tot;
            if (xx >= 0 && xx < cw && yy >= 0 && yy < ch) {
                int j = (yy * cw + xx) * 4;
                if (src[j] || src[j + 2]) ++hit;
            }
        }
    }
    float t = fminf(1.0f, fmaxf(0.0f, ((float)hit / (float)tot - 0.35f) / 0.50f));
    float fade = 0.12f + 0.88f * t * t * (3.0f - 2.0f * t);
    dst[idx + 0] = (uint8_t)__float2int_rn((float)r * fade);
    dst[idx + 1] = g;
    dst[idx + 2] = (uint8_t)__float2int_rn((float)b * fade);
    dst[idx + 3] = a;
}

// Kernel 4: Advect Pinpoint 3D particles directly into int16[N_pts * 6] (lat, lon, z_km, aod, aai, env)
// Keeps valid advected position slightly past t_cut (up to t_cut+3h with env=0) so frame-to-frame
// interpolation glides cleanly from opacity 0->1->0 with zero sudden popping or teleporting!
__global__ void k_advect_pinpoint(
    int N_pts, int multi_day, float t_target, float tau_t,
    int n_h, int n_p, int n_lat, int n_lon,
    float h0, float inv_dh, float lat0, float inv_dlat, float lon0, float inv_dlon,
    const float* __restrict__ u4d, const float* __restrict__ v4d,
    const float* __restrict__ w4d, const float* __restrict__ z4d,
    const Parcel* __restrict__ pts,
    int16_t* __restrict__ out_i16)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N_pts) return;
    Parcel p = pts[i];
    float dt_day = t_target - p.t_day;
    float env = causal_env_dev(t_target, p.t_day, tau_t, multi_day);
    if (multi_day && (dt_day > 2.45f * tau_t + 3.0f || dt_day < -(0.75f * tau_t + 3.0f))) {
        out_i16[i * 6 + 0] = 0;
        out_i16[i * 6 + 1] = 0;
        out_i16[i * 6 + 2] = 0;
        out_i16[i * 6 + 3] = 0;
        out_i16[i * 6 + 4] = -1000;
        out_i16[i * 6 + 5] = 0;
        return;
    }
    float dt_hr_abs = fabsf(t_target - p.t_hr);
    int n_sub = max(4, min(28, __float2int_rn(dt_hr_abs * 1.5f) + 2));
    float lat = p.lat, lon = p.lon, z = p.z_km;
    advect_rk2_dev(lat, lon, z, p.t_hr, t_target, n_sub,
                   n_h, n_p, n_lat, n_lon, h0, inv_dh, lat0, inv_dlat, lon0, inv_dlon,
                   u4d, v4d, w4d, z4d);
    auto cl = [](float v) -> int16_t { return (int16_t)min(32767, max(-32768, __float2int_rn(v))); };
    out_i16[i * 6 + 0] = cl(lat * 100.0f);
    out_i16[i * 6 + 1] = cl(lon * 100.0f);
    out_i16[i * 6 + 2] = cl(z * 1000.0f);
    out_i16[i * 6 + 3] = cl(fminf(15.0f, fmaxf(0.0f, p.aod)) * 1000.0f);
    out_i16[i * 6 + 4] = cl(fminf(30.0f, fmaxf(-10.0f, p.aai)) * 500.0f);
    out_i16[i * 6 + 5] = cl(env * 10000.0f);
}

// ---------- Host HDF5 Readers ----------
static bool read_h5_2d(hid_t fid, const char* path, int& n0, int& n1, std::vector<float>& out) {
    if (H5Lexists(fid, path, H5P_DEFAULT) <= 0) return false;
    hid_t ds = H5Dopen2(fid, path, H5P_DEFAULT);
    if (ds < 0) return false;
    hid_t sp = H5Dget_space(ds);
    int nd = H5Sget_simple_extent_ndims(sp);
    hsize_t dims[4] = {0};
    H5Sget_simple_extent_dims(sp, dims, nullptr);
    H5Sclose(sp);
    if (nd == 3) { n0 = (int)dims[1]; n1 = (int)dims[2]; }
    else if (nd == 2) { n0 = (int)dims[0]; n1 = (int)dims[1]; }
    else { H5Dclose(ds); return false; }
    out.resize((size_t)n0 * n1);
    herr_t rc = H5Dread(ds, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
    H5Dclose(ds);
    return rc >= 0;
}

static bool read_h5_delta_time(hid_t fid, std::vector<double>& dt_hr) {
    const char* path = "/PRODUCT/delta_time";
    if (H5Lexists(fid, path, H5P_DEFAULT) <= 0) return false;
    hid_t ds = H5Dopen2(fid, path, H5P_DEFAULT);
    if (ds < 0) return false;
    hid_t sp = H5Dget_space(ds);
    int nd = H5Sget_simple_extent_ndims(sp);
    hsize_t dims[4] = {0};
    H5Sget_simple_extent_dims(sp, dims, nullptr);
    H5Sclose(sp);
    int n = (nd == 2) ? (int)dims[1] : (int)dims[0];
    std::vector<int32_t> ms(n);
    herr_t rc = H5Dread(ds, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, ms.data());
    H5Dclose(ds);
    if (rc < 0) return false;
    dt_hr.resize(n);
    for (int i = 0; i < n; ++i) {
        double sec = (double)ms[i] * 1e-3;
        double mod = fmod(sec, 86400.0);
        if (mod < 0.0) mod += 86400.0;
        dt_hr[i] = mod / 3600.0;
    }
    return true;
}

int main(int argc, char** argv) {
    std::string wind_path, out_dir, date_str = "2025-06-03";
    std::vector<std::string> nc_paths, l2_paths, cld_paths, aai_paths;
    std::vector<float> orb_times_cli;
    float lat_min = -65.0f, lat_max = 84.0f, lon_min = -180.0f, lon_max = 180.0f;
    float t_start = 17.5f, t_end = 23.5f, tau_t = 1.65f, bg_aod = 0.0f, aai_min = -999.0f;
    int n_frames = 36, max_pin_pts = 72000, doy = 154;
    int W_full = 1024, H_full = 512;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--wind" && i + 1 < argc) wind_path = argv[++i];
        else if (a == "--nc" && i + 1 < argc) nc_paths.push_back(argv[++i]);
        else if (a == "--t-orb" && i + 1 < argc) orb_times_cli.push_back((float)atof(argv[++i]));
        else if (a == "--l2" && i + 1 < argc) l2_paths.push_back(argv[++i]);
        else if (a == "--cloud" && i + 1 < argc) cld_paths.push_back(argv[++i]);
        else if (a == "--aai" && i + 1 < argc) aai_paths.push_back(argv[++i]);
        else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--date" && i + 1 < argc) date_str = argv[++i];
        else if (a == "--doy" && i + 1 < argc) doy = atoi(argv[++i]);
        else if (a == "--t-start" && i + 1 < argc) t_start = (float)atof(argv[++i]);
        else if (a == "--t-end" && i + 1 < argc) t_end = (float)atof(argv[++i]);
        else if (a == "--tau" && i + 1 < argc) tau_t = (float)atof(argv[++i]);
        else if (a == "--bg-aod" && i + 1 < argc) bg_aod = (float)atof(argv[++i]);
        else if (a == "--aai-min" && i + 1 < argc) aai_min = (float)atof(argv[++i]);
        else if (a == "--frames" && i + 1 < argc) n_frames = atoi(argv[++i]);
        else if (a == "--max-pts" && i + 1 < argc) max_pin_pts = atoi(argv[++i]);
        else if (a == "--tex-w" && i + 1 < argc) W_full = atoi(argv[++i]);
        else if (a == "--tex-h" && i + 1 < argc) H_full = atoi(argv[++i]);
        else if (a == "--bbox" && i + 1 < argc) {
            sscanf(argv[++i], "%f,%f,%f,%f", &lat_min, &lat_max, &lon_min, &lon_max);
        }
    }
    if (wind_path.empty() || nc_paths.empty() || out_dir.empty()) {
        fprintf(stderr, "Usage: wind-advect-gpu --wind <wind.wbin> --nc <orb1.nc> [--nc <orb2.nc>] --l2 <l2_1.nc> [--cloud <c1.nc>] [--aai <aai1.nc>] --out-dir <dir>\n");
        return 1;
    }
    mkdir(out_dir.c_str(), 0755);

    auto wall0 = std::chrono::steady_clock::now();

    // 1. Load 4D ECMWF wind binary (.wbin)
    FILE* fw = fopen(wind_path.c_str(), "rb");
    if (!fw) { perror("fopen wind"); return 1; }
    WindGridHeader wh{};
    if (fread(&wh, sizeof(wh), 1, fw) != 1 || wh.magic != WBIN_MAGIC) {
        fprintf(stderr, "Invalid wind grid header in %s\n", wind_path.c_str()); return 1;
    }
    size_t wn = (size_t)wh.n_h * wh.n_p * wh.n_lat * wh.n_lon;
    std::vector<float> hu(wn), hv(wn), hw(wn), hz(wn);
    if (fread(hu.data(), 4, wn, fw) != wn || fread(hv.data(), 4, wn, fw) != wn ||
        fread(hw.data(), 4, wn, fw) != wn || fread(hz.data(), 4, wn, fw) != wn) {
        fprintf(stderr, "Truncated wind grid\n"); return 1;
    }
    fclose(fw);
    printf("[WIND-GPU] Loaded 4D ECMWF wind grid: %u hrs x %u p-levs x %ux%u (lat %.0f..%.0f, lon %.0f..%.0f)\n",
           wh.n_h, wh.n_p, wh.n_lat, wh.n_lon, wh.lat0, wh.lat0 + (wh.n_lat - 1) * wh.dlat,
           wh.lon0, wh.lon0 + (wh.n_lon - 1) * wh.dlon);

    // 2. Load retrieved aerosol & cloud parcels from all input orbits
    std::vector<Parcel> aer_parcels, cld_parcels;
    std::vector<float> orbit_mid_t;
    for (size_t oi = 0; oi < nc_paths.size(); ++oi) {
        hid_t f = H5Fopen(nc_paths[oi].c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
        if (f < 0) { fprintf(stderr, "Failed to open %s\n", nc_paths[oi].c_str()); return 1; }
        int ns = 0, ng = 0;
        std::vector<float> lat, lon, alh, sig, aod, qa;
        read_h5_2d(f, "/PRODUCT/latitude", ns, ng, lat);
        read_h5_2d(f, "/PRODUCT/longitude", ns, ng, lon);
        read_h5_2d(f, "/PRODUCT/aerosol_mid_height", ns, ng, alh);
        read_h5_2d(f, "/PRODUCT/aerosol_mid_height_precision", ns, ng, sig);
        read_h5_2d(f, "/PRODUCT/aerosol_optical_thickness", ns, ng, aod);
        read_h5_2d(f, "/PRODUCT/qa_value", ns, ng, qa);
        H5Fclose(f);

        double t_def = (oi < orb_times_cli.size()) ? (double)orb_times_cli[oi] : (18.5 + 1.69 * (double)oi);
        std::vector<double> dt_hr(ns, t_def);
        if (oi < l2_paths.size() && !l2_paths[oi].empty()) {
            hid_t fl = H5Fopen(l2_paths[oi].c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
            if (fl >= 0) { read_h5_delta_time(fl, dt_hr); H5Fclose(fl); }
        } else if (oi < orb_times_cli.size() && ns > 1) {
            // Smooth +/-0.12h along-track timestamp across the regional pass (~7 min across SE Australia)
            for (int s = 0; s < ns; ++s) dt_hr[s] = t_def + 0.24 * ((double)s / (double)(ns - 1) - 0.5);
        }
        std::vector<float> aai_v;
        int ans = 0, ang = 0;
        if (oi < aai_paths.size() && !aai_paths[oi].empty()) {
            hid_t fa = H5Fopen(aai_paths[oi].c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
            if (fa >= 0) { read_h5_2d(fa, "/PRODUCT/aerosol_index_354_388", ans, ang, aai_v); H5Fclose(fa); }
        }
        int aai_off = (ang == 450 && ng == 448) ? 2 : 0;

        bool full_lon = (lon_max - lon_min) >= 358.0f;
        double tsum = 0.0; size_t tcnt = 0;
        for (int s = 0; s < ns; ++s) {
            float th = (s < (int)dt_hr.size()) ? (float)dt_hr[s] : (float)dt_hr.back();
            for (int g = 0; g < ng; ++g) {
                size_t k = (size_t)s * ng + g;
                float la = lat[k], lo = lon[k], z = alh[k] * 1e-3f, t = aod[k], q = qa[k];
                if (!std::isfinite(la) || !std::isfinite(lo) || !std::isfinite(z) || !std::isfinite(t)) continue;
                if (la < lat_min || la > lat_max) continue;
                if (!full_lon && (lo < lon_min - 8.0f || lo > lon_max + 8.0f)) continue;
                if (z <= 0.05f || z >= 15.0f || t <= 0.01f || t >= 10.0f || q < 0.5f) continue;
                float sg = (std::isfinite(sig[k]) && sig[k] > 50.0f && sig[k] < 5000.0f) ? (sig[k] * 1e-3f) : 0.5f;
                float t_eff = fmaxf(0.0f, t - bg_aod);
                float aai = (bg_aod > 0.0f)
                    ? fminf(12.0f, fmaxf(-1.5f, 1.8f * (t - bg_aod - 0.15f) + 0.14f * fmaxf(0.0f, z - 2.5f)))
                    : fmaxf(0.15f, 2.2f * (t - 0.15f));
                if (!aai_v.empty() && s < ans && g + aai_off < ang) {
                    float av = aai_v[(size_t)s * ang + (g + aai_off)];
                    if (std::isfinite(av) && fabsf(av) < 50.0f) {
                        aai = av;
                    } else if (aai_min > -100.0f) {
                        continue;
                    }
                    t_eff = t;
                }
                if (aai_min > -100.0f) {
                    // Trim extreme TROPOMI limb edges (VZA > 63 deg -> false red walls; adjacent orbit overlaps!)
                    if (ng >= 440 && (g < 12 || g > 420)) continue;
                    if (aai < aai_min) continue;
                    float sg_aai = fminf(1.0f, fmaxf(0.0f, (aai - aai_min) / 1.0f));
                    t_eff = t * (0.25f + 0.75f * sg_aai);
                } else if (bg_aod > 0.0f && t_eff <= 0.02f) {
                    continue;
                }
                int d_idx = ((t_end - t_start) > 36.0f) ? std::max(0, (int)floorf((th + 10.0f) / 24.0f)) : 0;
                aer_parcels.push_back(Parcel{la, lo, z, t_eff, aai, sg, q, th, th, d_idx});
                tsum += th; ++tcnt;
            }
        }
        float mid_t = (tcnt > 0) ? (float)(tsum / (double)tcnt) : 18.5f;
        orbit_mid_t.push_back(mid_t);
        printf("[WIND-GPU] Orbit %zu: %zu aerosol parcels (mid UTC=%.3fh)\n", oi, tcnt, mid_t);

        if (oi < cld_paths.size() && !cld_paths[oi].empty()) {
            hid_t fc = H5Fopen(cld_paths[oi].c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
            if (fc >= 0) {
                int cns = 0, cng = 0;
                std::vector<float> clat, clon, cf, cth;
                read_h5_2d(fc, "/PRODUCT/latitude", cns, cng, clat);
                read_h5_2d(fc, "/PRODUCT/longitude", cns, cng, clon);
                read_h5_2d(fc, "/PRODUCT/cloud_fraction", cns, cng, cf);
                read_h5_2d(fc, "/PRODUCT/cloud_top_height", cns, cng, cth);
                H5Fclose(fc);
                for (int s = 0; s < cns; s += 2) {
                    float th = (s < (int)dt_hr.size()) ? (float)dt_hr[s] : mid_t;
                    int d_idx = ((t_end - t_start) > 36.0f) ? std::max(0, (int)floorf((th + 10.0f) / 24.0f)) : 0;
                    for (int g = 0; g < cng; g += 2) {
                        size_t k = (size_t)s * cng + g;
                        float la = clat[k], lo = clon[k], f_c = cf[k], zc = cth[k] * 1e-3f;
                        if (!std::isfinite(la) || !std::isfinite(lo) || !std::isfinite(f_c) || !std::isfinite(zc)) continue;
                        if (la < lat_min - 3.0f || la > lat_max + 3.0f) continue;
                        if (!full_lon && (lo < lon_min - 8.0f || lo > lon_max + 8.0f)) continue;
                        if (f_c < 0.25f || f_c > 1.05f || zc <= 0.1f || zc > 18.0f) continue;
                        cld_parcels.push_back(Parcel{la, lo, zc, f_c, 0.0f, 0.5f, 1.0f, th, th, d_idx});
                    }
                }
            }
        }
    }

    // Build Pinpoint particle banks:
    // - Single-day runs (span <= 36h): 1 flat bank of <= max_pin_pts
    // - Multi-day runs (span > 36h): 3-Bank (mod 3) sliding pool!
    //   Each bank swaps every 36h (10h AFTER particles fade smoothly to env=0 at 26.4h),
    //   guaranteeing ZERO bank-swap teleportation & ZERO popping chunks!
    bool multi_day_pin = (t_end - t_start) > 36.0f;
    int max_day = 0;
    for (const auto& p : aer_parcels) if (p.day_idx > max_day) max_day = p.day_idx;
    int n_days = multi_day_pin ? std::max(3, max_day + 1) : 1;
    int pin_bank_sz = multi_day_pin ? (max_pin_pts / 3) : max_pin_pts;
    int pin_out_cnt = multi_day_pin ? (pin_bank_sz * 3) : 0;

    std::vector<Parcel> pin_parcels;
    std::vector<Parcel*> d_day_pins;
    std::vector<int> day_pin_cnt;
    std::vector<float> day_mid_t;

    if (multi_day_pin) {
        std::vector<double> d_tsum(n_days, 0.0);
        std::vector<size_t> d_tcnt(n_days, 0);
        for (const auto& p : aer_parcels) {
            int d = std::min(n_days - 1, std::max(0, p.day_idx));
            d_tsum[d] += p.t_hr;
            d_tcnt[d] += 1;
        }
        day_mid_t.resize(n_days, 0.0f);
        for (int d = 0; d < n_days; ++d) {
            day_mid_t[d] = (d_tcnt[d] > 0) ? (float)(d_tsum[d] / (double)d_tcnt[d]) : (24.0f * (float)d + 3.5f);
        }
        // Assign unified daily t_day to ALL parcels so all 4 orbits of a day transition together
        // (eliminates 4 separate swath edges fading in/out 1.7h apart!)
        for (auto& p : aer_parcels) {
            int d = std::min(n_days - 1, std::max(0, p.day_idx));
            p.t_day = day_mid_t[d];
        }
        for (auto& p : cld_parcels) {
            int d = std::min(n_days - 1, std::max(0, p.day_idx));
            p.t_day = day_mid_t[d];
        }
        std::vector<std::vector<Parcel>> by_day(n_days);
        for (const auto& p : aer_parcels) {
            int d = std::min(n_days - 1, std::max(0, p.day_idx));
            by_day[d].push_back(p);
        }
        d_day_pins.resize(n_days, nullptr);
        day_pin_cnt.resize(n_days, 0);
        for (int d = 0; d < n_days; ++d) {
            auto& src = by_day[d];
            std::vector<Parcel> sub;
            sub.reserve(pin_bank_sz);
            if (!src.empty()) {
                double step = std::max(1.0, (double)src.size() / (double)pin_bank_sz);
                for (double x = 0.0; x < (double)src.size() && (int)sub.size() < pin_bank_sz; x += step) {
                    sub.push_back(src[(size_t)x]);
                }
            }
            day_pin_cnt[d] = (int)sub.size();
            if (!sub.empty()) {
                CUDA_CHECK(cudaMalloc(&d_day_pins[d], sub.size() * sizeof(Parcel)));
                CUDA_CHECK(cudaMemcpy(d_day_pins[d], sub.data(), sub.size() * sizeof(Parcel), cudaMemcpyHostToDevice));
            }
        }
        printf("[WIND-GPU] Multi-day 3-bank Pinpoint pool: %d days x %d pts/day -> %d slots/frame (36h bank swap = zero pop!)\n",
               n_days, pin_bank_sz, pin_out_cnt);
    } else {
        int stride_p = std::max(1, (int)aer_parcels.size() / std::max(1, max_pin_pts));
        pin_parcels.reserve(std::min((int)aer_parcels.size(), max_pin_pts + 1024));
        for (size_t i = 0; i < aer_parcels.size(); i += (size_t)stride_p) {
            if ((int)pin_parcels.size() >= max_pin_pts) break;
            pin_parcels.push_back(aer_parcels[i]);
        }
        pin_out_cnt = (int)pin_parcels.size();
    }
    printf("[WIND-GPU] Total parcels: %zu aerosol, %zu cloud, %d Pinpoint live slots/frame\n",
           aer_parcels.size(), cld_parcels.size(), pin_out_cnt);

    // 3. Determine cropped region inside Cinema's equirectangular texture
    bool full_lon_crop = (lon_max - lon_min) >= 358.0f;
    int x0 = full_lon_crop ? 0 : std::max(0, (int)floorf((lon_min / 360.0f + 0.5f) * W_full) - 4);
    int x1 = full_lon_crop ? W_full : std::min(W_full, (int)ceilf((lon_max / 360.0f + 0.5f) * W_full) + 4);
    int y0 = std::max(0, (int)floorf((lat_min / 180.0f + 0.5f) * H_full) - 4);
    int y1 = std::min(H_full, (int)ceilf((lat_max / 180.0f + 0.5f) * H_full) + 4);
    int cw = x1 - x0, ch = y1 - y0;
    int fstep = std::max(1, (int)lroundf(3.0f * (float)W_full / 2048.0f));
    printf("[WIND-GPU] Cinema sub-texture crop: x=[%d..%d) y=[%d..%d) -> %dx%d RGBA (%zu KB/frame)\n",
           x0, x1, y0, y1, cw, ch, (size_t)cw * ch * 4 / 1024);

    // 4. Upload to GPU & execute all frames!
    float *d_u, *d_v, *d_w, *d_z;
    Parcel *d_aer, *d_cld = nullptr, *d_pin = nullptr;
    float *d_awga, *d_awa, *d_asa, *d_aha, *d_awgc, *d_awc, *d_asc, *d_ahc;
    int *d_me0a, *d_me1a, *d_me0c, *d_me1c;
    uint8_t *d_rgba0, *d_rgba1;
    int16_t *d_pin_out;

    auto upf = [](const std::vector<float>& v) {
        float* d; CUDA_CHECK(cudaMalloc(&d, v.size() * 4));
        CUDA_CHECK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
        return d;
    };
    d_u = upf(hu); d_v = upf(hv); d_w = upf(hw); d_z = upf(hz);
    CUDA_CHECK(cudaMalloc(&d_aer, aer_parcels.size() * sizeof(Parcel)));
    CUDA_CHECK(cudaMemcpy(d_aer, aer_parcels.data(), aer_parcels.size() * sizeof(Parcel), cudaMemcpyHostToDevice));
    if (!cld_parcels.empty()) {
        CUDA_CHECK(cudaMalloc(&d_cld, cld_parcels.size() * sizeof(Parcel)));
        CUDA_CHECK(cudaMemcpy(d_cld, cld_parcels.data(), cld_parcels.size() * sizeof(Parcel), cudaMemcpyHostToDevice));
    }
    if (!multi_day_pin && !pin_parcels.empty()) {
        CUDA_CHECK(cudaMalloc(&d_pin, pin_parcels.size() * sizeof(Parcel)));
        CUDA_CHECK(cudaMemcpy(d_pin, pin_parcels.data(), pin_parcels.size() * sizeof(Parcel), cudaMemcpyHostToDevice));
    }

    size_t npix = (size_t)cw * ch;
    CUDA_CHECK(cudaMalloc(&d_awga, npix * 4)); CUDA_CHECK(cudaMalloc(&d_awa, npix * 4)); CUDA_CHECK(cudaMalloc(&d_asa, npix * 4)); CUDA_CHECK(cudaMalloc(&d_aha, npix * 4));
    CUDA_CHECK(cudaMalloc(&d_awgc, npix * 4)); CUDA_CHECK(cudaMalloc(&d_awc, npix * 4)); CUDA_CHECK(cudaMalloc(&d_asc, npix * 4)); CUDA_CHECK(cudaMalloc(&d_ahc, npix * 4));
    CUDA_CHECK(cudaMalloc(&d_me0a, npix * 4)); CUDA_CHECK(cudaMalloc(&d_me1a, npix * 4));
    CUDA_CHECK(cudaMalloc(&d_me0c, npix * 4)); CUDA_CHECK(cudaMalloc(&d_me1c, npix * 4));
    CUDA_CHECK(cudaMalloc(&d_rgba0, npix * 4)); CUDA_CHECK(cudaMalloc(&d_rgba1, npix * 4));
    CUDA_CHECK(cudaMalloc(&d_pin_out, (size_t)pin_out_cnt * 6 * sizeof(int16_t)));

    std::vector<uint8_t> h_rgba(npix * 4);
    std::vector<int16_t> h_pin((size_t)pin_out_cnt * 6);

    FILE* f_cin = fopen((out_dir + "/cinema_frames.bin").c_str(), "wb");
    FILE* f_pin = fopen((out_dir + "/pinpoint_frames.bin").c_str(), "wb");

    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1);
    float gpu_ms_tot = 0.0f;

    int multi_day_i = multi_day_pin ? 1 : 0;
    std::vector<float> frame_times(n_frames);
    for (int fi = 0; fi < n_frames; ++fi) {
        float tf = (n_frames > 1) ? (t_start + (t_end - t_start) * (float)fi / (float)(n_frames - 1)) : t_start;
        frame_times[fi] = tf;

        cudaEventRecord(ev0);
        CUDA_CHECK(cudaMemset(d_awga, 0, npix * 4)); CUDA_CHECK(cudaMemset(d_awa, 0, npix * 4)); CUDA_CHECK(cudaMemset(d_asa, 0, npix * 4)); CUDA_CHECK(cudaMemset(d_aha, 0, npix * 4));
        CUDA_CHECK(cudaMemset(d_awgc, 0, npix * 4)); CUDA_CHECK(cudaMemset(d_awc, 0, npix * 4)); CUDA_CHECK(cudaMemset(d_asc, 0, npix * 4)); CUDA_CHECK(cudaMemset(d_ahc, 0, npix * 4));
        CUDA_CHECK(cudaMemset(d_me0a, 0, npix * 4)); CUDA_CHECK(cudaMemset(d_me1a, 0, npix * 4));
        CUDA_CHECK(cudaMemset(d_me0c, 0, npix * 4)); CUDA_CHECK(cudaMemset(d_me1c, 0, npix * 4));

        k_advect_splat_swath<<<((int)aer_parcels.size() + 255) / 256, 256>>>(
            (int)aer_parcels.size(), 0, multi_day_i, tf, tau_t, W_full, H_full, x0, y0, cw, ch,
            (int)wh.n_h, (int)wh.n_p, (int)wh.n_lat, (int)wh.n_lon,
            wh.h0, 1.0f / wh.dh, wh.lat0, 1.0f / wh.dlat, wh.lon0, 1.0f / wh.dlon,
            d_u, d_v, d_w, d_z, d_aer, d_awga, d_awa, d_asa, d_aha, d_me0a, d_me1a);

        if (d_cld) {
            k_advect_splat_swath<<<((int)cld_parcels.size() + 255) / 256, 256>>>(
                (int)cld_parcels.size(), 1, multi_day_i, tf, tau_t, W_full, H_full, x0, y0, cw, ch,
                (int)wh.n_h, (int)wh.n_p, (int)wh.n_lat, (int)wh.n_lon,
                wh.h0, 1.0f / wh.dh, wh.lat0, 1.0f / wh.dlat, wh.lon0, 1.0f / wh.dlon,
                d_u, d_v, d_w, d_z, d_cld, d_awgc, d_awc, d_asc, d_ahc, d_me0c, d_me1c);
        }

        k_finalize_swath_rgba<<<((int)npix + 255) / 256, 256>>>(
            cw, ch, multi_day_i,
            d_awga, d_awa, d_asa, d_aha, d_me0a, d_me1a,
            d_awgc, d_awc, d_asc, d_ahc, d_me0c, d_me1c, d_rgba0);
        dim3 blk2(16, 16), grd2((cw + 15) / 16, (ch + 15) / 16);
        k_feather_edges<<<grd2, blk2>>>(cw, ch, fstep, d_rgba0, d_rgba1);

        if (multi_day_pin) {
            CUDA_CHECK(cudaMemset(d_pin_out, 0, (size_t)pin_out_cnt * 6 * sizeof(int16_t)));
            // 3-Bank (mod 3) pool: each bank holds its day for 36h before swapping (10h after env->0!)
            int best_b[3] = {-1, -1, -1};
            float best_dt[3] = {1e9f, 1e9f, 1e9f};
            for (int d = 0; d < n_days; ++d) {
                if (day_pin_cnt[d] <= 0) continue;
                int b = d % 3;
                float dt_d = fabsf(tf - day_mid_t[d]);
                if (dt_d < best_dt[b]) { best_dt[b] = dt_d; best_b[b] = d; }
            }
            for (int b = 0; b < 3; ++b) {
                int d = best_b[b];
                if (d >= 0) {
                    k_advect_pinpoint<<<(day_pin_cnt[d] + 255) / 256, 256>>>(
                        day_pin_cnt[d], 1, tf, tau_t,
                        (int)wh.n_h, (int)wh.n_p, (int)wh.n_lat, (int)wh.n_lon,
                        wh.h0, 1.0f / wh.dh, wh.lat0, 1.0f / wh.dlat, wh.lon0, 1.0f / wh.dlon,
                        d_u, d_v, d_w, d_z, d_day_pins[d], d_pin_out + (size_t)b * pin_bank_sz * 6);
                }
            }
        } else if (d_pin) {
            k_advect_pinpoint<<<(pin_out_cnt + 255) / 256, 256>>>(
                pin_out_cnt, 0, tf, tau_t,
                (int)wh.n_h, (int)wh.n_p, (int)wh.n_lat, (int)wh.n_lon,
                wh.h0, 1.0f / wh.dh, wh.lat0, 1.0f / wh.dlat, wh.lon0, 1.0f / wh.dlon,
                d_u, d_v, d_w, d_z, d_pin, d_pin_out);
        }

        cudaEventRecord(ev1);
        cudaEventSynchronize(ev1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
        gpu_ms_tot += ms;

        CUDA_CHECK(cudaMemcpy(h_rgba.data(), d_rgba1, npix * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pin.data(), d_pin_out, h_pin.size() * sizeof(int16_t), cudaMemcpyDeviceToHost));
        fwrite(h_rgba.data(), 1, h_rgba.size(), f_cin);
        fwrite(h_pin.data(), sizeof(int16_t), h_pin.size(), f_pin);
    }
    fclose(f_cin);
    fclose(f_pin);

    // 5. Write manifest.json for WebGL2 Cinema & Pinpoint player!
    FILE* fm = fopen((out_dir + "/manifest.json").c_str(), "w");
    fprintf(fm, "{\n");
    fprintf(fm, "  \"date\": \"%s\",\n  \"doy\": %d,\n", date_str.c_str(), doy);
    fprintf(fm, "  \"frames\": %d,\n  \"t_start\": %.4f,\n  \"t_end\": %.4f,\n", n_frames, t_start, t_end);
    fprintf(fm, "  \"tex_w\": %d,\n  \"tex_h\": %d,\n", W_full, H_full);
    fprintf(fm, "  \"crop\": [%d, %d, %d, %d],\n", x0, y0, cw, ch);
    fprintf(fm, "  \"pinpoint_count\": %d,\n  \"pinpoint_stride\": 6,\n", pin_out_cnt);
    fprintf(fm, "  \"orbit_times\": [");
    for (size_t i = 0; i < orbit_mid_t.size(); ++i) fprintf(fm, "%s%.4f", i ? ", " : "", orbit_mid_t[i]);
    fprintf(fm, "],\n  \"frame_times\": [");
    for (int i = 0; i < n_frames; ++i) fprintf(fm, "%s%.4f", i ? ", " : "", frame_times[i]);
    fprintf(fm, "]\n}\n");
    fclose(fm);

    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    printf("[WIND-GPU] DONE! %d full 3D frames (Cinema %dx%d RGBA + %d Pinpoint pts) in %.2f ms GPU (%.2f ms/frame = %.0f FPS!) | total_wall=%.2fs\n",
           n_frames, cw, ch, pin_out_cnt, gpu_ms_tot, gpu_ms_tot / n_frames, 1000.0f * n_frames / fmaxf(1e-3f, gpu_ms_tot), wall_s);

    cudaFree(d_u); cudaFree(d_v); cudaFree(d_w); cudaFree(d_z);
    cudaFree(d_aer); if (d_cld) cudaFree(d_cld); if (d_pin) cudaFree(d_pin);
    for (auto* dp : d_day_pins) if (dp) cudaFree(dp);
    cudaFree(d_awga); cudaFree(d_awa); cudaFree(d_asa); cudaFree(d_aha);
    cudaFree(d_awgc); cudaFree(d_awc); cudaFree(d_asc); cudaFree(d_ahc);
    cudaFree(d_me0a); cudaFree(d_me1a); cudaFree(d_me0c); cudaFree(d_me1c);
    cudaFree(d_rgba0); cudaFree(d_rgba1); cudaFree(d_pin_out);
    return 0;
}
