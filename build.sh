#!/usr/bin/env bash
set -euo pipefail

SWATH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SWATH_DIR}/bin"
mkdir -p "${OUT_DIR}"

NVCC="${NVCC:-$(command -v nvcc || echo /usr/local/cuda-11.8/bin/nvcc)}"
if [[ ! -x "${NVCC}" ]]; then
  echo "Error: nvcc not found (set NVCC=/path/to/nvcc)" >&2
  exit 1
fi

if [[ -z "${CUDA_ARCH:-}" ]]; then
  CC=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.[:space:]' || true)
  if [[ -n "${CC}" ]]; then
    CUDA_ARCH="sm_${CC}"
  else
    CUDA_ARCH="sm_75"
  fi
fi

# Auto-detect libhdf5 (conda, system, or HDF5_ROOT override) for native S5P .nc streaming
HDF5_FLAGS=()
HDF5_INC=""
HDF5_LIB=""
for cand in "${HDF5_ROOT:-}" "${CONDA_PREFIX:-}" "${HOME}/anaconda3" "${HOME}/miniconda3" "/usr/lib/x86_64-linux-gnu/hdf5/serial" "/usr"; do
  [[ -z "${cand}" ]] && continue
  if [[ -f "${cand}/include/hdf5.h" && ( -f "${cand}/lib/libhdf5.so" || -f "${cand}/lib/libhdf5.a" ) ]]; then
    HDF5_INC="${cand}/include"
    HDF5_LIB="${cand}/lib"
    break
  elif [[ -f "/usr/include/hdf5/serial/hdf5.h" && -f "${cand}/libhdf5.so" ]]; then
    HDF5_INC="/usr/include/hdf5/serial"
    HDF5_LIB="${cand}"
    break
  fi
done

if [[ -n "${HDF5_INC}" && -n "${HDF5_LIB}" ]]; then
  echo "[build] libhdf5 detected: inc=${HDF5_INC} lib=${HDF5_LIB}"
  HDF5_FLAGS=(-DHAVE_HDF5 "-I${HDF5_INC}" "-L${HDF5_LIB}" "-Xlinker" "-rpath,${HDF5_LIB}" -lhdf5_hl -lhdf5 -lz)
  # Auto-detect libcurl + OpenSSL for native zero-disk s3:// HDF5 VFD streaming
  if [[ ( -f "${HDF5_INC}/curl/curl.h" || -f "/usr/include/x86_64-linux-gnu/curl/curl.h" || -f "/usr/include/curl/curl.h" ) && \
        ( -f "/usr/include/openssl/hmac.h" || -f "${HDF5_INC}/openssl/hmac.h" ) ]]; then
    echo "[build] libcurl + OpenSSL detected: enabling native zero-disk S3 Range HDF5 VFD (-DHAVE_S3_VFD)"
    HDF5_FLAGS+=(-DHAVE_S3_VFD -lcurl -lcrypto)
  fi
else
  echo "[build] WARNING: libhdf5 not found; building without native --l1b/--l2 HDF5 streaming"
fi

echo "[build] ${NVCC} -O3 -std=c++17 -arch=${CUDA_ARCH} -> ${OUT_DIR}/disamar-swath-gpu"
"${NVCC}" -O3 -std=c++17 -arch="${CUDA_ARCH}" \
  "${SWATH_DIR}/cuda/disamar_swath_gpu.cu" \
  "${HDF5_FLAGS[@]}" \
  -lcublas -lpthread \
  -o "${OUT_DIR}/disamar-swath-gpu"
echo "[build] OK: ${OUT_DIR}/disamar-swath-gpu"

if [[ -n "${HDF5_INC}" && -n "${HDF5_LIB}" && -f "${SWATH_DIR}/cuda/wind_advect_gpu.cu" ]]; then
  echo "[build] ${NVCC} -O3 -std=c++17 -arch=${CUDA_ARCH} -> ${OUT_DIR}/wind-advect-gpu"
  "${NVCC}" -O3 -std=c++17 -arch="${CUDA_ARCH}" \
    "${SWATH_DIR}/cuda/wind_advect_gpu.cu" \
    "-I${HDF5_INC}" "-L${HDF5_LIB}" "-Xlinker" "-rpath,${HDF5_LIB}" -lhdf5 -lz \
    -o "${OUT_DIR}/wind-advect-gpu"
  echo "[build] OK: ${OUT_DIR}/wind-advect-gpu"
fi
