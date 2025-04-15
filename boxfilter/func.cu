//****************************************************************************
// Also note that we've supplied a helpful debugging macro called CUDA_HANDLE.
// You should wrap your allocation and copying statements like we've done in the
// code we're supplying you. Here is an example of the unsafe way to allocate
// memory on the GPU:
//
// cudaMalloc(&dev_r, sizeof(uchar) * rows * cols);
//
// Here is an example of the safe way to do the same thing:
//
// CUDA_HANDLE(cudaMalloc(&dev_r, sizeof(uchar) * rows * cols));
//****************************************************************************

#include <cuda.h>
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>

#include <iostream>

#define CUDA_HANDLE(val) check((val), #val, __FILE__, __LINE__)

template <typename T> void check(T err, char const* const func, char const* const file, int const line) {
  if (err != cudaSuccess) {
    std::cerr << "CUDA error at: " << file << ":" << line << std::endl;
    std::cerr << cudaGetErrorString(err) << " " << func << std::endl;
    exit(1);  // NOLINT(concurrency-mt-unsafe)
  }
}

using ulong = unsigned long;  // NOLINT(google-runtime-int)
using uchar = unsigned char;
enum TextureWrap : int8_t {
  kClampToEdge       = 0,
  kBorderColor       = 1,
  kMirroredRepeat    = 2,
  kRepeat            = 3,
  kMirrorClampToEdge = 4,
};
enum FilterId : int8_t {
  kGaussian = 0,
  kLaplace  = 1,
  kSobelHor = 2,
  kSobelVer = 3,
  kSharpen  = 4,
  kBoxBlur  = 5,
  kEdgeHor  = 6,
  kEdgeVer  = 7,
};
enum ReductionType : int8_t { kSum = 0, kMin = 1, kMax = 2 };

// Defines a utilizar en caso de realizar esa funcionalidad (con ifdef y ifndef)
#define _CONSTANT_MEMORY  // NOLINT(bugprone-reserved-identifier, readability-identifier-naming)
#define _SHARED_MEMORY    // NOLINT(bugprone-reserved-identifier, readability-identifier-naming)
#define _CANNY_EDGE       // NOLINT(bugprone-reserved-identifier, readability-identifier-naming)

// Texture wrap strategy
#define TEXTURE_WRAP kMirroredRepeat
#define BORDER_COLOR 0  // NOLINT(cppcoreguidelines-macro-*)

constexpr int kTileWidth  = 16;
constexpr int kTileHeight = 16;
constexpr int kBlockSize  = kTileWidth * kTileHeight;
// Variable global que debe ser tratadas como si fueran constantes si no es _CANNY_EDGE
#ifdef _CANNY_EDGE
constexpr int kFilterSize = 5;
#else
constexpr int kFilterSize = 9;
#endif
constexpr float kCannyEdgeLow  = 0.05;
constexpr float kCannyEdgeHigh = 0.09;

// Device constants
template <typename T> __device__ T kPixelMin;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables, readability-identifier-naming)
template <> constexpr __device__ uchar kPixelMin<uchar> = 0;
template <> constexpr __device__ float kPixelMin<float> = 0.0F;

template <typename T> __device__ T kPixelWeak;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables, readability-identifier-naming)
template <> constexpr __device__ uchar kPixelWeak<uchar> = 127;
template <> constexpr __device__ float kPixelWeak<float> = 0.5F;

template <typename T> __device__ T kPixelMax;  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables, readability-identifier-naming)
template <> constexpr __device__ uchar kPixelMax<uchar> = 255;
template <> constexpr __device__ float kPixelMax<float> = 1.0F;

constexpr __device__ float kPi = 3.141593F;

// Device functions
template <typename T> constexpr __device__ T Clamp(T const& val, T const& minv, T const& maxv) { return min(max(val, minv), maxv); }

template <bool C = true> constexpr __device__ float Map(float val, float mina, float maxa, float minb, float maxb);
template <> constexpr __device__ float Map<true>(float const val, float const mina, float const maxa, float const minb, float const maxb) {
  return Clamp((val - mina) / (maxa - mina), 0.0F, 1.0F) * (maxb - minb) + minb;
}
template <> constexpr __device__ float Map<false>(float const val, float const mina, float const maxa, float const minb, float const maxb) {
  return (val - mina) / (maxa - mina) * (maxb - minb) + minb;
}

template <typename T> constexpr __device__ T Get(T const* const array, ulong const cols, ulong2 const idx) { return array[idx.x + idx.y * cols]; }
template <typename T> constexpr __device__ T Get(T const* const array, ulong2 const size, ulong2 const idx) { return array[idx.x + idx.y * size.x]; }

template <typename T> constexpr __device__ void Set(T* const array, ulong2 const size, ulong2 const idx, T const val) { array[idx.x + idx.y * size.x] = val; }

/// Safely read a value from an array using the mirror wrap strategy
template <typename T> constexpr __device__ T GetSafe(T const* const array, ulong2 const size, long2 idx) {
  long2 const lsize = make_long2(static_cast<long>(size.x), static_cast<long>(size.y));  // NOLINT(google-runtime-int)
  long2 const size2 = make_long2(lsize.x * 2, lsize.y * 2);

  switch (TEXTURE_WRAP) {
    case kClampToEdge:
      idx.x = Clamp(idx.x, 0L, lsize.x - 1);
      idx.y = Clamp(idx.y, 0L, lsize.y - 1);

      return array[idx.x + idx.y * size.x];

    default:
      [[fallthrough]];

    case kBorderColor:
      if (idx.x < 0 || idx.y < 0 || idx.x >= lsize.x || idx.y >= lsize.y) return BORDER_COLOR;
      return array[idx.x + idx.y * size.x];

    case kMirroredRepeat:
      idx.x = ((idx.x % size2.x) + size2.x) % size2.x;
      idx.y = ((idx.y % size2.y) + size2.y) % size2.y;

      idx.x = min(idx.x, size2.x - 1 - idx.x);
      idx.y = min(idx.y, size2.y - 1 - idx.y);

      return array[idx.x + idx.y * size.x];

    case kRepeat:
      idx.x = ((idx.x % lsize.x) + lsize.x) % lsize.x;
      idx.y = ((idx.y % lsize.y) + lsize.y) % lsize.y;

      return array[idx.x + idx.y * size.x];

    case kMirrorClampToEdge:
      idx.x = Clamp(idx.x, 0L, size2.x - 1);
      idx.y = Clamp(idx.y, 0L, size2.y - 1);

      idx.x = min(idx.x, size2.x - 1 - idx.x);
      idx.y = min(idx.y, size2.y - 1 - idx.y);

      return array[idx.x + idx.y * size.x];
  }
}

// Constant memory...
#ifdef _CONSTANT_MEMORY
__constant__ float kFilter[kFilterSize * kFilterSize];  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables, readability-identifier-naming)
#endif

// Kernels...
template <typename T, bool C = true>
__global__ void Convolution(T const* const input, T* const output, ulong const rows, ulong const cols, float const* const filter, ulong const fcols) {
  // TODO(e.ruiz.2024): ...
#ifdef _SHARED_MEMORY
  extern __shared__ T shared[];  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

  ulong2 const ssize = make_ulong2(blockDim.x + fcols - 1UL, blockDim.y + fcols - 1UL);
#endif

  ulong2 const size = make_ulong2(cols, rows);
  ulong2 const fsiz = make_ulong2(fcols, fcols);

  ulong2 const tidx = make_ulong2(threadIdx.x, threadIdx.y);
  ulong2 const bdim = make_ulong2(blockDim.x, blockDim.y);
  ulong2 const bidx = make_ulong2(blockIdx.x, blockIdx.y);
  // ulong2 const gdim = make_ulong2(gridDim.x  , gridDim.y  );

  ulong2 const gidx = make_ulong2(tidx.x + bidx.x * bdim.x, tidx.y + bidx.y * bdim.y);

  long const off = static_cast<long>(fcols >> 1UL);  // NOLINT(google-runtime-int)
  float value    = 0.0F;

#ifdef _CONSTANT_MEMORY
  float const* const filt = kFilter;
#else
  float const* const filt = filter;
#endif

#ifdef _SHARED_MEMORY
  // Load image block into shared memory
  for (ulong i = tidx.y; i < ssize.y; i += bdim.y) {
    for (ulong j = tidx.x; j < ssize.x; j += bdim.x) {
      long2 const iidx  = make_long2(static_cast<long>(bidx.x * bdim.x + j) - off, static_cast<long>(bidx.y * bdim.y + i) - off);  // NOLINT(google-runtime-int)
      ulong2 const sidx = make_ulong2(j, i);

      Set(shared, ssize, sidx, GetSafe(input, size, iidx));
    }
  }
  __syncthreads();

  if (gidx.x >= size.x || gidx.y >= size.y) return;

  for (ulong i = 0; i < fcols; ++i) {
    for (ulong j = 0; j < fcols; ++j) {
      ulong2 const sidx = make_ulong2(tidx.x + j, tidx.y + i);
      ulong2 const fidx = make_ulong2(j, i);

      value += static_cast<float>(Get(shared, ssize, sidx)) * Get(filt, fsiz, fidx);
    }
  }
#else
  if (gidx.x >= size.x || gidx.y >= size.y) return;

  for (long i = 0; i < static_cast<long>(fcols); ++i) {                                                          // NOLINT(google-runtime-int)
    for (long j = 0; j < static_cast<long>(fcols); ++j) {                                                        // NOLINT(google-runtime-int)
      long2 const iidx  = make_long2(static_cast<long>(gidx.x) + j - off, static_cast<long>(gidx.y) + i - off);  // NOLINT(google-runtime-int)
      ulong2 const fidx = make_ulong2(j, i);

      value += static_cast<float>(GetSafe(input, size, iidx)) * Get(filt, fsiz, fidx);
    }
  }
#endif

  if (C) value = Clamp<float>(value, kPixelMin<T>, kPixelMax<T>);  // Clamp non HDR channels
  Set(output, size, gidx, static_cast<T>(value));
}

template <typename T, typename U, bool C = true> __global__ void Cast(T const* const input, U* const output, ulong const rows, ulong const cols) {
  ulong2 const size = make_ulong2(cols, rows);

  ulong2 const tidx = make_ulong2(threadIdx.x, threadIdx.y);
  ulong2 const bdim = make_ulong2(blockDim.x, blockDim.y);
  ulong2 const bidx = make_ulong2(blockIdx.x, blockIdx.y);
  // ulong2 const gdim = make_ulong2(gridDim.x  , gridDim.y  );

  ulong2 const gidx = make_ulong2(tidx.x + bidx.x * bdim.x, tidx.y + bidx.y * bdim.y);
  if (gidx.x >= size.x || gidx.y >= size.y) return;

  U value = static_cast<U>(Map<C>(Get<T>(input, size, gidx), kPixelMin<T>, kPixelMax<T>, kPixelMin<U>, kPixelMax<U>));
  Set(output, size, gidx, value);
}

/// This kernel takes in an image represented as a uchar4 and splits it into three images consisting of only one color channel each
__global__ void SeparateChannels(uchar4 const* const in_rgba, ulong const rows, ulong const cols, uchar* const out_r, uchar* const out_g, uchar* const out_b) {
  // TODO(e.ruiz.2024): ...
  ulong2 const size = make_ulong2(cols, rows);

  ulong2 const tidx = make_ulong2(threadIdx.x, threadIdx.y);
  ulong2 const bdim = make_ulong2(blockDim.x, blockDim.y);
  ulong2 const bidx = make_ulong2(blockIdx.x, blockIdx.y);
  // ulong2 const gdim = make_ulong2(gridDim.x, gridDim.y);

  ulong2 const gidx = make_ulong2(tidx.x + bidx.x * bdim.x, tidx.y + bidx.y * bdim.y);
  if (gidx.x >= cols || gidx.y >= rows) return;

  auto const rgba = Get<uchar4>(in_rgba, size, gidx);

  Set<uchar>(out_r, size, gidx, rgba.x);
  Set<uchar>(out_g, size, gidx, rgba.y);
  Set<uchar>(out_b, size, gidx, rgba.z);
}

/// This kernel takes in three color channels and recombines them into one image. The alpha channel is set to 255 to represent that this image has no
/// transparency.
__global__ void RecombineChannels(uchar const* const in_r, uchar const* const in_g, uchar const* const in_b, uchar4* const out_rgba, ulong rows, ulong cols) {
  ulong2 const size = make_ulong2(cols, rows);

  ulong2 const tidx = make_ulong2(threadIdx.x, threadIdx.y);
  ulong2 const bdim = make_ulong2(blockDim.x, blockDim.y);
  ulong2 const bidx = make_ulong2(blockIdx.x, blockIdx.y);
  // ulong2 const gdim = make_ulong2(gridDim.x, gridDim.y);

  ulong2 const gidx = make_ulong2(tidx.x + bidx.x * bdim.x, tidx.y + bidx.y * bdim.y);
  if (gidx.x >= cols || gidx.y >= rows) return;

  // Alpha should be 255 for no transparency
  uchar4 output{};
  output.x = Get(in_r, size, gidx);
  output.y = Get(in_g, size, gidx);
  output.z = Get(in_b, size, gidx);
  output.w = kPixelMax<uchar>;

  Set(out_rgba, size, gidx, output);
}

/// This kernel takes in three color channels and combines them into a single grayscale channel.
__global__ void Grayscale(uchar const* const in_r, uchar const* const in_g, uchar const* const in_b, uchar* const out, ulong rows, ulong cols) {
  ulong2 const size = make_ulong2(cols, rows);

  ulong2 const tidx = make_ulong2(threadIdx.x, threadIdx.y);
  ulong2 const bdim = make_ulong2(blockDim.x, blockDim.y);
  ulong2 const bidx = make_ulong2(blockIdx.x, blockIdx.y);
  // ulong2 const gdim = make_ulong2(gridDim.x, gridDim.y);

  ulong2 const gidx = make_ulong2(tidx.x + bidx.x * bdim.x, tidx.y + bidx.y * bdim.y);
  if (gidx.x >= cols || gidx.y >= rows) return;

  // Alpha should be 255 for no transparency
  float const red   = static_cast<float>(Get(in_r, size, gidx)) * 0.2126F;
  float const green = static_cast<float>(Get(in_g, size, gidx)) * 0.7152F;
  float const blue  = static_cast<float>(Get(in_b, size, gidx)) * 0.0722F;
  uchar const lum   = static_cast<uchar>(Clamp<float>(red + green + blue, kPixelMin<uchar>, kPixelMax<uchar>));

  Set(out, size, gidx, lum);
}

/// This kernel takes in three color channels and combines them into a single grayscale channel.
__global__ void VectorToPolar(float* const channel_h, float* const channel_v, ulong rows, ulong cols) {
  ulong2 const size = make_ulong2(cols, rows);

  ulong2 const tidx = make_ulong2(threadIdx.x, threadIdx.y);
  ulong2 const bdim = make_ulong2(blockDim.x, blockDim.y);
  ulong2 const bidx = make_ulong2(blockIdx.x, blockIdx.y);
  // ulong2 const gdim = make_ulong2(gridDim.x, gridDim.y);

  ulong2 const gidx = make_ulong2(tidx.x + bidx.x * bdim.x, tidx.y + bidx.y * bdim.y);
  if (gidx.x >= cols || gidx.y >= rows) return;

  // Alpha should be 255 for no transparency
  float const hor = Get(channel_h, size, gidx);
  float const ver = Get(channel_v, size, gidx);
  float const mod = sqrt(hor * hor + ver * ver);
  float const ang = atan2(ver, hor);

  Set(channel_h, size, gidx, mod);
  Set(channel_v, size, gidx, ang);
}

/// Perform non-maximum surpression to thin out the edges
__global__ void NonMaximumSuppression(float const* const in_m, float const* const in_a, float* const out_m, ulong const rows, ulong const cols) {
  // TODO(e.ruiz.2024): ...
#ifdef _SHARED_MEMORY
  extern __shared__ float sh_m[];  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

  long const off     = 1L;  // NOLINT(google-runtime-int)
  ulong2 const ssize = make_ulong2(blockDim.x + 2UL, blockDim.y + 2UL);
#endif

  ulong2 const size = make_ulong2(cols, rows);

  ulong2 const tidx = make_ulong2(threadIdx.x, threadIdx.y);
  ulong2 const bdim = make_ulong2(blockDim.x, blockDim.y);
  ulong2 const bidx = make_ulong2(blockIdx.x, blockIdx.y);
  // ulong2 const gdim = make_ulong2(gridDim.x  , gridDim.y  );

  ulong2 const gidx = make_ulong2(tidx.x + bidx.x * bdim.x, tidx.y + bidx.y * bdim.y);

  float ang = Get(in_a, size, gidx);
  if (ang < 0) ang += kPi;

#ifdef _SHARED_MEMORY
  // Load image block into shared memory
  for (ulong i = tidx.y; i < ssize.y; i += bdim.y) {
    for (ulong j = tidx.x; j < ssize.x; j += bdim.x) {
      long2 const iidx  = make_long2(static_cast<long>(bidx.x * bdim.x + j) - off, static_cast<long>(bidx.y * bdim.y + i) - off);  // NOLINT(google-runtime-int)
      ulong2 const sidx = make_ulong2(j, i);

      Set(sh_m, ssize, sidx, GetSafe(in_m, size, iidx));
    }
  }
  __syncthreads();
  if (gidx.x >= size.x || gidx.y >= size.y) return;

  float const mod = Get(sh_m, ssize, make_ulong2(tidx.x + off, tidx.y + off));
  float mod_a     = 0;
  float mod_b     = 0;

  if (ang <= kPi * 1 / 8 || ang > kPi * 7 / 8) {  // NOLINT(*-magic-numbers)
    mod_b = Get(sh_m, ssize, make_ulong2(tidx.x + off + 1, tidx.y + off));
    mod_a = Get(sh_m, ssize, make_ulong2(tidx.x + off - 1, tidx.y + off));
  } else if (ang <= kPi * 3 / 8) {  // NOLINT(*-magic-numbers)
    mod_b = Get(sh_m, ssize, make_ulong2(tidx.x + off + 1, tidx.y + off + 1));
    mod_a = Get(sh_m, ssize, make_ulong2(tidx.x + off - 1, tidx.y + off - 1));
  } else if (ang <= kPi * 5 / 8) {  // NOLINT(*-magic-numbers)
    mod_b = Get(sh_m, ssize, make_ulong2(tidx.x + off, tidx.y + off + 1));
    mod_a = Get(sh_m, ssize, make_ulong2(tidx.x + off, tidx.y + off - 1));
  } else if (ang <= kPi * 7 / 8) {  // NOLINT(*-magic-numbers)
    mod_a = Get(sh_m, ssize, make_ulong2(tidx.x + off - 1, tidx.y + off + 1));
    mod_b = Get(sh_m, ssize, make_ulong2(tidx.x + off + 1, tidx.y + off - 1));
  }
#else
  if (gidx.x >= size.x || gidx.y >= size.y) return;

  float const mod = Get(in_m, size, gidx);
  float mod_a     = 0;
  float mod_b     = 0;

  if (ang <= kPi * 1 / 8 || ang > kPi * 7 / 8) {
    mod_b = GetSafe(in_m, size, make_long2(gidx.x + 1, gidx.y));
    mod_a = GetSafe(in_m, size, make_long2(gidx.x - 1, gidx.y));
  } else if (ang <= kPi * 3 / 8) {
    mod_b = GetSafe(in_m, size, make_long2(gidx.x + 1, gidx.y + 1));
    mod_a = GetSafe(in_m, size, make_long2(gidx.x - 1, gidx.y - 1));
  } else if (ang <= kPi * 5 / 8) {
    mod_b = GetSafe(in_m, size, make_long2(gidx.x, gidx.y + 1));
    mod_a = GetSafe(in_m, size, make_long2(gidx.x, gidx.y - 1));
  } else if (ang <= kPi * 7 / 8) {
    mod_a = GetSafe(in_m, size, make_long2(gidx.x - 1, gidx.y + 1));
    mod_b = GetSafe(in_m, size, make_long2(gidx.x + 1, gidx.y - 1));
  }
#endif

  Set(out_m, size, gidx, (mod >= mod_a && mod >= mod_b) ? mod : 0);
}

/// Perform non-maximum surpression to thin out the edges
__global__ void DoubleThreshold(float* const channel, ulong const rows, ulong const cols, float const mint, float const maxt) {
  // TODO(e.ruiz.2024): ...
  ulong2 const size = make_ulong2(cols, rows);

  ulong2 const tidx = make_ulong2(threadIdx.x, threadIdx.y);
  ulong2 const bdim = make_ulong2(blockDim.x, blockDim.y);
  ulong2 const bidx = make_ulong2(blockIdx.x, blockIdx.y);
  // ulong2 const gdim = make_ulong2(gridDim.x  , gridDim.y  );

  ulong2 const gidx = make_ulong2(tidx.x + bidx.x * bdim.x, tidx.y + bidx.y * bdim.y);
  if (gidx.x >= size.x || gidx.y >= size.y) return;

  float const value = Get(channel, size, gidx);

  float next = kPixelMin<float>;
  if (value >= mint) next = kPixelWeak<float>;
  if (value >= maxt) next = kPixelMax<float>;

  Set(channel, size, gidx, next);
}

// -------------------- Reduction --------------------
template <ReductionType RT, typename T> __device__ float Reduce(T* const lhs, T const rhs) {
  switch (RT) {
    case kMin:
      return *lhs = min(*lhs, rhs);
    case kMax:
      return *lhs = max(*lhs, rhs);
    default:
      return *lhs += rhs;
  }
}

#ifdef _SHARED_MEMORY
template <ReductionType RT, typename T> __global__ void Reduce(T const* const input, size_t const size, T* const output) {
  extern __shared__ T rdata[];  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

  size_t const tidx = threadIdx.x;
  size_t const bidx = blockIdx.x;
  size_t const bdim = blockDim.x;
  size_t const gdim = gridDim.x;
  size_t const gidx = tidx + bidx * bdim;

  // Load block into shared memory
  if (gidx < size) rdata[tidx] = input[gidx];
  for (size_t offset = bdim * gdim; gidx + offset < size; offset += bdim * gdim) Reduce<RT>(&rdata[tidx], input[gidx + offset]);
  __syncthreads();

  // Add elements in block
  size_t ssize = min(size - bidx * bdim, bdim);
  while (ssize > 1) {
    size_t stride = (ssize + 1) >> 1;
    if (tidx + stride < ssize) Reduce<RT>(&rdata[tidx], rdata[tidx + stride]);
    ssize = stride;
    __syncthreads();
  }

  // Block leader writes back to global memory
  if (tidx == 0) output[bidx] = rdata[tidx];
}
#else
template <ReductionType RT, typename T> __global__ void Reduce(T* const input, size_t const size, T* const output) {
  // extern __shared__ T rdata[];  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

  size_t const tidx = threadIdx.x;
  size_t const bidx = blockIdx.x;
  size_t const bdim = blockDim.x;
  size_t const gdim = gridDim.x;
  size_t const gidx = tidx + bidx * bdim;

  // Load block into shared memory
  for (size_t offset = bdim * gdim; gidx + offset < size; offset += bdim * gdim) Reduce<RT>(&input[gidx], input[gidx + offset]);
  __syncthreads();

  // Add elements in block
  size_t ssize = min(size - bidx * bdim, bdim);
  while (ssize > 1) {
    size_t stride = (ssize + 1) >> 1;
    if (tidx + stride < ssize) Reduce<RT>(&input[gidx], input[gidx + stride]);
    ssize = stride;
    __syncthreads();
  }

  // Block leader writes back to global memory
  if (tidx == 0) output[bidx] = input[gidx];
}
#endif

template <ReductionType RT, typename T> void Reduce(T const* const dinput, size_t const size, T& output) {
  T* idev = nullptr;
  T* odev = nullptr;

  size_t const isize = size;
  CUDA_HANDLE(cudaMalloc(&idev, isize * sizeof(T)));
  CUDA_HANDLE(cudaMemcpy(idev, dinput, isize * sizeof(T), cudaMemcpyDeviceToDevice));

  size_t const osize = (size - 1) / kBlockSize + 1;
  CUDA_HANDLE(cudaMalloc(&odev, osize * sizeof(T)));
  CUDA_HANDLE(cudaMemset(odev, 0, osize * sizeof(T)));

  dim3 const block(kBlockSize);
#ifdef _SHARED_MEMORY
  size_t const shared = block.x * sizeof(T);
#else
  size_t const shared = 0;
#endif
  for (size_t next = size; next > 1;) {
    dim3 const grid((next - 1) / block.x + 1);
    Reduce<RT><<<grid, block, shared>>>(idev, next, odev);
    next = grid.x;
    std::swap(idev, odev);
  }

  CUDA_HANDLE(cudaMemcpy(&output, idev, sizeof(T), cudaMemcpyDeviceToHost));
  CUDA_HANDLE(cudaDeviceSynchronize());

  CUDA_HANDLE(cudaFree(idev));
  CUDA_HANDLE(cudaFree(odev));
}
// -------------------- Reduction --------------------

// -------------------- Hysteresis --------------------
size_t SharedMemory(size_t const csize, dim3 const block, size_t const fsize);

/// Transform weak pixels into strong ones if they are connected to at least one strong pixel
__global__ void HysteresisEdgeFollowing(float* const channel, ulong const rows, ulong const cols, bool* const gmod) {
#ifdef _SHARED_MEMORY
  // TODO(e.ruiz.2024): ...
  extern __shared__ float shyst[];  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

  ulong2 const ssize = make_ulong2(blockDim.x + 2UL, blockDim.y + 2UL);
#endif

  ulong2 const size = make_ulong2(cols, rows);

  ulong2 const tidx = make_ulong2(threadIdx.x, threadIdx.y);
  ulong2 const bdim = make_ulong2(blockDim.x, blockDim.y);
  ulong2 const bidx = make_ulong2(blockIdx.x, blockIdx.y);
  // ulong2 const gdim = make_ulong2(gridDim.x, gridDim.y);

  ulong2 const gidx = make_ulong2(tidx.x + bidx.x * bdim.x, tidx.y + bidx.y * bdim.y);

  long const off = 1L;  // NOLINT(google-runtime-int)

  float const strong = (kPixelMax<float> + kPixelWeak<float>)*0.5F;
  float const weak   = (kPixelMin<float> + kPixelWeak<float>)*0.5F;

  __shared__ bool rmod;

#ifdef _SHARED_MEMORY
  // Load image block into shared memory
  for (ulong i = tidx.y; i < ssize.y; i += bdim.y) {
    for (ulong j = tidx.x; j < ssize.x; j += bdim.x) {
      long2 const iidx  = make_long2(static_cast<long>(bidx.x * bdim.x + j) - off, static_cast<long>(bidx.y * bdim.y + i) - off);  // NOLINT(google-runtime-int)
      ulong2 const sidx = make_ulong2(j, i);

      Set(shyst, ssize, sidx, GetSafe(channel, size, iidx));
    }
  }
  __syncthreads();

  if (gidx.x >= size.x || gidx.y >= size.y) return;
  float value = 0.0F;

  if (tidx.x == 0 && tidx.y == 0) rmod = true;
  __syncthreads();

  while (rmod) {
    if (tidx.x == 0 && tidx.y == 0) rmod = false;
    __syncthreads();

    value = Get(shyst, ssize, make_ulong2(tidx.x + off, tidx.y + off));
    if (weak < value && value < strong) {
      for (ulong i = 0; i < 3; ++i) {
        for (ulong j = 0; j < 3; ++j) {
          if (i == 1 && j == 1) continue;

          float const other = Get(shyst, ssize, make_ulong2(tidx.x + j, tidx.y + i));
          if (other < strong) continue;

          value = kPixelMax<float>;
          Set(shyst, ssize, make_ulong2(tidx.x + off, tidx.y + off), value);
          rmod = true;
        }
      }
    }
    __syncthreads();

    if (tidx.x == 0 && tidx.y == 0 && rmod) *gmod = true;
  }
#else
  if (gidx.x >= size.x || gidx.y >= size.y) return;
  float value = 0.0F;

  if (tidx.x == 0 && tidx.y == 0) rmod = true;
  __syncthreads();

  while (rmod) {
    if (tidx.x == 0 && tidx.y == 0) rmod = false;
    __syncthreads();

    value = Get(channel, size, gidx);
    if (weak < value && value < strong) {
      for (ulong i = 0; i < 3; ++i) {
        for (ulong j = 0; j < 3; ++j) {
          if (i == 1 && j == 1) continue;

          float const other = GetSafe(channel, size, make_long2(static_cast<long>(gidx.x + j) - off, static_cast<long>(gidx.y + i) - off));
          if (other < strong) continue;

          value = kPixelMax<float>;
          Set(channel, size, gidx, value);
          rmod = true;
        }
      }
    }
    __syncthreads();

    if (tidx.x == 0 && tidx.y == 0 && rmod) *gmod = true;
  }
#endif

  Set(channel, size, gidx, value);
}

/// Transform weak pixels into strong ones if they are connected to at least one strong pixel
__global__ void HysteresisZeroes(float* const channel, ulong const rows, ulong const cols) {
  // TODO(e.ruiz.2024): ...
  ulong2 const size = make_ulong2(cols, rows);

  ulong2 const tidx = make_ulong2(threadIdx.x, threadIdx.y);
  ulong2 const bdim = make_ulong2(blockDim.x, blockDim.y);
  ulong2 const bidx = make_ulong2(blockIdx.x, blockIdx.y);
  // ulong2 const gdim = make_ulong2(gridDim.x, gridDim.y);

  ulong2 const gidx = make_ulong2(tidx.x + bidx.x * bdim.x, tidx.y + bidx.y * bdim.y);

  float const strong = (kPixelMax<float> + kPixelWeak<float>)*0.5F;

  if (gidx.x >= size.x || gidx.y >= size.y) return;

  float const value = Get(channel, size, gidx);
  Set(channel, size, gidx, value > strong ? kPixelMax<float> : kPixelMin<float>);
}

void Hysteresis(float* channel, ulong const rows, ulong const cols) {
  // https://www.inf.ufpr.br/vri/alumni/2011-LuisLourenco/wscad2012-lourenco.pdf
  bool* d_repeat = nullptr;
  CUDA_HANDLE(cudaMalloc(&d_repeat, sizeof(bool)));

  dim3 const block(kTileWidth, kTileHeight);
  dim3 const grid((cols - 1) / block.x + 1, (rows - 1) / block.y + 1);
  size_t const shared = SharedMemory(sizeof(float), block, 3);

  bool repeat = true;
  while (repeat) {
    repeat = false;
    CUDA_HANDLE(cudaMemcpy(d_repeat, &repeat, sizeof(bool), cudaMemcpyHostToDevice));
    HysteresisEdgeFollowing<<<grid, block, shared>>>(channel, rows, cols, d_repeat);
    CUDA_HANDLE(cudaMemcpy(&repeat, d_repeat, sizeof(bool), cudaMemcpyDeviceToHost));
  }

  HysteresisZeroes<<<grid, block>>>(channel, rows, cols);
}
// -------------------- Hysteresis --------------------

// Host functions...
size_t SharedMemory(size_t const csize, dim3 const block, size_t const fsize) {
#ifdef _SHARED_MEMORY
  return csize * (block.x + fsize - 1) * (block.y + fsize - 1);
#else
  return 0;
#endif
}

void AllocateFilterAndCopyToGpu(float const* h_filter, size_t const fsize, float** d_filter) {
  // TODO(e.ruiz.2024): ...
  size_t size = sizeof(float) * fsize * fsize;
#ifdef _CONSTANT_MEMORY
  CUDA_HANDLE(cudaMemcpyToSymbol(kFilter, h_filter, size));
#else
  CUDA_HANDLE(cudaMalloc(d_filter, size));
  CUDA_HANDLE(cudaMemcpy(*d_filter, h_filter, size, cudaMemcpyHostToDevice));
#endif
}

void FreeFilters(float const* h_filter, float* d_filter) {
  // TODO(e.ruiz.2024): ...
  delete[] h_filter;  // NOLINT(cppcoreguidelines-owning-memory)
#ifndef _CONSTANT_MEMORY
  CUDA_HANDLE(cudaFree(d_filter));
#endif
}

void create_filter(float** h_filter, int* fsize, int id_filter) {
  int const kernel_width = kFilterSize;  // OJO CON EL TAMAÑO DEL FILTRO//
  *fsize                 = kernel_width;

  // create and fill the filter we will convolve with
  *h_filter = new float[static_cast<ulong>(kernel_width * kernel_width)];  // NOLINT(cppcoreguidelines-owning-memory)

  switch (id_filter) {
    case kGaussian:  // Filtro gaussiano: blur
    {
      float const kernel_sigma = 2.;

      float filter_sum = 0.0F;  // for normalization

      for (int i = -kernel_width / 2; i <= kernel_width / 2; ++i) {
        for (int j = -kernel_width / 2; j <= kernel_width / 2; ++j) {
          float filter_value = expf(-static_cast<float>(j * j + i * i) / (2 * kernel_sigma * kernel_sigma));
          (*h_filter)[(i + kernel_width / 2) * kernel_width + j + kernel_width / 2]  = filter_value;
          filter_sum                                                                += filter_value;
        }
      }

      float normalization_factor = 1.F / filter_sum;

      for (int i = -kernel_width / 2; i <= kernel_width / 2; ++i) {
        for (int j = -kernel_width / 2; j <= kernel_width / 2; ++j) {
          (*h_filter)[(i + kernel_width / 2) * kernel_width + j + kernel_width / 2] *= normalization_factor;
        }
      }
    } break;

    case kLaplace:  // Filtro Laplaciano 5x5
    {
      // NOLINTBEGIN(*-magic-numbers)
      (*h_filter)[0] = 0;
      (*h_filter)[1] = 0;
      (*h_filter)[2] = -1.;
      (*h_filter)[3] = 0;
      (*h_filter)[4] = 0;

      (*h_filter)[5] = 0;
      (*h_filter)[6] = -1.;
      (*h_filter)[7] = -2.;
      (*h_filter)[8] = -1.;
      (*h_filter)[9] = 0;

      (*h_filter)[10] = -1.;
      (*h_filter)[11] = -2.;
      (*h_filter)[12] = 17.;
      (*h_filter)[13] = -2.;
      (*h_filter)[14] = -1.;

      (*h_filter)[15] = 0;
      (*h_filter)[16] = -1.;
      (*h_filter)[17] = -2.;
      (*h_filter)[18] = -1.;
      (*h_filter)[19] = 0;

      (*h_filter)[20] = 0;
      (*h_filter)[21] = 0;
      (*h_filter)[22] = -1.;
      (*h_filter)[23] = 0;
      (*h_filter)[24] = 0;

      *fsize = 5;
      // NOLINTEND(*-magic-numbers)
    } break;

    // TODO(e.ruiz.2024): crear los filtros segun necesidad. filter debe contener el filtro al finalizar esta función
    // NOTA: cuidado al establecer el tamaño del filtro a utilizar

    case kSobelHor:  // Filtro sobel 3x3 (bordes)
    {
      // NOLINTBEGIN(*-magic-numbers)
      (*h_filter)[0] = -1;
      (*h_filter)[1] = 0;
      (*h_filter)[2] = 1;

      (*h_filter)[3] = -2;
      (*h_filter)[4] = 0;
      (*h_filter)[5] = 2;

      (*h_filter)[6] = -1;
      (*h_filter)[7] = 0;
      (*h_filter)[8] = 1;

      *fsize = 3;
      // NOLINTEND(*-magic-numbers)
    } break;

    case kSobelVer:  // Filtro sobel 3x3 (bordes)
    {
      // NOLINTBEGIN(*-magic-numbers)
      (*h_filter)[0] = -1;
      (*h_filter)[1] = -2;
      (*h_filter)[2] = -1;

      (*h_filter)[3] = 0;
      (*h_filter)[4] = 0;
      (*h_filter)[5] = 0;

      (*h_filter)[6] = 1;
      (*h_filter)[7] = 2;
      (*h_filter)[8] = 1;

      *fsize = 3;
      // NOLINTEND(*-magic-numbers)
    } break;

    case kSharpen:  // Filtro de paso alto 3x3 (nitidez)
    {
      // NOLINTBEGIN(*-magic-numbers)
      (*h_filter)[0] = -1;
      (*h_filter)[1] = -1;
      (*h_filter)[2] = -1;

      (*h_filter)[3] = -1;
      (*h_filter)[4] = 9;
      (*h_filter)[5] = -1;

      (*h_filter)[6] = -1;
      (*h_filter)[7] = -1;
      (*h_filter)[8] = -1;

      *fsize = 3;
      // NOLINTEND(*-magic-numbers)
    } break;

    case kBoxBlur:  // Desenfoque de caja 3x3 (suavizado)
    {
      // NOLINTBEGIN(*-magic-numbers)
      (*h_filter)[0] = 0.111F;
      (*h_filter)[1] = 0.111F;
      (*h_filter)[2] = 0.111F;

      (*h_filter)[3] = 0.111F;
      (*h_filter)[4] = 0.111F;
      (*h_filter)[5] = 0.111F;

      (*h_filter)[6] = 0.111F;
      (*h_filter)[7] = 0.111F;
      (*h_filter)[8] = 0.111F;

      *fsize = 3;
      // NOLINTEND(*-magic-numbers)
    } break;

    case kEdgeHor:  // Aristas Horizontales (aristas)
    {
      // NOLINTBEGIN(*-magic-numbers)
      (*h_filter)[0] = -1;
      (*h_filter)[1] = -1;
      (*h_filter)[2] = -1;

      (*h_filter)[3] = 2;
      (*h_filter)[4] = 2;
      (*h_filter)[5] = 2;

      (*h_filter)[6] = -1;
      (*h_filter)[7] = -1;
      (*h_filter)[8] = -1;

      *fsize = 3;
      // NOLINTEND(*-magic-numbers)
    } break;

    case kEdgeVer:  // Aristas Verticales (aristas)
    {
      // NOLINTBEGIN(*-magic-numbers)
      (*h_filter)[0] = -1;
      (*h_filter)[1] = 2;
      (*h_filter)[2] = -1;

      (*h_filter)[3] = -1;
      (*h_filter)[4] = 2;
      (*h_filter)[5] = -1;

      (*h_filter)[6] = -1;
      (*h_filter)[7] = 2;
      (*h_filter)[8] = -1;

      *fsize = 3;
      // NOLINTEND(*-magic-numbers)
    } break;

    default:
      std::cerr << "Filtro no definido" << std::endl;
      exit(1);  // NOLINT(concurrency-mt-unsafe)
  }
}

void box_filter(uchar4* const dev_in, uchar4* const dev_out, size_t const rows, size_t const cols, uchar* dev_rf, uchar* dev_gf, uchar* dev_bf, int id_filter) {
  cudaProfilerStart();

  // Crea d_red, d_green y d_blue en GPU. Son variables LOCALES con una vez basta
#ifdef _CANNY_EDGE
  using channel_t = float;
#else
  using channel_t = uchar;
#endif

  channel_t* dev_r = nullptr;
  channel_t* dev_g = nullptr;
  channel_t* dev_b = nullptr;

  CUDA_HANDLE(cudaMalloc(&dev_r, sizeof(channel_t) * rows * cols));
  CUDA_HANDLE(cudaMalloc(&dev_g, sizeof(channel_t) * rows * cols));
  CUDA_HANDLE(cudaMalloc(&dev_b, sizeof(channel_t) * rows * cols));

  // Almacena los filtros de convolución en h_filter
  float* h_filter = nullptr;
  float* d_filter = nullptr;
  int fsize       = 0;

  // TODO(e.ruiz.2024): Calcular tamaños de bloque
  dim3 const block(kTileWidth, kTileHeight);
  dim3 const grid((cols - 1) / block.x + 1, (rows - 1) / block.y + 1);
  size_t shared = 0;  // SharedMemory(sizeof(channel_t), block, kFilterSize);

#ifdef _CANNY_EDGE
  // TODO(e.ruiz.2024): Lanzar kernel para separar imagenes RGBA en diferentes colores
  SeparateChannels<<<grid, block>>>(dev_in, rows, cols, dev_rf, dev_gf, dev_bf);

  // 1. Pasar la imagen a escala de grises
  Grayscale<<<grid, block>>>(dev_rf, dev_gf, dev_bf, dev_rf, rows, cols);
  Cast<<<grid, block>>>(dev_rf, dev_r, rows, cols);

  // 2. Eliminar ruido con un filtro gaussiano (5 x 5)
  // Crear el filtro en CPU y subirlo a GPU
  create_filter(&h_filter, &fsize, kGaussian);
  AllocateFilterAndCopyToGpu(h_filter, fsize, &d_filter);
  shared = SharedMemory(sizeof(channel_t), block, fsize);
  Convolution<<<grid, block, shared>>>(dev_r, dev_b, rows, cols, d_filter, fsize);
  FreeFilters(h_filter, d_filter);

  // 3. Cálculo del gradiente en magnitud y dirección mediante filtros de sobel horizontal y vertical (3 x 3)
  create_filter(&h_filter, &fsize, kSobelHor);
  AllocateFilterAndCopyToGpu(h_filter, fsize, &d_filter);
  shared = SharedMemory(sizeof(channel_t), block, fsize);
  Convolution<float, false><<<grid, block, shared>>>(dev_b, dev_r, rows, cols, d_filter, fsize);
  FreeFilters(h_filter, d_filter);

  create_filter(&h_filter, &fsize, kSobelVer);
  AllocateFilterAndCopyToGpu(h_filter, fsize, &d_filter);
  shared = SharedMemory(sizeof(channel_t), block, fsize);
  Convolution<float, false><<<grid, block, shared>>>(dev_b, dev_g, rows, cols, d_filter, fsize);
  FreeFilters(h_filter, d_filter);

  VectorToPolar<<<grid, block>>>(dev_r, dev_g, rows, cols);

  // 4. Supresión de los no-máximos en la dirección del gradiente.
  shared = SharedMemory(sizeof(channel_t), block, 3);
  NonMaximumSuppression<<<grid, block, shared>>>(dev_r, dev_g, dev_b, rows, cols);

  // 5. Umbral doble de valores.
  channel_t maxv = 0;
  Reduce<kMax, channel_t>(dev_b, cols * rows, maxv);
  DoubleThreshold<<<grid, block>>>(dev_b, rows, cols, maxv * kCannyEdgeLow, maxv * kCannyEdgeHigh);

  // 6. Afinar los bordes mediante Hysteresis thresholding
  Hysteresis(dev_b, rows, cols);

  // Recombining the results.
  Cast<<<grid, block>>>(dev_b, dev_rf, rows, cols);
  RecombineChannels<<<grid, block>>>(dev_rf, dev_rf, dev_rf, dev_out, rows, cols);
  CUDA_HANDLE(cudaDeviceSynchronize());
  CUDA_HANDLE(cudaGetLastError());
#else
  // TODO(e.ruiz.2024): Lanzar kernel para separar imagenes RGBA en diferentes colores
  SeparateChannels<<<grid, block>>>(dev_in, rows, cols, dev_r, dev_g, dev_b);

  // Crear el filtro en CPU y subirlo a GPU
  create_filter(&h_filter, &fsize, id_filter);
  AllocateFilterAndCopyToGpu(h_filter, fsize, &d_filter);
  shared = SharedMemory(sizeof(channel_t), block, fsize);

  // TODO(e.ruiz.2024): Ejecutar kernels para convoluciones teniendo uno por canal
  Convolution<<<grid, block, shared>>>(dev_r, dev_rf, rows, cols, d_filter, fsize);
  Convolution<<<grid, block, shared>>>(dev_g, dev_gf, rows, cols, d_filter, fsize);
  Convolution<<<grid, block, shared>>>(dev_b, dev_bf, rows, cols, d_filter, fsize);
  FreeFilters(h_filter, d_filter);

  // Recombining the results.
  RecombineChannels<<<grid, block>>>(dev_rf, dev_gf, dev_bf, dev_out, rows, cols);
  CUDA_HANDLE(cudaDeviceSynchronize());
  CUDA_HANDLE(cudaGetLastError());
#endif

  // Free all the memory that we allocated
  // TODO(e.ruiz.2024): make sure you free any arrays that you allocated
  CUDA_HANDLE(cudaFree(dev_r));
  CUDA_HANDLE(cudaFree(dev_g));
  CUDA_HANDLE(cudaFree(dev_b));

  cudaProfilerStop();
}
