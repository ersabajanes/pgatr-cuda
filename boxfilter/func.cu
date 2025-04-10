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
};

// Defines a utilizar en caso de realizar esa funcionalidad (con ifdef y ifndef)
#define _CONSTANT_MEMORY  // NOLINT(bugprone-reserved-identifier, readability-identifier-naming)
// #define _SHARED_MEMORY    // NOLINT(bugprone-reserved-identifier, readability-identifier-naming)
// #define _CANNY_EDGE  // NOLINT(bugprone-reserved-identifier, readability-identifier-naming)

// Texture wrap strategy
#define TEXTURE_WRAP kMirroredRepeat
#define BORDER_COLOR 0  // NOLINT(cppcoreguidelines-macro-*)

constexpr int kTileWidth  = 32;
constexpr int kTileHeight = 32;
// Variable global que debe ser tratadas como si fueran constantes si no es _CANNY_EDGE
constexpr int kFilterSize = 9;

// Device constants
constexpr __device__ uchar kPixelMin = 0;
constexpr __device__ uchar kPixelMax = 255;

template <typename T> constexpr __device__ T Clamp(T const& val, T const& minv, T const& maxv) { return max(minv, min(val, maxv)); }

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

#ifdef _CONSTANT_MEMORY
__constant__ float kFilter[kFilterSize * kFilterSize];  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables, readability-identifier-naming)
#endif

__global__ void Convolution(uchar const* const input, uchar* const output, ulong const rows, ulong const cols, float const* const filter, ulong const fcols) {
  // TODO(e.ruiz.2024): ...
#ifdef _SHARED_MEMORY
  extern __shared__ uchar shared[];  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

  ulong2 const ssize = make_ulong2(blockDim.x + fcols - 1UL, blockDim.y + fcols - 1UL);
#endif

  ulong2 const size = make_ulong2(cols, rows);
  ulong2 const fsiz = make_ulong2(fcols, fcols);

  ulong2 const tidx = make_ulong2(threadIdx.x, threadIdx.y);
  ulong2 const bdim = make_ulong2(blockDim.x, blockDim.y);
  ulong2 const bidx = make_ulong2(blockIdx.x, blockIdx.y);
  // ulong2 const gdim = make_ulong2(gridDim.x  , gridDim.y  );

  ulong2 const gidx = make_ulong2(tidx.x + bidx.x * bdim.x, tidx.y + bidx.y * bdim.y);
  if (gidx.x >= size.x || gidx.y >= size.y) return;

  long const off = static_cast<long>(fcols - 1UL) >> 1;  // NOLINT(google-runtime-int)
  float value    = 0.0F;

#ifdef _SHARED_MEMORY
  bool const top    = tidx.y == 0;
  bool const bottom = tidx.y == bdim.y - 1 || gidx.y == size.y - 1;
  bool const left   = tidx.x == 0;
  bool const right  = tidx.x == bdim.x - 1 || gidx.x == size.x - 1;

  // Load image block into shared memory
  for (long i = 0; i < static_cast<long>(fcols); ++i) {    // NOLINT(google-runtime-int)
    for (long j = 0; j < static_cast<long>(fcols); ++j) {  // NOLINT(google-runtime-int)
      if (i < off && j == off && !top) continue;
      if (i > off && j == off && !bottom) continue;

      if (i == off && j < off && !left) continue;
      if (i == off && j > off && !right) continue;

      if (i < off && j < off && (!top || !left)) continue;
      if (i > off && j < off && (!bottom || !left)) continue;
      if (i < off && j > off && (!top || !right)) continue;
      if (i > off && j > off && (!bottom || !right)) continue;

      long2 const iidx  = make_long2(static_cast<long>(gidx.x) + j - off, static_cast<long>(gidx.y) + i - off);  // NOLINT(google-runtime-int)
      ulong2 const sidx = make_ulong2(tidx.x + j, tidx.y + i);

      Set(shared, ssize, sidx, GetSafe(input, size, iidx));
    }
  }
  __syncthreads();

  for (ulong i = 0; i < fcols; ++i) {
    for (ulong j = 0; j < fcols; ++j) {
      ulong2 const iidx = make_ulong2(tidx.x + j, tidx.y + i);
      ulong2 const fidx = make_ulong2(j, i);

      value += static_cast<float>(Get(shared, ssize, iidx)) * Get(filter, fsiz, fidx);
    }
  }
#else
  for (long i = 0; i < static_cast<long>(fcols); ++i) {                                                          // NOLINT(google-runtime-int)
    for (long j = 0; j < static_cast<long>(fcols); ++j) {                                                        // NOLINT(google-runtime-int)
      long2 const iidx  = make_long2(static_cast<long>(gidx.x) + j - off, static_cast<long>(gidx.y) + i - off);  // NOLINT(google-runtime-int)
      ulong2 const fidx = make_ulong2(j, i);

#ifdef _CONSTANT_MEMORY
      value += static_cast<float>(GetSafe(input, size, iidx)) * Get(kFilter, fsiz, fidx);
#else
      value += static_cast<float>(GetSafe(input, size, iidx)) * Get(filter, fsiz, fidx);
#endif
    }
  }
#endif

  value = Clamp<float>(value, kPixelMin, kPixelMax);
  Set(output, size, gidx, static_cast<uchar>(value));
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
  output.w = kPixelMax;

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
  uchar const lum   = static_cast<uchar>(Clamp<float>(red + green + blue, kPixelMin, kPixelMax));

  Set(out, size, gidx, lum);
}

void AllocateFilterAndCopyToGpu(float const* h_filter, size_t const fsize, float** d_filter) {
  // TODO(e.ruiz.2024): ...
#ifdef _CONSTANT_MEMORY
  CUDA_HANDLE(cudaMemcpyToSymbol(kFilter, h_filter, sizeof(float) * fsize * fsize));
#else
  size_t size = sizeof(float) * fsize * fsize;
  CUDA_HANDLE(cudaMalloc(d_filter, size));
  CUDA_HANDLE(cudaMemcpy(*d_filter, h_filter, size, cudaMemcpyHostToDevice));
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

    default:
      std::cerr << "Filtro no definido" << std::endl;
      exit(1);  // NOLINT(concurrency-mt-unsafe)
  }
}

void box_filter(uchar4* const dev_in, uchar4* const dev_out, size_t const rows, size_t const cols, uchar* dev_rf, uchar* dev_gf, uchar* dev_bf, int id_filter) {
  cudaProfilerStart();

  // Crea d_red, d_green y d_blue en GPU. Son variables LOCALES con una vez basta
  uchar* dev_r = nullptr;
  uchar* dev_g = nullptr;
  uchar* dev_b = nullptr;

  CUDA_HANDLE(cudaMalloc(&dev_r, sizeof(uchar) * rows * cols));
  CUDA_HANDLE(cudaMalloc(&dev_g, sizeof(uchar) * rows * cols));
  CUDA_HANDLE(cudaMalloc(&dev_b, sizeof(uchar) * rows * cols));

  // Almacena los filtros de convolución en h_filter
  float* h_filter = nullptr;
  float* d_filter = nullptr;
  int fsize       = 0;

#ifdef _CANNY_EDGE
  uchar* dev_a = nullptr;
  CUDA_HANDLE(cudaMalloc(&dev_a, sizeof(uchar) * rows * cols));
#endif

  // TODO(e.ruiz.2024): Calcular tamaños de bloque
  dim3 const block(kTileWidth, kTileHeight);
  dim3 const grid((cols - 1) / block.x + 1, (rows - 1) / block.y + 1);
#ifdef _SHARED_MEMORY
  size_t const shared = sizeof(uchar) * (block.x + fsize - 1) * (block.y + fsize - 1);
#else
  size_t const shared = 0;
#endif

  // TODO(e.ruiz.2024): Lanzar kernel para separar imagenes RGBA en diferentes colores
  SeparateChannels<<<grid, block>>>(dev_in, rows, cols, dev_r, dev_g, dev_b);

#ifdef _CANNY_EDGE
  Grayscale<<<grid, block>>>(dev_r, dev_g, dev_b, dev_a, rows, cols);

  // Crear el filtro en CPU y subirlo a GPU
  create_filter(&h_filter, &fsize, kSobelHor);
  AllocateFilterAndCopyToGpu(h_filter, fsize, &d_filter);

  Convolution<<<grid, block, shared>>>(dev_r, dev_rf, rows, cols, d_filter, fsize);

  // Recombining the results.
  RecombineChannels<<<grid, block>>>(dev_a, dev_a, dev_a, dev_out, rows, cols);
  CUDA_HANDLE(cudaDeviceSynchronize());
  CUDA_HANDLE(cudaGetLastError());
#else
  // Crear el filtro en CPU y subirlo a GPU
  create_filter(&h_filter, &fsize, id_filter);
  AllocateFilterAndCopyToGpu(h_filter, fsize, &d_filter);

  // TODO(e.ruiz.2024): Ejecutar kernels para convoluciones teniendo uno por canal
  Convolution<<<grid, block, shared>>>(dev_r, dev_rf, rows, cols, d_filter, fsize);
  Convolution<<<grid, block, shared>>>(dev_g, dev_gf, rows, cols, d_filter, fsize);
  Convolution<<<grid, block, shared>>>(dev_b, dev_bf, rows, cols, d_filter, fsize);

  // Recombining the results.
  RecombineChannels<<<grid, block>>>(dev_rf, dev_gf, dev_bf, dev_out, rows, cols);
  CUDA_HANDLE(cudaDeviceSynchronize());
  CUDA_HANDLE(cudaGetLastError());

#ifndef _CONSTANT_MEMORY
  CUDA_HANDLE(cudaFree(d_filter));
#endif
  delete[] h_filter;  // NOLINT(cppcoreguidelines-owning-memory)
#endif

  // Free all the memory that we allocated
  // TODO(e.ruiz.2024): make sure you free any arrays that you allocated
  CUDA_HANDLE(cudaFree(dev_r));
  CUDA_HANDLE(cudaFree(dev_g));
  CUDA_HANDLE(cudaFree(dev_b));
#ifdef _CANNY_EDGE
  CUDA_HANDLE(cudaFree(dev_a));
#endif

  cudaProfilerStop();
}
