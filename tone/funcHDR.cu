#include <cuda.h>
#include <cuda_runtime.h>

#include <iostream>
#include <string_view>

#define USE_SHARED_MEMORY
#define CUDA_HANDLE(command) HandleError(command, #command, __FILE__, __LINE__)

namespace {
constexpr int kBlockSize = 128;
constexpr cudaStream_t kStreamA{};
constexpr cudaStream_t kStreamB{};

void HandleError(cudaError_t const cuda_status, std::string_view const& command, std::string_view const& file, int const line) {
  if (cuda_status == cudaSuccess) return;
  std::cerr << "CUDA error in " << file << "(" << line << "): " << command << std::endl;
  std::cerr << cudaGetErrorString(cuda_status) << std::endl;
  std::exit(1);  // NOLINT(concurrency-mt-unsafe)
}
}  // namespace

/// -------------------- Reduction --------------------
///< Reduction operator
enum ReductionType : int8_t { kSum = 0, kMin = 1, kMax = 2 };

template <ReductionType RT, typename T> __device__ float Reduce(T* const lhs, T const rhs) {
  switch (RT) {
    case kMin: return *lhs  = min(*lhs, rhs);
    case kMax: return *lhs  = max(*lhs, rhs);
    default:   return *lhs += rhs;
  }
}

#ifdef USE_SHARED_MEMORY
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
  CUDA_HANDLE(cudaMallocAsync(&idev, isize * sizeof(T), kStreamA));
  CUDA_HANDLE(cudaMemcpyAsync(idev, dinput, isize * sizeof(T), cudaMemcpyDeviceToDevice, kStreamA));

  size_t const osize = (size - 1) / kBlockSize + 1;
  CUDA_HANDLE(cudaMallocAsync(&odev, osize * sizeof(T), kStreamB));
  CUDA_HANDLE(cudaMemsetAsync(odev, 0, osize * sizeof(T), kStreamB));

  // CUDA_HANDLE(cudaStreamSynchronize(kStreamA));
  CUDA_HANDLE(cudaStreamSynchronize(kStreamB));

  dim3 const block(kBlockSize);
  size_t const shared = block.x * sizeof(T);
  for (size_t next = size; next > 1;) {
    dim3 const grid((next - 1) / block.x + 1);
    Reduce<RT><<<grid, block, shared, kStreamA>>>(idev, next, odev);
    next = grid.x;
    std::swap(idev, odev);
  }

  CUDA_HANDLE(cudaMemcpyAsync(&output, idev, sizeof(T), cudaMemcpyDeviceToHost, kStreamA));
  CUDA_HANDLE(cudaStreamSynchronize(kStreamA));

  CUDA_HANDLE(cudaFree(idev));
  CUDA_HANDLE(cudaFree(odev));
}

/// -------------------- Histogram --------------------
template <typename T> __global__ void Histogram(T const* const input, size_t const size, unsigned int* const hist, size_t const bins, T minl, T rangel) {
  size_t const tidx = threadIdx.x;
  size_t const bidx = blockIdx.x;
  size_t const bdim = blockDim.x;
  size_t const gdim = gridDim.x;
  size_t const gidx = tidx + bidx * bdim;

  for (size_t offset = 0; gidx + offset < size; offset += bdim * gdim) {
    auto const bin = min(bins, static_cast<size_t>(((input[gidx + offset] - minl) / rangel) * static_cast<T>(bins)));
    atomicAdd(&hist[bin], 1);
  }
}

/// -------------------- Scan --------------------
template <typename T> __global__ void Scan(T* const input, size_t const isize, T* const gsum) {
  extern __shared__ T sdata[];  // NOLINT(cppcoreguidelines-avoid-non-const-global-variables)

  size_t const tidx = threadIdx.x;
  size_t const bidx = blockIdx.x;
  size_t const bdim = blockDim.x;
  size_t const gdim = gridDim.x;
  size_t const gidx = tidx + bidx * bdim;

  size_t const bsize = ((isize - 1) / bdim + 1) * bdim;
  for (size_t offset = 0; gidx + offset < bsize; offset += bdim * gdim) {
    // Load block into shared memory
    if (gidx + offset < isize)
      sdata[tidx] = input[gidx + offset];
    else
      sdata[tidx] = 0;
    __syncthreads();

    // Reduction
    for (size_t shift = 2; shift <= bdim; shift <<= 1) {
      if ((tidx + 1) % shift == 0) sdata[tidx] += sdata[tidx - (shift >> 1)];
      __syncthreads();
    }

    if (tidx == bdim - 1) {
      // Store group sum for later (multiblock scan)
      gsum[(gidx + offset) / bdim] = sdata[tidx];

      // Set group sum to zero (exclusive scan)
      sdata[tidx] = 0;
    }
    __syncthreads();

    // Scan
    for (size_t shift = bdim; shift > 1; shift >>= 1) {
      if ((tidx + 1) % shift == 0) {
        T const tmp                 = sdata[tidx - (shift >> 1)];
        sdata[tidx - (shift >> 1)]  = sdata[tidx];
        sdata[tidx]                += tmp;
      }
      __syncthreads();
    }

    // Load result into global memory
    if (gidx + offset < isize) input[gidx + offset] = sdata[tidx];
  }
}

template <typename T> __global__ void AddBlock(T* const input, size_t const isize, T* const gsum) {
  size_t const tidx = threadIdx.x;
  size_t const bidx = blockIdx.x;
  size_t const bdim = blockDim.x;
  size_t const gdim = gridDim.x;
  size_t const gidx = tidx + bidx * bdim;

  size_t const bsize = ((isize - 1) / bdim + 1) * bdim;
  for (size_t offset = 0; gidx + offset < bsize; offset += bdim * gdim)
    if (gidx + offset < isize) input[gidx + offset] += gsum[(gidx + offset) / bdim];
}

template <typename T> void Scan(T* const idev, size_t const isize) {
  T* odev = nullptr;

  dim3 const block(kBlockSize);  // kBlockSize has to be a power of two...
  dim3 const grid((isize - 1) / block.x + 1);
  size_t const shared = block.x * sizeof(T);

  size_t const osize = grid.x;
  CUDA_HANDLE(cudaMallocAsync(&odev, osize * sizeof(T), kStreamA));

  Scan<<<grid, block, shared, kStreamA>>>(idev, isize, odev);

  // Check to perform a multiblock scan
  if (osize > 1) {
    Scan(odev, osize);
    AddBlock<<<grid, block, 0, kStreamA>>>(idev, isize, odev);
  }

  cudaStreamSynchronize(kStreamA);
}

/// -------------------- Host --------------------
void calculate_cdf(float const* const d_lum, unsigned int* const d_cdf, float& minl, float& maxl, size_t const rows, size_t const cols, size_t const bins) {
  size_t const size = cols * rows;

  // 1) Encontrar el valor máximo y mínimo de luminancia en min_logLum and max_logLum a partir del canal logLuminance
  Reduce<kMin>(d_lum, size, minl);
  Reduce<kMax>(d_lum, size, maxl);

  // 2) Obtener el rango a representar
  float const rangel = maxl - minl;

  // 3) Generar un histograma de todos los valores del canal logLuminance usando la formula: bin = (Lum[i] - lumMin) / lumRange * numBins
  CUDA_HANDLE(cudaMemsetAsync(d_cdf, 0, bins * sizeof(unsigned int), kStreamA));
  dim3 const block(kBlockSize);
  dim3 const grid((size - 1) / block.x + 1);
  Histogram<<<grid, block, 0, kStreamA>>>(d_lum, size, d_cdf, bins, minl, rangel);
  CUDA_HANDLE(cudaStreamSynchronize(kStreamA));

  // 4) Realizar un exclusive scan en el histograma para obtener la distribución acumulada (cdf) de los valores de luminancia. Se debe almacenar en el puntero
  // c_cdf
  Scan(d_cdf, bins);
}
