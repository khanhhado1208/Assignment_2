#include <stdio.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <driver_functions.h>

#include "CycleTimer.h"

#define cudaCheckError(ans) { cudaAssert((ans), __FILE__, __LINE__); }
inline void cudaAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
    if (code != cudaSuccess)
    {
        fprintf(stderr, "CUDA Error: %s at %s:%d\n",
                cudaGetErrorString(code), file, line);
        if (abort) exit(code);
    }
}

// return GB/sec
float GBPerSec(int bytes, float sec) {
  return static_cast<float>(bytes) / (1024. * 1024. * 1024.) / sec;
}

// This is the CUDA "kernel" function that is run on the GPU.  You
// know this because it is marked as a __global__ function.
__global__ void saxpy_kernel(int N, float alpha, float *x, float *y,
                             float *result) {

  // compute overall thread index from position of thread in current
  // block, and given the block we are in (in this example only a 1D
  // calculation is needed so the code only looks at the .x terms of
  // blockDim and threadIdx.
  int index = blockIdx.x * blockDim.x + threadIdx.x;

  // this check is necessary to make the code work for values of N
  // that are not a multiple of the thread block size (blockDim.x)
  if (index < N)
    result[index] = alpha * x[index] + y[index];
}

// saxpyCuda --
//
// This function is regular C code running on the CPU.  It allocates
// memory on the GPU using CUDA API functions, uses CUDA API functions
// to transfer data from the CPU's memory address space to GPU memory
// address space, and launches the CUDA kernel function on the GPU.
void saxpyCuda(int N, float alpha, float *xarray, float *yarray,
               float *resultarray) {

  // must read both input arrays (xarray and yarray) and write to
  // output array (resultarray)
  int totalBytes = sizeof(float) * 3 * N;

  // compute number of blocks and threads per block.  In this
  // application we've hardcoded thread blocks to contain 512 CUDA
  // threads.
  const int threadsPerBlock = 512;

  // Notice the round up here.  The code needs to compute the number
  // of threads blocks needed such that there is one thread per
  // element of the arrays.  This code is written to work for values
  // of N that are not multiples of threadPerBlock.
  const int blocks = (N + threadsPerBlock - 1) / threadsPerBlock;

  float *device_x = nullptr;
  float *device_y = nullptr;
  float *device_result = nullptr;

  // TODO: allocate device memory buffers on the GPU using cudaMalloc.
cudaCheckError(cudaMalloc((void **)&device_x, N * sizeof(float)));
cudaCheckError(cudaMalloc((void **)&device_y, N * sizeof(float)));
cudaCheckError(cudaMalloc((void **)&device_result, N * sizeof(float)));

  // start timing after allocation of device memory
  double startTime = CycleTimer::currentSeconds();

  // TODO: copy input arrays to the GPU using cudaMemcpy
cudaCheckError(cudaMemcpy(device_x, xarray, N * sizeof(float), cudaMemcpyHostToDevice));
cudaCheckError(cudaMemcpy(device_y, yarray, N * sizeof(float), cudaMemcpyHostToDevice));
cudaCheckError(cudaMemset(device_result, 0, N * sizeof(float)));

  // additional timer: kernel-only time
  double kernelStartTime = CycleTimer::currentSeconds();

  // run CUDA kernel
 saxpy_kernel<<<blocks, threadsPerBlock>>>(N, alpha, device_x, device_y,
                                          device_result);

cudaCheckError(cudaGetLastError());
cudaCheckError(cudaDeviceSynchronize());

  double kernelEndTime = CycleTimer::currentSeconds();

  // TODO: copy result from GPU back to CPU using cudaMemcpy
cudaCheckError(cudaMemcpy(resultarray, device_result, N * sizeof(float),
                          cudaMemcpyDeviceToHost));

  // end timing after result has been copied back into host memory
  double endTime = CycleTimer::currentSeconds();

if (errCode != cudaSuccess) {
  fprintf(stderr, "WARNING: A CUDA error occured: code=%d, %s\n", errCode,
          cudaGetErrorString(errCode));
}

  double overallDuration = endTime - startTime;
  double kernelDuration = kernelEndTime - kernelStartTime;

  printf("Total CUDA saxpy time: %.3f ms\t\t[%.3f GB/s]\n",
         1000.f * overallDuration, GBPerSec(totalBytes, overallDuration));

  printf("Kernel-only CUDA saxpy time: %.3f ms\t[%.3f GB/s]\n",
         1000.f * kernelDuration, GBPerSec(totalBytes, kernelDuration));

  // TODO: free memory buffers on the GPU using cudaFree
cudaCheckError(cudaFree(device_x));
cudaCheckError(cudaFree(device_y));
cudaCheckError(cudaFree(device_result));
}

void printCudaInfo() {

  // print out stats about the GPU in the machine.  Useful if
  // students want to know what GPU they are running on.

  int deviceCount = 0;
  cudaError_t err = cudaGetDeviceCount(&deviceCount);

  printf("---------------------------------------------------------\n");
  printf("Found %d CUDA devices\n", deviceCount);

  for (int i = 0; i < deviceCount; i++) {
    cudaDeviceProp deviceProps;
    cudaGetDeviceProperties(&deviceProps, i);
    printf("Device %d: %s\n", i, deviceProps.name);
    printf("   SMs:        %d\n", deviceProps.multiProcessorCount);
    printf("   Global mem: %.0f MB\n",
           static_cast<float>(deviceProps.totalGlobalMem) / (1024 * 1024));
    printf("   CUDA Cap:   %d.%d\n", deviceProps.major, deviceProps.minor);
  }
  printf("---------------------------------------------------------\n");
}
