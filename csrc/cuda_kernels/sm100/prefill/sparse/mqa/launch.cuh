#pragma once

#include <mutex>
#include <vector>

#include <kerutils/kerutils.cuh>

namespace sm100::prefill::sparse_mqa {

// Each phase-1 kernel has a fixed shared memory plan. The CUDA attribute
// belongs to the kernel on the current device.
template <typename Kernel>
void configure_smem(const void* kernel) {
  static std::vector<std::once_flag> configured([] {
    int count;
    KU_CUDA_CHECK(cudaGetDeviceCount(&count));
    return count;
  }());
  int device;
  KU_CUDA_CHECK(cudaGetDevice(&device));
  std::call_once(configured.at(device), [&] {
    KU_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        sizeof(typename Kernel::SharedMemoryPlan)));
  });
}

}  // namespace sm100::prefill::sparse_mqa
