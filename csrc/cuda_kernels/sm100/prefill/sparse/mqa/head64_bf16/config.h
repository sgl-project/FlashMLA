#pragma once

#include "../head64_common.cuh"

namespace sm100::prefill::sparse_mqa::head64_bf16 {

struct KernelTemplate : Head64 {
  static constexpr int NUM_BUFS = 3;
  static constexpr int NUM_THREADS = 3 * 128;
  static constexpr int NUM_WORKER_THREADS = 128 + 128 + 1 + B_TOPK / 8 + 1;
  static constexpr int D_SLOT = D_K + D_V;

  struct SharedMemoryPlan {
    // Each slot holds [K | V]. Q and O reuse slots between jobs.
    array_aligned<bf16, B_TOPK * D_SLOT> qko_slots[NUM_BUFS];
    alignas(128) bf16 s[B_H * B_TOPK];
    char is_k_valid[NUM_BUFS][B_TOPK / 8];
    transac_bar_t bar_prologue_q, bar_prologue_utccp;
    transac_bar_t bar_kv_ready[NUM_BUFS][2];
    transac_bar_t bar_qk_done[NUM_BUFS], bar_sv_done[NUM_BUFS];
    transac_bar_t bar_p_free, bar_so_ready;
    transac_bar_t bar_o_write_back_done, bar_o_write_back_done_waited;
    transac_bar_t bar_k_valid_ready[NUM_BUFS], bar_k_valid_free[NUM_BUFS];
    transac_bar_t bar_clc_full, bar_clc_empty;
    array_aligned<uint32_t, 1> tmem_start_addr;
    // The row max, double-buffered by k parity (no per-iteration warp-pair
    // barrier keeps a warp from overwriting it early)
    float rowwise_max_buf[2][128], rowwise_li_buf[128];
    ku::CLCResponseObj clc_response_obj;

    CUTE_DEVICE bf16* output_tile(int slot) { return qko_slots[slot].data(); }
  };

  template <typename Shape_Q, typename TMA_Q, typename Shape_O, typename TMA_O>
  struct TmaParams {
    Shape_Q shape_Q;
    TMA_Q tma_Q;
    Shape_O shape_O;
    TMA_O tma_O;
    CUtensorMap tensor_map_kv;
  };

  template <typename TmaParam>
  static __device__ void sparse_attn_fwd_kernel_devfunc(
      const SparseMqaFwdParams& params, const TmaParam& tma_params);

  static void run(const SparseMqaFwdParams& params);
};

}  // namespace sm100::prefill::sparse_mqa::head64_bf16
