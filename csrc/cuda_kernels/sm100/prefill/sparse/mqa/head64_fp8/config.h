#pragma once

#include "../head64_common.cuh"

namespace sm100::prefill::sparse_mqa::head64_fp8 {

// Sparse MQA over an FP8 KV cache (see phase1.cu). Each kv row is 528 bytes:
// [K e4m3 (256) | V e4m3 (256) | 4 fp32 scales], scale i covering values
// [128 i, 128 i + 128) of the row (K: scales 0-1, V: scales 2-3). Scales must
// be powers of two, as written by FlashMLA's fp8_ds_mla cache writers and the
// power-of-two per-128 quantization, so that dequantizing in bf16 is exact.
struct KernelTemplate : Head64 {
  static constexpr int NUM_BUFS = 2;  // Raw rows, bf16 K tiles and bf16 V tiles
  static constexpr int NUM_THREADS = 128 * 4;
  // Threads that run the outer loop: softmax (128), K and V dequant (2 x 128),
  // MMA (1), the valid masks (B_TOPK / 8), CLC (1) and the raw KV producer (1)
  static constexpr int NUM_WORKER_THREADS =
      128 + 2 * 128 + 1 + B_TOPK / 8 + 1 + 1;

  static constexpr int ROW_BYTES = D_K + D_V + 4 * 4;  // 528
  // A raw row in shared memory: one TMA box of the 528 bytes plus 16 zero bytes
  // (out of bounds), so that the 4 rows of a gather4 (2176 B) keep the next
  // gather4 destination 128 B aligned
  static constexpr int RAW_ROW_SMEM_BYTES = 544;
  static_assert(4 * RAW_ROW_SMEM_BYTES % 128 == 0 &&
                RAW_ROW_SMEM_BYTES % 128 == 32 &&  // See the dequant warps
                RAW_ROW_SMEM_BYTES % 16 == 0 && RAW_ROW_SMEM_BYTES / 4 <= 256);
  static constexpr int SCALE_OFFSET = D_K + D_V;  // Of the scales in a row

  struct SharedMemoryPlan {
    // K tile i also receives Q at the start of a job, V tile i the output at
    // its end (see phase1.cu)
    alignas(1024) bf16 k_tiles[NUM_BUFS][TILE_ELEMS];
    alignas(1024) bf16 v_tiles[NUM_BUFS][TILE_ELEMS];
    alignas(128) uint8_t raw[NUM_BUFS][B_TOPK * RAW_ROW_SMEM_BYTES];
    alignas(128) bf16 s[B_H * B_TOPK];
    char is_k_valid[NUM_BUFS][B_TOPK / 8];
    transac_bar_t bar_prologue_q, bar_prologue_utccp;
    transac_bar_t bar_raw_ready[NUM_BUFS], bar_raw_free[NUM_BUFS];
    transac_bar_t bar_k_ready[NUM_BUFS], bar_v_ready[NUM_BUFS];
    transac_bar_t bar_qk_done[NUM_BUFS];  // P = QK^T done, K tile free
    transac_bar_t bar_sv_done[NUM_BUFS];  // O += SV done, S and V tile free
    transac_bar_t bar_p_free;
    transac_bar_t bar_so_ready;  // S and O are ready
    transac_bar_t bar_o_write_back_done;
    // Whether the V dequant warpgroup has waited for the barrier above. Keeps
    // the softmax warpgroup from arriving twice before that
    transac_bar_t bar_o_write_back_done_waited;
    transac_bar_t bar_k_valid_ready[NUM_BUFS], bar_k_valid_free[NUM_BUFS];
    transac_bar_t bar_clc_full, bar_clc_empty;
    array_aligned<uint32_t, 1> tmem_start_addr;
    // The row max, double-buffered by k parity (no per-iteration warp-pair
    // barrier keeps a warp from overwriting it early)
    float rowwise_max_buf[2][128], rowwise_li_buf[128];
    ku::CLCResponseObj clc_response_obj;

    CUTE_DEVICE bf16* output_tile(int slot) { return v_tiles[slot]; }
  };

  template <typename Shape_Q, typename TMA_Q, typename Shape_O, typename TMA_O>
  struct TmaParams {
    Shape_Q shape_Q;
    TMA_Q tma_Q;
    Shape_O shape_O;
    TMA_O tma_O;
    CUtensorMap tensor_map_kv;
    int num_head_blocks;  // ceil(h_q / B_H)
  };

  template <typename TmaParam>
  static __device__ void sparse_attn_fwd_kernel_devfunc(
      const SparseMqaFwdParams& params, const TmaParam& tma_params);

  static void run(const SparseMqaFwdParams& params);
};

}  // namespace sm100::prefill::sparse_mqa::head64_fp8
