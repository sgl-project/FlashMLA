/*
Sparse MQA Forward Pass over an FP8 KV cache — SM100, h_q <= 64 per CTA

The head64 sparse MQA kernel (../head64_bf16/phase1.cuh) with
528-byte FP8 rows [K e4m3 (256) | V e4m3 (256) | 4 fp32 scales] instead of bf16
[K | V] rows. Blackwell has no bf16 x fp8 MMA, and Q stays bf16, so each block
of B_TOPK rows is:
  1. TMA-gathered as raw rows (data and scales together) into a staging buffer,
  2. dequantized into bf16 K and V tiles by a dedicated warpgroup (exact: the
     scales are powers of two, see config.h),
  3. consumed by the same bf16 MMAs and softmax as the bf16 kernel.

Grid: [s_q * num_splits * num_head_blocks, 1, 1] (persistent, with cluster
launch control). Above 64 heads a query runs as two head blocks of 64 heads
(adjacent jobs, so that the second gather of the same rows mostly hits L2).
Rows of a head block >= h_q are zero-filled by TMA and not written back.

Warp roles (512 threads):
  warps 0-3   softmax and epilogue (as in the bf16 kernel)
  warps 4-7   K dequant: raw rows -> bf16 K tile
  warps 8-11  V dequant: raw rows -> bf16 V tile
  warp 12     MMA
  warp 13     valid masks (lanes 0-7) and CLC (lane 8)
  warp 14     raw KV producer (TMA gather4)
  warp 15     idle

Buffers (NUM_BUFS = 2 of each): raw rows, bf16 K tiles, bf16 V tiles. K and V
tiles are dequantized by their own warpgroups and freed separately (after QK^T,
resp. SV), so the K of block i only waits for QK^T of block i-2. Q is loaded
into the K tile of the job's second block and the output staged in the V tile of
its last block, as the bf16 kernel does with its [K | V] slots.

I/O: See SparseMqaFwdParams in kernels/params.h
*/
#include "phase1.h"

#include <cutlass/arch/arch.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/cuda_host_adapter.hpp>

#include "config.h"
#include "../launch.cuh"

namespace sm100::prefill::sparse_mqa::head64_fp8 {

using namespace cute;

template <typename TmaParam>
__device__ void KernelTemplate::sparse_attn_fwd_kernel_devfunc(
    const SparseMqaFwdParams& params, const TmaParam& tma_params) {
#if (defined(__CUDA_ARCH__) &&                           \
     (__CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200)) || \
    (defined(__CLION_IDE__) || defined(__VSCODE_IDE__))
  const int warp_idx = cutlass::canonical_warp_idx_sync();
  const int lane_idx = threadIdx.x % 32;
  const int warpgroup_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
  const int idx_in_warpgroup = threadIdx.x % 128;

  extern __shared__ char wksp_buf[];
  SharedMemoryPlan& plan = *reinterpret_cast<SharedMemoryPlan*>(wksp_buf);

  if (warp_idx == 0 && elect_one_sync()) {
    cute::prefetch_tma_descriptor(tma_params.tma_Q.get_tma_descriptor());
    cute::prefetch_tma_descriptor(tma_params.tma_O.get_tma_descriptor());
    cute::prefetch_tma_descriptor(&(tma_params.tensor_map_kv));

    plan.bar_prologue_q.init(1);
    plan.bar_prologue_utccp.init(1);
    plan.bar_clc_full.init(1);
    plan.bar_clc_empty.init(NUM_WORKER_THREADS);
    fence_barrier_init();
  } else if (warp_idx == 1 && elect_one_sync()) {
    CUTE_UNROLL
    for (int i = 0; i < NUM_BUFS; ++i) {
      plan.bar_raw_ready[i].init(1);
      plan.bar_raw_free[i].init(2 * 128);
      plan.bar_k_ready[i].init(128);
      plan.bar_v_ready[i].init(128);
      plan.bar_qk_done[i].init(1);
      plan.bar_sv_done[i].init(1);
      plan.bar_k_valid_ready[i].init(B_TOPK / 8);
      plan.bar_k_valid_free[i].init(128);
    }
    plan.bar_p_free.init(128);
    plan.bar_so_ready.init(128);
    plan.bar_o_write_back_done.init(128);
    plan.bar_o_write_back_done_waited.init(128);
    fence_barrier_init();
  } else if (warp_idx == 2) {
    cute::TMEM::Allocator1Sm().allocate(512, plan.tmem_start_addr.data());
    TRAP_ONLY_DEVICE_ASSERT(plan.tmem_start_addr.data()[0] == 0);
    cute::TMEM::Allocator1Sm().release_allocation_lock();
  }

  __syncthreads();

  auto run_outer_loop = [&](auto body) {
    for_each_job(params, plan, tma_params.num_head_blocks, body);
  };

  RingBufferState rs;
  // Reserve 160 registers per softmax thread and 120 per dequant
  // thread. The remaining 112 per thread cover MMA, masks, CLC and TMA.
  if (warpgroup_idx == 0) {
    cutlass::arch::warpgroup_reg_alloc<160>();
    softmax_and_epilogue<NUM_BUFS>(params, plan, tma_params, run_outer_loop);
  } else if (warpgroup_idx <= 2) {
    cutlass::arch::warpgroup_reg_dealloc<120>();
    // Dequant warpgroups: raw rows -> bf16 K tile (warpgroup 1, raw bytes
    // [0, 256) and scales 0-1 of each row) or V tile (warpgroup 2, raw bytes
    // [256, 512) and scales 2-3). 8 threads per row cover one 128 B
    // swizzle-atom row (64 columns) per step, so that the STS.128 of 8 lanes
    // are conflict-free (as KVBlockDequantizer in
    // kernels/sm100/dequant_utils.cuh); 16 rows per pass, B_TOPK / 16 passes. A
    // thread handles rows (local_row * 16 + group_idx).
    const int part = warpgroup_idx - 1;
    static constexpr int GROUP_SIZE = 8, NUM_GROUPS = 128 / GROUP_SIZE,
                         ROWS_PER_GROUP = B_TOPK / NUM_GROUPS,
                         NUM_STEPS = D_K / 64;
    // The rows of a warp's quarters are 0, 2, 1, 3 (plus 4 * warp): rows are
    // RAW_ROW_SMEM_BYTES = 32 mod 128 bytes apart, so that the two rows of a
    // half-warp start 64 B apart and its LDS.64 has no bank conflict
    const int group_idx = idx_in_warpgroup / 32 * 4 +
                          (0x3120 >> (lane_idx / GROUP_SIZE * 4) & 0xF);
    const int idx_in_group = idx_in_warpgroup % GROUP_SIZE;
    const int row_in_atom = group_idx % 8;
    // This thread's first 16 B chunk in a tile: 8-row swizzle atoms are
    // stacked along the rows, and the chunk index in an atom row is XORed with
    // the row's position in the atom
    const uint32_t dst_offset = group_idx / 8 * (8 * 128) + row_in_atom * 128 +
                                (idx_in_group ^ row_in_atom) * 16;
    const uint32_t tiles_addr = cute::cast_smem_ptr_to_uint(
        part == 0 ? plan.k_tiles[0] : plan.v_tiles[0]);
    transac_bar_t* bar_ready = part == 0 ? plan.bar_k_ready : plan.bar_v_ready;
    // The tile of block k is free once QK^T (K) or SV (V) of block k-2 is done
    transac_bar_t* bar_tile_free =
        part == 0 ? plan.bar_qk_done : plan.bar_sv_done;
    // This thread's first raw word and scales in a raw buffer
    const int raw_offset =
        group_idx * RAW_ROW_SMEM_BYTES + part * D_K + idx_in_group * 8;
    const int scale_offset =
        group_idx * RAW_ROW_SMEM_BYTES + SCALE_OFFSET + part * 8;

    run_outer_loop([&](const OuterloopArgs& args) {
      const int* gIndices = params.indices +
                            args.s_q_idx * params.stride_indices_s_q +
                            args.first_k_block * B_TOPK + group_idx;
      // The indices of this thread's rows, loaded one block ahead
      int indices[ROWS_PER_GROUP];
      CUTE_UNROLL
      for (int local_row = 0; local_row < ROWS_PER_GROUP; ++local_row) {
        indices[local_row] = __ldg(gIndices + local_row * NUM_GROUPS);
      }
      CUTE_NO_UNROLL
      for (int k = 0; k < args.num_k_blocks; ++k) {
        // Rows outside the slice or with an invalid index are written as zeros
        // (without reading their raw bytes): their scores are masked, and a
        // zero V row keeps a stale or NaN row out of the output
        bool is_row_valid[ROWS_PER_GROUP];
        CUTE_UNROLL
        for (int local_row = 0; local_row < ROWS_PER_GROUP; ++local_row) {
          int pos = (args.first_k_block + k) * B_TOPK + local_row * NUM_GROUPS +
                    group_idx;
          is_row_valid[local_row] =
              indices[local_row] >= 0 && indices[local_row] < params.s_kv &&
              pos >= args.valid_begin && pos < args.valid_end;
        }
        if (k + 1 < args.num_k_blocks) {
          CUTE_UNROLL
          for (int local_row = 0; local_row < ROWS_PER_GROUP; ++local_row) {
            indices[local_row] =
                __ldg(gIndices + (k + 1) * B_TOPK + local_row * NUM_GROUPS);
          }
        }

        auto [buf_idx, bar_phase] = rs.get<NUM_BUFS>();
        plan.bar_raw_ready[buf_idx].wait(bar_phase);
        const uint8_t* raw = plan.raw[buf_idx];

        uint64_t data[ROWS_PER_GROUP][NUM_STEPS];
        float2 scales[ROWS_PER_GROUP];
        CUTE_UNROLL
        for (int local_row = 0; local_row < ROWS_PER_GROUP; ++local_row) {
          const int row_offset = local_row * NUM_GROUPS * RAW_ROW_SMEM_BYTES;
          const bool valid = is_row_valid[local_row];
          scales[local_row] =
              valid ? *(const float2*)(raw + scale_offset + row_offset)
                    : make_float2(0.0f, 0.0f);
          CUTE_UNROLL
          for (int step = 0; step < NUM_STEPS; ++step) {
            data[local_row][step] =
                valid ? *(const uint64_t*)(raw + raw_offset + row_offset +
                                           step * 64)
                      : 0ull;
          }
        }

        // Wait for the tile to be free right before the first store, so that
        // the wait overlaps with the loads
        bar_tile_free[buf_idx].wait(bar_phase ^ 1);
        if (k == 1) {
          if (part == 0) {
            // Q was staged in this K tile
            plan.bar_prologue_utccp.wait(args.outer_loop_phase);
          } else {
            // The previous job's output was staged in this V tile
            plan.bar_o_write_back_done.wait(args.outer_loop_phase);
            plan.bar_o_write_back_done_waited.arrive();
          }
        }
        const uint32_t dst =
            tiles_addr + buf_idx * TILE_ELEMS * sizeof(bf16) + dst_offset;
        CUTE_UNROLL
        for (int local_row = 0; local_row < ROWS_PER_GROUP; ++local_row) {
          // Exact: the scales are powers of two
          const auto scale_lo = mqa_scale_e8m0(scales[local_row].x);
          const auto scale_hi = mqa_scale_e8m0(scales[local_row].y);
          CUTE_UNROLL
          for (int step = 0; step < NUM_STEPS; ++step) {
            // Columns [step * 64, +64) use the scale of their 128-column half
            const auto scale = step < NUM_STEPS / 2 ? scale_lo : scale_hi;
            ku::nvbf16x2 out[4];
            CUTE_UNROLL
            for (int i = 0; i < 4; ++i) {
              out[i] = fp8x2_to_bf16x2_with_scale(
                  ((ku::nve4m3x2*)&data[local_row][step])[i], scale);
            }
            asm volatile(
                "st.weak.shared::cta.b128 [%0], %1;\n"
                :
                : "r"(dst + local_row * NUM_GROUPS * 128 + step * B_TOPK * 128),
                  "q"(*(__int128_t*)out));
          }
        }
        fence_view_async_shared();
        bar_ready[buf_idx].arrive();
        plan.bar_raw_free[buf_idx].arrive();

        rs.update();
      }
    });
  } else {
    cutlass::arch::warpgroup_reg_dealloc<112>();
    if (warp_idx == 12 && elect_one_sync()) {
      // MMA warp
      TiledMMA tiled_mma_P = TiledMMA_P{};
      TiledMMA tiled_mma_O = TiledMMA_O{};
      // NOTE These tXXX tensors are only for a forged layout (so that CuTe is
      // able to generate correct address in cute::gemm)
      Tensor tP =
          partition_fragment_C(tiled_mma_P, Shape<Int<B_H>, Int<B_TOPK>>{});
      Tensor tQ_part0 = tiled_mma_P.get_slice(_0{}).make_fragment_A(
          partition_shape_A(tiled_mma_P, Shape<Int<B_H>, Int<D_K / 2>>{}));
      Tensor tQ_part1 = tiled_mma_P.get_slice(_0{}).make_fragment_A(
          partition_shape_A(tiled_mma_P, Shape<Int<B_H>, Int<D_K / 2>>{}));
      Tensor tO =
          partition_fragment_C(tiled_mma_O, Shape<Int<B_H>, Int<D_V>>{});
      tP.data().get() = tmem_cols::P;
      tQ_part0.data().get() = tmem_cols::Q;
      tQ_part1.data().get() = tmem_cols::Q + D_K / 4;
      tO.data().get() = tmem_cols::O;

      run_outer_loop([&](const OuterloopArgs& args) {
        // Load Q into the K tile of the job's second block. It is free: QK^T
        // of the previous job's last block (same tile) is done, since its S was
        // computed before the last SV gemm was issued, and the dequant
        // warpgroup waits for bar_prologue_utccp before filling it again
        int q_slot_idx = rs.offset_by(+1).get<NUM_BUFS>().first;
        load_and_broadcast_q(args, plan, tma_params, plan.k_tiles[q_slot_idx]);

        CUTE_NO_UNROLL
        for (int k = 0; k < args.num_k_blocks + 1; ++k) {
          if (k < args.num_k_blocks) {
            // P = QK^T
            auto [buf_idx, bar_phase] = rs.get<NUM_BUFS>();
            auto [__, binary_bar_phase] = rs.get<1>();
            plan.bar_p_free.wait(binary_bar_phase ^ 1);
            if (k == 0) {
              plan.bar_prologue_utccp.wait(args.outer_loop_phase);
            }
            plan.bar_k_ready[buf_idx].wait(bar_phase);
            ku::tcgen05_after_thread_sync();

            Tensor sK = make_tensor(make_smem_ptr(plan.k_tiles[buf_idx]),
                                    SmemLayoutK{});
            Tensor sK_divided = flat_divide(
                sK, Tile<Int<B_TOPK>, Int<D_K / 2>>{})(_, _, _0{}, _);
            ku::utcmma_ts(tiled_mma_P, tQ_part0, sK_divided(_, _, _0{}), tP,
                          true);
            ku::utcmma_ts(tiled_mma_P, tQ_part1, sK_divided(_, _, _1{}), tP,
                          false);
            ku::umma_arrive_noelect(plan.bar_qk_done[buf_idx]);
          }
          if (k > 0) {
            // O += S(i-1)V(i-1)
            auto [buf_idx, bar_phase] = rs.offset_by(-1).get<NUM_BUFS>();
            Tensor sS = make_tensor(make_smem_ptr(plan.s), SmemLayoutS{});
            Tensor sV = make_tensor(make_smem_ptr(plan.v_tiles[buf_idx]),
                                    SmemLayoutV{});

            plan.bar_v_ready[buf_idx].wait(bar_phase);
            auto [__, binary_bar_phase] = rs.offset_by(-1).get<1>();
            plan.bar_so_ready.wait(binary_bar_phase);
            ku::tcgen05_after_thread_sync();

            ku::utcmma_ss(tiled_mma_O, sS, sV, tO, k == 1);
            ku::umma_arrive_noelect(plan.bar_sv_done[buf_idx]);
          }

          rs.update();
        }
        rs = rs.offset_by(-1);
      });
    } else if (warp_idx == 13) {
      load_masks_and_issue_clc<NUM_BUFS>(params, plan, run_outer_loop);
    } else if (warp_idx == 14 && elect_one_sync()) {
      // Raw KV producer: one gather4 per 4 rows, each row a 544 B box (its 528
      // bytes and 16 zero bytes)
      run_outer_loop([&](const OuterloopArgs& args) {
        int* gIndices = params.indices +
                        args.s_q_idx * params.stride_indices_s_q +
                        args.first_k_block * B_TOPK;
        CUTE_NO_UNROLL
        for (int k = 0; k < args.num_k_blocks; ++k) {
          int4 indices[B_TOPK / 4];
          int max_indices = -1, min_indices = params.s_kv;
          CUTE_UNROLL
          for (int i = 0; i < B_TOPK / 4; ++i) {
            indices[i] = __ldg((int4*)(gIndices + k * B_TOPK) + i);
            max_indices = max(max_indices, int4_max(indices[i]));
            min_indices = min(min_indices, int4_min(indices[i]));
          }
          // The dequant warpgroup writes zeros for invalid rows without
          // reading them, so a block of invalid rows needs no load
          bool should_skip_tma =
              min_indices == params.s_kv || max_indices == -1;

          auto [buf_idx, bar_phase] = rs.get<NUM_BUFS>();
          plan.bar_raw_free[buf_idx].wait(bar_phase ^ 1);
          if (!should_skip_tma) {
            plan.bar_raw_ready[buf_idx].arrive_and_expect_tx(
                B_TOPK * RAW_ROW_SMEM_BYTES);
            CUTE_UNROLL
            for (int i = 0; i < B_TOPK / 4; ++i) {
              ku::tma_gather4(
                  &(tma_params.tensor_map_kv), plan.bar_raw_ready[buf_idx],
                  plan.raw[buf_idx] + i * 4 * RAW_ROW_SMEM_BYTES, 0, indices[i],
                  (int64_t)TMA::CacheHintSm90::EVICT_LAST);
            }
          } else {
            plan.bar_raw_ready[buf_idx].arrive();
          }

          rs.update();
        }
      });
    }
  }

#else
  if (cute::thread0()) {
    CUTE_INVALID_CONTROL_PATH("This kernel only supports sm100");
  }
#endif
}

template <typename Kernel, typename TmaParams>
__global__ void __launch_bounds__(Kernel::NUM_THREADS, 1, 1)
    sparse_attn_fwd_kernel(__grid_constant__ const SparseMqaFwdParams params,
                           __grid_constant__ const TmaParams tma_params) {
  Kernel::sparse_attn_fwd_kernel_devfunc(params, tma_params);
}

void KernelTemplate::run(const SparseMqaFwdParams& params) {
  KU_ASSERT(params.h_kv == 1);
  KU_ASSERT(params.topk % B_TOPK == 0);  // To save some boundary checks
  KU_ASSERT(params.topk >= 2 * B_TOPK);  // At least 2 blocks, see the kernel
  KU_ASSERT(params.h_q >= 1 && params.h_q <= 2 * B_H);
  KU_ASSERT(params.d_qk == D_K);
  KU_ASSERT(params.d_v == D_V);
  int num_head_blocks = (params.h_q + B_H - 1) / B_H;

  // The TMA descriptors cover the real h_q rows, so that loads zero-fill and
  // stores skip the rows >= h_q, while the kernel indexes num_head_blocks * B_H
  // rows
  auto shape_Q = make_shape(params.h_q, D_K, params.s_q);
  auto tma_Q = cute::make_tma_copy(
      SM90_TMA_LOAD{},
      make_tensor(make_gmem_ptr((bf16*)params.q),
                  make_layout(shape_Q, make_stride(params.stride_q_h_q, _1{},
                                                   params.stride_q_s_q))),
      SmemLayoutQ{});
  shape_Q = make_shape(num_head_blocks * B_H, D_K, params.s_q);

  auto shape_O = make_shape(params.h_q, params.d_v, params.s_q);
  auto tma_O = cute::make_tma_copy(
      SM90_TMA_STORE{},
      make_tensor(make_gmem_ptr((bf16*)params.out),
                  make_layout(shape_O, make_stride(params.d_v, _1{},
                                                   params.h_q * params.d_v))),
      SmemLayoutTiles<1>{});
  shape_O = make_shape(num_head_blocks * B_H, params.d_v, params.s_q);

  // dim0: the 132 words of a row; the 136-word box adds 16 zero bytes per row
  CUtensorMap tensor_map_kv = ku::make_tensor_map(
      {(uint64_t)ROW_BYTES / 4, (uint64_t)params.s_kv},
      {(uint64_t)params.stride_kv_s_kv}, {RAW_ROW_SMEM_BYTES / 4, 1},
      (void*)params.kv, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_UINT32,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_NONE,
      CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_256B);

  TmaParams<decltype(shape_Q), decltype(tma_Q), decltype(shape_O),
            decltype(tma_O)>
      tma_params = {shape_Q, tma_Q,         shape_O,
                    tma_O,   tensor_map_kv, num_head_blocks};
  auto kernel = &sparse_attn_fwd_kernel<KernelTemplate, decltype(tma_params)>;

  constexpr size_t smem_size = sizeof(SharedMemoryPlan);
  configure_smem<KernelTemplate>((const void*)kernel);

  int num_jobs = params.s_q * params.num_splits * num_head_blocks;
  kernel<<<num_jobs, NUM_THREADS, smem_size, params.stream>>>(params,
                                                              tma_params);
  KU_CHECK_KERNEL_LAUNCH();
}

void run_sparse_mqa_fp8_fwd_kernel(const SparseMqaFwdParams& params) {
  KernelTemplate::run(params);
}

}  // namespace sm100::prefill::sparse_mqa::head64_fp8
