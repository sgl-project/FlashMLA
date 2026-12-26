/*
Sparse MQA forward (SM100, 1–64 heads). Each BF16 row holds [K | V].
Grid: [s_q * num_splits, 1, 1] (persistent, with cluster launch control)

Sparse MQA also supports h_q < 64 (Q rows >= h_q are zero-filled by TMA, and
outputs of those rows are not written) and the top-k split (see
SparseMqaFwdParams).

*/
#pragma once
#include "phase1.h"

#include <cutlass/arch/arch.h>
#include <cutlass/cuda_host_adapter.hpp>

#include "config.h"

namespace sm100::prefill::sparse_mqa::head64_bf16 {

using namespace cute;

/*
Pipeline Overview:

| Copy |    MMA    |   Scale & Exp   |

KV0
KV1
KV2
        P0 = QK0^T
                    S0 = exp(P0)
                    scale(O) w.r.t P0
        P1 = QK1^T
                    S1 = exp(P1)
        O += S0V0
KV3                 scale(O) w.r.t P1
        P2 = QK2^T
                    S2 = exp(P2)
        O += S1V1
KV4                 scale(O) w.r.t P2
        P3 = QK3^T
                    S3 = exp(P3)
        O += S2V2
KV5                 scale(O) w.r.t P3

...

        O += S(n-3)V(n-3)
                    scale(O) w.r.t P(n-2)
        P(n-1) = QK(n-1)^T
                   S(n-1) = exp(P(n-1))
        O += S(n-2)V(n-2)
                   scale(O) w.r.t P(n-1)
        O += S(n-1)V(n-1)
*/

template <typename TmaParam>
__device__ void KernelTemplate::sparse_attn_fwd_kernel_devfunc(
    const SparseMqaFwdParams& params, const TmaParam& tma_params) {
#if (defined(__CUDA_ARCH__) &&                           \
     (__CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1200)) || \
    (defined(__CLION_IDE__) || defined(__VSCODE_IDE__))
  const int warp_idx = cutlass::canonical_warp_idx_sync();
  const int warpgroup_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);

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
    // Initialize other barriers
    CUTE_UNROLL
    for (int i = 0; i < NUM_BUFS; ++i) {
      plan.bar_qk_done[i].init(1);
      plan.bar_sv_done[i].init(1);
      plan.bar_kv_ready[i][0].init(1);
      plan.bar_kv_ready[i][1].init(1);
      plan.bar_k_valid_ready[i].init(B_TOPK / 8);
      plan.bar_k_valid_free[i].init(128);
    }
    plan.bar_p_free.init(128);
    plan.bar_so_ready.init(128);
    plan.bar_o_write_back_done.init(128);
    plan.bar_o_write_back_done_waited.init(4);
    fence_barrier_init();
  } else if (warp_idx == 2) {
    // Initialize TMEM
    cute::TMEM::Allocator1Sm().allocate(512, plan.tmem_start_addr.data());
    TRAP_ONLY_DEVICE_ASSERT(plan.tmem_start_addr.data()[0] == 0);
    cute::TMEM::Allocator1Sm().release_allocation_lock();
  }

  __syncthreads();

  auto run_outer_loop = [&](auto body) { for_each_job(params, plan, 1, body); };

  RingBufferState rs;
  if (warpgroup_idx == 0) {
    softmax_and_epilogue<NUM_BUFS>(params, plan, tma_params, run_outer_loop);
  } else if (warpgroup_idx == 1) {
    // Producer warp for KV
    int warp_idx = cutlass::canonical_warp_idx_sync() - 4;
    constexpr int NUM_WARPS = 4,
                  NUM_LOCAL_ROWS_PER_WARP = (B_TOPK / 4) / NUM_WARPS;
    run_outer_loop([&](const OuterloopArgs& args) {
      if (elect_one_sync()) {
        int* gIndices = params.indices +
                        args.s_q_idx * params.stride_indices_s_q +
                        args.first_k_block * B_TOPK;  // [topk]
        CUTE_NO_UNROLL
        for (int k = 0; k < args.num_k_blocks; ++k) {
          int4 indices[NUM_LOCAL_ROWS_PER_WARP];
          int max_indices = -1, min_indices = params.s_kv;
          CUTE_UNROLL
          for (int local_row = 0; local_row < NUM_LOCAL_ROWS_PER_WARP;
               ++local_row) {
            indices[local_row] = __ldg((int4*)(gIndices + k * B_TOPK) +
                                       local_row * NUM_WARPS + warp_idx);
            max_indices = max(max_indices, int4_max(indices[local_row]));
            min_indices = min(min_indices, int4_min(indices[local_row]));
          }
          bool is_all_rows_invalid =
              min_indices == params.s_kv || max_indices == -1;
          bool should_skip_tma =
              is_all_rows_invalid &&
              k >= NUM_BUFS;  // Don't skip TMA for the first NUM_BUFS turns to
                              // swipe out invalid values in kv buffer

          if (k == 1) {
            // Q occupies the second slot.
            plan.bar_prologue_utccp.wait(args.outer_loop_phase);
          } else if (k == 2) {
            // The previous output occupies the third slot.
            plan.bar_o_write_back_done.wait(args.outer_loop_phase);
          }

          auto [buf_idx, bar_phase] = rs.get<NUM_BUFS>();
          plan.bar_sv_done[buf_idx].wait(bar_phase ^ 1);
          bf16* sK_base = plan.qko_slots[buf_idx].data() + warp_idx * 4 * 64;

          auto load_kv_part = [&](int part_idx) {
            CUTE_UNROLL
            for (int local_row = 0; local_row < NUM_LOCAL_ROWS_PER_WARP;
                 ++local_row) {
              CUTE_UNROLL
              for (int local_col = part_idx * (D_SLOT / 2 / 64);
                   local_col < (part_idx + 1) * (D_SLOT / 2 / 64);
                   ++local_col) {
                ku::tma_gather4(&(tma_params.tensor_map_kv),
                                plan.bar_kv_ready[buf_idx][part_idx],
                                sK_base + local_row * (4 * NUM_WARPS) * 64 +
                                    local_col * (B_TOPK * 64),
                                local_col * 64, indices[local_row],
                                (int64_t)TMA::CacheHintSm90::EVICT_LAST);
              }
            }
          };

          if (!should_skip_tma) {
            load_kv_part(0);
            load_kv_part(1);
          } else {
            // NOTE See head128_bf16/phase1.cuh for this TMA skipping technique
            CUTE_UNROLL
            for (int part_idx = 0; part_idx < 2; ++part_idx)
              plan.bar_kv_ready[buf_idx][part_idx].complete_transaction(
                  NUM_LOCAL_ROWS_PER_WARP * 4 * D_SLOT / 2 * sizeof(bf16));
          }

          rs.update();
        }
        if (args.num_k_blocks <= 2) {
          plan.bar_o_write_back_done.wait(args.outer_loop_phase);
        }
        plan.bar_o_write_back_done_waited.arrive();
      }
      __syncwarp();
    });
  } else {
    // MMA warp
    if (warp_idx == 8 && elect_one_sync()) {
      // Allocate tmem tensors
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
        // The penultimate SV of the previous job is done by the time its
        // last SV issues, so the second KV slot is free for Q.
        int q_slot_idx = rs.offset_by(1).get<NUM_BUFS>().first;
        load_and_broadcast_q(args, plan, tma_params,
                             plan.qko_slots[q_slot_idx].data());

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
            plan.bar_kv_ready[buf_idx][0].arrive_and_expect_tx(B_TOPK * D_K *
                                                               sizeof(bf16));
            plan.bar_kv_ready[buf_idx][0].wait(bar_phase);
            ku::tcgen05_after_thread_sync();

            Tensor sK = make_tensor(
                make_smem_ptr(plan.qko_slots[buf_idx].data()), SmemLayoutK{});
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
            Tensor sV = make_tensor(
                make_smem_ptr(plan.qko_slots[buf_idx].data() + D_K * B_TOPK),
                SmemLayoutV{});
            plan.bar_kv_ready[buf_idx][1].arrive_and_expect_tx(B_TOPK * D_V *
                                                               sizeof(bf16));
            plan.bar_kv_ready[buf_idx][1].wait(bar_phase);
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
    } else if (warp_idx == 9) {
      load_masks_and_issue_clc<NUM_BUFS>(params, plan, run_outer_loop);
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
  KU_ASSERT(params.h_q >= 1 && params.h_q <= B_H);
  KU_ASSERT(params.d_qk == D_K);
  KU_ASSERT(params.d_v == D_V);

  // The TMA descriptors cover the real h_q rows, so that loads zero-fill and
  // stores skip the rows >= h_q, while the kernel indexes B_H rows
  auto shape_Q = make_shape(params.h_q, D_K, params.s_q);
  auto tma_Q = cute::make_tma_copy(
      SM90_TMA_LOAD{},
      make_tensor(make_gmem_ptr((bf16*)params.q),
                  make_layout(shape_Q, make_stride(params.stride_q_h_q, _1{},
                                                   params.stride_q_s_q))),
      SmemLayoutQ{});
  shape_Q = make_shape((int)B_H, D_K, params.s_q);

  auto shape_O = make_shape(params.h_q, params.d_v, params.s_q);
  auto tma_O = cute::make_tma_copy(
      SM90_TMA_STORE{},
      make_tensor(make_gmem_ptr((bf16*)params.out),
                  make_layout(shape_O, make_stride(params.d_v, _1{},
                                                   params.h_q * params.d_v))),
      SmemLayoutTiles<1>{});
  shape_O = make_shape((int)B_H, params.d_v, params.s_q);

  CUtensorMap tensor_map_kv;
  {
    uint64_t size[2] = {D_SLOT, (unsigned long)params.s_kv};
    uint64_t stride[1] = {params.stride_kv_s_kv * sizeof(bf16)};
    uint32_t box_size[2] = {64, 1};
    uint32_t elem_stride[2] = {1, 1};
    CUresult res = CUTLASS_CUDA_DRIVER_WRAPPER_CALL(cuTensorMapEncodeTiled)(
        &tensor_map_kv, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        2, params.kv, size, stride, box_size, elem_stride,
        CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
        CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_128B,
        CUtensorMapL2promotion::CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    KU_ASSERT(res == CUresult::CUDA_SUCCESS);
  }

  TmaParams<decltype(shape_Q), decltype(tma_Q), decltype(shape_O),
            decltype(tma_O)>
      tma_params = {shape_Q, tma_Q, shape_O, tma_O, tensor_map_kv};
  auto kernel = &sparse_attn_fwd_kernel<KernelTemplate, decltype(tma_params)>;

  constexpr size_t smem_size = sizeof(SharedMemoryPlan);
  KU_CUDA_CHECK(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  int num_jobs = params.s_q * params.num_splits;
  kernel<<<num_jobs, NUM_THREADS, smem_size, params.stream>>>(params,
                                                              tma_params);
  KU_CHECK_KERNEL_LAUNCH();
}

void run_sparse_fwd_phase1_kernel(const SparseMqaFwdParams& params) {
  KernelTemplate::run(params);
}

}  // namespace sm100::prefill::sparse_mqa::head64_bf16
