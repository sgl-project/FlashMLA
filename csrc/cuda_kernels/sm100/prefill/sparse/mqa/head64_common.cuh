#pragma once

#include <math_constants.h>
#include <cute/tensor.hpp>
#include <kerutils/kerutils.cuh>

#include "cuda_kernels/utils.h"
#include "cuda_kernels/sm100/helpers.h"
#include "cuda_kernels/sm100/common_subroutine.h"
#include "topk_split.h"

namespace sm100::prefill::sparse_mqa {

using namespace cute;

// Both 64-head kernels consume BF16 tiles after KV loading or dequantization.
struct Head64 {
  static constexpr int B_H = 64;  // Head rows per CTA (a head block)
  static constexpr int D_K = 256;
  static constexpr int D_V = 256;
  static constexpr int B_TOPK = 64;
  static constexpr float MAX_INIT_VAL = -1e30;  // Avoids -inf - (-inf) = nan

  static constexpr int B_EPI = 64;
  static constexpr int B_EPI_SB = 256;  // "SB" means SuperBlock
  static_assert(D_V % B_EPI_SB == 0);
  static_assert(B_EPI_SB % ((128 / B_H) * B_EPI) == 0);

  // Tensor memory columns
  struct tmem_cols {
    //   0 ~ 128: output
    // 256 ~ 384: Q
    // 400 ~ 432: P
    static constexpr int O = 0;
    static constexpr int Q = 256;
    static constexpr int P = 400;
  };

  template <int NUM_TILES>
  using SmemLayoutTiles = decltype(coalesce(
      tile_to_shape(UMMA::Layout_K_SW128_Atom<bf16>{},
                    Shape<Int<B_H>, Int<64 * NUM_TILES>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  // Q, O, and the K and V tiles are all 64 rows x 256 columns, K-major SW128
  static_assert(B_H == B_TOPK && D_K == D_V);
  using SmemLayoutQ = SmemLayoutTiles<D_K / 64>;
  using SmemLayoutO = SmemLayoutTiles<D_V / B_EPI>;
  using SmemLayoutK = SmemLayoutTiles<D_K / 64>;
  // V as a D_V x B_TOPK view of its tile
  using SmemLayoutV = decltype(coalesce(
      composition(
          SmemLayoutTiles<D_V / 64>{},
          Layout<Shape<Int<D_V>, Int<B_TOPK>>, Stride<Int<B_TOPK>, _1>>{}),
      Shape<_1, _1>{}));

  using SmemLayoutS = decltype(coalesce(
      tile_to_shape(UMMA::Layout_K_INTER_Atom<bf16>{},
                    Shape<Int<B_H>, Int<B_TOPK>>{}, Step<_1, _2>{}),
      Shape<_1, _1>{}));

  static constexpr int TILE_ELEMS = B_TOPK * D_K;  // 32 KB of bf16

  // Both TMEM lane halves hold the full Q, so lanes 0-63 get the complete
  // scores of keys 0 ~ B_TOPK/2 and lanes 64-127 of the rest
  using TiledMMA_P = decltype(make_tiled_mma(
      SM100_MMA_F16BF16_WS_TS_NOELECT<bf16, bf16, float, B_H, B_TOPK,
                                      UMMA::Major::K, UMMA::Major::K>{}));

  using TiledMMA_O = decltype(make_tiled_mma(
      SM100_MMA_F16BF16_WS_SS_NOELECT<bf16, bf16, float, B_H, 256,
                                      UMMA::Major::K, UMMA::Major::MN>{}));

  enum NamedBarriers : int {
    wg0_sync = 0,
  };

  struct OuterloopArgs {
    bool outer_loop_phase;
    int s_q_idx;
    int split_idx;
    int head_block_idx;
    int first_k_block;  // Top-k block of iteration k = 0
    int num_k_blocks;
    int valid_begin, valid_end;  // Top-k positions attended to
  };

  template <typename Plan, typename Body>
  static CUTE_DEVICE void for_each_job(const SparseMqaFwdParams& params,
                                       Plan& plan, int num_head_blocks,
                                       Body loop_body) {
    int outer_loop_phase = false;
    ku::CLCResult next_job = {true, (int)blockIdx.x, 0, 0};
    CUTE_NO_UNROLL
    while (next_job.is_valid) {
      // num_k_blocks always >= 2 to simplify synchronizations across outer
      // loop boundaries
      TopkSlice slice =
          get_topk_slice<B_TOPK, 2>(params, next_job.x / num_head_blocks);
      OuterloopArgs args = {
          (bool)outer_loop_phase, slice.s_q_idx,
          slice.split_idx,        next_job.x % num_head_blocks,
          slice.first_block,      slice.num_blocks,
          slice.valid_begin,      slice.valid_end};
      loop_body(args);

      plan.bar_clc_full.wait(outer_loop_phase);
      next_job = ku::get_clc_query_response<true>(plan.clc_response_obj);
      outer_loop_phase ^= 1;

      plan.bar_clc_empty.arrive();
    }
  }

  template <int NUM_BUFS, typename Plan, typename TmaParam, typename Loop>
  static CUTE_DEVICE void softmax_and_epilogue(const SparseMqaFwdParams& params,
                                               Plan& plan,
                                               const TmaParam& tma_params,
                                               Loop run_outer_loop) {
    RingBufferState rs;
    const int warp_idx = cutlass::canonical_warp_idx_sync();
    const int lane_idx = threadIdx.x % 32;
    const int idx_in_warpgroup = threadIdx.x % 128;
    // Scale & Exp warps
    bf16* sS_base = plan.s + lane_idx * 8 + (warp_idx & 1) * (B_H / 2) * 8 +
                    (warp_idx / 2) * B_H * (B_TOPK / 2);
    static constexpr int NUM_ELEMS_PER_THREAD = B_TOPK / 2;

    run_outer_loop([&](const OuterloopArgs& args) {
      // mi: max logits used to scale P (O := exp2(P*scale - mi) @ V), li:
      // sumexp, real_mi: real max logits. Identical within the two threads that
      // control one row (threads t and t+64) after every update
      float mi = MAX_INIT_VAL;
      float li = 0.0f;
      float real_mi = -CUDART_INF_F;

      cute::tma_store_wait<0>();
      plan.bar_o_write_back_done.arrive();

      CUTE_NO_UNROLL
      for (int k = 0; k < args.num_k_blocks; ++k) {
        auto [buf_idx, bar_phase] = rs.get<NUM_BUFS>();
        plan.bar_qk_done[buf_idx].wait(bar_phase);
        plan.bar_k_valid_ready[buf_idx].wait(bar_phase);
        ku::tcgen05_after_thread_sync();

        // Complete scores of this thread's half of the keys
        float p[NUM_ELEMS_PER_THREAD];
        ku::tmem_ld_st_decomposed<NUM_ELEMS_PER_THREAD, 1>(
            tmem_cols::P, p, []<int N>(uint32_t ts, void* d) {
              ku::tmem_ld_32dp32bNx<N>(ts, d);
            });
        cutlass::arch::fence_view_async_tmem_load();
        ku::tcgen05_before_thread_sync();
        plan.bar_p_free.arrive();

        static_assert(NUM_ELEMS_PER_THREAD == 32);
        uint8_t is_k_valid_masks[NUM_ELEMS_PER_THREAD / 8];
        *(uint32_t*)is_k_valid_masks =
            *(uint32_t*)(plan.is_k_valid[buf_idx] +
                         (warp_idx >= 2 ? NUM_ELEMS_PER_THREAD / 8 : 0));
        CUTE_UNROLL
        for (int i = 0; i < NUM_ELEMS_PER_THREAD; i += 1) {
          if (!(is_k_valid_masks[i / 8] >> (i % 8) & 1)) p[i] = -CUDART_INF_F;
        }
        plan.bar_k_valid_free[buf_idx].arrive();

        float cur_pi_max = get_max<NUM_ELEMS_PER_THREAD>(p);
        cur_pi_max *= params.sm_scale_div_log2;

        float* rowwise_max_buf = plan.rowwise_max_buf[k & 1];
        rowwise_max_buf[idx_in_warpgroup] = cur_pi_max;
        NamedBarrier::arrive_and_wait(128, NamedBarriers::wg0_sync);
        cur_pi_max = max(cur_pi_max, rowwise_max_buf[idx_in_warpgroup ^ 64]);
        real_mi = max(real_mi, cur_pi_max);
        bool should_scale_o = __any_sync(0xffffffff, cur_pi_max - mi > 6.0f);

        float new_max, scale_for_old;
        if (!should_scale_o) {
          scale_for_old = 1.0f;
          new_max = mi;
        } else {
          new_max = max(cur_pi_max, mi);
          scale_for_old = exp2f(mi - new_max);
        }
        mi = new_max;

        nv_bfloat162 s[NUM_ELEMS_PER_THREAD / 2];
        float cur_sum = get_s_from_p<NUM_ELEMS_PER_THREAD>(
            s, p, params.sm_scale_div_log2, new_max);
        li = fma(li, scale_for_old, cur_sum);

        // Wait for last SV gemm, write S
        if (k > 0) {
          auto [last_sv_buf_idx, last_sv_bar_phase] =
              rs.offset_by(-1).get<NUM_BUFS>();
          plan.bar_sv_done[last_sv_buf_idx].wait(last_sv_bar_phase);
        }
        CUTE_UNROLL
        for (int i = 0; i < NUM_ELEMS_PER_THREAD / 8; i += 1) {
          *(uint128_t*)(sS_base + B_H * 8 * i) = *(uint128_t*)(s + i * 4);
        }

        if (k > 0 && should_scale_o) {
          ku::tcgen05_after_thread_sync();
          rescale_O<D_V / (128 / B_H), 32, tmem_cols::O>(scale_for_old);
          ku::tcgen05_before_thread_sync();
        }

        fence_view_async_shared();
        plan.bar_so_ready.arrive();

        rs.update();
      }

      plan.bar_o_write_back_done_waited.wait(args.outer_loop_phase);

      // Epilogue
      if (real_mi == -CUDART_INF_F) {
        // No valid top-k index: li := 0 to fit li := sum(exp(x[i] - mi))
        li = 0.0f;
        mi = -CUDART_INF_F;
      }

      plan.rowwise_li_buf[idx_in_warpgroup] = li;
      NamedBarrier::arrive_and_wait(128, NamedBarriers::wg0_sync);
      li += plan.rowwise_li_buf[idx_in_warpgroup ^ 64];

      // A split writes its partial results to the FP32 accumulators
      bool is_split = params.num_splits > 1;
      const int head_idx = args.head_block_idx * B_H + idx_in_warpgroup % B_H;
      const bool is_padding_row = head_idx >= params.h_q;

      if (idx_in_warpgroup < B_H && !is_padding_row) {
        float cur_lse = fmaf(mi, CUDART_LN2_F, logf(li));
        if (is_split) {
          // -inf when the slice has no valid index
          int accum_index =
              (args.split_idx * params.s_q + args.s_q_idx) * params.h_q +
              head_idx;
          params.max_logits_accum[accum_index] = real_mi * CUDART_LN2_F;
          params.lse_accum[accum_index] = cur_lse;
        } else {
          cur_lse = cur_lse == -CUDART_INF_F ? +CUDART_INF_F : cur_lse;
          int global_index = args.s_q_idx * params.h_q + head_idx;
          params.max_logits[global_index] = real_mi * CUDART_LN2_F;
          params.lse[global_index] = cur_lse;
        }
      }

      // Reuse the last KV buffer for output after the final SV
      auto [o_slot_idx, __] = rs.offset_by(-1).get<NUM_BUFS>();

      float attn_sink = (params.attn_sink == nullptr || is_padding_row)
                            ? -CUDART_INF_F
                            : __ldg(params.attn_sink + head_idx) * CUDART_L2E_F;
      // A split's output is normalized by its own sum; the combine kernel
      // applies the sink
      float output_scale = is_split
                               ? (li == 0.0f ? 0.0f : __fdividef(1.0f, li))
                               : __fdividef(1.0f, li + exp2f(attn_sink - mi));
      Tensor sO = make_tensor(make_smem_ptr(plan.output_tile(o_slot_idx)),
                              SmemLayoutO{});
      Tensor tma_gO = flat_divide(
          tma_params.tma_O.get_tma_tensor(tma_params.shape_O)(_, _,
                                                              args.s_q_idx),
          Shape<Int<B_H>, Int<B_EPI>>{})(_, _, args.head_block_idx, _);
      Tensor sO_divided =
          flat_divide(sO, Shape<Int<B_H>, Int<B_EPI>>{})(_, _, _0{}, _);
      auto thr_tma = tma_params.tma_O.get_slice(_0{});

      float2 o[B_EPI / 2];
      // Keeps some threads with li == 0 and others with li != 0 from
      // deadlocking in ku::tmem_ld
      bool have_valid_indices = __any_sync(0xffffffff, li != 0);
      if (!have_valid_indices) {
        CUTE_UNROLL
        for (int i = 0; i < B_EPI / 2; ++i) o[i].x = o[i].y = 0.0f;
        output_scale = 1.0f;
      }

      float2 output_scale_float2 = make_float2(output_scale, output_scale);

      bf16* sO_addrs[8];
      CUTE_UNROLL
      for (int i = 0; i < B_EPI / 8; ++i) {
        sO_addrs[i] = &sO(idx_in_warpgroup % B_H, i * 8);
      }

      // Wait for the last GEMM
      {
        auto [last_sv_buf_idx, last_sv_bar_phase] =
            rs.offset_by(-1).get<NUM_BUFS>();
        plan.bar_sv_done[last_sv_buf_idx].wait(last_sv_bar_phase);
        ku::tcgen05_after_thread_sync();
      }

      static constexpr int NUM_EPI_SB = D_V / B_EPI_SB;
      static constexpr int NUM_TMA_PARTS = 2;
      CUTE_UNROLL
      for (int c = 0; c < NUM_EPI_SB; ++c) {
        CUTE_UNROLL
        for (int k = 0; k < B_EPI_SB / B_EPI / NUM_TMA_PARTS; ++k) {
          if (have_valid_indices) {
            ku::tmem_ld_32dp32bNx<B_EPI>(
                tmem_cols::O + c * (B_EPI_SB / NUM_TMA_PARTS) + k * B_EPI, o);
            cutlass::arch::fence_view_async_tmem_load();
          }
          // NOTE The first O gemm of the next job depends on S, which depends
          // on this warpgroup, so tmem_O needs no barrier

          if (is_split) {
            // Store the FP32 partial output of this row directly
            if (!is_padding_row) {
              int col = c * B_EPI_SB +
                        (idx_in_warpgroup / B_H) * (B_EPI_SB / (128 / B_H)) +
                        k * B_EPI;
              float4* o_accum_ptr =
                  (float4*)(params.o_accum +
                            ((int64_t)(args.split_idx * params.s_q +
                                       args.s_q_idx) *
                                 params.h_q +
                             head_idx) *
                                D_V +
                            col);
              CUTE_UNROLL
              for (int i = 0; i < B_EPI / 4; ++i) {
                float2 lo = ku::float2_mul(o[i * 2], output_scale_float2);
                float2 hi = ku::float2_mul(o[i * 2 + 1], output_scale_float2);
                o_accum_ptr[i] = make_float4(lo.x, lo.y, hi.x, hi.y);
              }
            }
            continue;
          }

          CUTE_UNROLL
          for (int i = 0; i < B_EPI / 8; ++i) {
            nv_bfloat162 o_bf16[4];
            CUTE_UNROLL
            for (int j = 0; j < 4; ++j) {
              o[i * 4 + j] = ku::float2_mul(o[i * 4 + j], output_scale_float2);
              o_bf16[j] = __float22bfloat162_rn(o[i * 4 + j]);
            }
            bf16* o_smem_ptr = sO_addrs[i] + (c * B_EPI_SB +
                                              (idx_in_warpgroup / B_H) *
                                                  (B_EPI_SB / (128 / B_H)) +
                                              k * B_EPI) *
                                                 B_H;
            ku::st_shared(o_smem_ptr, *(__int128_t*)(o_bf16));
          }

          fence_view_async_shared();
          NamedBarrier::arrive_and_wait(128, NamedBarriers::wg0_sync);

          if (warp_idx < NUM_TMA_PARTS && elect_one_sync()) {
            int epi_chunk_idx =
                c * (B_EPI_SB / B_EPI) +
                ((B_EPI_SB / B_EPI) / NUM_TMA_PARTS) * warp_idx + k;
            cute::copy(tma_params.tma_O,
                       thr_tma.partition_S(sO_divided(_, _, epi_chunk_idx)),
                       thr_tma.partition_D(tma_gO(_, _, epi_chunk_idx)));
          }
        }
      }
      cute::tma_store_arrive();
    });

    // Split stores skip the TMA barriers. Join all TMEM readers before free.
    if (params.num_splits > 1) {
      ku::tcgen05_before_thread_sync();
      NamedBarrier::arrive_and_wait(128, NamedBarriers::wg0_sync);
    }
    if (warp_idx == 3) {
      ku::tcgen05_after_thread_sync();
      cute::TMEM::Allocator1Sm().free(0, 512);
    }
  }

  template <int NUM_BUFS, typename Plan, typename Loop>
  static CUTE_DEVICE void load_masks_and_issue_clc(
      const SparseMqaFwdParams& params, Plan& plan, Loop run_outer_loop) {
    RingBufferState rs;
    const int lane_idx = threadIdx.x % 32;
    if (lane_idx < B_TOPK / 8) {
      run_outer_loop([&](const OuterloopArgs& args) {
        int* gIndices = params.indices +
                        args.s_q_idx * params.stride_indices_s_q +
                        args.first_k_block * B_TOPK;
        CUTE_NO_UNROLL
        for (int k = 0; k < args.num_k_blocks; ++k) {
          char k_validness_mask = load_indices_and_generate_mask_in_range(
              lane_idx, gIndices + k * B_TOPK, params.s_kv,
              (args.first_k_block + k) * B_TOPK, args.valid_begin,
              args.valid_end);

          auto [buf_idx, bar_phase] = rs.get<NUM_BUFS>();
          plan.bar_k_valid_free[buf_idx].wait(bar_phase ^ 1);
          plan.is_k_valid[buf_idx][lane_idx] = k_validness_mask;
          plan.bar_k_valid_ready[buf_idx].arrive();

          rs.update();
        }
      });
    } else if (lane_idx == B_TOPK / 8) {
      run_outer_loop([&](const OuterloopArgs& args) {
        plan.bar_clc_empty.wait(args.outer_loop_phase ^ 1);
        ku::issue_clc_query(plan.bar_clc_full, plan.clc_response_obj);
        plan.bar_clc_full.arrive_and_expect_tx(sizeof(plan.clc_response_obj));
      });
    }
  }

  template <typename Plan, typename TmaParam>
  static CUTE_DEVICE void load_and_broadcast_q(const OuterloopArgs& args,
                                               Plan& plan,
                                               const TmaParam& tma_params,
                                               bf16* sQ_ptr) {
    {
      Tensor gQ = flat_divide(
          tma_params.tma_Q.get_tma_tensor(tma_params.shape_Q)(_, _,
                                                              args.s_q_idx),
          Shape<Int<B_H>, Int<D_K>>{})(_, _, args.head_block_idx, _0{});
      Tensor sQ = make_tensor(make_smem_ptr(sQ_ptr), SmemLayoutQ{});
      ku::launch_tma_copy(tma_params.tma_Q, gQ, sQ, plan.bar_prologue_q,
                          TMA::CacheHintSm90::EVICT_FIRST);
    }
    plan.bar_prologue_q.arrive_and_expect_tx(B_H * D_K * sizeof(bf16));
    plan.bar_prologue_q.wait(args.outer_loop_phase);
    ku::tcgen05_after_thread_sync();
    {
      UMMA::SmemDescriptor sQ_desc = UMMA::make_umma_desc<UMMA::Major::K>(
          make_tensor(make_smem_ptr(sQ_ptr),
                      tile_to_shape(UMMA::Layout_K_SW128_Atom<bf16>{},
                                    Shape<Int<B_H * 2>, Int<64>>{})));
      // Broadcast the full Q to both TMEM lane halves: row h goes to lanes
      // h and h + 64
      CUTE_UNROLL
      for (int col_block_idx = 0; col_block_idx < D_K / 64; ++col_block_idx) {
        // A column block is B_H rows * 64 cols (128B)
        CUTE_UNROLL
        for (int subtile_idx = 0; subtile_idx < 8; ++subtile_idx) {
          // A subtile is B_H rows * 8 cols (128b, 16B)
          SM100_UTCCP_2x64dp128bitlw0213_1cta::copy(
              sQ_desc + (col_block_idx * (B_H * 128) + subtile_idx * 16) /
                            16,  // Remember that 4 LSBs are not included
              tmem_cols::Q + col_block_idx * 32 + subtile_idx * 4);
        }
      }
      ku::umma_arrive_noelect(plan.bar_prologue_utccp);
    }
  }
};

}  // namespace sm100::prefill::sparse_mqa
