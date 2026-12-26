#include "common.h"
#include "params.h"

enum class SparseFwdFeatures : int {
    HEAD_64,
    HEAD_128,

    ATTN_SINK,
    TOPK_LENGTH
};

class SparseFwdImplBase : public ImplBase<
    SparseAttnFwdParams,
    SparseFwdFeatures
> {};

#ifdef FLASH_MLA_IS_BUILD_ON_CUDA

#include "cuda_kernels/sm100/prefill/sparse/fwd/head64/phase1.h"
#include "cuda_kernels/sm100/prefill/sparse/fwd/head128/phase1.h"
#include "cuda_kernels/sm100/prefill/sparse/fwd_for_small_topk/head128/phase1.h"

#include <algorithm>

#include "cuda_kernels/sm100/prefill/sparse/mqa/combine.h"
#include "cuda_kernels/sm100/prefill/sparse/mqa/head128_bf16/phase1.h"
#include "cuda_kernels/sm100/prefill/sparse/mqa/head64_bf16/phase1.h"
#include "cuda_kernels/sm100/prefill/sparse/mqa/head64_fp8/gather.h"
#include "cuda_kernels/sm100/prefill/sparse/mqa/head64_fp8/phase1.h"

class SparseFwd_Sm100_Head64_Impl : public SparseFwdImplBase {
    DECLARE_SUPPORTED_FEATURES(
        SparseFwdFeatures::HEAD_64,
        SparseFwdFeatures::ATTN_SINK,
        SparseFwdFeatures::TOPK_LENGTH
    )

protected:
    void run_(const SparseAttnFwdParams &params, const std::vector<FeatureT> &required_features) override {
        sm100::prefill::sparse_fwd::head64::run_sparse_fwd_phase1_kernel(params);
    }
};

class SparseFwd_Sm100_Head128_Impl : public SparseFwdImplBase {
    DECLARE_SUPPORTED_FEATURES(
        SparseFwdFeatures::HEAD_128,
        SparseFwdFeatures::ATTN_SINK,
        SparseFwdFeatures::TOPK_LENGTH
    )

protected:
    void run_(const SparseAttnFwdParams &params, const std::vector<FeatureT> &required_features) override {
        sm100::prefill::sparse_fwd::head128::run_sparse_fwd_phase1_kernel(params);
    }
};

class SparseFwd_Sm100_Head128_Small_TopK_Impl : public SparseFwdImplBase {
    DECLARE_SUPPORTED_FEATURES(
        SparseFwdFeatures::HEAD_128,
        SparseFwdFeatures::ATTN_SINK,
        SparseFwdFeatures::TOPK_LENGTH
    )

protected:
    void run_(const SparseAttnFwdParams &params, const std::vector<FeatureT> &required_features) override {
        sm100::prefill::sparse_fwd_for_small_topk::head128::run_sparse_fwd_for_small_topk_phase1_kernel<SparseAttnFwdMode::Prefill, ModelType::V41, ModelType::V41>(params);
    }
};

#endif  // FLASH_MLA_IS_BUILD_ON_CUDA

#ifdef FLASH_MLA_IS_BUILD_ON_ASCEND

#include "ascend_kernels/prefill/sparse/kernel.h"

class SparseFwdImpl : public SparseFwdImplBase {
    DECLARE_SUPPORTED_FEATURES(
        SparseFwdFeatures::HEAD_64,
        SparseFwdFeatures::ATTN_SINK,
        SparseFwdFeatures::TOPK_LENGTH
    )

protected:
    void run_(const SparseAttnFwdParams &params, const std::vector<FeatureT> &required_features) override {
        DISPATCH_BOOLEAN_FLAG(params.attn_sink != nullptr, HAVE_ATTN_SINK, ([&]() {
            static constexpr ascend::prefill::sparse_fwd::Config CONFIG = {
                SparseAttnFwdMode::Prefill,
                64,
                640,
                HAVE_ATTN_SINK,
                ModelType::V41,
                ModelType::V41
            };
            ascend::prefill::sparse_fwd::run_sparse_fwd_kernel<CONFIG>(params);
        }));
    }
};

#endif  // FLASH_MLA_IS_BUILD_ON_ASCEND

static std::vector<Tensor> sparse_prefill_fwd(
    const Tensor &q,
    const Tensor &kv,
    const Tensor &indices,
    double sm_scale,
    int64_t d_v,
    const std::optional<Tensor> &attn_sink,
    const std::optional<Tensor> &topk_length
) {
#ifdef FLASH_MLA_IS_BUILD_ON_CUDA
    Arch arch = Arch();
    STD_TORCH_CHECK(arch.is_sm100f(), "Sparse Attention Prefill Kernel (sparse_prefill_fwd) is only supported on SM100f architectures.");
#endif
    KU_CHECK_NDIM(q, 3);
    KU_CHECK_NDIM(kv, 3);
    KU_CHECK_NDIM(indices, 3);
    KU_CHECK_NDIM(attn_sink, 1);
    KU_CHECK_NDIM(topk_length, 1);

    int s_q = q.size(0);
    int s_kv = kv.size(0);
    int h_q = q.size(1);
    int h_kv = kv.size(1);
    int d_qk = q.size(2);
    int topk = indices.size(2);
    bool have_topk_length = topk_length.has_value();

    STD_TORCH_CHECK(d_qk == 512, "Invalid d_qk: ", d_qk);
    STD_TORCH_CHECK(d_v == 512, "Invalid d_v", d_v);

    KU_CHECK_DEVICE(q);
    KU_CHECK_DEVICE(kv);
    KU_CHECK_DEVICE(indices);
    KU_CHECK_DEVICE(attn_sink);
    KU_CHECK_DEVICE(topk_length);

    KU_CHECK_DTYPE(q, ScalarType::BFloat16);
    KU_CHECK_DTYPE(kv, ScalarType::BFloat16);
    KU_CHECK_DTYPE(indices, ScalarType::Int);
    KU_CHECK_DTYPE(attn_sink, ScalarType::Float);
    KU_CHECK_DTYPE(topk_length, ScalarType::Int);

    KU_CHECK_SHAPE(q, s_q, h_q, d_qk);
    KU_CHECK_SHAPE(kv, s_kv, h_kv, d_qk);
    KU_CHECK_SHAPE(indices, s_q, h_kv, topk);
    KU_CHECK_SHAPE(attn_sink, h_q);
    KU_CHECK_SHAPE(topk_length, s_q);

    KU_CHECK_LAST_DIM_CONTIGUOUS(q);
    KU_CHECK_LAST_DIM_CONTIGUOUS(kv);
    KU_CHECK_LAST_DIM_CONTIGUOUS(indices);
    KU_CHECK_LAST_DIM_CONTIGUOUS(attn_sink);
    KU_CHECK_LAST_DIM_CONTIGUOUS(topk_length);

    // Allocate results
    torch::stable::accelerator::DeviceGuard device_guard(q.get_device_index());
    Tensor out = torch::stable::new_empty(q, {s_q, h_q, d_v});
    Tensor max_logits = torch::stable::new_empty(q, {s_q, h_q}, ScalarType::Float);
    Tensor lse = torch::stable::new_empty(q, {s_q, h_q}, ScalarType::Float);
    KU_CHECK_CONTIGUOUS(out);
    KU_CHECK_CONTIGUOUS(max_logits);
    KU_CHECK_CONTIGUOUS(lse);

    SparseAttnFwdParams params = {
        s_q, s_kv, h_q, h_kv, d_qk, static_cast<int>(d_v), topk,
        static_cast<float>(sm_scale), static_cast<float>(sm_scale * LOG_2_E),

        (bf16*)q.data_ptr(),
        (bf16*)kv.data_ptr(),
        (int*)indices.data_ptr(),
        ku::get_optional_tensor_ptr<float>(attn_sink),
        ku::get_optional_tensor_ptr<int>(topk_length),

        int64_stride_to_int(q.stride(0)), int64_stride_to_int(q.stride(1)),
        int64_stride_to_int(kv.stride(0)), int64_stride_to_int(kv.stride(1)),
        int64_stride_to_int(indices.stride(0)), int64_stride_to_int(indices.stride(1)),

        (bf16*)out.data_ptr(),
        (float*)max_logits.data_ptr(),
        (float*)lse.data_ptr(),

        SparseAttnFwdMode::Prefill,
        get_num_sms(),
        get_current_stream()
    };

    std::vector<SparseFwdFeatures> required_features;
    if (h_q == 64) {
        required_features.push_back(SparseFwdFeatures::HEAD_64);
    } else if (h_q == 128) {
        required_features.push_back(SparseFwdFeatures::HEAD_128);
    } else {
        STD_TORCH_CHECK(false, "Unsupported h_q: ", h_q);
    }
    if (attn_sink.has_value()) {
        required_features.push_back(SparseFwdFeatures::ATTN_SINK);
    }
    if (have_topk_length) {
        required_features.push_back(SparseFwdFeatures::TOPK_LENGTH);
    }

#ifdef FLASH_MLA_IS_BUILD_ON_CUDA
    if (h_q == 64) {
        SparseFwd_Sm100_Head64_Impl fwd_impl;
        fwd_impl.run(params, required_features);
    } else {
        SparseFwd_Sm100_Head128_Small_TopK_Impl small_topk_impl;
        SparseFwd_Sm100_Head128_Impl regular_impl;
        bool use_small_topk_impl = false;
        if (
            (topk <= 1280 && small_topk_impl.check_if_all_features_are_supported(required_features)) ||
            !regular_impl.check_if_all_features_are_supported(required_features)
        ) {
            use_small_topk_impl = true;
        }
        if (use_small_topk_impl) {
            small_topk_impl.run(params, required_features);
        } else {
            regular_impl.run(params, required_features);
        }
    }
#endif  // FLASH_MLA_IS_BUILD_ON_CUDA

#ifdef FLASH_MLA_IS_BUILD_ON_ASCEND
    SparseFwdImpl fwd_impl;
    fwd_impl.run(params, required_features);
#endif  // FLASH_MLA_IS_BUILD_ON_ASCEND

    return {out, max_logits, lse};
}

#ifdef FLASH_MLA_IS_BUILD_ON_CUDA
// Sparse MQA: kv rows hold [K (256) | V (256)], scores use K and the output V.
// bf16 rows (kv of dtype bfloat16, 512 wide): h_q <= 64 runs the head64 kernel
// and h_q > 64 the head128 one, both padding the heads internally. FP8 rows (kv
// of dtype uint8, 528 bytes: [K e4m3 | V e4m3 | 4 fp32 power-of-two scales, one
// per 128 values]) run the head64_fp8 kernel, as two head blocks above 64
// heads. num_splits <= 0 picks the number of top-k splits.
std::vector<Tensor> sparse_mqa_prefill_interface(
    const Tensor &q,
    const Tensor &kv,
    const Tensor &indices,
    double sm_scale,
    const std::optional<Tensor> &attn_sink,
    const std::optional<Tensor> &topk_length,
    const std::optional<Tensor> &out_,
    int64_t num_splits
) {
    using bf16 = cutlass::bfloat16_t;
    constexpr int D = 256;

    KU_CHECK_DEVICE(q);
    torch::stable::accelerator::DeviceGuard device_guard(q.get_device_index());
    Arch arch = Arch();
    STD_TORCH_CHECK(arch.is_sm100f(),
                    "Sparse MQA prefill is only supported on SM100f");

    KU_CHECK_NDIM(q, 3);
    KU_CHECK_NDIM(kv, 3);
    KU_CHECK_NDIM(indices, 3);
    KU_CHECK_NDIM(attn_sink, 1);
    KU_CHECK_NDIM(topk_length, 1);

    int s_q = q.size(0);
    int s_kv = kv.size(0);
    int h_q = q.size(1);
    int topk = indices.size(2);
    STD_TORCH_CHECK(h_q >= 1 && h_q <= 128,
                    "Sparse MQA prefill needs 1 to 128 query heads, got ", h_q);
    STD_TORCH_CHECK(topk > 0 && topk % 128 == 0,
                    "Sparse MQA prefill needs topk to be a positive multiple "
                    "of 128, got ", topk);

    KU_CHECK_DEVICE(kv);
    KU_CHECK_DEVICE(indices);
    KU_CHECK_DEVICE(attn_sink);
    KU_CHECK_DEVICE(topk_length);

    // FP8 rows: [K e4m3 (256) | V e4m3 (256) | 4 fp32 scales]
    constexpr int FP8_ROW_BYTES = 2 * D + 4 * sizeof(float);
    bool is_fp8 = kv.scalar_type() == ScalarType::Byte;

    KU_CHECK_DTYPE(q, ScalarType::BFloat16);
    STD_TORCH_CHECK(
        is_fp8 || kv.scalar_type() == ScalarType::BFloat16,
        "Sparse MQA prefill needs kv of dtype bfloat16 or uint8 (FP8 rows)");
    KU_CHECK_DTYPE(indices, ScalarType::Int);
    KU_CHECK_DTYPE(attn_sink, ScalarType::Float);
    KU_CHECK_DTYPE(topk_length, ScalarType::Int);

    KU_CHECK_SHAPE(q, s_q, h_q, D);
    KU_CHECK_SHAPE(kv, s_kv, 1, is_fp8 ? FP8_ROW_BYTES : 2 * D);
    KU_CHECK_SHAPE(indices, s_q, 1, topk);
    KU_CHECK_SHAPE(attn_sink, h_q);
    KU_CHECK_SHAPE(topk_length, s_q);

    KU_CHECK_LAST_DIM_CONTIGUOUS(q);
    KU_CHECK_LAST_DIM_CONTIGUOUS(kv);
    KU_CHECK_LAST_DIM_CONTIGUOUS(indices);
    KU_CHECK_LAST_DIM_CONTIGUOUS(attn_sink);
    KU_CHECK_LAST_DIM_CONTIGUOUS(topk_length);

    Tensor out;
    if (out_.has_value()) {
        out = out_.value();
        KU_CHECK_DTYPE(out, ScalarType::BFloat16);
        KU_CHECK_SHAPE(out, s_q, h_q, D);
        KU_CHECK_DEVICE(out);
    } else {
        out = torch::stable::new_empty(q, {s_q, h_q, D});
    }
    Tensor lse = torch::stable::new_empty(q, {s_q, h_q}, ScalarType::Float);
    Tensor max_logits = torch::stable::new_empty(q, {s_q, h_q}, ScalarType::Float);
    KU_CHECK_CONTIGUOUS(out);

    if (s_q == 0) {
        return {out, max_logits, lse};
    }
    STD_TORCH_CHECK(s_kv > 0, "Sparse MQA prefill needs a nonempty KV cache");

    // TMA accesses q, kv and out. KU_LDG_256 loads eight indices per lane.
    STD_TORCH_CHECK((uintptr_t)q.data_ptr() % 16 == 0 &&
                    q.stride(0) % 8 == 0 && q.stride(1) % 8 == 0,
                    "q rows must be 16 B aligned");
    STD_TORCH_CHECK((uintptr_t)kv.data_ptr() % 16 == 0 &&
                    kv.stride(0) % (is_fp8 ? 16 : 8) == 0,
                    "kv rows must be 16 B aligned");
    STD_TORCH_CHECK(!is_fp8 || kv.stride(0) >= FP8_ROW_BYTES,
                    "FP8 kv row stride must be at least ", FP8_ROW_BYTES);
    STD_TORCH_CHECK((uintptr_t)out.data_ptr() % 16 == 0,
                    "out must be 16 B aligned");
    STD_TORCH_CHECK((uintptr_t)indices.data_ptr() % 32 == 0 &&
                    indices.stride(0) % 8 == 0,
                    "indices rows must be 32 B aligned");

    // Split the top-k list of each query when the queries alone leave SMs idle,
    // keeping at least 256 indices per split.
    bool is_head64 = is_fp8 || h_q <= 64;
    int b_topk = is_head64 ? 64 : 128;
    int min_split_blocks = is_head64 ? 2 : 1;  // The kernels' minimum
    int total_blocks = topk / b_topk;
    if (num_splits <= 0) {
        // The head128 kernel's two-CTA clusters gain less from splitting: at 32
        // queries, 2 splits (128 CTAs) are slower than none on B200
        int num_ctas = s_q * (is_fp8 ? (h_q + 63) / 64 : (is_head64 ? 1 : 4));
        num_splits = std::clamp(arch.num_sms / std::max(num_ctas, 1), 1,
                                std::max(topk / 256, 1));
    }
    num_splits = std::min<int64_t>(
        num_splits, sm100::prefill::sparse_mqa::SPARSE_MQA_MAX_SPLITS);
    // Every split gets at least one top-k block
    int split_num_blocks = std::max(
        (total_blocks + (int)num_splits - 1) / (int)num_splits, min_split_blocks);
    num_splits = (total_blocks + split_num_blocks - 1) / split_num_blocks;

    SparseMqaFwdParams params = {
        {
            s_q, s_kv, h_q, 1, D, D, topk,
            (float)sm_scale, (float)sm_scale * LOG_2_E,

            (bf16*)q.data_ptr(),
            (bf16*)kv.data_ptr(),
            (int*)indices.data_ptr(),
            ku::get_optional_tensor_ptr<float>(attn_sink),
            ku::get_optional_tensor_ptr<int>(topk_length),

            int64_stride_to_int(q.stride(0)), int64_stride_to_int(q.stride(1)),
            int64_stride_to_int(kv.stride(0)), int64_stride_to_int(kv.stride(1)),
            int64_stride_to_int(indices.stride(0)), int64_stride_to_int(indices.stride(1)),

            (bf16*)out.data_ptr(),
            (float*)max_logits.data_ptr(),
            (float*)lse.data_ptr(),

            SparseAttnFwdMode::Prefill,
            arch.num_sms,
            get_current_stream()
        },
        (int)num_splits,
        split_num_blocks,
        nullptr,
        nullptr,
        nullptr
    };

    Tensor o_accum, lse_accum, max_logits_accum;
    if (num_splits > 1) {
        // Allocated per call (from the caching allocator, so CUDA-graph safe)
        o_accum = torch::stable::new_empty(q, {num_splits, s_q, h_q, D},
                                           ScalarType::Float);
        lse_accum =
            torch::stable::new_empty(q, {num_splits, s_q, h_q}, ScalarType::Float);
        max_logits_accum =
            torch::stable::new_empty(q, {num_splits, s_q, h_q}, ScalarType::Float);
        params.o_accum = (float*)o_accum.data_ptr();
        params.lse_accum = (float*)lse_accum.data_ptr();
        params.max_logits_accum = (float*)max_logits_accum.data_ptr();
    }

    if (is_fp8) {
        sm100::prefill::sparse_mqa::head64_fp8::run_sparse_mqa_fp8_fwd_kernel(
            params);
    } else if (is_head64) {
        sm100::prefill::sparse_mqa::head64_bf16::run_sparse_fwd_phase1_kernel<
            SparseAttnFwdMode::Prefill, D, D>(params);
    } else {
        sm100::prefill::sparse_mqa::head128_bf16::run_sparse_fwd_phase1_kernel<
            D, D>(params);
    }
    if (num_splits > 1) {
        sm100::prefill::sparse_mqa::combine_sparse_mqa_splits(params);
    }

    return {out, max_logits, lse};
}

// Dequantizes FP8 sparse MQA rows to bf16: out[i] = kv[rows[i]] as [K | V]
// bf16, zeros for rows[i] outside [0, s_kv)
void sparse_mqa_fp8_gather_bf16_interface(
    const Tensor &kv,
    const Tensor &rows,
    Tensor out
) {
    constexpr int FP8_ROW_BYTES = 528, D = 512;
    KU_CHECK_DEVICE(kv);
    KU_CHECK_DEVICE(rows);
    KU_CHECK_DEVICE(out);
    KU_CHECK_NDIM(kv, 3);
    KU_CHECK_NDIM(rows, 1);
    KU_CHECK_NDIM(out, 3);
    KU_CHECK_DTYPE(kv, ScalarType::Byte);
    KU_CHECK_DTYPE(rows, ScalarType::Int);
    KU_CHECK_DTYPE(out, ScalarType::BFloat16);
    int s_kv = kv.size(0);
    int num_rows = rows.size(0);
    KU_CHECK_SHAPE(kv, s_kv, 1, FP8_ROW_BYTES);
    KU_CHECK_SHAPE(out, num_rows, 1, D);
    KU_CHECK_LAST_DIM_CONTIGUOUS(kv);
    KU_CHECK_CONTIGUOUS(rows);
    KU_CHECK_LAST_DIM_CONTIGUOUS(out);
    STD_TORCH_CHECK((int64_t)kv.data_ptr() % 16 == 0 && kv.stride(0) % 16 == 0,
                    "kv rows must be 16 B aligned");
    STD_TORCH_CHECK((int64_t)out.data_ptr() % 16 == 0 && out.stride(0) % 8 == 0,
                    "out rows must be 16 B aligned");
    torch::stable::accelerator::DeviceGuard device_guard(kv.get_device_index());
    STD_TORCH_CHECK(Arch().is_sm100f(),
                    "Sparse MQA FP8 gather is only supported on SM100f");
    sm100::prefill::sparse_mqa::head64_fp8::run_gather_mqa_fp8_rows(
        (const uint8_t*)kv.data_ptr(), kv.stride(0), s_kv,
        (const int*)rows.data_ptr(), num_rows, out.data_ptr(), out.stride(0),
        get_current_stream());
}

STABLE_TORCH_LIBRARY_IMPL(flash_mla, CUDA, m) {
    m.impl("sparse_prefill_fwd", TORCH_BOX(&sparse_prefill_fwd));
    m.impl("sparse_mqa_prefill_fwd", TORCH_BOX(&sparse_mqa_prefill_interface));
    m.impl("sparse_mqa_fp8_gather_bf16", TORCH_BOX(&sparse_mqa_fp8_gather_bf16_interface));
}
#endif  // FLASH_MLA_IS_BUILD_ON_CUDA

#ifdef FLASH_MLA_IS_BUILD_ON_ASCEND
STABLE_TORCH_LIBRARY_IMPL(flash_mla, PrivateUse1, m) {
    m.impl("sparse_prefill_fwd", TORCH_BOX(&sparse_prefill_fwd));
}
#endif
