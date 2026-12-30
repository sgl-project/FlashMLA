#pragma once

#include "params.h"

namespace sm100::prefill::sparse_mqa::head128_bf16 {

void run_sparse_fwd_phase1_kernel(const SparseMqaFwdParams& params);

}
