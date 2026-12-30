"""Exercise the row-local WDL policy code without a CUDA runtime or Torch JIT."""

from pathlib import Path
import shutil
import subprocess

import pytest


PERF = Path(__file__).resolve().parents[2] / "engine/perf"


def test_policy_mapping_and_settlement_guards(tmp_path: Path) -> None:
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("host C++ compiler unavailable")
    raw = (PERF / "cuda_architecture_b_flattened_wdl_controller_v2_kernels.cu").read_text()
    start = raw.index("__device__ __forceinline__ void fixed_mlp_policy_logits_from_pack_exact_v1(")
    rows = raw[start:raw.index("__global__ void hapb_ordinary_birth_mutate_rows_kernel_v1(", start)]
    start = raw.index("__global__ void hapb_settle_prepared_policy_rows_kernel_v1(")
    admission = raw[start:raw.index("    using namespace persistent_stochastic_policy;", start)]
    # Retain exactly the device checks preceding RNG use. Exit with a success
    # marker instead of calling the full stochastic policy from a host test.
    admission += "    counters_out[cell * 8] = 1;\n}\n}\n"
    driver = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <algorithm>
#define __global__
#define __device__
#define __forceinline__ inline
#define CUDART_NAN_F NAN
using std::isfinite;
struct Thread { int x = 0; };
Thread blockIdx, threadIdx;
""" + rows + admission + r"""
int main() {
    float pack[9991]{}, obs[83]{}, logits[7]{}, drive[4]{}, scale[1]{1};
    pack[9990] = 4;
    for (int64_t slot : {0, -1, 512}) {
        for (auto kernel : {hapb_compact_policy_logits_kernel_v1,
                            hapb_hot_prefix_policy_logits_kernel_v1,
                            hapb_resident_policy_logits_oracle_kernel_v1}) {
            std::fill_n(logits, 7, 0.f);
            kernel(pack, obs, &slot, drive, scale, scale, scale, logits,
                   1, 1, 83, 64, 7, 4, 0, 0, 0, 0, 0);
            if (slot == 0) assert(logits[6] == 5.f);
            else for (float value : logits) assert(std::isnan(value));
        }
    }
    int64_t slot = 0;
    for (int64_t content : {0, -1, 256}) {
        std::fill_n(logits, 7, 0.f);
        hapb_content_alias_policy_logits_kernel_v1(pack, obs, &slot, &content,
            drive, scale, scale, scale, logits, 1, 2, 83, 64, 7, 4, 0, 0, 0, 0, 0);
        if (content == 0) assert(logits[6] == 5.f);
        else for (float value : logits) assert(std::isnan(value));
    }
    int64_t active = 2, misses = 2, rows[2]{0, 1}, counters[8]{};
    int32_t slots[2]{0, 511};
    float scores[14]{};
    auto accepted = [&] {
        std::fill_n(counters, 8, 0);
        hapb_settle_prepared_policy_rows_kernel_v1(
            slots, nullptr, nullptr, nullptr, nullptr, nullptr, scores, nullptr,
            rows, &active, &misses, nullptr, nullptr, counters, 512, 2, 0, 0, 0, 0, 0
        );
        if (counters[0] == 1) return true;
        for (auto value : counters) assert(value == -1);
        return false;
    };
    assert(accepted());
    slots[1] = 512; assert(!accepted());
    slots[1] = 0; assert(!accepted());
    slots[1] = 1;
    rows[1] = -1; assert(!accepted());
    rows[1] = 2; assert(!accepted());
    rows[1] = 0; assert(!accepted());
    rows[1] = 1;
    scores[13] = NAN; assert(!accepted());
    scores[13] = 0.f;
    misses = 3; assert(!accepted());
    misses = 0; assert(accepted());
    active = -1; assert(!accepted());
}
"""
    source = tmp_path / "policy.cpp"
    source.write_text(driver)
    executable = tmp_path / "policy"
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(executable)], check=True)
    subprocess.run([str(executable)], check=True)


def test_outer_context_and_settlement_checks_precede_publication() -> None:
    binding = (PERF / "cuda_architecture_b_flattened_wdl_controller_v2_binding.cpp").read_text()
    assert binding.count("eed_controller::validated_resident_context_v1(") == 4
    assert binding.count("    require_independent_eed_state_v1(") == 4
    assert "eiel::cuda_architecture_b::tensor_views_v1::require_disjoint(outputs" in binding
    context = (PERF / "cuda_architecture_b_hapb_policy_context_v1.cpp").read_text()
    assert context.index("ordered_seen[slot] = true") < context.index("dense_logits =")
    assert context.index("boundary.status.masked_fill_") < context.index("target_actions.index_copy_")
    assert ".mul_(settled)" in context
