#pragma once

// Host checks for standalone device entry points shared by TensorWorld and HAPB.
// These must not copy a device scalar to the host or synchronize graph capture.
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cstdint>
#include <limits>

namespace tw_rngv2::launch {

constexpr int threads = 128;

inline std::int64_t batch(const torch::Tensor& first, const int rank) {
    TORCH_CHECK(first.defined() && first.is_cuda(), "RNGV2 requires a CUDA tensor");
    TORCH_CHECK(first.dim() == rank, "RNGV2 unexpected input rank");
    const auto count = first.size(0);
    TORCH_CHECK(
        count <= static_cast<std::int64_t>(std::numeric_limits<int>::max()) * threads,
        "RNGV2 launch exceeds CUDA grid.x"
    );
    return count;
}

inline int blocks(const std::int64_t count) {
    return count == 0 ? 0 : static_cast<int>(1 + (count - 1) / threads);
}

inline void check(
    const torch::Tensor& tensor,
    const char* name,
    const torch::Device& device,
    const torch::ScalarType dtype,
    const std::int64_t count,
    const std::int64_t width = 0
) {
    TORCH_CHECK(tensor.defined() && tensor.is_cuda() && tensor.device() == device,
                name, " must be on the same CUDA device");
    TORCH_CHECK(tensor.scalar_type() == dtype, name, " has invalid dtype");
    TORCH_CHECK(tensor.layout() == torch::kStrided && tensor.is_contiguous(),
                name, " must have contiguous storage");
    TORCH_CHECK(
        tensor.dim() == (width ? 2 : 1) && tensor.size(0) == count &&
            (!width || tensor.size(1) == width),
        name, " has invalid shape"
    );
}

}  // namespace tw_rngv2::launch
