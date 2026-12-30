#pragma once

#include <cstdint>
#include <vector>

#include <torch/types.h>

namespace eiel::cuda_architecture_b::tensor_views_v1 {

// Direct kernels can mutate without Torch's overlap checks. Compare complete
// byte ranges, including the offset of each contiguous view. For strided
// read-only inputs conservatively protect their whole backing allocation.
inline void require_disjoint(
    const std::vector<torch::Tensor>& destinations, std::vector<torch::Tensor> sources
) {
    for (const auto& dst : destinations) {
        if (!dst.defined() || dst.numel() == 0) continue;
        TORCH_CHECK(dst.is_contiguous() && !dst.requires_grad(),
            "Native mutable tensor must be contiguous and independent of autograd");
        const auto start = reinterpret_cast<std::uintptr_t>(dst.data_ptr());
        for (const auto& src : sources) {
            if (!src.defined() || src.numel() == 0 || src.device() != dst.device()) continue;
            const auto prior = reinterpret_cast<std::uintptr_t>(
                src.is_contiguous() ? src.data_ptr() : src.storage().data()
            );
            const auto bytes = src.is_contiguous() ? src.nbytes() : src.storage().nbytes();
            TORCH_CHECK((start <= prior ? prior - start >= dst.nbytes() : start - prior >= bytes),
                "Native mutable tensor views must not alias");
        }
        sources.push_back(dst);
    }
}

}  // namespace eiel::cuda_architecture_b::tensor_views_v1
