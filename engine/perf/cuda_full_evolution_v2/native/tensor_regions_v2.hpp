#pragma once

// Byte buffers are contiguous, but a slice can still be misaligned or alias a
// differently typed view. Check the actual data ranges, including storage offsets.
#include <cstdint>
#include <initializer_list>
#include <torch/extension.h>

namespace eiel_tensor_regions_v2 {

inline void require_alignment(const torch::Tensor& tensor, std::size_t alignment) {
    TORCH_CHECK(reinterpret_cast<std::uintptr_t>(tensor.data_ptr()) % alignment == 0,
                "misaligned native tensor data");
}

inline void require_disjoint(std::initializer_list<const torch::Tensor*> tensors) {
    for (auto first = tensors.begin(); first != tensors.end(); ++first) {
        if (!*first || !(*first)->numel()) continue;
        const auto start = reinterpret_cast<std::uintptr_t>((*first)->data_ptr());
        for (auto other = tensors.begin(); other != first; ++other) {
            if (!*other || !(*other)->numel()) continue;
            const auto prior = reinterpret_cast<std::uintptr_t>((*other)->data_ptr());
            const bool separate = prior <= start
                ? start - prior >= (*other)->nbytes()
                : prior - start >= (*first)->nbytes();
            TORCH_CHECK(separate, "native tensor byte ranges overlap");
        }
    }
}

}  // namespace eiel_tensor_regions_v2
