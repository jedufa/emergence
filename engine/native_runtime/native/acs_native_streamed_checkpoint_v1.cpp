#include "acs_native_streamed_checkpoint_v1.hpp"

#include <array>
#include <algorithm>
#include <cstring>
#include <limits>

namespace eiel::native::acs_native_streamed_checkpoint_v1 {

namespace {

// Same bound as the container writer. Reject invalid requests before allocating
// either slab, including requests made directly through the Python binding.
constexpr std::int64_t kMaxChunkBytes = 256LL * 1024 * 1024;

void check_chunk_size(const std::int64_t bytes) {
    TORCH_CHECK(
        bytes > 0 && bytes <= kMaxChunkBytes,
        "native checkpoint chunk_bytes must be in [1, 268435456]"
    );
}

torch::Tensor source_bytes(const torch::Tensor& source) {
    TORCH_CHECK(
        source.device().is_cpu() || source.device().is_cuda(),
        "native checkpoint requires CPU or CUDA source storage"
    );
    TORCH_CHECK(
        source.numel() <= std::numeric_limits<std::int64_t>::max() / source.element_size(),
        "native checkpoint tensor byte extent overflow"
    );
    // Reinterpret storage after flattening, including scalar and bfloat16 fields.
    return source.reshape({-1}).view(torch::kUInt8);
}

void write_chunk(
    const pybind11::object& sink,
    const pybind11::bytes& raw,
    const std::int64_t length
) {
    auto written = sink.attr("write")(raw);
    TORCH_CHECK(
        PyLong_CheckExact(written.ptr()) && written.cast<std::int64_t>() == length,
        "native checkpoint sink short write"
    );
}

// Entry and exit run under the Python GIL. The sink and CUDA waits can release
// it, so a second call must not borrow the slabs until this scope has exited.
struct CaptureScope {
    explicit CaptureScope(bool& active) : active_(active) {
        TORCH_CHECK(!active_, "native checkpoint slab pool is busy");
        active_ = true;
    }
    ~CaptureScope() { active_ = false; }
    bool& active_;
};

}  // namespace

std::uint64_t copy_tensor_chunks(
    torch::Tensor tensor,
    pybind11::object sink,
    const std::int64_t chunk_bytes
) {
    check_chunk_size(chunk_bytes);
    TORCH_CHECK(tensor.defined(), "native checkpoint tensor must be defined");
    TORCH_CHECK(
        sink && pybind11::hasattr(sink, "write"),
        "native checkpoint sink must expose write"
    );

    auto source = tensor.detach();
    if (!source.is_contiguous()) {
        source = source.contiguous();
    }
    auto bytes = source_bytes(source);
    const auto total_bytes = bytes.numel();
    if (total_bytes == 0) {
        return 0;
    }

    const auto slab_options = torch::TensorOptions()
        .dtype(torch::kUInt8)
        .device(torch::kCPU)
        .pinned_memory(source.device().is_cuda());
    std::array<torch::Tensor, 2> slabs{
        torch::empty({chunk_bytes}, slab_options),
        torch::empty({chunk_bytes}, slab_options),
    };
    std::uint64_t chunk_count = 0;
    for (std::int64_t offset = 0; offset < total_bytes;) {
        const auto length = std::min<std::int64_t>(chunk_bytes, total_bytes - offset);
        auto slab = slabs[chunk_count % slabs.size()];
        auto source_slice = bytes.slice(0, offset, offset + length);
        if (source.device().is_cuda()) {
            slab.slice(0, 0, length).copy_(source_slice, false);
        } else {
            std::memcpy(
                slab.data_ptr<std::uint8_t>(),
                source_slice.data_ptr<std::uint8_t>(),
                static_cast<std::size_t>(length)
            );
        }
        auto raw = pybind11::bytes(
            reinterpret_cast<const char*>(slab.data_ptr<std::uint8_t>()),
            static_cast<pybind11::ssize_t>(length)
        );
        write_chunk(sink, raw, length);
        offset += length;
        ++chunk_count;
    }
    return chunk_count;
}

SlabPool::SlabPool(const std::int64_t chunk_bytes, const bool pinned)
    : chunk_bytes_(chunk_bytes), pinned_(pinned) {
    check_chunk_size(chunk_bytes);
    auto options = torch::TensorOptions()
        .dtype(torch::kUInt8)
        .device(torch::kCPU);
    if (pinned) {
        options = options.pinned_memory(true);
    }
    slabs_[0] = torch::empty({chunk_bytes}, options);
    slabs_[1] = torch::empty({chunk_bytes}, options);
    if (pinned) {
        TORCH_CHECK(
            slabs_[0].is_pinned() && slabs_[1].is_pinned(),
            "native checkpoint capture requires two pinned slabs"
        );
    }
}

std::uint64_t SlabPool::copy_tensor_chunks(
    torch::Tensor tensor,
    pybind11::object sink
) {
    CaptureScope scope(active_);
    TORCH_CHECK(!poisoned_, "native checkpoint CUDA slab pool failed to drain");
    TORCH_CHECK(tensor.defined(), "native checkpoint tensor must be defined");
    TORCH_CHECK(
        sink && pybind11::hasattr(sink, "write"),
        "native checkpoint sink must expose write"
    );
    auto source = tensor.detach();
    if (!source.is_contiguous()) {
        source = source.contiguous();
    }
    if (source.device().is_cuda() && !pinned_) {
        TORCH_CHECK(
            false,
            "native checkpoint CUDA capture requires pinned slab ownership"
        );
    }
    source_device_ = source.device().str();
    auto bytes = source_bytes(source);
    const auto total_bytes = bytes.numel();
    constexpr auto max_counter = std::numeric_limits<std::int64_t>::max();
    TORCH_CHECK(
        copied_bytes_ <= static_cast<std::uint64_t>(max_counter - total_bytes)
            && field_count_ < static_cast<std::uint64_t>(max_counter),
        "native checkpoint telemetry counter overflow"
    );
    if (total_bytes == 0) {
        ++field_count_;
        return 0;
    }

    ++field_count_;
    if (source.device().is_cuda()) {
        // The extension is intentionally built as ordinary C++ and links no
        // private CUDA runtime ABI.  Torch's public Python CUDA event objects
        // still bind the exact current stream and provide slab-local waits.
        auto torch_cuda = pybind11::module_::import("torch").attr("cuda");
        const auto current_stream = [&]() {
            return torch_cuda.attr("current_stream")(pybind11::arg("device") = source_device_);
        };
        auto stream = current_stream();
        std::array<pybind11::object, 2> ready_events{
            torch_cuda.attr("Event")(),
            torch_cuda.attr("Event")(),
        };
        std::array<bool, 2> pending{false, false};
        std::array<std::int64_t, 2> pending_lengths{0, 0};

        const auto flush_slab = [&](const std::size_t slab_index) {
            if (!pending[slab_index]) {
                return;
            }
            ready_events[slab_index].attr("synchronize")();
            ++cuda_event_wait_count_;
            const auto length = pending_lengths[slab_index];
            auto& slab = slabs_[slab_index];
            auto raw = pybind11::bytes(
                reinterpret_cast<const char*>(slab.data_ptr<std::uint8_t>()),
                static_cast<pybind11::ssize_t>(length)
            );
            write_chunk(sink, raw, length);
            pending[slab_index] = false;
            pending_lengths[slab_index] = 0;
            last_slab_index_ = slab_index;
            ++chunk_count_;
            ++copy_operations_;
            copied_bytes_ += static_cast<std::uint64_t>(length);
        };

        try {
            std::size_t most_recent_slab = 0;
            for (std::int64_t offset = 0; offset < total_bytes;) {
                const auto length = std::min<std::int64_t>(
                    chunk_bytes_,
                    total_bytes - offset
                );
                const auto slab_index = static_cast<std::size_t>(
                    next_slab_ % slabs_.size()
                );
                // The slab's prior file write completed before it can be reused.
                TORCH_CHECK(
                    !pending[slab_index],
                    "native checkpoint attempted to reuse a pending slab"
                );
                // A Python sink may change the thread's current stream. Never
                // record a readiness event on a different stream from the copy.
                TORCH_CHECK(current_stream().equal(stream), "native checkpoint capture stream changed");
                auto source_slice = bytes.slice(0, offset, offset + length);
                slabs_[slab_index]
                    .slice(0, 0, length)
                    .copy_(source_slice, true);
                ready_events[slab_index].attr("record")(stream);
                pending[slab_index] = true;
                pending_lengths[slab_index] = length;
                most_recent_slab = slab_index;
                next_slab_ = (next_slab_ + 1) % slabs_.size();

                // Once the current D2H is queued, the preceding slab can be
                // written while that transfer progresses.  The event wait is
                // slab-local; it never synchronizes the producer/device stream.
                const auto preceding = (slab_index + 1) % slabs_.size();
                flush_slab(preceding);
                offset += length;
            }
            flush_slab(most_recent_slab);
        } catch (...) {
            // A sink failure can leave the other slab in flight. Drain this
            // capture stream before source/slab ownership can unwind.
            // If draining itself fails, disallow further use of these slabs.
            poisoned_ = true;
            stream.attr("synchronize")();
            poisoned_ = false;
            throw;
        }
        ++final_cuda_fence_count_;
    } else {
        for (std::int64_t offset = 0; offset < total_bytes;) {
            const auto length = std::min<std::int64_t>(
                chunk_bytes_,
                total_bytes - offset
            );
            const auto slab_index = static_cast<std::size_t>(
                next_slab_ % slabs_.size()
            );
            auto& slab = slabs_[slab_index];
            auto source_slice = bytes.slice(0, offset, offset + length);
            std::memcpy(
                slab.data_ptr<std::uint8_t>(),
                source_slice.data_ptr<std::uint8_t>(),
                static_cast<std::size_t>(length)
            );
            auto raw = pybind11::bytes(
                reinterpret_cast<const char*>(slab.data_ptr<std::uint8_t>()),
                static_cast<pybind11::ssize_t>(length)
            );
            write_chunk(sink, raw, length);
            offset += length;
            last_slab_index_ = slab_index;
            next_slab_ = (next_slab_ + 1) % slabs_.size();
            ++chunk_count_;
            ++copy_operations_;
            copied_bytes_ += static_cast<std::uint64_t>(length);
        }
    }
    return static_cast<std::uint64_t>(1 + (total_bytes - 1) / chunk_bytes_);
}

pybind11::dict SlabPool::telemetry() const {
    pybind11::dict out;
    out["schema_version"] = "eiel_acs_native_slab_pool_v1";
    out["chunk_bytes"] = chunk_bytes_;
    out["slab_count"] = static_cast<std::int64_t>(slabs_.size());
    out["pinned"] = pinned_;
    out["preallocated"] = true;
    out["chunk_count"] = static_cast<std::int64_t>(chunk_count_);
    out["copy_operations"] = static_cast<std::int64_t>(copy_operations_);
    out["copied_bytes"] = static_cast<std::int64_t>(copied_bytes_);
    out["field_count"] = static_cast<std::int64_t>(field_count_);
    out["last_slab_index"] = static_cast<std::int64_t>(last_slab_index_);
    out["cuda_event_wait_count"] = static_cast<std::int64_t>(cuda_event_wait_count_);
    out["final_cuda_fence_count"] = static_cast<std::int64_t>(final_cuda_fence_count_);
    out["per_chunk_stream_synchronizations"] = static_cast<std::int64_t>(0);
    out["source_device"] = source_device_;
    return out;
}

}  // namespace eiel::native::acs_native_streamed_checkpoint_v1
