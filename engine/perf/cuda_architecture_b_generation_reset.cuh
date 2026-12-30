#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace eiel::cuda_architecture_b::persistent_active_mechanics {

// A continuation may start a new launch in the middle of a generation.
// Keep the previous drive delta and episode-level accumulators across starts.
__host__ __device__ inline bool starts_generation(int64_t start_tick, int64_t tick) {
    return start_tick == 0 && tick == 0;
}

template <class TickState, class BirthState>
__host__ __device__ inline void reset_generation_statistics(
    int64_t slot, const bool* alive, int32_t* switches, int32_t* oscillations,
    const TickState& state, const BirthState& birth
) {
    if (!alive[slot]) {
        return;
    }
    switches[slot] = 0;
    oscillations[slot] = 0;
    state.drive_volatility[slot] = 0.0f;
    state.drive_jitter[slot] = 0.0f;
    state.last_energy_delta[slot] = 0.0f;
    state.last_health_delta[slot] = 0.0f;
    state.last_injury_delta[slot] = 0.0f;
    state.selfharm_events[slot] = 0;
    if (birth.pred_err_sum != nullptr && birth.pred_err_count != nullptr) {
        birth.pred_err_sum[slot] = 0.0f;
        birth.pred_err_count[slot] = 0;
    }
}

}  // namespace eiel::cuda_architecture_b::persistent_active_mechanics
