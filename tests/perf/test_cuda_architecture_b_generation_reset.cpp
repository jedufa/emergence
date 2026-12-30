#include "cuda_architecture_b_generation_reset.cuh"
#include "cuda_architecture_b_persistent_generation.hpp"
#include <cassert>

int main() {
    using namespace eiel::cuda_architecture_b::persistent_active_mechanics;
    using namespace eiel::cuda_architecture_b::persistent_generation;
    assert(starts_generation(0, 0));
    assert(!starts_generation(1, 0));
    assert(!starts_generation(0, 1));
    assert(!starts_generation(INT64_MAX, 1));

    bool live[] = {false, true};
    int32_t switches[] = {9, 9}, oscillations[] = {8, 8};
    int32_t harms[] = {1, 1}, errors[] = {2, 2};
    float volatility[] = {10, 10}, jitter[] = {11, 11}, delta[] = {12, 12};
    float energy[] = {13, 13}, health[] = {14, 14}, injury[] = {15, 15};
    float prediction[] = {16, 16}, episode[] = {17, 17};
    FlatFullTickState state{};
    state.drive_volatility = volatility;
    state.drive_jitter = jitter;
    state.prev_drive_delta = delta;
    state.last_energy_delta = energy;
    state.last_health_delta = health;
    state.last_injury_delta = injury;
    state.selfharm_events = harms;
    state.episode0_drive_jitter_sum = episode;
    FlatOrdinaryBirthState birth{};
    birth.pred_err_sum = prediction;
    birth.pred_err_count = errors;
    for (int i = 0; i < 2; ++i) {
        reset_generation_statistics(i, live, switches, oscillations, state, birth);
        assert(delta[i] == 12 && episode[i] == 17);
    }
    assert(switches[0] == 9 && oscillations[0] == 8 && harms[0] == 1 && errors[0] == 2);
    assert(volatility[0] == 10 && jitter[0] == 11 && energy[0] == 13);
    assert(health[0] == 14 && injury[0] == 15 && prediction[0] == 16);
    assert(switches[1] == 0 && oscillations[1] == 0 && harms[1] == 0 && errors[1] == 0);
    assert(volatility[1] == 0 && jitter[1] == 0 && energy[1] == 0);
    assert(health[1] == 0 && injury[1] == 0 && prediction[1] == 0);
    birth = {};
    reset_generation_statistics(1, live, switches, oscillations, state, birth);
}
