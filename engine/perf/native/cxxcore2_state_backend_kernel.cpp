#include "cxxcore_liveness.hpp"
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

extern "C" int cxxcore2_backend_run_no_rng(
    const std::int32_t* agent_ids,
    const float* initial_energy,
    const float* initial_health,
    const float* initial_injury,
    const float* initial_scar,
    const std::int32_t* initial_pos_y_by_id,
    const std::int32_t* initial_pos_x_by_id,
    const std::int64_t pos_len,
    const std::int32_t* initial_agent_grid,
    const std::int8_t* initial_grid,
    const float* move_cost_mults,
    const float* juvenile_harvest_mults,
    const std::int32_t* actions_by_tick,
    const std::int64_t ticks,
    const std::int64_t n,
    const std::int64_t height,
    const std::int64_t width,
    const float move_cost,
    const float gather_cost,
    const float rest_cost,
    const float attack_cost,
    const float action_cost_mult,
    const float rest_cost_mult,
    const float food_energy,
    const float max_energy,
    const std::int64_t checkpoint_interval,
    const std::int32_t export_final,
    float* out_energy,
    float* out_health,
    float* out_injury,
    float* out_scar,
    std::uint8_t* out_died,
    std::int32_t* out_pos_y,
    std::int32_t* out_pos_x,
    std::int8_t* out_grid,
    float* checkpoint_energy,
    std::int32_t* checkpoint_pos_y,
    std::int32_t* checkpoint_pos_x,
    std::uint8_t* checkpoint_died,
    std::int64_t* out_checkpoint_count,
    double* out_checksum
) {
    if (!cxxcore::valid_extent(n, ticks, height, width, pos_len)) {
        return 1;
    }
    if (!agent_ids || !initial_energy || !initial_health || !initial_injury || !initial_scar
        || !initial_pos_y_by_id || !initial_pos_x_by_id || !initial_agent_grid || !initial_grid
        || !move_cost_mults || !juvenile_harvest_mults || (n > 0 && ticks > 0 && !actions_by_tick)) {
        return 1;
    }
    if (export_final && (!out_energy || !out_health || !out_injury || !out_scar
        || !out_died || !out_pos_y || !out_pos_x || !out_grid)) {
        return 1;
    }
    if (checkpoint_interval > 0 && ticks > 0 && n > 0
        && (!checkpoint_energy || !checkpoint_pos_y || !checkpoint_pos_x || !checkpoint_died)) {
        return 1;
    }
    const std::int64_t cells = height * width;
    std::vector<float> energy(initial_energy, initial_energy + n);
    std::vector<float> health(initial_health, initial_health + n);
    std::vector<float> injury(initial_injury, initial_injury + n);
    std::vector<float> scar(initial_scar, initial_scar + n);
    std::vector<std::uint8_t> died(static_cast<std::size_t>(n), 0);
    std::vector<std::int32_t> pos_y(initial_pos_y_by_id, initial_pos_y_by_id + pos_len);
    std::vector<std::int32_t> pos_x(initial_pos_x_by_id, initial_pos_x_by_id + pos_len);
    std::vector<std::int32_t> occ(initial_agent_grid, initial_agent_grid + cells);
    std::vector<std::int8_t> grid(initial_grid, initial_grid + cells);
    std::vector<std::int64_t> order(static_cast<std::size_t>(n));
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](std::int64_t a, std::int64_t b) {
        return agent_ids[a] < agent_ids[b];
    });
    if (!cxxcore::initialize_rows(
            agent_ids, initial_energy, initial_health, height, width, pos_len,
            pos_y, pos_x, order, occ, died)) {
        return 2;
    }

    std::int64_t ck = 0;
    for (std::int64_t tick = 0; tick < ticks; ++tick) {
        std::vector<float> costs(static_cast<std::size_t>(n), 0.0f);
        std::vector<float> food_gained(static_cast<std::size_t>(n), 0.0f);
        const std::int64_t tick_offset = tick * n;

        for (std::int64_t oi = 0; oi < n; ++oi) {
            const std::int64_t src = order[static_cast<std::size_t>(oi)];
            if (died[src]) continue;
            const std::int32_t action = actions_by_tick[tick_offset + src];
            float cost = move_cost * move_cost_mults[src];
            if (action == 4) {
                cost = gather_cost;
            } else if (action == 5) {
                cost = rest_cost;
            } else if (action == 6) {
                cost = attack_cost;
            }
            if (action_cost_mult != 1.0f) {
                cost *= action_cost_mult;
            }
            if (rest_cost_mult != 1.0f && action == 5) {
                cost *= rest_cost_mult;
            }
            costs[static_cast<std::size_t>(src)] = cost;
        }

        for (std::int64_t oi = 0; oi < n; ++oi) {
            const std::int64_t src = order[static_cast<std::size_t>(oi)];
            if (died[src]) continue;
            const std::int32_t action = actions_by_tick[tick_offset + src];
            const std::int32_t aid = agent_ids[src];
            const std::int32_t y = pos_y[static_cast<std::size_t>(aid)];
            const std::int32_t x = pos_x[static_cast<std::size_t>(aid)];
            if (action >= 0 && action <= 3) {
                std::int32_t ny = y;
                std::int32_t nx = x;
                if (action == 0) {
                    ny -= 1;
                } else if (action == 1) {
                    ny += 1;
                } else if (action == 2) {
                    nx += 1;
                } else {
                    nx -= 1;
                }
                if (ny >= 0 && ny < height && nx >= 0 && nx < width) {
                    const std::int64_t old_idx = static_cast<std::int64_t>(y) * width + x;
                    const std::int64_t new_idx = static_cast<std::int64_t>(ny) * width + nx;
                    if (occ[static_cast<std::size_t>(new_idx)] == -1) {
                        if (occ[static_cast<std::size_t>(old_idx)] == aid) {
                            occ[static_cast<std::size_t>(old_idx)] = -1;
                        }
                        occ[static_cast<std::size_t>(new_idx)] = aid;
                        pos_y[static_cast<std::size_t>(aid)] = ny;
                        pos_x[static_cast<std::size_t>(aid)] = nx;
                    }
                }
            } else if (action == 4) {
                const std::int64_t idx = static_cast<std::int64_t>(y) * width + x;
                if (grid[static_cast<std::size_t>(idx)] == 1) {
                    grid[static_cast<std::size_t>(idx)] = 0;
                    food_gained[static_cast<std::size_t>(src)] = food_energy * juvenile_harvest_mults[src];
                }
            }
        }

        for (std::int64_t i = 0; i < n; ++i) {
            if (died[i]) continue;
            float post = energy[static_cast<std::size_t>(i)] - costs[static_cast<std::size_t>(i)] + food_gained[static_cast<std::size_t>(i)];
            if (post > max_energy) {
                post = max_energy;
            }
            if (post < 0.0f) {
                post = 0.0f;
            }
            energy[static_cast<std::size_t>(i)] = post;
            if (post <= 0.0f || health[i] <= 0.0f) {
                died[i] = 1;
                const auto aid = agent_ids[i];
                cxxcore::retire(aid, pos_y[aid], pos_x[aid], width, occ);
            }
        }

        if (checkpoint_interval > 0 && (((tick + 1) % checkpoint_interval) == 0 || (tick + 1) == ticks)) {
            const std::int64_t base = ck * n;
            for (std::int64_t i = 0; i < n; ++i) {
                const std::int32_t aid = agent_ids[i];
                checkpoint_energy[base + i] = energy[static_cast<std::size_t>(i)];
                checkpoint_pos_y[base + i] = pos_y[static_cast<std::size_t>(aid)];
                checkpoint_pos_x[base + i] = pos_x[static_cast<std::size_t>(aid)];
                checkpoint_died[base + i] = died[static_cast<std::size_t>(i)];
            }
            ck += 1;
        }
    }

    double checksum = 0.0;
    for (std::int64_t i = 0; i < n; ++i) {
        const std::int32_t aid = agent_ids[i];
        checksum += static_cast<double>(energy[static_cast<std::size_t>(i)]);
        checksum += static_cast<double>(pos_y[static_cast<std::size_t>(aid)]) * 0.001;
        checksum += static_cast<double>(pos_x[static_cast<std::size_t>(aid)]) * 0.000001;
    }
    if (out_checksum != nullptr) {
        *out_checksum = checksum;
    }
    if (out_checkpoint_count != nullptr) {
        *out_checkpoint_count = ck;
    }
    if (export_final != 0) {
        for (std::int64_t i = 0; i < n; ++i) {
            const std::int32_t aid = agent_ids[i];
            out_energy[i] = energy[static_cast<std::size_t>(i)];
            out_health[i] = health[static_cast<std::size_t>(i)];
            out_injury[i] = injury[static_cast<std::size_t>(i)];
            out_scar[i] = scar[static_cast<std::size_t>(i)];
            out_died[i] = died[static_cast<std::size_t>(i)];
            out_pos_y[i] = pos_y[static_cast<std::size_t>(aid)];
            out_pos_x[i] = pos_x[static_cast<std::size_t>(aid)];
        }
        for (std::int64_t i = 0; i < cells; ++i) {
            out_grid[i] = grid[static_cast<std::size_t>(i)];
        }
    }
    return 0;
}
