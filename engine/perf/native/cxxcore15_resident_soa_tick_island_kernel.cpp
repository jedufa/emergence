#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include "cxxcore4_cost_layout_backend_kernel.cpp"

static inline void cxxcore15_write_summary(
    const std::int32_t* agent_ids,
    const std::int64_t n,
    const std::int64_t height,
    const std::int64_t width,
    const std::vector<float>& energy,
    const std::vector<std::uint8_t>& died,
    const std::vector<std::int32_t>& pos_y,
    const std::vector<std::int32_t>& pos_x,
    const std::vector<std::int8_t>& grid,
    const std::vector<float>& cost_total,
    double* out
) {
    double energy_sum = 0.0;
    double energy_min = n > 0 ? std::numeric_limits<double>::infinity() : 0.0;
    double energy_max = n > 0 ? -std::numeric_limits<double>::infinity() : 0.0;
    double died_count = 0.0;
    double pos_checksum = 0.0;
    double grid_sum = 0.0;
    double cost_sum = 0.0;
    for (std::int64_t i = 0; i < n; ++i) {
        const std::int32_t aid = agent_ids[i];
        const double e = static_cast<double>(energy[static_cast<std::size_t>(i)]);
        energy_sum += e;
        if (e < energy_min) {
            energy_min = e;
        }
        if (e > energy_max) {
            energy_max = e;
        }
        died_count += died[static_cast<std::size_t>(i)] ? 1.0 : 0.0;
        pos_checksum += static_cast<double>(pos_y[static_cast<std::size_t>(aid)]) * 1009.0
            + static_cast<double>(pos_x[static_cast<std::size_t>(aid)]) * 917.0;
        cost_sum += static_cast<double>(cost_total[static_cast<std::size_t>(i)]);
    }
    const std::int64_t cells = height * width;
    for (std::int64_t i = 0; i < cells; ++i) {
        grid_sum += static_cast<double>(grid[static_cast<std::size_t>(i)]);
    }
    out[0] = energy_sum;
    out[1] = energy_min;
    out[2] = energy_max;
    out[3] = died_count;
    out[4] = pos_checksum;
    out[5] = grid_sum;
    out[6] = cost_sum;
}

extern "C" int cxxcore15_resident_run(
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
    const double* cost_layout_rows,
    const std::int64_t cost_layout_cols,
    const std::int32_t charge_channels,
    const std::int32_t charge_radius,
    const std::int32_t ledger_enabled,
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
    const std::int64_t sparse_interval,
    const std::int32_t export_final,
    float* out_energy,
    float* out_health,
    float* out_injury,
    float* out_scar,
    std::uint8_t* out_died,
    std::int32_t* out_pos_y,
    std::int32_t* out_pos_x,
    std::int8_t* out_grid,
    std::int32_t* out_agent_grid,
    float* out_cost_total_by_agent,
    float* out_food_gained,
    std::uint8_t* out_moved,
    std::uint8_t* out_views_dirty,
    double* out_final_summary,
    std::int32_t* out_sparse_ticks,
    double* out_sparse_summaries,
    std::int64_t* out_sparse_count
) {
    if (
        !cxxcore::valid_extent(n, ticks, height, width, pos_len)
        || cost_layout_cols != 8 || cost_layout_rows == nullptr
    ) {
        return 1;
    }
    if (!agent_ids || !initial_energy || !initial_health || !initial_injury || !initial_scar
        || !initial_pos_y_by_id || !initial_pos_x_by_id || !initial_agent_grid || !initial_grid
        || !move_cost_mults || !juvenile_harvest_mults || (n > 0 && ticks > 0 && !actions_by_tick)) {
        return 1;
    }
    if (export_final && (!out_energy || !out_health || !out_injury || !out_scar
        || !out_died || !out_pos_y || !out_pos_x || !out_grid || !out_cost_total_by_agent
        || !out_agent_grid || !out_food_gained || !out_moved)) {
        return 1;
    }
    if (sparse_interval > 0 && ticks > INT32_MAX) return 1;
    const std::int64_t cells = height * width;
    std::vector<float> energy(initial_energy, initial_energy + n);
    std::vector<float> health(initial_health, initial_health + n);
    std::vector<float> injury(initial_injury, initial_injury + n);
    std::vector<float> scar(initial_scar, initial_scar + n);
    std::vector<float> cost_total(static_cast<std::size_t>(n), 0.0f);
    std::vector<float> layout_scalar(static_cast<std::size_t>(n), 0.0f);
    std::vector<float> food_total(static_cast<std::size_t>(n), 0.0f);
    std::vector<std::uint8_t> moved(static_cast<std::size_t>(n), 0);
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
    for (std::int64_t i = 0; i < n; ++i) {
        layout_scalar[static_cast<std::size_t>(i)] = layout_scalar_f32(
            cost_layout_rows,
            i,
            cost_layout_cols,
            charge_channels,
            charge_radius,
            ledger_enabled
        );
    }

    std::int64_t sparse_count = 0;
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
                        moved[static_cast<std::size_t>(src)] = 1;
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
            const float extra_cost = layout_scalar[static_cast<std::size_t>(i)];
            cost_total[static_cast<std::size_t>(i)] += extra_cost;
            food_total[static_cast<std::size_t>(i)] += food_gained[static_cast<std::size_t>(i)];
            float post = energy[static_cast<std::size_t>(i)] - costs[static_cast<std::size_t>(i)] + food_gained[static_cast<std::size_t>(i)] - extra_cost;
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
        if (sparse_interval > 0 && ((tick + 1) % sparse_interval == 0 || (tick + 1) == ticks)) {
            if (out_sparse_ticks != nullptr) {
                out_sparse_ticks[sparse_count] = static_cast<std::int32_t>(tick + 1);
            }
            if (out_sparse_summaries != nullptr) {
                cxxcore15_write_summary(
                    agent_ids,
                    n,
                    height,
                    width,
                    energy,
                    died,
                    pos_y,
                    pos_x,
                    grid,
                    cost_total,
                    out_sparse_summaries + (sparse_count * 7)
                );
            }
            ++sparse_count;
        }
    }

    if (out_sparse_count != nullptr) {
        *out_sparse_count = sparse_count;
    }
    if (out_final_summary != nullptr) {
        cxxcore15_write_summary(
            agent_ids,
            n,
            height,
            width,
            energy,
            died,
            pos_y,
            pos_x,
            grid,
            cost_total,
            out_final_summary
        );
    }
    if (export_final != 0) {
        std::uint8_t views_dirty = 0;
        for (std::int64_t i = 0; i < n; ++i) {
            const std::int32_t aid = agent_ids[i];
            out_energy[i] = energy[static_cast<std::size_t>(i)];
            out_health[i] = health[static_cast<std::size_t>(i)];
            out_injury[i] = injury[static_cast<std::size_t>(i)];
            out_scar[i] = scar[static_cast<std::size_t>(i)];
            out_died[i] = died[static_cast<std::size_t>(i)];
            out_pos_y[i] = pos_y[static_cast<std::size_t>(aid)];
            out_pos_x[i] = pos_x[static_cast<std::size_t>(aid)];
            out_cost_total_by_agent[i] = cost_total[static_cast<std::size_t>(i)];
            out_food_gained[i] = food_total[static_cast<std::size_t>(i)];
            out_moved[i] = moved[static_cast<std::size_t>(i)];
            if (died[i] || moved[static_cast<std::size_t>(i)] || food_total[static_cast<std::size_t>(i)] > 0.0f) {
                views_dirty = 1;
            }
        }
        if (out_views_dirty != nullptr) {
            *out_views_dirty = views_dirty;
        }
        for (std::int64_t i = 0; i < cells; ++i) {
            out_grid[i] = grid[static_cast<std::size_t>(i)];
            out_agent_grid[i] = occ[static_cast<std::size_t>(i)];
        }
    }
    return 0;
}
