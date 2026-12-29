#include "../experience/cuda/protocol.hpp"
#include <algorithm>
#include <cstring>
#define EIEL_W32_DUET
#include "serial_host_v1.hpp"

using duet::Overlay;
static_assert(row_bytes == kStateBytes);

extern "C" int founders(std::uint8_t* row, Overlay* s) {
    const auto cfg = s->config;
    if (!duet::validate_config(cfg)) return 1;
    std::memset(s, 0, sizeof(Overlay));
    s->config = cfg;
    make_row(Case{cfg.origin}, row);
    for (int j = 0; j < kInitialPopulation; ++j) {
        duet::init_founder_overlay(*s, j);
    }
    for (int j = kInitialPopulation; j < kCapacity; ++j) {
        s->last[j].tick = -1;
    }
    return 0;
}

extern "C" int serial(std::uint8_t* row, Overlay* s, int steps) {
    if (!duet::validate_config(s->config)) return 99;
    constexpr auto mask = kFullCapabilityMask | kBalancedTransfer | kSymmetricJungle;
    alignas(64) std::uint8_t scratch[kReferenceScratchBytes]{};
    LifecycleEventRow events[kEventRowsPerTick]{};
    std::int32_t count = 0;
    auto* h = field<std::uint64_t>(row, kHeaderOffset);
    auto* waste = field<std::uint16_t>(row, kWasteOffset);
    std::int64_t ctrl[22];
    duet::build_science_controls(s->config, h, ctrl);
    for (int t = 0; t < steps && h[kActiveCount]; ++t) {
        if (h[kNextAbsoluteTick] >= s->config.horizon_ticks) return 98;
        std::uint16_t diffused[kSites];
        for (int i = 0; i < kSites; ++i) diffused[i] = duet::transport(waste, i);
        std::copy_n(diffused, kSites, waste);
        advance_reference_kernel(
            row, row_bytes, scratch, sizeof(scratch), events,
            kEventRowsPerTick, &count, 1, mask, 60, nullptr, s->spoiled,
            nullptr, nullptr, nullptr, s, ctrl
        );
        if (h[kStatus]) return int(h[kStatus]);
    }
    return 0;
}

extern "C" int preview_schedule(
    const duet::Config* cfg, int ticks,
    std::int32_t* polarity_out, std::uint8_t* blank_out,
    std::uint8_t* switched_out, std::int32_t* cue_out
) {
    if (!cfg || ticks < 0 || !duet::validate_config(*cfg)) return 1;
    duet::Overlay tmp{};
    tmp.config = *cfg;
    const std::uint32_t rank0 =
        counter_rng32(make_uint2(cfg->field_seed, 1u), 0xd4000001u, 0u, 0u, 0u) & 1023u;
    for (int t = 0; t < ticks; ++t) {
        duet::schedule_advance(tmp, static_cast<std::uint64_t>(t));
        const unsigned eff_rank = cfg->uncertainty_mode == duet::unc_temporal
            ? (counter_rng32(make_uint2(cfg->field_seed, 1u), 0x71d115u, 0u,
                             static_cast<unsigned>(t / cfg->block_ticks), 0u) & 1023u)
            : rank0;
        const int true_marker = eff_rank < 512u ? -1 : 1;
        const bool rel_hit = duet::prob_hit(
            counter_rng32(make_uint2(cfg->field_seed, 2u), 0x51a20001u, 0u,
                          static_cast<unsigned>(t), 0u),
            cfg->cue_rel_u32
        );
        const int obs_marker = rel_hit ? true_marker : -true_marker;
        polarity_out[t] = tmp.sched.polarity;
        blank_out[t] = static_cast<std::uint8_t>(tmp.sched.blank_now);
        switched_out[t] = static_cast<std::uint8_t>(tmp.sched.switched_now);
        cue_out[t] = tmp.sched.blank_now ? 0 : obs_marker;
    }
    return 0;
}

extern "C" std::uint64_t abi_overlay_bytes() { return sizeof(Overlay); }
extern "C" std::uint64_t abi_config_bytes() { return sizeof(duet::Config); }
