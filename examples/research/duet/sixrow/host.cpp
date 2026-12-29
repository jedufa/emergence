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

extern "C" int serial_ex(
    std::uint8_t* row, Overlay* s, int steps, int freeze_mutations
) {
    if (!duet::validate_config(s->config)) return 99;
    constexpr auto base_mask = kFullCapabilityMask | kBalancedTransfer | kSymmetricJungle;
    const auto mask = freeze_mutations ? (base_mask & ~kMutation) : base_mask;
    alignas(64) std::uint8_t scratch[kReferenceScratchBytes]{};
    LifecycleEventRow events[kEventRowsPerTick]{};
    std::int32_t count = 0;
    auto* h = field<std::uint64_t>(row, kHeaderOffset);
    auto* waste = field<std::uint16_t>(row, kWasteOffset);
    std::int64_t ctrl[22];
    duet::build_science_controls(s->config, h, ctrl);
    if (freeze_mutations) {
        ctrl[kScienceCapabilityMask] &= ~static_cast<std::int64_t>(kMutation);
    }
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

extern "C" int serial(std::uint8_t* row, Overlay* s, int steps) {
    return serial_ex(row, s, steps, 0);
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

extern "C" int eval_native_control(
    const std::int8_t* strand_a, int size_a,
    const std::int8_t* strand_b, int size_b,
    int self_connections,
    const int* prefix_h,
    const int* readings, int n_readings,
    int replace_lag, int replacement,
    const int* native_scores_opt,
    std::uint32_t origin,
    int* diag_out,
    int* factual_h_out,
    int* altered_h_out,
    int* factual_adj_out,
    int* altered_adj_out,
    int* factual_scores_out,
    int* altered_scores_out,
    int* actions_out,
    std::int8_t* features_out
) {
    if (size_a < 0 || size_a > mem::capacity || size_b < 0 || size_b > mem::capacity) return 1;
    const int width = size_a > size_b ? size_a : size_b;
    if (width < 1 || n_readings < 0 || (self_connections != 0 && self_connections != 1)) return 2;
    if (!prefix_h || (n_readings > 0 && !readings) || !diag_out || !factual_h_out ||
        !altered_h_out || !factual_adj_out || !altered_adj_out ||
        !factual_scores_out || !altered_scores_out || !actions_out) return 3;

    mem::Genes g;
    g.reset(0);
    g.copy[0].size = static_cast<std::uint8_t>(size_a);
    g.copy[1].size = static_cast<std::uint8_t>(size_b);
    for (int k = 0; k < mem::length(size_a); ++k) g.copy[0].bases[k] = strand_a[k];
    for (int k = 0; k < mem::length(size_b); ++k) g.copy[1].bases[k] = strand_b[k];

    mem::Net net{};
    std::int8_t diag[mem::capacity]{};
    const bool use_self = (self_connections != 0);
    duet::express_net(net, diag, g, use_self);

    int h_fact[mem::capacity]{};
    int h_alt[mem::capacity]{};
    for (int i = 0; i < width; ++i) {
        h_fact[i] = prefix_h[i];
        h_alt[i] = prefix_h[i];
    }
    for (int p = 0; p < n_readings; ++p) {
        const int x_fact = readings[p];
        const int x_alt = (replace_lag > 0 && p == n_readings - replace_lag) ? replacement : x_fact;
        duet::apply_net(net, diag, use_self, h_fact, h_fact, x_fact);
        duet::apply_net(net, diag, use_self, h_alt, h_alt, x_alt);
    }

    int adj_fact[kActions]{};
    int adj_alt[kActions]{};
    net.scores(h_fact, duet::kSixrowGain, adj_fact);
    net.scores(h_alt, duet::kSixrowGain, adj_alt);

    int act_fact = 0;
    int act_alt = 0;
    if (native_scores_opt) {
        for (int a = 0; a < kActions; ++a) {
            factual_scores_out[a] = native_scores_opt[a] + adj_fact[a];
            altered_scores_out[a] = native_scores_opt[a] + adj_alt[a];
            if (factual_scores_out[a] > factual_scores_out[act_fact]) act_fact = a;
            if (altered_scores_out[a] > altered_scores_out[act_alt]) act_alt = a;
        }
        if (features_out) {
            for (int f = 0; f < kFeatures; ++f) features_out[f] = 0;
        }
    } else {
        alignas(64) std::uint8_t row[row_bytes]{};
        make_row(Case{origin >= 1u ? origin : 1u}, row);
        constexpr auto mask = kFullCapabilityMask | kBalancedTransfer | kSymmetricJungle;
        const uint2 key = make_uint2(origin >= 1u ? origin : 1u, 0u);
        std::int8_t feats[kFeatures]{};
        // cue_override = -128 leaves native features[8] (scent/4 - 16) completely unchanged.
        act_fact = controller_action(row, 0, mask, key, 0, adj_fact, -128, feats, factual_scores_out);
        act_alt = controller_action(row, 0, mask, key, 0, adj_alt, -128, nullptr, altered_scores_out);
        if (features_out) {
            for (int f = 0; f < kFeatures; ++f) features_out[f] = feats[f];
        }
    }

    for (int i = 0; i < mem::capacity; ++i) {
        diag_out[i] = static_cast<int>(diag[i]);
        factual_h_out[i] = (i < width) ? h_fact[i] : 0;
        altered_h_out[i] = (i < width) ? h_alt[i] : 0;
    }
    for (int a = 0; a < kActions; ++a) {
        factual_adj_out[a] = adj_fact[a];
        altered_adj_out[a] = adj_alt[a];
    }
    actions_out[0] = act_fact;
    actions_out[1] = act_alt;
    return 0;
}

extern "C" std::uint64_t abi_overlay_bytes() { return sizeof(Overlay); }
extern "C" std::uint64_t abi_config_bytes() { return sizeof(duet::Config); }
