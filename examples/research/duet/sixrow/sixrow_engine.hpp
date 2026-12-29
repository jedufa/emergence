// Included inside the private W32 namespace after native RNG and policy helpers.
// Strictly <= 6 computational rows for all evolving arms; zero 96-byte state tables.
#pragma once
#include "../experience/cuda/genes.hpp"

namespace duet {
enum Arm : unsigned {
    arm_active = 0,
    arm_masked = 1,
    arm_uninformative = 2,
    arm_baseline = 3,
    arm_inactive = 4,      // diagnostic_only=true, inside_evolving_population=false
    arm_adaptive = 5       // diagnostic_only=true, inside_evolving_population=false
};

enum ScheduleMode : unsigned {
    sched_irregular = 0,
    sched_blanks_no_reversal = 1,
    sched_reversals_no_blank = 2,
    sched_steady = 3,
    sched_unseen_irregular = 4
};

enum UncertaintyMode : unsigned {
    unc_spatial = 0,
    unc_temporal = 1,
    unc_mixed = 2
};

enum UninfMode : unsigned {
    uninf_unrelated = 0,
    uninf_omitted = 1
};

struct Config {
    std::uint32_t origin;
    std::uint32_t field_seed;
    std::uint32_t schedule_seed;
    std::uint32_t arm;
    std::uint32_t max_rows;
    std::uint32_t init_rows;
    std::uint32_t cost;
    std::uint32_t sched_mode;
    std::uint32_t switch_thresh_u32;
    std::uint32_t blank_thresh_u32;
    std::uint32_t dwell_lo;
    std::uint32_t dwell_hi;
    std::uint32_t init_polarity_code;
    std::uint32_t bad_rank_count;
    std::uint32_t good_bad_rank_count;
    std::uint32_t cue_rel_u32;
    std::uint32_t uncertainty_mode;
    std::uint32_t block_ticks;
    std::uint32_t uptake_base;
    std::uint32_t movement_cost;
    std::uint32_t carrying_base;
    std::uint32_t carrying_variation;
    std::uint32_t growth_base;
    std::uint32_t growth_variation;
    std::uint32_t mutation_prob_per_1024;
    std::uint32_t resize_prob_per_1024;
    std::uint32_t uninf_mode;
    std::uint32_t wdl_damage;
    std::uint32_t jungle_damage_threshold;
    std::uint32_t eed_loss_shift;
    std::uint32_t horizon_ticks;
};

struct ScheduleState {
    std::int32_t polarity;
    std::uint32_t next_switch_tick;
    std::uint32_t dwell_idx;
    std::uint32_t blank_now;
    std::uint32_t switched_now;
    std::uint32_t initialized;
};

struct Observation {
    std::int32_t tick;
    std::int32_t cue;
    std::int32_t true_feedback;
    std::int32_t obs_feedback;
    std::int32_t action;
    std::int32_t energy_before;
    std::int32_t health_before;
    std::int32_t site;
    std::int8_t features[16];
    std::int32_t logits[7];
    std::int32_t sixrow_offsets[7];
};

struct Overlay {
    Config config;
    ScheduleState sched;
    mem::Genes genes[kCapacity];
    mem::Net net[kCapacity];
    std::uint32_t gen_depth[kCapacity];
    std::uint32_t agent_mutations[kCapacity];
    std::uint32_t agent_paid[kCapacity];
    std::uint32_t births_as_parent[kCapacity];
    std::uint32_t decisions[kCapacity];
    std::uint32_t gathers[kCapacity];
    std::uint32_t good_gathers[kCapacity];
    std::uint32_t bad_gathers[kCapacity];
    std::uint32_t empty_gathers[kCapacity];
    std::uint32_t rests[kCapacity];
    std::uint32_t moves[kCapacity];
    std::uint32_t paid[kCapacity];
    std::uint32_t mutations[kCapacity];
    std::uint32_t point_changes[kCapacity];
    std::uint32_t additions[kCapacity];
    std::uint32_t deletions[kCapacity];
    std::int32_t intake_sum[kCapacity];
    std::uint8_t ref_pol[kCapacity];      // strictly 0 on evolving arms
    std::uint8_t marker_bits[kCapacity];
    std::uint8_t fb_bits[kCapacity];
    std::uint8_t pol_bits[kCapacity];
    Observation last[kCapacity];
    std::uint8_t spoiled[kSites];         // scratch, write-before-read, not checkpointed
};

static_assert(sizeof(Config) == 124);
static_assert(sizeof(ScheduleState) == 24);
static_assert(sizeof(mem::Strand) == 104);
static_assert(sizeof(mem::Genes) == 212);
static_assert(sizeof(mem::Net) == 88);
static_assert(sizeof(Observation) == 104);
static_assert(kActions == 7 && kFeatures == 16 && mem::capacity == 6);
static_assert(
    sizeof(Overlay) ==
        124 + 24 + kCapacity * (212 + 88 + 17 * 4 + 4 + 104) + kSites
);

constexpr int kEvidenceScale = 127;
constexpr int kSixrowGain = 96;
constexpr int kAdaptiveGain = 384;

#ifdef __CUDACC__
#define SIXROW_HD __host__ __device__
#else
#define SIXROW_HD __device__
#endif

__device__ __forceinline__ bool prob_hit(std::uint32_t draw, std::uint32_t thresh) {
    return thresh == 0xffffffffu ? true : (draw < thresh);
}

SIXROW_HD inline void build_science_controls(
    const Config& c, const std::uint64_t* header, std::int64_t* ctrl
) {
    for (int i = 0; i < 22; ++i) ctrl[i] = 0;
    ctrl[kScienceCapabilityMask] =
        static_cast<std::int64_t>(kFullCapabilityMask | kBalancedTransfer | kSymmetricJungle);
    ctrl[kScienceMutationThreshold] = static_cast<std::int64_t>(kMutationThresholdV2);
    ctrl[kScienceMutationStep] = 1;
    ctrl[kScienceResourceCarryingBase] = static_cast<std::int64_t>(c.carrying_base);
    ctrl[kScienceResourceCarryingVariation] = static_cast<std::int64_t>(c.carrying_variation);
    ctrl[kScienceResourceGrowthBase] = static_cast<std::int64_t>(c.growth_base);
    ctrl[kScienceResourceGrowthVariation] = static_cast<std::int64_t>(c.growth_variation);
    ctrl[kScienceResourceMultiplierQ16] = 65536;
    ctrl[kScienceMovementCost] = static_cast<std::int64_t>(c.movement_cost);
    ctrl[kScienceResourceUptakeBase] = static_cast<std::int64_t>(c.uptake_base);
    ctrl[kScienceWdlDamage] = static_cast<std::int64_t>(c.wdl_damage);
    ctrl[kScienceJungleDamageThreshold] = static_cast<std::int64_t>(c.jungle_damage_threshold);
    ctrl[kScienceEedLossShift] = static_cast<std::int64_t>(c.eed_loss_shift);
    ctrl[kScienceReproductionEnergyThreshold] = 60;
    ctrl[kScienceReproductionEnergyCost] = 30;
    ctrl[kScienceSelectionPressureQ16] = 65536;
    ctrl[kScienceSeedEcology] = static_cast<std::int64_t>(header[kRngKey]);
    ctrl[kScienceSeedFounder] = static_cast<std::int64_t>(header[kRngKey]);
    ctrl[kScienceSeedPolicy] = static_cast<std::int64_t>(header[kRngKey]);
    ctrl[kScienceSeedMutation] = static_cast<std::int64_t>(header[kRngKey]);
    ctrl[kScienceSeedTaskEnvironment] = static_cast<std::int64_t>(header[kWorldUid]);
    ctrl[kScienceSeedInitialization] = static_cast<std::int64_t>(header[kRngKey]);
}

SIXROW_HD inline bool validate_config(const Config& c) {
    return c.origin >= 1u && c.field_seed >= 1u && c.schedule_seed >= 1u &&
           c.arm <= arm_adaptive &&
           c.max_rows >= 1u && c.max_rows <= static_cast<std::uint32_t>(mem::capacity) &&
           c.init_rows >= 1u && c.init_rows <= c.max_rows &&
           c.cost <= 128u &&
           c.sched_mode <= sched_unseen_irregular &&
           c.dwell_lo >= 1u && c.dwell_hi >= c.dwell_lo &&
           c.init_polarity_code <= 2u &&
           c.bad_rank_count <= 512u && c.good_bad_rank_count <= 512u &&
           c.uncertainty_mode <= unc_mixed && c.block_ticks >= 1u &&
           c.uptake_base >= 1u && c.uptake_base <= 32u &&
           c.movement_cost <= 16u &&
           c.carrying_base >= 8u && c.carrying_base <= 512u &&
           c.carrying_variation <= 128u &&
           c.growth_base <= 32u && c.growth_variation <= 32u &&
           c.mutation_prob_per_1024 <= 1024u &&
           c.resize_prob_per_1024 <= 256u &&
           c.uninf_mode <= uninf_omitted &&
           c.wdl_damage <= 16u && c.jungle_damage_threshold <= 128u &&
           c.eed_loss_shift >= 1u && c.eed_loss_shift <= 12u &&
           c.horizon_ticks >= 1u;
}

// V2 decoupled signed-marker schedule: blanks and reversals are independent
// counter-RNG processes with disjoint per-mode hash tags.
__device__ inline void schedule_advance(Overlay& s, std::uint64_t tick) {
    const auto& c = s.config;
    auto& st = s.sched;
    const std::uint32_t tag = 0x51a10000u + (c.sched_mode << 8);
    const uint2 skey = make_uint2(c.schedule_seed, 2u);
    if (!st.initialized) {
        st.initialized = 1u;
        if (c.init_polarity_code == 1u) st.polarity = 1;
        else if (c.init_polarity_code == 2u) st.polarity = -1;
        else st.polarity = (counter_rng32(skey, tag, 0u, 0u, 0u) & 1u) ? 1 : -1;
        if (c.sched_mode == sched_unseen_irregular && c.switch_thresh_u32 > 0u) {
            const std::uint32_t d = counter_rng32(skey, tag | 2u, 0u, 0u, 0u);
            st.next_switch_tick = 1u + static_cast<std::uint32_t>(
                (static_cast<std::uint64_t>(d) * c.dwell_hi) >> 32
            );
            st.dwell_idx = 1u;
        } else {
            st.next_switch_tick = 0xffffffffu;
            st.dwell_idx = 0u;
        }
    }
    std::uint32_t switched = 0u;
    if (tick > 0u) {
        if (c.sched_mode == sched_irregular || c.sched_mode == sched_reversals_no_blank) {
            const std::uint32_t d = counter_rng32(
                skey, tag | 1u, static_cast<std::uint32_t>(tick), 0u, 0u
            );
            if (prob_hit(d, c.switch_thresh_u32)) switched = 1u;
        } else if (c.sched_mode == sched_unseen_irregular && c.switch_thresh_u32 > 0u &&
                   static_cast<std::uint32_t>(tick) == st.next_switch_tick) {
            switched = 1u;
            const std::uint32_t span = c.dwell_hi - c.dwell_lo + 1u;
            const std::uint32_t d = counter_rng32(skey, tag | 2u, st.dwell_idx, 0u, 0u);
            const std::uint32_t step_dwell = c.dwell_lo + static_cast<std::uint32_t>(
                (static_cast<std::uint64_t>(d) * span) >> 32
            );
            ++st.dwell_idx;
            st.next_switch_tick = static_cast<std::uint32_t>(tick) + step_dwell;
        }
    }
    if (switched) st.polarity = -st.polarity;
    std::uint32_t blank = 0u;
    if (c.sched_mode != sched_reversals_no_blank && c.sched_mode != sched_steady) {
        const std::uint32_t d = counter_rng32(
            skey, tag | 3u, static_cast<std::uint32_t>(tick), 0u, 0u
        );
        if (prob_hit(d, c.blank_thresh_u32)) blank = 1u;
    }
    st.blank_now = blank;
    st.switched_now = switched;
}

__device__ inline int decide(
    Overlay& s, std::uint8_t* row, int j, uint2 key,
    std::uint64_t mask, std::uint64_t tick
) {
    const auto& c = s.config;
    const unsigned site = field<std::uint16_t>(row, kPositionOffset)[j];
    const unsigned patch = (site / 64u) * 16u + (site % 32u) / 2u;
    const bool use_temporal =
        c.uncertainty_mode == unc_temporal ||
        (c.uncertainty_mode == unc_mixed && (patch & 1u));
    const unsigned eff_rank = use_temporal
        ? (counter_rng32(make_uint2(c.field_seed, 1u), 0x71d115u, site,
                         static_cast<unsigned>(tick / c.block_ticks), 0u) & 1023u)
        : (counter_rng32(make_uint2(c.field_seed, 1u), 0xd4000001u, patch, 0u, 0u) & 1023u);
    const int true_marker = eff_rank < 512u ? -1 : 1;
    bool bad = false;
    if (s.sched.polarity > 0) {
        bad = eff_rank < 512u
            ? (eff_rank < c.bad_rank_count)
            : ((eff_rank - 512u) < c.good_bad_rank_count);
    } else {
        bad = eff_rank >= 512u
            ? ((1023u - eff_rank) < c.bad_rank_count)
            : ((511u - eff_rank) < c.good_bad_rank_count);
    }
    const bool rel_hit = prob_hit(
        counter_rng32(make_uint2(c.field_seed, 2u), 0x51a20001u, site,
                      static_cast<unsigned>(tick), 0u),
        c.cue_rel_u32
    );
    const int obs_marker = rel_hit ? true_marker : -true_marker;
    const int cue = s.sched.blank_now ? 0 : obs_marker;
    s.spoiled[site] = bad ? 1u : 0u;

    // Strictly <= 6-row offsets for evolving arms; masked/inactive/baseline zero readout.
    int offsets[kActions] = {};
    if (c.arm == arm_active || c.arm == arm_uninformative) {
        s.net[j].scores(s.net[j].h, kSixrowGain, offsets);
    } else if (c.arm == arm_adaptive) {
        // Isolated diagnostic reference only (never inside evolving populations).
        const unsigned rp = s.ref_pol[j];
        if (cue != 0 && rp != 0u) {
            const int pred_pol = (rp == 1u) ? 1 : -1;
            if (pred_pol * cue > 0) offsets[5] = kAdaptiveGain;
            else offsets[0] = kAdaptiveGain;
        }
    }

    auto& energy = field<std::int16_t>(row, kEnergyOffset)[j];
    const auto& health = field<std::int16_t>(row, kHealthOffset)[j];
    const int energy_before = energy;
    const int health_before = health;

    std::int8_t feats[kFeatures] = {};
    int logits[kActions] = {};
    const int action = controller_action(
        row, j, mask, key, 0, offsets, cue, feats, logits
    );

    const std::uint16_t res = field<std::uint16_t>(row, kResourceOffset)[site];
    const int true_fb = (action == 5 && res > 0u) ? (bad ? -1 : 1) : 0;
    const auto uid = field<std::uint64_t>(row, kAgentIdOffset)[j];
    int obs_fb = true_fb;
    if (c.arm == arm_uninformative) {
        if (c.uninf_mode == uninf_omitted) {
            obs_fb = 0;
        } else {
            obs_fb = true_fb != 0
                ? ((counter_rng32(make_uint2(c.schedule_seed, 3u), 0x51a00003u,
                                  static_cast<unsigned>(uid),
                                  static_cast<unsigned>(tick), 0u) & 1u) ? 1 : -1)
                : 0;
        }
    }

    // Record exact last decision including features, logits, and <=6-row motor offsets.
    auto& obs = s.last[j];
    obs.tick = static_cast<std::int32_t>(tick);
    obs.cue = cue;
    obs.true_feedback = true_fb;
    obs.obs_feedback = obs_fb;
    obs.action = action;
    obs.energy_before = energy_before;
    obs.health_before = health_before;
    obs.site = static_cast<std::int32_t>(site);
    for (int f = 0; f < kFeatures; ++f) obs.features[f] = feats[f];
    for (int a = 0; a < kActions; ++a) {
        obs.logits[a] = logits[a];
        obs.sixrow_offsets[a] = offsets[a];
    }

    // Exposure and ecological outcome tallies (per-slot: zero races, zero atomics).
    ++s.decisions[j];
    if (cue < 0) s.marker_bits[j] |= 1u;
    else if (cue > 0) s.marker_bits[j] |= 2u;
    if (action == 0) {
        ++s.rests[j];
    } else if (action >= 1 && action <= 4) {
        ++s.moves[j];
    } else if (action == 5) {
        ++s.gathers[j];
        if (res == 0u) {
            ++s.empty_gathers[j];
        } else {
            const auto* traits = field<std::int16_t>(row, kExpressedTraitOffset);
            const int take = min(
                static_cast<int>(res),
                static_cast<int>(c.uptake_base) +
                    (abs(static_cast<int>(traits[expressed_trait_index(2, j)])) & 3)
            );
            s.intake_sum[j] += bad ? -take : take;
            if (bad) {
                ++s.bad_gathers[j];
                s.fb_bits[j] |= 1u;
            } else {
                ++s.good_gathers[j];
                s.fb_bits[j] |= 2u;
            }
            s.pol_bits[j] |= s.sched.polarity < 0 ? 1u : 2u;
        }
    }

    // Advance <=6-row private recurrent state with signed evidence x = 127 * cue * obs_fb.
    // Blank ticks or non-gather ticks pass x = 0 so persistence/decay is genuinely tested.
    if (c.arm == arm_adaptive) {
        if (cue != 0 && obs_fb != 0) s.ref_pol[j] = (cue == obs_fb) ? 1u : 2u;
    } else if (c.arm != arm_baseline) {
        s.net[j].step(kEvidenceScale * cue * obs_fb);
    }

    if (c.arm != arm_baseline &&
        (counter_rng32(key, 0x71d2c0u, static_cast<unsigned>(uid), 0u, 0u) & 127u) < c.cost) {
        --energy;
        ++s.paid[j];
        ++s.agent_paid[j];
    }
    return action;
}

__device__ inline int move_size_capped(
    int n, std::uint32_t draw, int max_rows, std::uint32_t resize_prob
) {
    const std::uint32_t r = draw & 1023u;
    if (r < resize_prob) return n < max_rows ? n + 1 : n;
    if (r < 2u * resize_prob) return n > 0 ? n - 1 : n;
    return n;
}

__device__ inline void mutate_strand_capped(
    mem::Strand& s, uint2 key, std::uint64_t child, int side,
    std::uint32_t draw, const Config& c, mem::GeneticCounts& q
) {
    const int n = s.size;
    const int stop = n == 1 ? mem::length(2) : mem::length(n);
    for (int k = 0; k < stop; k += 4) {
        const auto r = counter_rng4x32(key, 0x71cf03u, child, side, k / 4);
        for (int h = 0; h < 4 && k + h < stop; ++h) {
            const std::uint32_t v = h == 0 ? r.x : (h == 1 ? r.y : (h == 2 ? r.z : r.w));
            if ((v & 1023u) >= c.mutation_prob_per_1024) continue;
            const int site = mem::legacy(k + h);
            if (site >= mem::length(n)) continue;
            auto& base = s.bases[site];
            const int next = base + ((v & 1024u) ? 1 : -1);
            if (next >= -3 && next <= 3) {
                ++q.point_changes;
                base = static_cast<std::int8_t>(next);
                s.mark(site, false);
            }
        }
    }
    s.size = static_cast<std::uint8_t>(
        move_size_capped(n, draw, static_cast<int>(c.max_rows), c.resize_prob_per_1024)
    );
    q.additions += s.size > n;
    q.deletions += s.size < n;
    for (int k = mem::length(s.size); k < mem::length(n); ++k) {
        s.bases[k] = 0;
        s.mark(k, false);
    }
}

__device__ inline void born(
    Overlay& s, std::uint8_t* row, int a, int b, int child,
    uint2 key, bool mutate
) {
    const auto& c = s.config;
    auto* energy = field<std::int16_t>(row, kEnergyOffset);
    energy[a] += 15;
    energy[b] += 15;
    energy[child] = 30;
    auto* policy = field<std::int32_t>(row, kExpressedPolicyOffset);
    for (int k = 0; k < kActions; ++k) policy[expressed_policy_index(k, 3, child)] &= 0xff00ffffu;

    const auto uid = field<std::uint64_t>(row, kAgentIdOffset)[child];
    const auto da = s.gen_depth[a];
    const auto db = s.gen_depth[b];
    s.gen_depth[child] = (da > db ? da : db) + 1u;
    ++s.births_as_parent[a];
    ++s.births_as_parent[b];
    s.births_as_parent[child] = 0u;
    s.agent_paid[child] = 0u;
    s.agent_mutations[child] = 0u;
    s.ref_pol[child] = 0u;
    s.marker_bits[child] = 0u;
    s.fb_bits[child] = 0u;
    s.pol_bits[child] = 0u;
    s.last[child] = Observation{};
    s.last[child].tick = -1;

    mem::GeneticCounts q{};
    auto& g = s.genes[child];
    const auto bits = counter_rng32(key, 0x71cf02u, static_cast<unsigned>(uid), 0u, 0u);
    for (int side = 0; side < 2; ++side) {
        const auto& parent = side ? s.genes[b] : s.genes[a];
        const int pick = (bits >> side) & 1u;
        auto& st = g.copy[side];
        st = parent.copy[pick];
        if (mutate) {
            const auto draw = counter_rng4x32(key, 0x71d101u, uid, side, 0);
            mutate_strand_capped(st, key, uid, side, draw.x, c, q);
        }
        for (int i = 0; i < 2; ++i) {
            int v = parent.silent[i][pick];
            if (mutate) {
                v = move_size_capped(
                    v, counter_rng32(key, 0x71d102u + i, uid, side, 0),
                    static_cast<int>(c.max_rows), c.resize_prob_per_1024
                );
            }
            g.silent[i][side] = static_cast<std::uint8_t>(v);
        }
    }
    s.net[child].express(g);
    const std::uint32_t total_edits = q.point_changes + q.additions + q.deletions;
    s.agent_mutations[child] = total_edits;
    s.mutations[child] += total_edits;
    s.point_changes[child] += q.point_changes;
    s.additions[child] += q.additions;
    s.deletions[child] += q.deletions;
}

__device__ inline unsigned transport(const std::uint16_t* waste, int site) {
    int value = waste[site];
    for (int d = 1; d <= 4; ++d)
        value += (int(waste[movement_target(site, d)]) - int(waste[site])) / 4;
    return value;
}

__device__ inline void init_founder_overlay(Overlay& s, int j) {
    const auto& c = s.config;
    auto& g = s.genes[j];
    g.reset(static_cast<int>(c.init_rows));
    const int n_loci = mem::length(static_cast<int>(c.init_rows));
    for (int side = 0; side < 2; ++side) {
        for (int k = 0; k < n_loci; ++k) {
            const auto draw = counter_rng32(
                make_uint2(c.origin, 1u), 0x51a0d001u,
                static_cast<unsigned>(j + 1), static_cast<unsigned>(side * 128 + k), 0u
            );
            g.copy[side].bases[k] = static_cast<std::int8_t>(int(draw % 5u) - 2);
        }
    }
    s.net[j].express(g);
    s.gen_depth[j] = 0u;
    s.agent_mutations[j] = 0u;
    s.agent_paid[j] = 0u;
    s.births_as_parent[j] = 0u;
    s.ref_pol[j] = 0u;
    s.marker_bits[j] = 0u;
    s.fb_bits[j] = 0u;
    s.pol_bits[j] = 0u;
    s.last[j] = Observation{};
    s.last[j].tick = -1;
}
}  // namespace duet
#undef SIXROW_HD
