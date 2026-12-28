#pragma once
#include "cache.cuh"

// Include after the W32 and Duet definitions. Only for the fixed Duet
// protocol, with EED on, deterministic first-maximum ties and zero tick
// weights. No change to the stored policy, controller, or tally layouts.
namespace {

static_assert(kActions == 7 && kFeatures == 16 && mem::capacity == 6);
static_assert(alignof(mem::Net) >= 4 && sizeof(mem::Net) % 4 == 0);
static_assert(sizeof(mem::Net::out) == kActions * mem::capacity);

__device__ __forceinline__ unsigned sprint_word(const mem::Net& net, int word) {
    unsigned v;
    // The seven signed motor weights are not necessarily word aligned.
    // Read the object's representation via memcpy to avoid type punning.
    memcpy(&v, reinterpret_cast<const unsigned char*>(&net) + 4 * word, sizeof(v));
    return v;
}

template<class Values>
__device__ __forceinline__ uint2 sprint_motors(const mem::Net& net, const Values& h, int width) {
    // At most six signed inputs times two strands of weights in [-3,3].
    // Each biased action total therefore stays in [28,100]. Converting
    // unsigned bytes to signed radix-256 terms *before* addition prevents
    // negative weights from carrying into the next action. Multiply by 96
    // only after extracting the final lane. Empty nets read no motor data.
    uint2 sums = make_uint2(0x40404040u, 0x40404040u);
    for (int i = 0; i < width; ++i) {
        const unsigned sign = static_cast<unsigned>(mem::sign(h[i]));
        if (!sign) continue;
        const int offset = offsetof(mem::Net, out) + kActions * i;
        const int w = offset / 4;
        const int shift = 8 * (offset & 3);
        const unsigned a = sprint_word(net, w);
        const unsigned b = sprint_word(net, w + 1);
        // For the last row there may be no third word. In this case the
        // seven bytes fit in a,b and any bits from c are discarded.
        const unsigned c = sprint_word(net, min(w + 2, int(sizeof(net) / 4) - 1));
        const unsigned lo = __funnelshift_r(a, b, shift);
        const unsigned hi = __funnelshift_r(b, c, shift) & 0x00ffffffu;
        sums.x += sign * ((lo ^ 0x80808080u) - 0x80808080u);
        sums.y += sign * ((hi ^ 0x00808080u) - 0x00808080u);
    }
    return sums;
}

__device__ __forceinline__ int sprint_pack(int a, int b, int c, int d) {
    return static_cast<int>((unsigned(a) & 255u) | ((unsigned(b) & 255u) << 8) |
                            ((unsigned(c) & 255u) << 16) | (unsigned(d) << 24));
}

__device__ __forceinline__ int sprint_action(
    duet::Overlay& s, const std::uint8_t* row, int slot, bool developing,
    sprint_hot::Cache& cache, const sprint_hot::State& state
) {
    unsigned delta_count = 1u << 15;
    const auto& agent = s.agent[slot];
    const auto& net = agent.net;
    uint2 motors = sprint_motors(net, state, state.width());
    if (!developing && s.item.intervention == 4 && state.width() >= 3 && agent.age >= 3) {
        int replay[6];
        agent.replay(replay, true);
        const uint2 alternate = sprint_motors(net, replay, state.width());
        if (alternate.x != motors.x || alternate.y != motors.y) delta_count |= 1u << 23;
        motors = alternate;
    }

    cache.control[slot] = state.c + delta_count;
    const int site = field<std::uint16_t>(row, kPositionOffset)[slot];
    const int energy = field<std::int16_t>(row, kEnergyOffset)[slot];
    const int health = field<std::int16_t>(row, kHealthOffset)[slot];
    const int age = field<std::uint16_t>(row, kAgeOffset)[slot];
    const int wdl = field<std::uint8_t>(row, kWdlActiveOffset)[site];
    const int jungle = field<std::uint8_t>(row, kJungleOffset)[site];
    const int resource = field<std::uint16_t>(row, kResourceOffset)[site];
    const int impact = field<std::uint16_t>(row, kEedImpactOffset)[site];
    const int scent = field<std::uint16_t>(row, kScentOffset)[site];
    const int waste = field<std::uint16_t>(row, kWasteOffset)[site];
    const int terrain = field<std::uint8_t>(row, kTerrainOffset)[site];
    const auto* occupancy = field<std::uint16_t>(row, kOccupancyOffset);
    const bool odd = field<std::uint64_t>(row, kAgentIdOffset)[slot] & 1u;
    const auto* weights = field<std::int32_t>(row, kExpressedPolicyOffset);
    const int f0 = sprint_pack(32, clamp_i8(energy / 8 - 16), clamp_i8(health / 4 - 16),
                               clamp_i8(resource / 4 - 16));
    // update_site consumed all pending debits before scoring.
    const int f1 = sprint_pack(clamp_i8(wdl * 8 - 16), clamp_i8(jungle - 16),
                               clamp_i8(impact / 4 - 16), -16);
    const int f2 = sprint_pack(clamp_i8(scent / 4 - 16), clamp_i8(waste / 4 - 16),
                               clamp_i8(age / 8 - 16),
                               occupancy[movement_target(site, 1)] == kEmpty ? 16 : -16);
    // make_row zeros feature 14 and duet::born masks it after mutation.
    const int f3 = sprint_pack(occupancy[movement_target(site, 2)] == kEmpty ? 16 : -16,
                               odd ? 16 : -16, 0, clamp_i8(resource - impact - terrain * 8));

    int best = std::numeric_limits<int>::min(), selected = 0;
    #pragma unroll
    for (int action = 0; action < kActions; ++action) {
        const unsigned packed = action < 4 ? motors.x : motors.y;
        const int delta = int((packed >> ((action & 3) * 8)) & 255u) - 64;
        int score = __dp4a(weights[expressed_policy_index(action, 0, slot)], f0, delta * 96);
        score = __dp4a(weights[expressed_policy_index(action, 1, slot)], f1, score);
        score = __dp4a(weights[expressed_policy_index(action, 2, slot)], f2, score);
        score = __dp4a(weights[expressed_policy_index(action, 3, slot)], f3, score);
        if (score > best) selected = action;
        best = max(best, score);
    }
    return selected;
}

} // namespace
