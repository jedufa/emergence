// An opt-in W32 experiment with two continuously changing signs.
// The kernel has no information about the signs or the recurrent state.
#pragma once
#include "../w32_study.hpp"
#include <iostream>
#include <memory>
#include <string>
#include <array>
#include <cstring>
#ifdef NDEBUG
#error Compile with assertions enabled
#endif
#ifndef DUET_UNITS
#define DUET_UNITS 3
#endif
namespace {
namespace duet {
constexpr int n = DUET_UNITS;
static_assert(n >= 2 && n <= 6);
constexpr auto laws = kFullCapabilityMask | kBalancedTransfer;
constexpr int rec = 2*n, out = rec + n*n, intercept = out + n*kActions;
#if defined(DUET_EVOLVE_INTERCEPT) || defined(DUET_ACTIVATION)
constexpr int loci = intercept + n;
#else
constexpr int loci = intercept;
#endif
using Hidden = std::array<int, n>;
using Copy = std::array<std::int8_t, loci>;
struct Genes {
    Copy copy[2]{};
    int get(int k) const { return copy[0][k] + copy[1][k]; }
    Hidden next(const Hidden& h, int a, int b, bool feedback = true) const {
        Hidden y{};
        for (int i = 0; i < n; ++i) {
            int v = a * get(i) + b * get(i+n);
#ifdef DUET_EVOLVE_INTERCEPT
            v += get(intercept+i);
#endif
            if (feedback) for (int j = 0; j < n; ++j) v += h[j] * get(rec+i*n+j);
            y[i] = (v > 0) - (v < 0);
#ifdef DUET_ACTIVATION
            // A mutable alternative nonlinearity. Keep the same four
            // additional loci and mutation draws as the intercept model.
            const int allele = get(intercept+i);
            if (DUET_ACTIVATION==1 && allele) y[i]=abs(y[i]);
            if (DUET_ACTIVATION==2 && allele) y[i]=int(y[i]>0);
            if (DUET_ACTIVATION==3 && allele) y[i]=int(allele*y[i]>0);
            if (DUET_ACTIVATION==4 && !i) y[i]=abs(y[i]);
            if (DUET_ACTIVATION==5 && i<2) y[i]=int(y[i]>0);
            if (DUET_ACTIVATION==6 && !i) y[i]=clamp_int(abs(v),0,3);
            if (DUET_ACTIVATION==7 && !i) y[i]=clamp_int(v,-3,3);
            if (DUET_ACTIVATION==8 && allele) y[i]=clamp_int(abs(v),0,3);
            if (DUET_ACTIVATION==9 && allele) y[i]=clamp_int(allele>0 ? abs(v) : v,-3,3);
            if (DUET_ACTIVATION==10 && allele) y[i]=clamp_int(v+allele*abs(v),-3,3);
            if (DUET_ACTIVATION==11 && allele) y[i]=clamp_int(v,-3,3);
#endif
        }
        return y;
    }
    void scores(const Hidden& h, int gain, int* dest) const {
        for (int k = 0; k < kActions; ++k) {
            int sum = 0;
            for (int j = 0; j < n; ++j) sum += get(out+k*n+j) * h[j];
            dest[k] = gain * sum;
        }
    }
};
struct Agent {
    Genes g{};
    Hidden h{};
    bool born{}, bred{};
};
struct Counts {
    long births{}, breeders{}, decisions{}, good{}, bad{}, earned{}, lost{}, mutations{};
    long cases[4]{}, gathers[4]{};
};
struct Env {
    int b_lag, map_a, map_b, gain;
};
struct Trial {
    int ticks, risk_a, risk_b, mutation, cleanup;
    bool noise_a{}, noise_b{}, cut{}, freeze{};
    int shift_a{}, shift_b{};
    bool native_off{};  // Optional native-only mutation ablation in spacing.cpp.
    int minimum = 30;  // Each parent still transfers 30.
    int diagonal = -1; // Optional joint-risk law. Risk on the BB pair, in 1024ths.
};
inline int sign(unsigned x) { return x & 1u ? 1 : -1; }
inline uint4 stream(uint2 key, int site) {
    return counter_rng4x32(key, 0x71cf01u, site, 0, 0);
}
inline int read_a(uint4 x, bool noise) { return sign(noise ? x.y : x.x); }
inline int read_b(uint4 x, bool noise) { return sign(noise ? x.y >> 1 : x.w); }
// The energy sign depends on the original trails, never on a readout intervention.
inline bool spoiled(uint4 a, uint4 b, int category, const Trial& q) {
    if (q.diagonal >= 0) {
        const int cutoff[] = {0, q.risk_b, q.risk_a, q.diagonal};
        return int(a.z & 1023u) < cutoff[category];
    }
    return ((category & 2) && int(a.z & 1023u) < q.risk_a) ||
           ((category & 1) && int((b.z >> 10) & 1023u) < q.risk_b);
}
struct State {
    World w;
    Env env;
    std::array<Agent, kCapacity> agents{};
    Counts m{};
    std::vector<int> by_id;
    explicit State(unsigned seed, Env e) : w(seed), env(e) {
        assert((e.map_a==1 || e.map_a==-1) && (e.map_b==1 || e.map_b==-1));
        assert(e.b_lag >= 1 && e.b_lag <= 3 && e.gain >= 0 && e.gain <= 256);
    }
    int live() { return int(w.header()[kActiveCount]); }
    void reset() {
        by_id.resize(w.header()[kNextAgentId]);
        for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
            by_id.at(w.ids()[j]) = j;
            agents[j].born = agents[j].bred = false;
        }
        m = {};
    }
    void birth(int slot, const LifecycleEventRow& e, uint2 key, int rate) {
        assert(w.alive(slot) && w.ids()[slot] == e.agent_id);
        Agent child;
        child.born = true;
        const auto bits = counter_rng32(key, 0x71cf02u, e.agent_id, 0, 0);
        for (int i : {0, 1}) {
            const auto uid = i ? e.parent_b_id : e.parent_a_id;
            const int j = by_id.at(uid);
            assert(slot != j && w.alive(j) && w.ids()[j] == uid);
            auto& p = agents[j];
            if (p.born && !p.bred) {
                ++m.breeders;
                p.bred = true;
            }
            auto& c = child.g.copy[i];
            c = p.g.copy[(bits >> i) & 1u];
            if (!rate) continue;
            for (int k = 0; k < loci; k += 4) {
                const auto r = counter_rng4x32(key, 0x71cf03u, e.agent_id, i, k/4);
                const unsigned draws[] = {r.x,r.y,r.z,r.w};
                for (int l = 0; l < 4 && k+l < loci; ++l) if (int(draws[l] & 1023u) < rate) {
                    auto& x = c[k+l];
                    const int value = clamp_int(x + (draws[l] & 1024u ? 1 : -1), -3, 3);
                    m.mutations += x != value;
                    x = std::int8_t(value);
                }
            }
        }
        agents[slot] = child;
        by_id.at(e.agent_id) = slot;
        ++m.births;
    }
    void advance(const Trial& q) {
        assert(q.ticks > 0 && q.cleanup >= 0 && 0 <= q.mutation && q.mutation <= 1024);
        assert(q.risk_a >= 0 && q.risk_a <= 1024 && q.risk_b >= 0 && q.risk_b <= 1024);
        assert(abs(q.shift_a) <= 1 && abs(q.shift_b) <= 1);
        assert(!q.freeze || !q.mutation);
        assert(q.minimum >= 30 && q.minimum <= 300);
        assert(q.diagonal >= -1 && q.diagonal <= 1024);
        int score[kCapacity*kActions], intake[kCapacity], actions[kCapacity], category[kCapacity];
        std::uint8_t tainted[kSites]{};
        const auto start = w.header()[kBirthCount];
        const long initial = m.births;
        for (int t = 0; t < q.ticks && live(); ++t) {
            const auto tick = w.header()[kNextAbsoluteTick];
            if (q.cleanup && tick % q.cleanup == 0) {
                auto* waste = field<std::uint16_t>(w.row, kWasteOffset);
                for (int j = 0; j < kSites; ++j) waste[j] -= waste[j] != 0;
            }
            const auto key = rng_tick_key(w.header(), tick);
            const auto past_a = rng_tick_key(w.header(), tick+12-2);
            const auto past_b = rng_tick_key(w.header(), tick+12-env.b_lag);
            const auto now_a = rng_tick_key(w.header(), tick+12+q.shift_a);
            const auto now_b = rng_tick_key(w.header(), tick+12+q.shift_b);
            m.decisions += live();
            for (int j = 0; j < kCapacity; ++j) {
                category[j] = -1;
                if (!w.alive(j)) continue;
                const int site = w.positions()[j];
                const auto a = stream(past_a, site);
                const auto b = env.b_lag == 2 ? a : stream(past_b, site);
                const int cat = 2*(read_a(a, false) != env.map_a) + (read_b(b, false) != env.map_b);
                category[j] = cat;
                ++m.cases[cat];
                tainted[site] = spoiled(a, b, cat, q);
                const auto ca = stream(now_a, site);
                const auto cb = q.shift_a == q.shift_b ? ca : stream(now_b, site);
                auto& z = agents[j];
                z.g.scores(z.h, env.gain, score+j*kActions);
                z.h = z.g.next(z.h, read_a(ca,q.noise_a), read_b(cb,q.noise_b), !q.cut);
            }
            advance_reference_kernel(w.row, kStateBytes, w.scratch, sizeof(w.scratch),
                w.events, kEventRowsPerTick, &w.count, 1,
                (q.freeze || q.native_off) ? (laws & ~kMutation) : laws,
                q.minimum, nullptr, tainted, actions, score, intake);
            assert(w.header()[kStatus] == 0 && w.header()[kNextAbsoluteTick] == tick+1);
            assert(w.header()[kActiveCount] + w.header()[kDeathCount] ==
                   kInitialPopulation + w.header()[kBirthCount]);
            by_id.resize(w.header()[kNextAgentId]);
            for (int j = 0; j < kCapacity; ++j) {
                if (category[j] != -1 && actions[j] == 5) ++m.gathers[category[j]];
                if (intake[j]) assert(category[j] != -1 && actions[j] == 5);
                if (intake[j] > 0) { m.earned += intake[j]; ++m.good; }
                if (intake[j] < 0) { m.lost -= intake[j]; ++m.bad; }
                const auto& e = w.events[kCapacity+j];
                if (e.event_kind == 2) birth(j, e, key, q.mutation);
            }
        }
        assert(m.births-initial == long(w.header()[kBirthCount]-start));
    }
    void emit(const char* label) {
        std::cout << ',' << label << ',' << live() << ',' << m.births << ',' << m.breeders
                  << ',' << m.decisions << ',' << m.good << ',' << m.bad << ',' << m.earned
                  << ',' << m.lost << ',' << m.mutations;
        for (auto v : m.cases) std::cout << ',' << v;
        for (auto v : m.gathers) std::cout << ',' << v;
    }
};
enum Payload { circuit = 1, policy = 2, traits = 4, entire = 7 };
std::unique_ptr<State> transplant(State& donor, unsigned host, unsigned payload = circuit) {
    auto garden = std::make_unique<State>(host,donor.env);
    std::vector<int> slots;
    for (int j = 0; j < kCapacity; ++j) if (donor.w.alive(j)) slots.push_back(j);
    assert(int(slots.size()) == donor.live());
    const auto key = rng_tick_key(garden->w.header(),0);
    for (int j = 0; j < kCapacity; ++j) if (garden->w.alive(j) && !slots.empty()) {
        const auto bits = counter_rng32(key,0x71cf07u,garden->w.ids()[j],0,0);
        const int slot = slots[high_product(bits,unsigned(slots.size()))];
        if (payload & circuit) garden->agents[j].g = donor.agents[slot].g;
        for (int h : {0, 1}) {
            if (payload & policy) for (int l = 0; l < kPolicyLoci; ++l) {
                field<std::int8_t>(garden->w.row,kPolicyAllelesOffset)[policy_allele_index(h,l,j)] =
                    field<std::int8_t>(donor.w.row,kPolicyAllelesOffset)[policy_allele_index(h,l,slot)];
            }
            if (payload & traits) for (int l = 0; l < kTraitLoci; ++l) {
                field<std::int16_t>(garden->w.row,kTraitAllelesOffset)[trait_allele_index(h,l,j)] =
                    field<std::int16_t>(donor.w.row,kTraitAllelesOffset)[trait_allele_index(h,l,slot)];
            }
        }
        express_genome(garden->w.row,j);
    }
    garden->reset();
    return garden;
}
}  // namespace duet
}  // namespace
