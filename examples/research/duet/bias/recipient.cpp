// Count actual decisions without modifying the duet model or the W32 kernel.
#include "../../w32_study.hpp"
#include <cstring>
#include <set>

namespace {
namespace duet {
struct Audit {
    long actions[kActions]{};
    std::uint64_t first_late_id{};
    long late_births{};
    std::set<std::uint64_t> late_breeders;
};
Audit* audit = nullptr;

// State::advance calls this local wrapper, which forwards directly to the serial
// kernel. Save the pre-tick live bits because slots may be reused at birth.
constexpr auto advance_reference_kernel = [](std::uint8_t* row, std::int64_t stride, std::uint8_t* scratch,
        std::int64_t scratch_stride, LifecycleEventRow* events, std::int64_t event_stride,
        std::int32_t* count, int ticks, std::uint64_t mask, int minimum, const int* offsets,
        const std::uint8_t* spoiled, int* actions, const int* adjustments, int* uptake) {
    std::uint32_t active[kCapacity / 32];
    const auto* header = field<std::uint64_t>(row, kHeaderOffset);
    const auto tick = header[kNextAbsoluteTick];
    if (audit) {
        assert(ticks == 1 && !(mask & kMutation) && actions);
        std::memcpy(active, field<std::uint32_t>(row, kAliveWordsOffset), sizeof(active));
        if (tick == 1024) audit->first_late_id = header[kNextAgentId];
    }
    ::advance_reference_kernel(row, stride, scratch, scratch_stride, events, event_stride,
        count, ticks, mask, minimum, offsets, spoiled, actions, adjustments, uptake);
    if (!audit) return;
    for (int j = 0; j < kCapacity; ++j) {
        if (is_alive(active, j)) {
            assert(actions[j] >= 0 && actions[j] < kActions);
            ++audit->actions[actions[j]];
        }
        const auto& e = events[kCapacity + j];
        if (tick >= 1024 && e.event_kind == 2) {
            assert(audit->first_late_id && e.agent_id >= audit->first_late_id);
            ++audit->late_births;
            for (auto parent : {e.parent_a_id, e.parent_b_id})
                if (parent >= audit->first_late_id) audit->late_breeders.insert(parent);
        }
    }
};
}  // namespace duet
}  // namespace

#include "../probe.hpp"

namespace {
using namespace duet;
static_assert(n == 3 && kCapacity == 512);

void cautious(State& s) {
    for (int j = 0; j < kCapacity; ++j) if (s.w.alive(j)) {
        for (int h : {0, 1}) {
            auto& allele = field<std::int8_t>(s.w.row, kPolicyAllelesOffset)[policy_allele_index(h, 5, j)];
            assert(allele == -12);
            allele = -22;
        }
        express_genome(s.w.row, j);
    }
}

void add_uptake(State& dst, State& src) {
    for (int j = 0; j < kCapacity; ++j) if (dst.w.alive(j)) {
        assert(src.w.alive(j) && dst.w.ids()[j] == src.w.ids()[j]);
        for (int h : {0, 1}) {
            const int k = trait_allele_index(h, 2, j);
            field<std::int16_t>(dst.w.row, kTraitAllelesOffset)[k] =
                field<std::int16_t>(src.w.row, kTraitAllelesOffset)[k];
        }
        express_genome(dst.w.row, j);
    }
}
}  // namespace

int main() {
    unsigned seed, old_host, fresh;
    int a, b;
    if (!(std::cin >> seed >> old_host >> a >> b >> fresh)) return 2;
    auto donor = std::make_unique<State>(seed, Env{1, a, b, 96});
    for (auto trial : {Trial{3600,256,0,8,1}, Trial{2400,640,0,8,1}, Trial{3000,576,288,8,1},
                       Trial{3000,704,576,8,1}, Trial{2400,1024,1024,8,1}}) {
        donor->reset();
        donor->advance(trial);
    }
    const auto emit = [&](State& s, unsigned host, const char* name) {
        std::cout << seed << ',' << host << ',' << a << ',' << b;
        s.emit(name);
    };
    emit(*donor, old_host, "hard");
    std::cout << '\n';
    for (unsigned host : {old_host, fresh}) {
        auto standard = transplant(*donor, host, circuit);
        auto full = transplant(*donor, host, entire);
        auto partial = transplant(*donor, host, circuit | policy);
        add_uptake(*partial, *full);
        auto low = std::make_unique<State>(*standard);
        cautious(*low);
        const bool replay = host == old_host;
        const auto assess = [&](State& initial, const char* name, bool noise_a = false,
                                bool noise_b = false, bool cut = false, int cleanup = 1) {
            auto path = std::make_unique<State>(initial);
            auto& s = *path;
            Probe p{};
            if (!replay && !noise_a && !noise_b && cleanup) p = probe(s, !cut);
            Audit record;
            if (!replay) audit = &record;
            s.advance({1800,1024,1024,0,cleanup,noise_a,noise_b,cut,true});
            audit = nullptr;
            emit(s, host, name);
            if (!replay) {
                const auto* v = record.actions;
                assert(std::accumulate(v, v + kActions, 0L) == s.m.decisions);
                assert(v[5] == std::accumulate(s.m.gathers, s.m.gathers + 4, 0L));
                assert(record.late_births <= s.m.births && record.late_breeders.size() <= unsigned(s.m.breeders));
                std::cout << ',' << s.w.header()[kNextAbsoluteTick] << ',' << v[0] << ','
                          << v[1]+v[2]+v[3]+v[4] << ',' << v[6] << ',' << record.late_births
                          << ',' << record.late_breeders.size();
                p.emit();
            }
            std::cout << '\n';
        };
        assess(*standard, "circuit");
        assess(*low, "level_-48");
        assess(*full, "intact");
        assess(*partial, "policy_uptake");
        if (replay) continue;
        auto blank = transplant(*donor, host, 0);
        cautious(*blank);
        assess(*blank, "blank");
        assess(*low, "noise_a", true);
        assess(*low, "noise_b", false, true);
        assess(*low, "noise_both", true, true);
        assess(*low, "cut", false, false, true);
        assess(*standard, "ordinary_32", false, false, false, 0);
        assess(*low, "ordinary_-48", false, false, false, 0);
        assess(*full, "ordinary_full", false, false, false, 0);
    }
    return std::cout.flush() ? 0 : 1;
}
