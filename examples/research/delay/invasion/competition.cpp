// CPU W32 transplant experiment. No new mutation of either genome.
#include "../stream.hpp"

namespace {
using namespace stream;
static_assert(units == 2 && loci == 20 && kInitialPopulation == 256);
constexpr int horizon = 1800;
constexpr int doses[] = {1, 2, 32, 256, 512};
constexpr int snapshots[] = {128, 512, horizon};

// Most abundant exact homozygotes in the positive-polarity late census.
// The two rows contain one haplotype each. See donors.py for reconstruction.
constexpr Copy first = {-1,0,0,0,-3,-1, 0,0, 0,1, 0,-1, 2,-1, 0,1, 0,1, 0,0};
constexpr Copy second = {0,-1,-1,2,0,0, 1,0, -1,0, 0,0, 0,-1, 1,0, -2,1, 0,0};

struct Variant {
    const char* name;
    Copy allele;
    Mode mode = evolve;
};

std::array<Variant, 7> variants() {
    Copy tag{}, recent{};
    tag[0] = 1; // No outgoing weights. Tracks neutral inheritance.
    recent[0] = recent[inputs + 5 * units] = 1;
    const auto minimal = shift().copy[0];
    assert(exact(Genome{{minimal, {}}}) == 1);
    for (auto c : {first, second}) {
        assert(exact(Genome{{c, c}}) == 1);
        assert(exact(Genome{{c, {}}}) == 1);
    }
    return {{{"tag", tag}, {"minimal", minimal}, {"cut", minimal, cut},
             {"noise", minimal, scramble}, {"recent", recent},
             {"first", first}, {"second", second}}};
}

void trial(unsigned seed, int strength, int decay, int dose, const Variant& v) {
    State s(seed);
    s.freeze_native = true;
    s.decay = decay;
    s.begin();
    auto& w = s.w;
    std::vector<std::pair<std::uint32_t, int>> order;
    const auto key = rng_tick_key(w.header(), 0);
    for (int j = 0; j < kCapacity; ++j) if (w.alive(j))
        order.emplace_back(counter_rng32(key, 0x71cf08u, w.ids()[j], 0, 0), j);
    std::sort(order.begin(), order.end());
    const auto next = w.header()[kNextAgentId];
    assert(order.size() == kInitialPopulation && next == kInitialPopulation + 1);
    std::array<bool, kInitialPopulation + 1> marked{};
    for (int i = 0; i < dose; ++i) {
        const int j = order[i / 2].second;
        marked.at(w.ids()[j]) = true;
        s.agents[j].g.copy[i % 2] = v.allele;
    }
    int t = 0, direct = 0;
    const Settings settings{2, strength, 96, 0};
    for (int stop : snapshots) {
        while (t < stop && s.live()) {
            s.advance(1, settings, v.mode);
            ++t;
            for (int j = 0; j < kCapacity; ++j) {
                const auto& e = w.events[kCapacity + j];
                if (e.event_kind != 2) continue;
                // Both marked founders of the same child each earn a credit.
                for (auto id : {e.parent_a_id, e.parent_b_id})
                    direct += id < next && marked.at(id);
            }
        }
        int copies = 0, carriers = 0, founders = 0;
        for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
            int k = 0;
            for (const auto& c : s.agents[j].g.copy) {
                assert(c == Copy{} || c == v.allele);
                k += c == v.allele;
            }
            copies += k;
            carriers += k != 0;
            founders += w.ids()[j] < next && k;
        }
        assert(!s.m.mutations && !w.header()[kMutationCount]);
        assert(!(dose == 512 && copies != 2 * s.live()));
        assert(stop < 512 || !founders);
        std::cout << seed << ',' << strength << ',' << decay << ',' << dose << ',' << v.name
                  << ',' << stop << ',' << t << ',' << s.live() << ',' << copies << ',' << carriers
                  << ',' << founders << ',' << direct << ',' << s.m.births << ',' << s.m.breeders
                  << ',' << s.m.decisions << ',' << s.m.good << ',' << s.m.bad
                  << ',' << s.m.earned << ',' << s.m.lost << '\n';
    }
}
} // namespace

int main() {
    unsigned seed;
    if (!(std::cin >> seed) || seed < 800000000 || seed >= 810000000) return 2;
    for (int strength : {256, 1024})
        for (int dose : doses)
            for (const auto& v : variants())
                trial(seed, strength, strength == 256, dose, v);
    return std::cout.flush() ? 0 : 1;
}
