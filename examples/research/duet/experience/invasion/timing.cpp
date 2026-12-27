// Matched competition between two inherited latencies of personal feedback.
#include "../sense.hpp"
#include <string_view>

namespace {
using namespace experience;
static_assert(kInitialPopulation == 256 && n == 3 && loci == 36);
constexpr int horizon = 3600, founders = 16;
struct Tag {
    // Each bit records one copy. Index the pedigree by UID, never by slot.
    std::vector<unsigned char> pair;
    long founder_credits{}, credits{}, transmitted{}, decisions{}, good{}, bad{}, earned{}, lost{};

    explicit Tag(World& w) : pair(w.header()[kNextAgentId]) {
        assert(pair.size() == kInitialPopulation + 1);
        std::vector<std::pair<unsigned, unsigned>> rank;
        const auto key = rng_tick_key(w.header(), 0);
        for (int j=0; j<kCapacity; ++j) if (w.alive(j)) {
            const auto uid = w.ids()[j];
            rank.emplace_back(counter_rng32(key, 0x71cf24u, uid, 0, 0), uid);
        }
        assert(rank.size() == kInitialPopulation);
        std::sort(rank.begin(), rank.end());
        for (int i=0; i<founders; ++i) pair.at(rank[i].second) = 3;
    }

    void birth(const LifecycleEventRow& e, uint2 key) {
        const auto bits = counter_rng32(key, 0x71cf25u, e.agent_id, 0, 0);
        unsigned inherited = 0;
        for (int h : {0, 1}) {
            const auto id = h ? e.parent_b_id : e.parent_a_id;
            const unsigned v = pair.at(id);
            if (!v) continue;
            ++credits;
            founder_credits += id <= kInitialPopulation;
            const auto selected = (v >> ((bits >> h) & 1u)) & 1u;
            transmitted += selected;
            inherited |= selected << h;
        }
        pair.at(e.agent_id) = inherited;
    }
};

struct Competition {
    std::unique_ptr<State> garden;
    State& z;
    World& w;
    Tag mark;
    Observation m{};
    explicit Competition(const State& source) : garden(std::make_unique<State>(source)),
        z(*garden), w(z.w), mark(w) {}

    // Frozen recipient path of Rig::play, with a different input latency for
    // carriers only. Compare the neutral case to the original rig in each host.
    void run(const WorldRisk& risk, bool resident_delay, bool active) {
        z.reset();
        auto* energy = field<std::int16_t>(w.row, kEnergyOffset);
        auto* waste = field<std::uint16_t>(w.row, kWasteOffset);
        std::uint8_t spoiled[kSites]{};
        int lag[kCapacity]{}, old[kCapacity], site[kCapacity], score[kCapacity*kActions];
        std::uint64_t id[kCapacity];
        int actions[kCapacity], intake[kCapacity];
        for (int tick=0; tick<horizon && z.live(); ++tick) {
            ++m.t;
            m.decisions += z.live();
            const auto key = rng_tick_key(w.header(), tick);
            for (int i=0; i<kSites; ++i) waste[i] -= waste[i] != 0;
            for (int j=0; j<kCapacity; ++j) {
                site[j] = -1;
                if (!w.alive(j)) continue;
                id[j] = w.ids()[j];
                old[j] = energy[j];
                site[j] = w.positions()[j];
                spoiled[site[j]] = risk.bad(site[j], tick, 384);
                m.bad_sites += spoiled[site[j]];
                ++m.previous[1+lag[j]];
                auto& a = z.agents[j];
                a.g.scores(a.h, z.env.gain, score+j*kActions);
            }
            advance_reference_kernel(w.row, kStateBytes, w.scratch, sizeof(w.scratch),
                w.events, kEventRowsPerTick, &w.count, 1, laws & ~kMutation,
                30, nullptr, spoiled, actions, score, intake);
            assert(!w.header()[kStatus] && w.header()[kNextAbsoluteTick] == unsigned(tick+1));
            assert(w.header()[kActiveCount] + w.header()[kDeathCount] ==
                   kInitialPopulation + w.header()[kBirthCount]);
            mark.pair.resize(w.header()[kNextAgentId]);
            z.by_id.resize(mark.pair.size());
            for (int j=0; j<kCapacity; ++j) {
                if (site[j] >= 0) {
                    const bool carrier = mark.pair.at(id[j]) != 0;
                    if (actions[j] == 5) {
                        ++m.gathers;
                        m.risky_attempts += spoiled[site[j]];
                        ++m.after[1+lag[j]];
                    }
                    if (intake[j]) assert(actions[j] == 5 &&
                        (intake[j] < 0) == bool(spoiled[site[j]]));
                    z.m.good += intake[j] > 0;
                    z.m.bad += intake[j] < 0;
                    m.positive += std::max(0, intake[j]);
                    m.negative += std::max(0, -intake[j]);
                    if (carrier) {
                        ++mark.decisions;
                        mark.good += intake[j] > 0;
                        mark.bad += intake[j] < 0;
                        mark.earned += std::max(0, intake[j]);
                        mark.lost += std::max(0, -intake[j]);
                    }
                    if (w.alive(j) && w.ids()[j] == id[j]) {
                        int delta = (energy[j] > old[j]) - (energy[j] < old[j]);
                        const bool delayed_input = resident_delay != (active && carrier);
                        auto& a = z.agents[j];
                        a.h = a.g.next(a.h, delayed_input ? lag[j] : delta, 0, true);
                        lag[j] = delta;
                    }
                }
                const auto& e = w.events[kCapacity+j];
                if (e.event_kind == 2) {
                    mark.birth(e, key);
                    z.birth(j, e, key, 0);
                    lag[j] = 0;
                }
            }
        }
        assert(long(w.header()[kBirthCount]) == z.m.births);
        assert(!w.header()[kMutationCount] && !z.m.mutations);
    }

    void compare(const State& ref, const Rig& rig) const {
        assert(!std::memcmp(ref.w.row, w.row, kStateBytes));
        for (int j=0; j<kCapacity; ++j) {
            auto& a = z.agents[j];
            auto& b = ref.agents[j];
            assert(a.h == b.h && a.g.copy[0] == b.g.copy[0] && a.g.copy[1] == b.g.copy[1]);
            assert(a.born == b.born && a.bred == b.bred);
        }
        assert(z.m.births == ref.m.births && z.m.breeders == ref.m.breeders);
        assert(z.m.good == ref.m.good && z.m.bad == ref.m.bad);
        const auto& q = rig.m;
        assert(m.t == q.t && m.decisions == q.decisions && m.bad_sites == q.bad_sites);
        assert(m.gathers == q.gathers && m.risky_attempts == q.risky_attempts);
        assert(m.positive == q.positive && m.negative == q.negative);
        for (int k=0; k<3; ++k)
            assert(m.previous[k] == q.previous[k] && m.after[k] == q.after[k]);
    }

    void emit(unsigned seed, unsigned host, const char* name, bool tagged) {
        int carriers=0, copies=0;
        for (int j=0; j<kCapacity; ++j) if (w.alive(j)) {
            const auto id = w.ids()[j];
            assert(id > kInitialPopulation);
            const auto pair = mark.pair.at(id);
            copies += (pair & 1) + (pair >> 1);
            carriers += pair != 0;
        }
        std::cout << seed << ',' << host << ',' << name << ',' << z.live()
                  << ',' << z.m.births << ',' << z.m.breeders << ',' << z.m.mutations
                  << ',' << m.t << ',' << m.decisions << ',' << m.bad_sites << ',' << m.gathers
                  << ',' << m.risky_attempts << ',' << z.m.good << ',' << z.m.bad
                  << ',' << m.positive << ',' << m.negative;
        for (auto v : m.previous) std::cout << ',' << v;
        for (auto v : m.after) std::cout << ',' << v;
        for (auto v : {long(copies),long(carriers),mark.founder_credits,mark.credits,
                       mark.transmitted,mark.decisions,mark.good,mark.bad,mark.earned,mark.lost})
            std::cout << ',' << (tagged ? v : 0L);
        std::cout << '\n';
    }
};

void study(unsigned seed, unsigned host, bool replay) {
    auto source = std::make_unique<State>(seed, Env{1,1,1,96});
    Rig training{};
    WorldRisk original(seed, 8);
    for (int level : {128,224,288,320,352,384})
        training.play(*source, original, 2400, level, 8, own, false);
    auto garden = transplant(*source, host, entire);
    const WorldRisk risk(host, 8);
    for (bool slow : {false,true}) {
        auto pure = std::make_unique<State>(*garden);
        Rig rig{};
        rig.play(*pure, risk, horizon, 384, 0, slow ? delayed : own, true);
        Competition tag(*garden);
        tag.run(risk, slow, false);
        tag.compare(*pure, rig);
        tag.emit(seed, host, slow ? "delayed" : "own", false);
        if (replay && seed == 1070000009u) {
            // Complete substitution must replicate the opposite background.
            Competition all(*garden);
            std::fill(all.mark.pair.begin()+1, all.mark.pair.end(), 3);
            all.run(risk, !slow, true);
            all.compare(*pure, rig);
        }
        if (!replay) {
            tag.emit(seed, host, slow ? "tag_delayed" : "tag_own", true);
            Competition active(*garden);
            active.run(risk, slow, true);
            active.emit(seed, host, slow ? "rare_own" : "rare_delayed", true);
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    unsigned i;
    if (argc != 2 || !(std::cin >> i) || i >= 96) return 2;
    const bool replay = std::string_view(argv[1]) == "--replay";
    if (!replay && std::string_view(argv[1]) != "--fresh") return 2;
    study(1070000009u + 2113u*i,
          replay ? 1080000021u + 2143u*i : 1130000009u + 2153u*i, replay);
    return std::cout.flush() ? 0 : 1;
}
