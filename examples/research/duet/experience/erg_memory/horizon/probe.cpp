// Linux host diagnostic. Reuse the repository adapters for CUDA intrinsics.
// No world transition, checkpoint, graphics driver or device is required.
#include "../../cuda/protocol.hpp"
#define EIEL_W32_DUET
#include "../../../../w32_host_lanes.hpp"
#undef EIEL_W32_DUET
#include <cstddef>
namespace {
unsigned __funnelshift_r(unsigned lo, unsigned hi, int bits) {
    return unsigned(((std::uint64_t(hi) << 32) | lo) >> (bits & 31));
}
}
#define __device__
#define __forceinline__ inline
#define __dp4a signed_dot
#include "../../cuda/final/frame.cuh"
#include "../../cuda/final/hot.cuh"
#include "../../cuda/final/board.cuh"
#include "../../cuda/final/policy.cuh"

#if !defined(FINAL_VECTOR) || !defined(FINAL_PRIVATE) || defined(FINAL_FRAME)
#error Compile with the vector4 flags in cuda/final/variants.py.
#endif

namespace {
using Hidden = std::array<int, mem::capacity>;
using Motors = std::array<int, kActions>;
using History = std::vector<int>;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Decision {
    Hidden hidden{};
    Motors adjustment{};
    int winner{-1};
    bool operator==(const Decision&) const = default;
};

using Pair = std::array<Decision, 2>; // intact, then intervention 4
duet::Overlay reference{}, packed{};
duet_hot::Scratch hot{};
alignas(64) std::uint8_t row[row_bytes]{}, tiled[row_bytes]{};

// Canonical native scoring reads four planes per action. Vector4 expects
// four contiguous words per slot. The tick-parity coefficient stays zero.
void policy(int j, std::mt19937* rng) {
    auto* canonical = field<int>(row, kExpressedPolicyOffset);
    auto* vectors = field<uint4>(tiled, kExpressedPolicyOffset);
    for (int a = 0; a < kActions; ++a) {
        std::int8_t w[kFeatures]{};
        if (rng) {
            for (auto& v : w) v = int((*rng)() % 17) - 8;
            w[14] = 0;
        } else {
            w[0] = a == 0; // +32 to rest, no other physical score
        }
        unsigned words[4];
        for (int g = 0; g < 4; ++g) {
            words[g] = pack_features(w, g);
            canonical[expressed_policy_index(a, g, j)] = int(words[g]);
        }
        vectors[a*kCapacity + j] = make_uint4(words[0], words[1], words[2], words[3]);
    }
}

// Read the same supplied balances along two paths. The canonical agent
// carries pre-launch history. Its hot scratch supplies only the last k steps.
Pair evaluate(const mem::Genes& genes, const History& x, int j, int k, bool poison=false) {
    const int age = int(x.size()), width = genes.size();
    check(k >= 0 && k <= age, "split");
    const unsigned tick = 58000 + j;
    const int r = j / kThreads;
    auto& a = packed.agent[j];
    auto& b = reference.agent[j];
    a = {};
    a.genes = genes;
    a.net.express(a.genes);
    if (poison) std::fill_n(a.values, 6, -30000);
    b = a;
    auto feed = [](duet::Agent& agent, int value) {
        agent.net.step(value);
        agent.values[agent.age++ % 6] = value;
    };
    for (int i = 0; i < age; ++i) {
        if (i < age-k) feed(a, x[i]);
        feed(b, x[i]);
    }
    const int site = 33;
    field<std::uint16_t>(row, kPositionOffset)[j] = site;
    field<std::uint64_t>(row, kAgentIdOffset)[j] = 1001+j;
    field<std::uint64_t>(row, kHeaderOffset)[kNextAbsoluteTick] = tick;
    auto* occ = field<std::uint16_t>(row, kOccupancyOffset);
    occ[site] = j;
    set_alive(field<std::uint32_t>(row, kAliveWordsOffset), j);
    Frame frame(row);
    frame.update(j, age-k, 80);
    frame.energy[j] = a.age ? x[a.age-1] : 30;
    for (auto& values : hot.values) values[j] = poison ? -29000 : 0;
    hot.load(packed, j, tick-k);
    Working cache{};
    if (poison && !a.age) {
        // The previous occupant left active rows, hidden values and motors.
        // An age-zero update has to discard them before the first choice.
        mem::Net stale{};
        stale.width = mem::capacity;
        for (auto& h : stale.h) h = 367;
        for (auto& v : stale.out) v[5] = 3;
        hot.born(stale, j);
        cache.load(stale, j);
        cache.remember(packed, row, frame, j, true, tick-k-1, hot);
    } else {
        cache.load(a.net, j);
    }
    for (int i = age-k; i < age; ++i) {
        frame.update(j, i+1, 80);
        frame.energy[j] = x[i];
        cache.remember(packed, row, frame, j, true, tick-age+i, hot);
    }
    const auto state = cache.get(j);
    check(state.width() == width, "width");
    Hidden replay{};
    b.replay(replay.data(), false);
    for (int i = 0; i < width; ++i)
        check(state[i] == b.net.h[i] && replay[i] == b.net.h[i], "intact recurrence");

    Policy weights{};
    weights.load(tiled, j, r);
    Pair results;
    for (int alt : {0, 1, 0}) {
        packed.item.intervention = reference.item.intervention = 4*alt;
        const bool replace = alt && age >= 3 && width >= 3;
        const auto scoring = replace ? hot.replay(a, j, age, tick, state) : state;
        Decision observed;
        b.replay(observed.hidden.data(), replace);
        for (int i = 0; i < width; ++i)
            check(scoring[i] == observed.hidden[i], "scoring history");
        reference.tally[j] = {};
        duet::scores(reference, j, false, observed.adjustment.data());
        const auto motors = hot.motors(j, scoring, width);
        for (int m = 0; m < kActions; ++m) {
            const unsigned v = m < 4 ? motors.x : motors.y;
            const int delta = int((v >> (8*(m&3))) & 255) - 64;
            check(delta*96 == observed.adjustment[m], "motor adjustment");
        }
        observed.winner = controller_action(row, j, 0, {}, 0, observed.adjustment.data());
        const int chosen = decide<false>(packed, tiled, j, frame, cache, state, hot, tick,
                                         weights, Cell::read(row, site, tick), occ, r);
        check(chosen == observed.winner, "winner");
        const auto after = cache.get(j);
        check(((after.c >> 23) & 255) == reference.tally[j].altered, "altered tally");
        for (int i = 0; i < width; ++i)
            check(after[i] == state[i] && b.net.h[i] == state[i], "persistent state");
        if (!alt && results[1].winner != -1) check(observed == results[0], "restoration");
        results[alt] = observed;
    }
    clear_alive(field<std::uint32_t>(row, kAliveWordsOffset), j);
    occ[site] = kEmpty;
    return results;
}

mem::Genes delay(int width, bool cut=false) {
    mem::Genes genes{};
    genes.reset(width);
    auto* c = genes.copy[0].bases;
    c[mem::input(0)] = 1;
    for (int i = 1; i < width-1; ++i) c[mem::link(i,i-1)] = 1;
    c[mem::input(width-1)] = 1;
    c[mem::link(width-1,width-2)] = cut ? 0 : -1;
    c[mem::motor(width-1, 0)] = -1;
    c[mem::motor(width-1, 5)] = 1;
    return genes;
}

void witness(int width, int suffix, const char* label, bool cut=false) {
    constexpr int j = 311;
    policy(j, nullptr);
    for (int prior : {27, 39}) {
        History x{34, prior};
        x.insert(x.end(), suffix, 32);
        const auto genes = delay(width, cut);
        const Pair result = evaluate(genes, x, j, 2);
        // Same history completely before, inside and straddling a launch.
        for (int k = 0; k <= int(x.size()); ++k)
            check(evaluate(genes, x, j, k) == result, "witness launch split");
        for (int alt = 0; alt <= 1; ++alt) {
            const auto& d = result[alt];
            const int expected = cut ? 32 :
                (suffix >= width || (alt && width == 3)) ? 0 : 32-prior;
            check(d.hidden[width-1] == expected, "delay unit");
            Motors scores = d.adjustment;
            scores[0] += 32;
            const int target = expected > 0 ? 5 : 0;
            check(d.winner == target, "witness action");
            for (int a = 0; a < kActions; ++a)
                check(a == target || scores[a] < scores[target], "witness tie");
            std::cout << "witness " << label << ' ' << prior << ' ' << alt << ' '
                      << d.hidden[width-1] << ' ' << d.winner << ' ' << scores[0]
                      << ' ' << scores[5] << '\n';
        }
    }
}

mem::Genes sample(int width, std::mt19937& rng) {
    mem::Genes genes{};
    genes.reset(width);
    for (auto& strand : genes.copy)
        for (int i = 0; i < mem::length(width); ++i)
            strand.bases[i] = int(rng()%7)-3;
    return genes;
}

void startup() {
    std::mt19937 rng(11034);
    int n = 0;
    for (int w = 0; w <= 6; ++w) {
        const auto genes = sample(w, rng);
        for (int age = 0; age <= 6; ++age) {
            const int j = (age%2)*256+w;
            policy(j, &rng);
            History x;
            for (int i = 0; i < age; ++i) x.push_back(30+i*i);
            const Pair expected = evaluate(genes, x, j, 0);
            if (age < 3 || w < 3) check(expected[0] == expected[1], "early substitution");
            for (int k = 0; k <= age; ++k) {
                check(evaluate(genes, x, j, k, true) == expected, "stale history");
                ++n;
            }
        }
    }
    std::cout << "startup " << n << '\n';
}

struct Counts { int state{}, adjustment{}, winner{}; };

void sweep() {
    std::mt19937 rng(20261228);
    auto balance = [&]() {
        constexpr int edges[]{1, 32, 1023, 32767};
        const unsigned r = rng();
        return r%8 < 4 ? edges[r%8] : 1+int(r%255);
    };
    for (int w = 0; w <= 6; ++w) for (int d = 1; d <= 6; ++d) {
        Counts changes[2]{};
        for (int j = 0; j < kCapacity; ++j) {
            const auto genes = sample(w, rng);
            policy(j, &rng);
            const int age = 13+j%8, k = j%7;
            History a(age), b(age);
            for (int i = 0; i < age; ++i) {
                a[i] = balance();
                b[i] = i < age-d ? balance() : a[i];
            }
            if (a[age-d-1] == b[age-d-1])
                b[age-d-1] = 1+a[age-d-1]%32767;
            const Pair left = evaluate(genes, a, j, k);
            const Pair right = evaluate(genes, b, j, k);
            for (int alt = 0; alt <= 1; ++alt) {
                const auto& x = left[alt];
                const auto& y = right[alt];
                auto& n = changes[alt];
                n.state += x.hidden != y.hidden;
                n.adjustment += x.adjustment != y.adjustment;
                n.winner += x.winner != y.winner;
                if (d >= w || (alt && w == 3 && d == 2))
                    check(x == y, "common-suffix bound");
            }
        }
        for (int alt = 0; alt <= 1; ++alt) {
            const auto& n = changes[alt];
            std::cout << "pairs " << w << ' ' << d << ' ' << alt << ' '
                      << kCapacity << ' ' << n.state << ' ' << n.adjustment << ' '
                      << n.winner << '\n';
        }
    }
}

// Follow-up. The third row is the difference C-B. Delaying it by three
// further updates in a width-six example makes the sixth row F-E.
mem::Genes differences(int width, bool silence=false) {
    mem::Genes genes{};
    genes.reset(width);
    auto* c = genes.copy[0].bases;
    c[mem::input(0)] = 1;
    for (int i = 1; i < width; ++i) c[mem::link(i,i-1)] = 1;
    c[mem::link(2,0)] = -1;
    c[mem::motor(2,5)] = width == 3 ? -1 : 2;
    c[mem::motor(2,0)] = -c[mem::motor(2,5)];
    if (width == 6 && !silence) {
        c[mem::motor(5,5)] = 1;
        c[mem::motor(5,0)] = -1;
    }
    return genes;
}

Pair observe(const mem::Genes& g, const History& x, int input, const char* label) {
    constexpr int j = 33;
    policy(j, nullptr);
    Pair pair = evaluate(g, x, j, 2);
    for (int alt = 0; alt <= 1; ++alt) {
        const auto& d = pair[alt];
        const int sixth = g.size() == 6 ? d.hidden[5] : 0;
        std::cout << "response " << label << ' ' << input << ' ' << alt << ' '
                  << d.hidden[2] << ' ' << sixth << ' ' << d.winner << ' '
                  << 32+d.adjustment[0] << ' ' << d.adjustment[5] << '\n';
    }
    return pair;
}

void follow_up() {
    for (int initial : {27, 39}) {
        const History x{34, initial, 32, 32, 32, 25, 30};
        observe(differences(6), x, initial, "masked");
        observe(differences(6, true), x, initial, "silent");
    }

    // Only two synthetic histories. No action feeds the next probe.
    const std::array<Pair, 2> response{
        observe(differences(3), {34, 39, 39}, 5, "reflex"),
        observe(differences(3), {34, 27, 27}, -7, "reflex")
    };
    constexpr unsigned key = 2738500000u;
    for (int lag : {2, 1}) {
        int n = 0, same = 0, good = 0, gather = 0, favorable = 0;
        int intact = 0, altered = 0, always = 0;
        for (int site = 0; site < kSites; ++site) {
            for (unsigned tick = 57616; tick < 57632; ++tick) {
                bool bad = duet::spoiled(key, site, tick, 384);
                bool prior = duet::spoiled(key, site, tick-lag, 384);
                int payoff = bad ? -7 : 5;
                const auto& pair = response[prior];
                ++n;
                same += prior == bad;
                good += !bad;
                gather += pair[0].winner == 5;
                favorable += pair[0].winner == 5 && !bad;
                intact += (pair[0].winner == 5)*payoff;
                altered += (pair[1].winner == 5)*payoff;
                always += payoff;
            }
        }
        std::cout << "food " << lag << ' ' << n << ' ' << same << ' ' << good << ' '
                  << gather << ' ' << favorable << ' ' << intact << ' ' << altered
                  << ' ' << always << '\n';
    }
}
} // namespace

int main() {
    auto* occ = field<std::uint16_t>(row, kOccupancyOffset);
    std::fill_n(occ, kSites, kEmpty);
    field<std::uint16_t>(row, kResourceOffset)[33] = 32;
    witness(6, 5, "baseline");
    witness(6, 5, "edge_cut", true);
    witness(6, 5, "edge_restored");
    witness(6, 6, "six_common");
    witness(3, 2, "third");
    startup();
    sweep();
    follow_up();
}
