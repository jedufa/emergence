// Run one matched origin per process. All test branches start with either
// a copied training endpoint or a fresh W32 world with a sampled chromosome pair.
#include "stream.hpp"
#include <memory>

namespace {
using namespace stream;
constexpr int training = 3600, test = 1800, gain = 96, rate = 16;
static_assert(units == 2);
struct Source {
    const char* name;
    Mode mode;
    int strength;
    int decay;
};
constexpr Source sources[] = {
    {"selected", evolve, 256, 1}, {"baseline", evolve, 256, 0},
    {"noise", sham, 256, 1}, {"benign", evolve, 0, 1},
    {"no_feedback", reactive, 256, 1}, {"immediate", evolve, 1024, 1}
};

// Count changes in real native actions over 8 histories and 7 energy values,
// holding all other inputs fixed. No change to world state after this probe.
std::array<long, 3> probe(State& s, int mapping, bool feedback) {
    std::array<long, 3> sums{};
    auto* energy = field<std::int16_t>(s.w.row, kEnergyOffset);
    const auto key = rng_tick_key(s.w.header(), 0);
    for (int j = 0; j < kCapacity; ++j) if (s.w.alive(j)) {
        const auto& g = s.agents[j].g;
        const auto saved = energy[j];
        for (int history = 0; history < 8; ++history) {
            Hidden h{};
            for (int lag = 2; lag >= 0; --lag)
                h = update(g, h, (history >> lag) & 1 ? 1 : -1, feedback);
            int offsets[kActions];
            for (int a = 0; a < kActions; ++a) offsets[a] = gain * adjust(g, h, a);
            for (int e = 8; e <= 56; e += 8) {
                energy[j] = std::int16_t(e);
                if (controller_action(s.w.row, j, laws, key, 0, offsets) == 5)
                    for (int lag = 0; lag < 3; ++lag)
                        sums[lag] += mapping * ((history >> lag) & 1 ? 1 : -1);
            }
        }
        energy[j] = saved;
    }
    return sums;
}

std::unique_ptr<State> transplant(State& donor, unsigned host) {
    auto garden = std::make_unique<State>(host);
    garden->begin();
    std::vector<int> slots;
    for (int i = 0; i < kCapacity; ++i) if (donor.w.alive(i)) slots.push_back(i);
    assert(int(slots.size()) == donor.live());
    const auto key = rng_tick_key(garden->w.header(), 0);
    for (int i = 0; i < kCapacity; ++i) if (garden->w.alive(i) && !slots.empty()) {
        const auto draw = counter_rng32(key, 0x71cf07u, garden->w.ids()[i], 0, 0);
        const int parent = slots[high_product(draw, unsigned(slots.size()))];
        garden->agents[i].g = donor.agents[parent].g;
        assert(garden->agents[i].h == Hidden{});
    }
    return garden;
}

struct Origin {
    unsigned seed, host;
    int mapping;

    void run(Source src) const {
        auto donor = std::make_unique<State>(seed);
        donor->begin();
        donor->decay = src.decay;
        donor->advance(training, {2, src.strength, gain, rate, mapping}, src.mode);
        auto garden = transplant(*donor, host);
        auto normal = probe(*garden, mapping, true);
        auto disabled = probe(*garden, mapping, false);
        assert(disabled[1] == 0 && disabled[2] == 0);
        auto emit = [&](const char* name, State& s) {
            std::cout << seed << ',' << host << ',' << mapping << ',' << src.name << ',' << name;
            for (const auto& values : {normal, disabled})
                for (const long x : values) std::cout << ',' << x;
            s.report();
            std::cout << '\n';
        };
        emit("train", *donor);
        emit("start", *garden);
        auto branch = [&](const char* name, State& state, Mode mode, int decay = 0,
                          int shift = 0, int mu = 0, int strength = 1024,
                          bool freeze = false) {
            auto path = std::make_unique<State>(state);
            path->begin();
            path->decay = decay;
            path->freeze_native = freeze;
            path->advance(test, {2, strength, gain, mu, mapping, shift}, mode);
            emit(name, *path);
            return path;
        };
        branch("host", *garden, src.mode == reactive ? reactive : evolve);
        branch("host_clean", *garden, src.mode == reactive ? reactive : evolve, 1);
        if (src.mode == evolve && src.decay && src.strength == 256) {
            auto intact = branch("intact", *donor, evolve, 1);
            branch("cut", *donor, cut, 1);
            branch("unrelated", *donor, scramble, 1);
            branch("inverted", *donor, reverse, 1);
            branch("withdraw", *donor, evolve);
            auto mutating = branch("mutating", *donor, evolve, 1, 0, rate);
            branch("steady", *donor, evolve, 1, 0, rate, 256);
            branch("host_cut", *garden, cut);
            branch("host_unrelated", *garden, scramble);
            branch("host_one", *garden, evolve, 0, -1);
            branch("host_three", *garden, evolve, 0, 1);
            branch("host_blank", *garden, mute);
            branch("clean_cut", *garden, cut, 1);
            branch("clean_one", *garden, evolve, 1, -1);
            branch("clean_three", *garden, evolve, 1, 1);
            for (int mu : {0, rate}) {
                auto final_host = transplant(mu ? *mutating : *intact, host);
                normal = probe(*final_host, mapping, true);
                disabled = probe(*final_host, mapping, false);
                emit(mu ? "ongoing_start" : "late_start", *final_host);
                branch(mu ? "ongoing" : "late", *final_host, evolve);
                if (mu) continue;
                branch("late_cut", *final_host, cut);
                branch("late_one", *final_host, evolve, 0, -1);
                branch("late_three", *final_host, evolve, 0, 1);
                branch("late_unrelated", *final_host, scramble);
                branch("late_clean", *final_host, evolve, 1);
                branch("frozen", *final_host, evolve, 0, 0, 0, 1024, true);
                branch("frozen_cut", *final_host, cut, 0, 0, 0, 1024, true);
            }
        } else {
            // Keep each comparison's own history. In particular, never
            // restore feedback to the control trained without recurrence.
            branch("intact", *donor, src.mode, src.decay);
            if (src.mode == sham || src.strength == 0) {
                // Now give these control populations the same full signal
                // for the last 1,800 ticks. Do random variants suffice?
                auto full = branch("full_signal", *donor, evolve, 1);
                auto garden2 = transplant(*full, host);
                normal = probe(*garden2, mapping, true);
                disabled = probe(*garden2, mapping, false);
                emit("late_start", *garden2);
                branch("late", *garden2, evolve);
            }
        }
    }
};
}

int main() {
    Origin input{};
    if (!(std::cin >> input.seed >> input.host >> input.mapping)) return 2;
    for (auto src : sources) input.run(src);
    return std::cout.flush() ? 0 : 1;
}
