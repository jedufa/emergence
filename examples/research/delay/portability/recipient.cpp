// Reconstitute the network-only transfer directly from the living-slot census.
#include "../stream.hpp"
#include <memory>

namespace {
using namespace stream;
static_assert(units == 2);

void snapshot(State& s, unsigned seed, unsigned host, unsigned draw,
              int mapping, const std::string& arm, int stop) {
    // At extinction, retain cumulative counters but count no occupied sites.
    long food = 0, waste = 0, empty = 0;
    for (int j = 0; j < kCapacity; ++j) if (s.w.alive(j)) {
        const int site = s.w.positions()[j];
        const int units_here = field<std::uint16_t>(s.w.row, kResourceOffset)[site];
        food += units_here;
        waste += field<std::uint16_t>(s.w.row, kWasteOffset)[site];
        empty += units_here == 0;
    }
    std::cout << seed << ',' << host << ',' << draw << ',' << mapping << ',' << arm
              << ',' << stop << ',' << food << ',' << waste << ',' << empty;
    s.report();
    std::cout << '\n';
}
}  // namespace

int main() {
    unsigned seed, host, draw;
    int mapping, count;
    if (!(std::cin >> seed >> mapping >> count) || abs(mapping) != 1
        || count < 0 || count > kCapacity) return 2;
    std::vector<Genome> living(count);
    for (auto& g : living) {
        int code;
        if (!(std::cin >> code)) return 2;
        for (auto& copy : g.copy) for (auto& value : copy) {
            int v;
            if (!(std::cin >> v) || v < -3 || v > 3) return 2;
            value = std::int8_t(v);
        }
        if (mapping * exact(g) != code) return 2;
    }
    std::string arm;
    while (std::cin >> host >> draw >> arm) {
        if (arm != "replay" && arm != "ordinary" && arm != "fourth" && arm != "frozen")
            return 2;
        auto garden = std::make_unique<State>(host);
        auto& s = *garden;
        s.begin();
        s.decay = arm == "fourth" ? 4 : 0;
        s.freeze_native = arm == "frozen";
        const auto key = rng_tick_key_values(draw, s.w.header()[kWorldUid], 0);
        for (int j = 0; j < kCapacity; ++j) if (s.w.alive(j) && !living.empty()) {
            const auto v = counter_rng32(key, 0x71cf07u, s.w.ids()[j], 0, 0);
            s.agents[j].g = living[high_product(v, unsigned(living.size()))];
        }
        int last = 0;
        for (const int stop : {0, 200, 600, 1200, 1800}) {
            if (stop) s.advance(stop - last, {2, 1024, 96, 0, mapping}, evolve);
            snapshot(s, seed, host, draw, mapping, arm, stop);
            last = stop;
        }
    }
    return std::cout.flush() ? 0 : 1;
}
