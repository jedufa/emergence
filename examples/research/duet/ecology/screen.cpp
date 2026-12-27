// Replay the first 16 Duet sources, then change only recipient ecology.
#include "ecology.hpp"

namespace {
using namespace ecology;
static_assert(n == 3);
}

int main() {
    unsigned seed, host;
    int a, b;
    if (!(std::cin >> seed >> host >> a >> b)) return 2;
    auto donor = std::make_unique<State>(seed, Env{1, a, b, 96});
    for (auto q : {Trial{3600,256,0,8,1}, Trial{2400,640,0,8,1}, Trial{3000,576,288,8,1},
                   Trial{3000,704,576,8,1}, Trial{2400,1024,1024,8,1}}) {
        donor->reset();
        donor->advance(q);
    }
    std::cout << seed << ',' << host << ',' << a << ',' << b;
    donor->emit("hard");
    std::cout << '\n';
    auto founders = transplant(*donor, host, entire);
    const auto test = [&](const char* name, Layout layout, int divisor, int cleanup, int noise = 0, unsigned draw = 0) {
        auto z = std::make_unique<State>(*founders);
        arrange(*z, layout, host + 808001u + draw);
        Budget budget(*z);
        const Trial q{1, 1024, 1024, 0, cleanup, noise == 1, noise == 2, false, true};
        for (int t = 1; t <= 7200; ++t) {
            if (z->live()) budget.step(*z, q, divisor);
            if (t % 450 != 0 && t != 90 && t != 180) continue;
            std::cout << seed << ',' << host << ',' << a << ',' << b;
            z->emit(name);
            std::cout << ',' << t << ',' << z->w.header()[kNextAbsoluteTick] << ',' << divisor;
            budget.emit();
            std::cout << '\n';
        }
    };
    test("intact", scattered, 0, 1);
    test("ordinary", scattered, 0, 0);
    test("compact", compact, 0, 0);
    test("pairs", pairs, 0, 0);
    test("squares", squares, 0, 0);
    test("lines", lines, 0, 0);
    test("grid", grid, 0, 0);
    for (int d : {64, 32, 16, 8, 4}) test("transport", scattered, d, 0);
    // Keep site-time hazards fixed when scrambling one signal at a time.
    test("noise_a", scattered, 8, 0, 1);
    test("noise_b", scattered, 8, 0, 2);
    // Additional controls after inspecting the first screen.
    test("noise_a", scattered, 4, 0, 1);
    test("noise_b", scattered, 4, 0, 2);
    for (unsigned draw = 1; draw <= 5; ++draw) {
        const auto label = "shuffle" + std::to_string(draw);
        test(label.c_str(), shuffled, 0, 0, 0, draw);
    }
    return std::cout.flush() ? 0 : 1;
}
