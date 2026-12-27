// Exploratory stress test. Ordinary mutation and circuit mutation stay on
// until the end. Only waste removal changes after the shared hard challenge.
#include "stream.hpp"
#include <memory>

int main() {
    using namespace stream;
    unsigned seed;
    int mapping;
    if (!(std::cin >> seed >> mapping)) return 2;
    auto s = std::make_unique<State>(seed);
    s->decay = 1;
    s->begin();
    s->advance(3600, {2, 256, 96, 16, mapping}, evolve);
    const Settings full{2, 1024, 96, 16, mapping};
    const auto emit = [&](const char* arm, int after, State& path) {
        std::cout << seed << ',' << mapping << ',' << arm << ',' << after;
        path.report();
        std::cout << '\n';
    };
    emit("training", 0, *s);
    s->begin();
    s->advance(1800, full, evolve);
    emit("challenge", 0, *s);
#ifdef STREAM_RECOVERY_SCAN
    for (const std::string arm : {"extra", "half", "third", "fourth", "fifth", "ordinary"}) {
#else
    for (const std::string arm : {"extra", "half", "ordinary", "taper", "cut"}) {
#endif
        auto path = std::make_unique<State>(*s);
        path->begin();
        for (int step = 0; step < 12; ++step) {
            path->decay = arm == "ordinary" ? 0 : arm == "half" ? 2 :
                arm == "third" ? 3 : arm == "fourth" ? 4 : arm == "fifth" ? 5 :
                arm == "taper" ? (step < 2 ? 2 : step < 4 ? 4 : 0) : 1;
            path->advance(600, full, arm == "cut" ? cut : evolve);
            if (step == 2 || step == 5 || step == 11)
                emit(arm.c_str(), (step + 1) * 600, *path);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
