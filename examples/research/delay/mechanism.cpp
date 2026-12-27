// Diagnostic factorial on new origins. Is extra cleanup still helpful
// when the native waste feature cannot influence any of the action scores?
#include "stream.hpp"
#include <memory>

namespace {
using namespace stream;
static_assert(units == 2);
void step_for(State& s, int ticks, Settings c, bool blind) {
    if (!blind) return s.advance(ticks, c, evolve);
    for (int t = 0; t < ticks && s.live(); ++t) {
        // Feature 9 is byte 1 of packed group 2. Clear the expressed
        // weight before each decision, including new agents. Both native
        // allele copies and the environmental waste dynamics are untouched.
        auto* policy = field<std::int32_t>(s.w.row, kExpressedPolicyOffset);
        for (int a = 0; a < kActions; ++a) {
            for (int j = 0; j < kCapacity; ++j) {
                auto& v = policy[expressed_policy_index(a, 2, j)];
                v = std::bit_cast<std::int32_t>(std::uint32_t(v) & 0xffff00ffu);
            }
        }
        s.advance(1, c, evolve);
    }
}

void sever(State& s, bool cross) {
    for (auto& agent : s.agents)
        for (auto& line : agent.g.copy)
            for (int i = 0; i < units; ++i)
                line[units + i * units + (cross ? 1 - i : i)] = 0;
}
}  // namespace

int main() {
    unsigned seed;
    int mapping;
    if (!(std::cin >> seed >> mapping)) return 2;
    for (int blind : {0, 1}) for (int cleanup : {0, 1}) {
        auto base = std::make_unique<State>(seed);
        base->decay = cleanup;
        base->begin();
        step_for(*base, 3600, {2, 256, 96, 16, mapping}, blind);
        const auto emit = [&](const char* arm, State& s) {
            std::cout << seed << ',' << mapping << ',' << blind << ',' << cleanup << ',' << arm;
            s.report();
            std::cout << '\n';
        };
        emit("train", *base);
        const auto branch = [&](const char* arm, int decay, int rate, int lesion = 0) {
            auto path = std::make_unique<State>(*base);
            path->begin();
            path->decay = decay;
            if (lesion) sever(*path, lesion == 1);
            step_for(*path, 1800, {2, 1024, 96, rate, mapping}, blind);
            emit(arm, *path);
        };
        branch("usual", 0, 0);
        branch("extra", 1, 0);
        if (cleanup && !blind) {
            branch("no_cross", 1, 0, 1);
            branch("no_self", 1, 0, 2);
            branch("ongoing", 0, 16);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
