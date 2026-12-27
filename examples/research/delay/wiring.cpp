// Read-only census. The replay must match the two locked population rows.
#include "stream.hpp"

int main() {
    using namespace stream;
    unsigned seed;
    int mapping;
    if (!(std::cin >> seed >> mapping)) return 2;
    State s(seed);
    s.decay = 1;
    for (int stop : {3600, 5400}) {
        s.begin();
        s.advance(stop == 3600 ? 3600 : 1800,
                  {2, stop == 3600 ? 256 : 1024, 96, stop == 3600 ? 16 : 0, mapping}, evolve);
        std::cout << seed << ',' << stop << ",0";
        s.report();
        std::cout << '\n';
        for (int j = 0; j < kCapacity; ++j) if (s.w.alive(j)) {
            const auto& g = s.agents[j].g;
            std::cout << seed << ',' << stop << ',' << s.w.ids()[j] << ',' << mapping * exact(g);
            for (const auto& copy : g.copy)
                for (const auto& value : copy) std::cout << ',' << int(value);
            std::cout << '\n';
        }
    }
    return std::cout.flush() ? 0 : 1;
}
