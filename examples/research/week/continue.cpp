// Extend the frozen staged replication. Keep item.ticks fixed throughout.
// Changing it would move the start of scarcity and the mutation cutoff.
#include "reference.cpp"

int main() try {
    for (const auto& c : read_cases()) {
        if (c.prefix != 1500 || c.ticks != 3600 || c.gap != 1400)
            throw std::invalid_argument("expected the staged replication schedule");
        World w(unsigned(c.seed));
        Overlay study{};
        study.item = c;
        for (auto& m : study.agent) m.site = -1;
        for (const int after : {900, 1800, 3600, 7200}) {
            const auto target = test_tick(c) + after;
            while (w.header()[kNextAbsoluteTick] < target) {
                advance_reference_kernel(w.row, row_bytes, w.scratch, sizeof(w.scratch),
                    w.events, kEventRowsPerTick, &w.count, 1, kFullCapabilityMask | kBalancedTransfer,
                    30, nullptr, nullptr, nullptr, &study);
                if (w.header()[kStatus] != 0) throw std::runtime_error("CPU dispatch failed");
            }
            // Only the validator's copy needs the extended horizon.
            Overlay check = study;
            check.item.ticks = int(target) - c.prefix;
            if (!validate_world(w.row, &check)) throw std::runtime_error("CPU invariant failed");
            std::cout << after << ',';
            print_world(w.row, &study);
#ifdef W32_CONFIRM_CROSSOVER
            if (after == 3600) break;
#endif
        }
    }
    return std::cout.flush() ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
