// Use the recording helpers only. The build drops the earlier driver's main.
#include "../check/observe.cpp"

namespace {
struct VariantRecord : Capture {
    using Capture::Capture;
    unsigned child{}, tick{}, left{}, right{}, lhs{}, rhs{}, side{}, index{};
    int inherited{}, observed{};
    bool done{};

    void birth(Arena& z, int j, const LifecycleEventRow& e, uint2 key) {
        Capture::birth(z, j, e, key); // archive the complete unmodified child
        if (!child || e.agent_id != child) return;
        auto& genes = z.genes[j];
        unsigned choice = counter_rng32(key, 0x71cf02u, child, 0, 0);
        assert(!done && !z.record[j].age && e.absolute_tick == tick);
        assert(e.parent_a_id == left && e.parent_b_id == right);
        assert((choice & 1u) == lhs && ((choice >> 1) & 1u) == rhs && side <= 1);
        auto& base = z.genes[z.by_id.at(side ? right : left)].copy[side ? rhs : lhs];
        assert(base.bases.at(index) == inherited);
        for (const auto& strand : genes.copy) {
            int n, allele;
            if (!(std::cin >> n) || n != strand.size) std::abort();
            for (int v : strand.bases)
                if (!(std::cin >> allele) || allele != v) std::abort();
        }
        auto& site = genes.copy[side].bases.at(index);
        assert(site == observed && std::abs(inherited - observed) == 1);
        site = Allele(inherited);
        z.net[j].express(genes, false); // newborn, no stored balances yet
        done = true;
        auto* after = std::fopen("after", "wbx");
        assert(after);
        for (const auto& strand : genes.copy) {
            put(after, &strand.size);
            put(after, strand.bases.data(), strand.bases.size());
        }
        if (std::fclose(after)) std::abort();
    }
};
}

int main() {
    constexpr unsigned seed = 4082144908u;
    auto z = create(seed, bare, true, false, Rule{0,6,24,24,8,false,false,0});
    initialize(*z, seed, true);
    const Habitat env(seed, interleaved, 2, limit, 60);
    gate::duration = 2400;
    auto* early = std::fopen("early", "wbx");
    assert(early && !growth::point_mask);
    LongWatch source("prefix", early);
    source.pool = true;
    for (int i = 1; i <= 24; ++i)
        window(seed, "pool128", *z, source, env, "source", i, nullptr);
    if (std::fclose(early)) return 3;
    source.recorder.events = nullptr;
    source.pool = false;
    record(*z, "source");
    auto* births = std::fopen("offspring", "wbx");
    auto* events = std::fopen("events", "wbx");
    assert(births && events);
    VariantRecord w(source, births, events);
    if (!(std::cin >> w.child)) return 4;
    if (w.child && !(std::cin >> w.tick >> w.left >> w.right >> w.lhs >> w.rhs >>
                     w.side >> w.index >> w.inherited >> w.observed)) return 5;
    const Habitat field(3940316921u, interleaved, 2, limit, 60);
    growth::point_mask = 853;
    for (int i = 1; i <= 4; ++i) {
        window(seed, "pool128", *z, w, field, "hard", i, nullptr);
        record(*z, "census"+std::to_string(i));
    }
    assert(w.done == bool(w.child));
    return std::fclose(births) || std::fclose(events) || !std::cout.flush();
}
