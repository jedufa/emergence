// Independent recording of the original-field IR continuation. No lineage tags.
#include "../../../opening/long.cpp"

namespace {
struct Capture : LongWatch {
    std::FILE* children;
    Capture(const LongWatch& w, std::FILE* births, std::FILE* events)
        : LongWatch(w), children(births) { recorder.events = events; }
    void birth(Arena& z, int j, const LifecycleEventRow& e, uint2 key) {
        LongWatch::birth(z, j, e, key);
        put(children, &e.agent_id);
        for (const auto& strand : z.genes[j].copy) {
            put(children, &strand.size);
            put(children, strand.bases.data(), strand.bases.size());
        }
    }
};

void record(const Arena& z, std::string name) {
    auto* out = std::fopen(name.c_str(), "wbx");
    assert(out);
    boundary(z, out, out);
    if (std::fclose(out)) std::abort();
}
}

int main() {
    constexpr unsigned seed = 4082144908u;
    auto z = create(seed, bare, true, false, Rule{0,6,24,24,8,false,false,0});
    initialize(*z, seed, true);
    const Habitat env(seed, interleaved, 2, limit, 60);
    gate::duration = 2400;
    LongWatch source("prefix", nullptr);
    source.pool = true;
    for (int i = 1; i <= 24; ++i)
        window(seed, "pool128", *z, source, env, "source", i, nullptr);
    source.pool = false;
    record(*z, "source");

    // Apply the published list once. The Python check separately reconstructs
    // the expected post-edit strands from the original individuals.
    unsigned uid;
    int side, k, previous, value;
    while (std::cin >> uid >> side >> k >> previous >> value) {
        const int j = z->by_id.at(uid);
        assert(z->w.alive(j) && z->w.ids()[j] == uid && (side == 0 || side == 1));
        auto& locus = z->genes[j].copy[side].bases.at(k);
        assert(locus == previous && value != previous && std::abs(value) <= 3);
        locus = Allele(value);
    }
    assert(std::cin.eof());
    for (int j = 0; j < kCapacity; ++j) if (z->w.alive(j)) {
        auto& net = z->net[j];
        const auto& h = z->record[j];
        net.express(z->genes[j], false);
        for (int age = std::min(h.age, net.size()); age > 0; --age)
            net.step(h.back(age), limit);
    }
    record(*z, "census0");
    auto* births = std::fopen("offspring", "wbx");
    auto* events = std::fopen("events", "wbx");
    assert(births && events);
    Capture tape(source, births, events);
    for (int i = 1; i <= 4; ++i) {
        window(seed, "pool128", *z, tape, env, "hard", i, nullptr);
        record(*z, "census"+std::to_string(i));
    }
    return std::fclose(births) || std::fclose(events) || !std::cout.flush();
}
