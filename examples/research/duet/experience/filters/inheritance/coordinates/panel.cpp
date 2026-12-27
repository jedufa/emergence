// CPU-only experimental harness. Built by panel.py with two observer hooks.
#include "../../../opening/long.cpp"

namespace {
constexpr unsigned origin = 4082144908u;
using Tape = std::vector<std::array<unsigned,kCapacity>>;

void flip(growth::Pair& p) {
    // Includes zeros, inactive sensors and cancelled forward connections.
    for (auto& s : p.copy)
        for (int k = 0; k < int(s.bases.size()); ++k)
            if (swapped_address[k]) s.bases[k] = -s.bases[k];
}

void same(const growth::Pair& left, const growth::Pair& right) {
    for (int h : {0, 1})
        assert(left.copy[h].size == right.copy[h].size && left.copy[h].bases == right.copy[h].bases);
    assert(!std::memcmp(left.silent, right.silent, sizeof(left.silent)));
}

void edit(Arena& z) {
    int count;
    std::cin >> count;
    assert(count > 0);
    for (int i = 0; i < count; ++i) {
        int uid, h, k, old, value;
        std::cin >> uid >> h >> k >> old >> value;
        int j = z.by_id.at(uid);
        assert(std::cin && z.w.alive(j) && z.w.ids()[j] == unsigned(uid));
        auto& locus = z.genes[j].copy[h].bases.at(k);
        assert(locus == old && value != old && std::abs(value) <= 3);
        locus = Allele(value);
    }
}

void express(Arena& z, int j) {
    auto& net = z.net[j];
    net.express(z.genes[j], false);
    z.record[j].replay(net, limit, net.h.data(), 128);
}

struct Ancestry {
    int origin[2]{};
    bool switched[2]{};
    int parents[2]{};
};

struct WatchChoice : LongWatch {
    Tape& reference;
    bool record;
    Ancestry tags[kCapacity]{};
    long mixed{}, births{}, comparisons{};
    int diverged{}, who{}, which{-1}, before{-1}, after_action{-1};
    Ancestry observed{};

    WatchChoice(const LongWatch& w, Tape& tape, bool write)
        : LongWatch(w), reference(tape), record(write) {}

    void birth(Arena& z, int j, const LifecycleEventRow& e, uint2 key) {
        LongWatch::birth(z, j, e, key);
        const auto choice = counter_rng32(key, 0x71cf02u, e.agent_id, 0, 0);
        ++births;
        for (int h : {0, 1}) {
            const int parent = int(h ? e.parent_b_id : e.parent_a_id);
            const int p = z.by_id.at(parent);
            const int strand = (choice >> h) & 1;
            assert(p != j && z.w.ids()[p] == unsigned(parent));
            tags[j].parents[h] = parent;
            tags[j].origin[h] = tags[p].origin[strand];
            tags[j].switched[h] = tags[p].switched[strand];
            if (!z.rule.point)
                assert(z.genes[j].copy[h].bases == z.genes[p].copy[strand].bases);
        }
        mixed += tags[j].switched[0] != tags[j].switched[1];
    }

    // The chosen action tape is copied before slot reuse changes pedigree tags.
    // Index k stores decisions for the transition from clock 57600+k.
    void choices(std::uint64_t tick, const int* site, const std::uint64_t* id, const int* actions) {
        if (diverged) return;
        const auto k = tick - 57600;
        if (record) {
            assert(k == reference.size());
            reference.emplace_back();
        }
        auto& line = reference.at(k);
        for (int j = 0; j < kCapacity; ++j) {
            if (site[j] < 0) {
                if (!record) assert(!line[j]);
                continue;
            }
            assert(id[j] > 0 && id[j] < (1u<<28) && actions[j] >= 0 && actions[j] < 7);
            ++comparisons;
            if (record) line[j] = unsigned(id[j]*8 + actions[j]);
            else {
                assert((line[j] >> 3) == id[j]);
                if (int(line[j]&7u) != actions[j]) {
                    diverged = int(tick+1);
                    who = int(id[j]);
                    which = j;
                    before = int(line[j]&7u);
                    after_action = actions[j];
                    observed = tags[j];
                    break;
                }
            }
        }
    }

    void emit(unsigned key, const std::string& arm, bool same_end) const {
        std::cerr << key << ',' << arm << ',' << births << ',' << mixed << ',' << comparisons
                  << ',' << diverged << ',' << who << ',' << which << ',' << before << ',' << after_action;
        for (int i : {0, 1})
            std::cerr << ',' << observed.parents[i] << ',' << observed.origin[i] << ','
                      << int(observed.switched[i]);
        std::cerr << ',' << same_end << '\n';
    }
};

void compare_terminal(const Arena& ir, const Arena& global) {
    assert(!std::memcmp(ir.w.row, global.w.row, kStateBytes));
    for (int j = 0; j < kCapacity; ++j) if (ir.w.alive(j)) {
        auto p = global.genes[j];
        flip(p);
        same(p, ir.genes[j]);
        auto h = global.net[j].h;
        if (h.size() > 1) h[1] *= -1;
        assert(h == ir.net[j].h);
    }
}
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    swapped_address[input(1)] = swapped_address[link(1,0)] = true;
    for (int i = 0; i < kActions; ++i) swapped_address[motor(1,i)] = true;
    for (int i = 2; i < 6; ++i) swapped_address[link(i,1)] = true;

    auto ir = create(origin, bare, true, false, Rule{0,6,24,24,8,false,false,0});
    initialize(*ir, origin, true);
    const Habitat env(origin, interleaved, 2, limit, 60);
    gate::duration = 2400;
    LongWatch source(argv[1], nullptr);
    source.pool = true;
    for (int i = 1; i <= 24; ++i) window(origin, "pool128", *ir, source, env, "source", i, nullptr);
    source.pool = false;
    auto* out = std::fopen(argv[2], "wbx");
    if (!out) return 3;
    boundary(*ir, out, out);
    if (std::fclose(out)) return 4;
    auto local = std::make_unique<Arena>(*ir);
    edit(*ir);
    edit(*local);
    std::bitset<kCapacity> selected;
    for (int i = 0; i < 191; ++i) {
        unsigned uid;
        std::cin >> uid;
        const auto j = ir->by_id.at(uid);
        assert(ir->w.alive(j) && ir->w.ids()[j] == uid);
        selected.set(j);
    }
    assert(std::cin && selected.count() == 191);
    for (int j = 0; j < kCapacity; ++j) if (ir->w.alive(j)) {
        express(*ir, j);
        auto p = ir->genes[j];
        if (selected[j]) flip(p);
        same(p, local->genes[j]);
    }

    unsigned key;
    while (std::cin >> key) {
        const Habitat field(key, interleaved, 2, limit, 60);
        for (bool fixed : {true, false}) {
            Tape tape;
            tape.reserve(14400);
            std::unique_ptr<Arena> baseline;
            for (int mode = 0; mode < (fixed ? 3 : 4); ++mode) {
                reflected_steps = mode == 3;
                const char* names[] = {"IR", "local", "global", "reflected"};
                const std::string arm = std::string(fixed ? "fixed_" : "ordinary_") + names[mode];
                auto z = std::make_unique<Arena>(*ir);
                WatchChoice w(source, tape, mode == 0);
                if (fixed) z->rule.point = z->rule.grow = z->rule.shrink = 0;
                for (int j = 0; j < kCapacity; ++j) if (z->w.alive(j)) {
                    const bool toggle = mode >= 2 || (mode == 1 && selected[j]);
                    for (int s : {0, 1}) {
                        w.tags[j].switched[s] = toggle;
                        w.tags[j].origin[s] = 2*int(z->w.ids()[j])+s;
                    }
                    if (toggle) {
                        flip(z->genes[j]);
                        express(*z, j);
                    }
                    int score[7], before[7];
                    z->net[j].scores(z->net[j].h.data(), 96, score);
                    ir->net[j].scores(ir->net[j].h.data(), 96, before);
                    assert(std::equal(score, score+7, before));
                }
                for (int i = 1; i <= 4; ++i) {
                    std::cout << key << ',' << arm << ',';
                    window(origin, "pool128", *z, w, field, "hard", i, nullptr);
                }
                if (!w.diverged)
                    assert(tape.size() == z->w.header()[kNextAbsoluteTick]-57600);
                bool must_match = mode == 3 || (fixed && mode == 2);
                if (must_match) {
                    assert(!w.diverged);
                    compare_terminal(*baseline, *z);
                }
                w.emit(key, arm, must_match);
                std::cout.flush();
                if (mode == 0) baseline = std::move(z);
            }
        }
    }
    return std::cin.eof() && std::cout ? 0 : 5;
}
