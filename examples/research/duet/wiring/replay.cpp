// Replay just the three surviving simultaneous-development cases. Emit a
// complete founder census before measuring transfer or applying lesions.
#include "../model.hpp"
#include <fstream>

namespace {
using namespace duet;
static_assert((n == 3 || n == 4) && !(laws & kRandomTies));

void founders(State& donor, State& host, unsigned host_seed) {
    auto& w = host.w;
    std::ofstream genes("copies.csv"), native("native.csv");
    std::ofstream source("source.csv"), transitions("transitions.csv");
    source << "slot,uid";
    for (int h : {0, 1})
        for (int i = 0; i < loci; ++i) source << ",c" << h << "_" << i;
    source << '\n';
    for (int slot = 0; slot < kCapacity; ++slot) {
        source << slot << ',' << donor.w.ids()[slot];
        for (const auto& copy : donor.agents[slot].g.copy)
            for (auto v : copy) source << ',' << int(v);
        source << '\n';
    }
    transitions << "uid,state,GG,GB,BG,BB\n";
    genes << "slot,uid,source";
    for (int h : {0, 1})
        for (int i = 0; i < loci; ++i) genes << ",c" << h << "_" << i;
    genes << '\n';
    native << "uid,energy,rest,north,east,south,west,gather,attack,actions\n";
    assert(donor.live() == kCapacity && host.live() == kInitialPopulation);
    assert(w.header()[kNextAbsoluteTick] == 0);
    const auto key = rng_tick_key(w.header(), 0);
    auto* energy = field<std::int16_t>(w.row, kEnergyOffset);
    // Verify the independent host setup and every transplanted allele.
    World blank(host_seed);
    for (int j = 0; j < kCapacity; ++j) {
        assert(w.alive(j) == blank.alive(j));
        if (!w.alive(j)) continue;
        assert(blank.positions()[j] == w.positions()[j] && blank.ids()[j] == w.ids()[j]);
        assert(energy[j] == field<std::int16_t>(blank.row, kEnergyOffset)[j]);
        const auto& g = host.agents[j].g;
        const auto draw = counter_rng32(key, 0x71cf07u, w.ids()[j], 0, 0);
        const int parent = high_product(draw, kCapacity); // all donor slots are live
        assert(host.agents[j].h == Hidden{});
        genes << j << ',' << w.ids()[j] << ',' << donor.w.ids()[parent];
        for (int h : {0, 1}) {
            assert(g.copy[h] == donor.agents[parent].g.copy[h]);
            for (auto v : g.copy[h]) genes << ',' << int(v);
            for (int l = 0; l < kPolicyLoci; ++l)
                assert(field<std::int8_t>(w.row,kPolicyAllelesOffset)[policy_allele_index(h,l,j)] ==
                       field<std::int8_t>(donor.w.row,kPolicyAllelesOffset)[policy_allele_index(h,l,parent)]);
            for (int l = 0; l < kTraitLoci; ++l)
                assert(field<std::int16_t>(w.row,kTraitAllelesOffset)[trait_allele_index(h,l,j)] ==
                       field<std::int16_t>(donor.w.row,kTraitAllelesOffset)[trait_allele_index(h,l,parent)]);
        }
        genes << '\n';
        const auto saved = energy[j];
        for (int e = 8; e <= 56; e += 8) {
            energy[j] = e;
            native << w.ids()[j] << ',' << e;
            // Recover each relative score from the first integer boost that
            // wins. A tie favors the smaller action index. Check every
            // possible hidden state against the actual native controller.
            const int winner = controller_action(w.row, j, laws, key);
            int base[kActions]{};
            for (int k = 0; k < kActions; ++k) {
                if (k != winner) {
                    int boost[kActions]{};
                    int lo = 0, hi = 1 << 20;
                    while (hi - lo > 1) {
                        boost[k] = (lo + hi) / 2;
                        if (controller_action(w.row, j, laws, key, 0, boost) == k) hi = boost[k];
                        else lo = boost[k];
                    }
                    base[k] = (k > winner) - hi;
                }
                native << ',' << base[k];
            }
            native << ',';
            for (int i = 0; i < (n == 3 ? 27 : 81); ++i) {
                Hidden h{};
                int code = i;
                for (auto& v : h) { v = code % 3 - 1; code /= 3; }
                if (e == 8) {
                    transitions << w.ids()[j] << ',' << i;
                    for (int bits = 0; bits < 4; ++bits) {
                        auto next = g.next(h, (bits & 2 ? -1 : 1) * host.env.map_a,
                                              (bits & 1 ? -1 : 1) * host.env.map_b);
                        int encoded = 0;
                        for (int k = n-1; k >= 0; --k) encoded = 3*encoded + next[k]+1;
                        transitions << ',' << encoded;
                    }
                    transitions << '\n';
                }
                int extras[kActions];
                g.scores(h, host.env.gain, extras);
                const int actual = controller_action(w.row, j, laws, key, 0, extras);
                for (int a = 0; a < kActions; ++a) extras[a] += base[a];
                assert(std::max_element(extras, extras+kActions) - extras == actual);
                native << actual;
            }
            native << '\n';
        }
        energy[j] = saved;
    }
    assert(genes.flush() && native.flush() && source.flush() && transitions.flush());
}

void remove(Genes& g, int unit, int edge) {
    for (auto& c : g.copy) {
        if (edge >= 0) c[rec + edge] = 0;
        if (unit < 0) continue;
        c[unit] = c[unit+n] = 0;
        for (int j = 0; j < n; ++j) c[rec+unit*n+j] = c[rec+j*n+unit] = 0;
        for (int a = 0; a < kActions; ++a) c[out+a*n+unit] = 0;
    }
}
} // namespace

int main() {
    using namespace duet;
    unsigned seed;
    if (!(std::cin >> seed) || !(seed == 824002170 || (seed == 824004323 && n == 4))) return 2;
    const int a = seed == 824002170 ? -1 : 1;
    auto s = std::make_unique<State>(seed, Env{3, a, -a, 96});
    const auto run = [](State& state, Trial t, const std::string& label) {
        state.reset();
        state.advance(t);
        std::cout << n;
        state.emit(label.c_str());
        std::cout << '\n';
    };
    run(*s, {4800,128,128,4,1}, "warm");
    run(*s, {3600,224,224,4,1}, "first");
    run(*s, {5400,320,320,4,1}, "add");
    run(*s, {5400,512,416,4,1}, "middle");
    run(*s, {3600,704,640,4,1}, "rise");
    run(*s, {2400,1024,1024,4,1}, "hard");
    const auto host_seed = seed + 10000000;
    auto host = transplant(*s, host_seed, entire);
    founders(*s, *host, host_seed);
    auto branch = [&](const std::string& label, int unit = -1, int edge = -1, int shift = 0) {
        auto path = std::make_unique<State>(*host);
        for (auto& x : path->agents) remove(x.g, unit, edge);
        run(*path, {1800,1024,1024,0,1,label=="noise_a",label=="noise_b",label=="cut",true,0,shift},
            label);
    };
    for (auto label : {"intact","noise_a","noise_b","cut"}) branch(label);
    branch("B2", -1, -1, -1);
    branch("B4", -1, -1, 1);
    for (int i = 0; i < n; ++i) {
        branch("u"+std::to_string(i), i);
        for (int j = 0; j < n; ++j)
            branch("r"+std::to_string(i)+std::to_string(j), -1, i*n+j);
    }
    return std::cout.flush() ? 0 : 1;
}
