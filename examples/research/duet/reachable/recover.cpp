// Curve 3 only. Read out every recipient before it experiences its first tick.
#include "../model.hpp"
#include <fstream>
namespace {
using namespace duet;
static_assert(n == 4 && loci == 52 && !(laws & kRandomTies));

Hidden state(int code) {
    Hidden h{};
    for (int& v : h) { v = code % 3 - 1; code /= 3; }
    return h;
}

void export_founders(State& donor, State& host, unsigned host_seed, const char* path) {
    World ordinary(host_seed);
    auto& w = host.w;
    std::vector<int> slots;
    for (int j = 0; j < kCapacity; ++j) if (donor.w.alive(j)) slots.push_back(j);
    assert(host.live() == kInitialPopulation && w.header()[kNextAbsoluteTick] == 0);
    const auto key = rng_tick_key(w.header(), 0);
    auto* energy = field<std::int16_t>(w.row, kEnergyOffset);
    std::ofstream out(path);
    for (int j = 0; j < kCapacity; ++j) {
        assert(w.alive(j) == ordinary.alive(j));
        if (!w.alive(j)) continue;
        assert(ordinary.ids()[j] == w.ids()[j] && ordinary.positions()[j] == w.positions()[j]);
        assert(field<std::int16_t>(ordinary.row,kEnergyOffset)[j] == energy[j]);
        const auto draw = counter_rng32(key, 0x71cf07u, w.ids()[j], 0, 0);
        const int parent = slots.empty() ? j : slots.at(high_product(draw, unsigned(slots.size())));
        const auto& g = host.agents[j].g;
        const auto* original = slots.empty() ? ordinary.row : donor.w.row;
        assert(host.agents[j].h == Hidden{});
        out << w.ids()[j] << ',' << (slots.empty() ? 0 : donor.w.ids()[parent]);
        for (int h : {0, 1}) {
            assert(g.copy[h] == (slots.empty() ? Copy{} : donor.agents[parent].g.copy[h]));
            for (int k = 0; k < kPolicyLoci; ++k)
                assert(field<std::int8_t>(original,kPolicyAllelesOffset)[policy_allele_index(h,k,parent)] ==
                       field<std::int8_t>(w.row,kPolicyAllelesOffset)[policy_allele_index(h,k,j)]);
            for (int k = 0; k < kTraitLoci; ++k)
                assert(field<std::int16_t>(original,kTraitAllelesOffset)[trait_allele_index(h,k,parent)] ==
                       field<std::int16_t>(w.row,kTraitAllelesOffset)[trait_allele_index(h,k,j)]);
            for (auto v : g.copy[h]) out << ',' << int(v);
        }
        // State codes have four trits, unit 0 least significant. Within
        // each state, input codes 0..3 mean GG, GB, BG and BB respectively.
        out << ',';
        for (int s = 0; s < 81; ++s) for (int i = 0; i < 4; ++i) {
            const auto next = g.next(state(s), (i & 2 ? -1 : 1) * host.env.map_a,
                                               (i & 1 ? -1 : 1) * host.env.map_b);
            int code = 0;
            for (int k = n-1; k >= 0; --k) code = 3*code + next[k] + 1;
            out << code/10 << code%10;
        }
        const auto saved = energy[j];
        for (int e = 8; e <= 56; e += 8) {
            energy[j] = e;
            out << ',';
            for (int s = 0; s < 81; ++s) {
                int extra[kActions];
                g.scores(state(s), host.env.gain, extra);
                out << controller_action(w.row, j, laws, key, 0, extra);
            }
        }
        energy[j] = saved;
        out << '\n';
    }
    assert(out.flush());
}
} // namespace

int main(int argc, char** argv) {
    using namespace duet;
    unsigned i;
    if (argc != 2 || !(std::cin >> i) || i >= 96) return 2;
    const unsigned seed = 930000023 + 2053*i, host = 940000027 + 2069*i;
    const int a = 1 - 2*int(i%2), b = 1 - 2*int(i/2%2);
    auto donor = std::make_unique<State>(seed, Env{3, a, b, 96});
    auto stage = [&](State& s, int curve, const char* name, Trial t) {
        s.reset();
        s.advance(t);
        std::cout << seed << ',' << host << ',' << a << ',' << b << ',' << curve;
        s.emit(name);
        std::cout << '\n';
    };
    stage(*donor,-1,"warm",   {4800, 32,224,2,1});
    stage(*donor,-1,"first",  {3600,128,320,2,1});
    stage(*donor,-1,"add",    {5400,224,416,2,1});
    stage(*donor,-1,"middle", {5400,368,560,2,1});
    stage(*donor, 3,"extra",  {9600,496,592,2,1});
    stage(*donor, 3,"rise",   {3600,672,672,2,1});
    stage(*donor, 3,"hard",   {2400,1024,1024,2,1});
    auto garden = transplant(*donor, host, entire);
    export_founders(*donor, *garden, host, argv[1]);
    stage(*garden,3,"intact",{1800,1024,1024,0,1,false,false,false,true});
    return std::cout.flush() ? 0 : 1;
}
