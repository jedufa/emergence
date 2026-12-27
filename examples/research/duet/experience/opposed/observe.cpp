// Replay the centered pair source and inspect the actual recipient at tick zero.
#include "../report.hpp"

namespace {
static_assert(n == 3 && loci == 36 && kActions == 7 && kInitialPopulation == 256);
static_assert(int(centered_pair) == 2);

// Independently exercise the controller at the unit-step boundary, for both
// directions and every ternary hidden state. A large common offset also
// excludes an unequal pair that only works close to the centering value.
unsigned audit(const Genes& g) {
    unsigned possible = 7, proved = 0;
    for (int i=0; i<n; ++i) {
        const int a=g.get(i), b=g.get(i+n);
        int radius=0;
        for (int j=0; j<n; ++j) radius += std::abs(g.get(rec+i*n+j));
        if (a == -b && std::abs(b) > radius) proved |= 1u << i;
    }
    for (int index=0; index<27; ++index) {
        const Hidden h{index%3-1, index/3%3-1, index/9-1};
        for (int base : {32, 32766}) for (int direction : {-1,1}) {
            int old=scale_energy(base+(direction<0),centered_pair);
            int next=scale_energy(base+(direction>0),centered_pair);
            const auto update=pair_update(g,h,old,next,own,false);
            for (int i=0; i<n; ++i) {
                const int b=g.get(i+n);
                if (!b || update[i] != direction*((b>0)-(b<0))) possible &= ~(1u<<i);
            }
        }
    }
    assert(possible == proved);
    return proved;
}

struct Replay : Reporter {
    void run() const {
        auto z=std::make_unique<State>(seed,Env{1,1,1,96});
        Rig r{};
        WorldRisk risk(seed,length);
        for (int level : {128,224,288,320,352,384}) {
            r.play(*z,risk,2400,level,mu,own,false,0,false,4,31,Economy{30,true,15},centered_pair);
            record(*z,r,("2_"+std::to_string(level)).c_str(),{},true);
        }
        auto garden=transplant(*z,host,entire);
        auto& world=garden->w;
        assert(world.header()[kNextAbsoluteTick] == 0 && garden->live() == kInitialPopulation);
        std::vector<int> slots;
        for (int j=0; j<kCapacity; ++j) if (z->w.alive(j)) slots.push_back(j);
        assert(int(slots.size()) == z->live());
        const auto key=rng_tick_key(world.header(),0);
        for (int j=0; j<kCapacity; ++j) if (world.alive(j)) {
            const auto id=world.ids()[j];
            const auto& g=garden->agents[j].g;
            assert(garden->agents[j].h == Hidden{});
            std::uint64_t donor=0;
            if (!slots.empty()) {
                const auto pick=counter_rng32(key,0x71cf07u,id,0,0);
                const int slot=slots.at(high_product(pick,unsigned(slots.size())));
                donor=z->w.ids()[slot];
                for (int h : {0,1}) assert(g.copy[h] == z->agents[slot].g.copy[h]);
            } else assert(g.copy[0] == Copy{} && g.copy[1] == Copy{});
            std::cout << seed << ',' << host << ',' << id << ',' << donor << ',' << audit(g);
            for (const auto& c : g.copy) for (auto v : c) std::cout << ',' << int(v);
            std::cout << '\n';
        }
    }
};
}
int main() {
    Replay r{};
    if (!(std::cin >> r.seed >> r.host)) return 2;
    r.mu=8;
    r.length=8;
    r.run();
    return std::cout.flush() ? 0 : 1;
}
