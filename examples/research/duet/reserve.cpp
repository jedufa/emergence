// Separate the energy needed to be eligible to mate from actual transfer cost.
#include "model.hpp"

namespace {
using namespace duet;
struct Study {
    unsigned seed, host;
    int a, b;
    void record(State& z,int cutoff,int removal,int time) const {
        std::cout << seed << ',' << host << ',' << a << ',' << b << ',' << cutoff << ',' << removal;
        z.emit(std::to_string(time).c_str());
        long food=0,waste=0,empty=0,energy=0,sites=0,eligible=0;
        const auto* stock=field<std::uint16_t>(z.w.row,kResourceOffset);
        const auto* trash=field<std::uint16_t>(z.w.row,kWasteOffset);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const int site=z.w.positions()[j];
            const int e=field<std::int16_t>(z.w.row,kEnergyOffset)[j];
            energy+=e;
            eligible+=e>=cutoff;
            food+=stock[site];
            waste+=trash[site];
            empty+=stock[site]==0;
        }
        for (int k=0;k<kSites;++k) sites+=stock[k];
        std::cout << ',' << food << ',' << waste << ',' << empty << ',' << energy << ','
                  << eligible << ',' << sites << '\n';
    }
    void run() const {
        auto donor=std::make_unique<State>(seed,Env{1,a,b,96});
        for (auto q : {Trial{3600,256,0,8,1}, Trial{2400,640,0,8,1}, Trial{3000,576,288,8,1},
                       Trial{3000,704,576,8,1}, Trial{2400,1024,1024,8,1}}) {
            donor->reset();
            donor->advance(q);
        }
        record(*donor,30,1,0);
        auto fresh=transplant(*donor,host,entire);
        int cutoff,removal;
        while (std::cin>>cutoff>>removal) {
            auto z=std::make_unique<State>(*fresh);
            z->reset();
            int prev=0;
            for (int t:{200,600,1200,1800,3600}) {
                Trial q{t-prev,1024,1024,0,removal,false,false,false,true};
                q.minimum=cutoff;
                z->advance(q);
                record(*z,cutoff,removal,t);
                prev=t;
            }
        }
    }
};
}
int main() {
    Study s{};
    if (!(std::cin >> s.seed >> s.host >> s.a >> s.b)) return 2;
    s.run();
    return std::cout.flush() ? 0 : 1;
}
