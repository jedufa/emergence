// Withdrawal of supplemental waste clearance after two-sign acquisition.
#include "model.hpp"

namespace {
using namespace duet;
struct Study {
    unsigned seed, host;
    int a, b;
    void record(State& z, int arm, const std::string& stage) const {
        std::cout << seed << ',' << host << ',' << a << ',' << b << ',' << arm;
        z.emit(stage.c_str());
        long food=0,waste=0,empty=0,energy=0,total=0;
        auto* stock=field<std::uint16_t>(z.w.row,kResourceOffset);
        auto* trash=field<std::uint16_t>(z.w.row,kWasteOffset);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const int s=z.w.positions()[j];
            energy+=field<std::int16_t>(z.w.row,kEnergyOffset)[j];
            food+=stock[s];
            waste+=trash[s];
            empty+=stock[s]==0;
        }
        for (int j=0;j<kSites;++j) total+=trash[j];
        std::cout << ',' << food << ',' << waste << ',' << empty << ',' << energy << ','
                  << total << '\n';
    }
    void run() const {
        auto donor=std::make_unique<State>(seed,Env{1,a,b,96});
        for (auto q : {Trial{3600,256,0,8,1}, Trial{2400,640,0,8,1}, Trial{3000,576,288,8,1},
                       Trial{3000,704,576,8,1}, Trial{2400,1024,1024,8,1}}) {
            donor->reset();
            donor->advance(q);
        }
        record(*donor,-1,"hard");
        int arm;
        while (std::cin>>arm) {
            assert(0<=arm && arm<=8);
            auto z=std::make_unique<State>(*donor);
            const int rates[]={2,3,4,6,8,0};
            const int threshold = arm==6 ? 31 : arm==7 ? 38 : 30;
            const int mu = arm==3 ? 0 : arm==4 ? 2 : arm==5 ? 16 : 8;
            for (int k=0;k<6;++k) {
                const int cleanup = arm==0 ? 1 : arm==1 ? 0 : arm==8 ? 2 : rates[k];
                Trial q{2400,1024,1024,mu,cleanup,false,false,false,arm==3};
                q.minimum=threshold;
                z->reset();
                z->advance(q);
                record(*z,arm,"p"+std::to_string(k+1));
            }
            auto fresh=transplant(*z,host,entire);
            z->reset();
            z->advance({3600,1024,1024,0,0,false,false,false,true});
            record(*z,arm,"same");
            for (int j=0;j<4;++j) {
                auto p=std::make_unique<State>(*fresh);
                p->advance({1800,1024,1024,0,j==3?1:0,j==1,j==2,false,true});
                const char* labels[]={"intact","noise_a","noise_b","extra"};
                record(*p,arm,labels[j]);
                if (!j) {
                    p->advance({5400,1024,1024,0,0,false,false,false,true});
                    record(*p,arm,"extended");
                }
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
