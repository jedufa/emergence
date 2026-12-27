#pragma once
// Same transport, training budget, native laws, transfer and milestones as
// recovery.cpp. Only the time courses of the two risks differ.
#include "../flux.hpp"

namespace {
using namespace duet;
static_assert(n == 3);
using Curve = std::array<int,20>;
constexpr Curve baseline_a{256,256,256,256,256,256, 640,640,640,640,
                           576,576,576,576,576, 704,704,704,704,704};
constexpr Curve baseline_b{0,0,0,0,0,0, 0,0,0,0, 288,288,288,288,288, 576,576,576,576,576};
constexpr Curve smooth{96,112,128,144,160,176, 208,240,272,304,
                       352,400,448,496,544, 608,672,736,800,864};
constexpr Curve coarse{136,136,136,136,136,136, 256,256,256,256,
                       448,448,448,448,448, 736,736,736,736,736};
constexpr Curve early{192,208,224,240,256,272, 304,336,368,400,
                      432,464,496,528,560, 624,688,752,816,880};
constexpr Curve lead{192,224,256,288,320,352, 400,448,496,544,
                     576,608,640,672,704, 752,800,848,896,944};
constexpr Curve lag{0,0,0,0,0,0, 64,96,128,160, 208,256,304,352,400, 480,560,640,720,800};
constexpr Curve later{0,0,0,0,0,0, 0,0,0,0, 80,160,240,320,400, 480,560,640,720,800};
constexpr Curve gate{256,256,256,256,256,256, 640,640,640,640,
                     704,704,704,704,704, 752,800,848,896,944};
// Four additional probes chosen after the first eight schedules were under way.
constexpr Curve dip_a{256,256,256,256,256,256, 640,640,640,640,
                      576,512,448,384,352, 416,480,576,672,800};
constexpr Curve dip_b{0,0,0,0,0,0, 0,0,0,0, 96,176,240,304,352, 416,480,576,672,800};
constexpr Curve hold{144,144,144,144,144,144, 224,224,224,224,
                     320,320,320,320,320, 480,480,480,672,672};
constexpr Curve skewed(int delta, bool alternate=false) {
    auto x = smooth;
    for (int i=0; i<20; ++i) {
        x[i] += (alternate && (i/2)%2) ? -delta : delta;
    }
    return x;
}
struct Schedule {
    const char* name;
    Curve a, b;
};
constexpr Schedule transport{"transport", baseline_a, baseline_b};
constexpr Schedule both_hold{"both_hold", hold, hold};
constexpr Schedule schedules[]{
    transport,
    {"both_smooth", smooth, smooth},
    {"both_coarse", coarse, coarse},
    {"both_early", early, early},
    {"a_leads", lead, lag},
    {"a_later_b", lead, later},
    {"a_gate", gate, later},
    {"b_leads", lag, lead},
    {"a_dip", dip_a, dip_b},
    both_hold,
    {"a_skew", skewed(96), skewed(-96)},
    {"alternate", skewed(96,true), skewed(-96,true)},
};

struct Study {
    unsigned seed, host;
    int a, b;
    void record(State& z, const char* path, const char* stage, int lowest) const {
        std::cout << seed << ',' << host << ',' << a << ',' << b << ',' << path;
        z.emit(stage);
        long total=0,local=0,empty=0;
        auto* waste=field<std::uint16_t>(z.w.row,kWasteOffset);
        for (int j=0;j<kSites;++j) total+=waste[j];
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            local+=waste[z.w.positions()[j]];
            empty+=field<std::uint16_t>(z.w.row,kResourceOffset)[z.w.positions()[j]]==0;
        }
        std::cout << ',' << total << ',' << local << ',' << empty << ','
                  << z.w.header()[kNextAbsoluteTick] << ',' << lowest << '\n';
    }
    static void block(State& z, const Trial& q, int ticks, int& lowest) {
        assert(q.ticks == 1 && q.cleanup == 0);
        for (int k=0; k<ticks && z.live(); ++k) {
            ecology::diffuse(field<std::uint16_t>(z.w.row,kWasteOffset),4);
            z.advance(q);
            lowest=std::min(lowest,z.live());
        }
    }
    std::unique_ptr<State> train(const Schedule& schedule) const {
        auto z=std::make_unique<State>(seed,Env{1,a,b,96});
        const int boundary[]={6,10,15,20,24};
        const char* stages[]={"warm","first","add","rise","hard"};
        for (int s=0; s<5; ++s) {
            z->reset();
            int lowest=z->live();
            const int start=s==0 ? 0 : boundary[s-1];
            for (int i=start; i<boundary[s] && z->live(); ++i) {
                const int ra=s<4 ? schedule.a.at(i) : 1024;
                const int rb=s<4 ? schedule.b.at(i) : 1024;
                block(*z,Trial{1,ra,rb,8,0},600,lowest);
            }
            record(*z,schedule.name,stages[s],lowest);
        }
        return transplant(*z,host,entire);
    }
    void test(const State& fresh, const Schedule& schedule, const char* name, int mu,
              int disruption=0, int da=0, int db=0) const {
        auto g=std::make_unique<State>(fresh);
        const Trial q{1,1024,1024,mu,0,disruption==1,disruption==2,disruption==3,mu==0,da,db};
        const auto early=std::string(name)+"_start";
        for (int ticks : {1800,5400}) {
            g->reset();
            int lowest=g->live();
            block(*g,q,ticks,lowest);
            record(*g,schedule.name,ticks==1800 ? early.c_str() : name,lowest);
        }
    }
};
}
