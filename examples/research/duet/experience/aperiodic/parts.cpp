// Mix only equal-width hidden circuits and readouts on common inputs.
// No constructed inputs or combinations are advanced through a real world.
#include "environment.hpp"

namespace {
constexpr unsigned selected=3810240179u;
using Bins=std::array<std::vector<int>,7>;
using Source=std::unique_ptr<Arena>;
Source train(int source) {
    Birth trace(false);
    auto pop=founders(selected,trace);
    Irregular habitat(selected,source ? Timing::two : Timing::one);
    Test t;
    t.inspect=true;
    for (int i=0;i<24;++i) {
        play(*pop,habitat,2400,144,true,t,trace);
        trace.audit(*pop);
    }
    assert(pop->live()==kCapacity && pop->w.header()[kNextAbsoluteTick]==57600);
    return pop;
}

Bins shuffled(Bins bins,int source,int step) {
    // Step 0 selects the width-balanced sets. Steps 1 to 4 shuffle readouts.
    for (int width=0;width<=6;++width) {
        auto& order=bins[width];
        const auto initial=order;
        for (int i=int(order.size())-1;i>0;--i) {
            const auto v=counter_rng32({selected,1u},0x71d2a3u,2*width+source,i,step);
            std::swap(order[i],order[high_product(v,i+1)]);
        }
        assert(std::is_permutation(order.begin(),order.end(),initial.begin()));
    }
    return bins;
}

struct PartTallies {
    int older{},recent{},gather[4]{};
    void add(Arena& context,const Pair& internal,const Pair& output) {
        assert(internal.size()==output.size());
        Circuit net;
        net.express(internal,false);
        for (int i=0;i<net.size();++i)
            for (int a=0;a<kActions;++a)
                net.units[i].out[a]=output.get(motor(i,a));
        const auto key=rng_tick_key(context.w.header(),0);
        auto* row=context.w.row;
        for (int e:{24,40,56,72,88,104}) {
            int score[4][kActions];
            std::array<int,6> signs[4]{};
            for (int g=0;g<4;++g) {
                const int x=(g&2) ? -6 : 6,y=(g&1) ? -6 : 6;
                std::fill(net.h.begin(),net.h.end(),0);
                for (int i=0;i<4;++i) net.step(e+2-x-y,limit);
                net.step(e+1-y,limit);
                net.step(e,limit);
                for (int j=0;j<net.size();++j) signs[g][j]=sgn(net.h[j]);
                net.scores(net.h.data(),96,score[g]);
            }
            older+=(signs[0]!=signs[2])+(signs[1]!=signs[3]);
            recent+=(signs[0]!=signs[1])+(signs[2]!=signs[3]);
            for (int k=0;k<8;++k) {
                const int slot=17*k;
                field<std::int16_t>(row,kEnergyOffset)[slot]=std::int16_t(e);
                for (int g=0;g<4;++g)
                    gather[g]+=controller_action(row,slot,memory::mask,key,0,score[g])==5;
            }
        }
    }
};
}

int main() {
    Source src[2]={train(0),train(1)};
    Birth trace(false);
    auto context=founders(1050000013u,trace);
    auto* row=context->w.row;
    ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
    const auto key=rng_tick_key(context->w.header(),0);
    for (int site=0;site<kSites;++site)
        (void)update_site(row,site,0,key,memory::mask,nullptr,false);
    Bins full[2],kept[2];
    for (int source:{0,1}) {
        for (int j=0;j<kCapacity;++j) full[source][src[source]->genes[j].size()].push_back(j);
        kept[source]=shuffled(full[source],source,0);
    }
    for (int i=0;i<=6;++i) {
        const auto n=std::min(full[0][i].size(),full[1][i].size());
        for (auto& arm:kept) arm[i].resize(n);
    }
    auto measure=[&](const char* treatment,int rep,int h,int m,const Bins& hidden,const Bins& output) {
        for (int width=0;width<=6;++width) {
            const auto n=hidden[width].size();
            assert(n==output[width].size());
            PartTallies tally{};
            for (std::size_t j=0;j<n;++j) {
                const auto& g=src[h]->genes[hidden[width][j]];
                const auto& motor=src[m]->genes[output[width][j]];
                assert(g.size()==width && motor.size()==width);
                tally.add(*context,g,motor);
            }
            std::cout << treatment << ',' << rep << ',' << h << ',' << m << ',' << width
                      << ',' << n << ',' << tally.older << ',' << tally.recent;
            for (int v:tally.gather) std::cout << ',' << v;
            std::cout << '\n';
        }
    };
    for (int i:{0,1}) measure("full",0,i,i,full[i],full[i]);
    for (int i:{0,1}) measure("kept",0,i,i,kept[i],kept[i]);
    for (int k=1;k<=4;++k) {
        Bins out[2]={shuffled(kept[0],0,k),shuffled(kept[1],1,k)};
        for (int h:{0,1}) for (int m:{0,1}) measure("mixed",k,h,m,kept[h],out[m]);
    }
    return std::cout.flush() ? 0 : 1;
}
