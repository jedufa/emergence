#pragma once
#include "environment.hpp"
#include <fstream>

namespace {
// A static decision panel. The living source is const and only its
// chromosome copies and native expressed policy enter the reconstruction.
void garden(const Arena& source,unsigned seed,const string& name,std::ostream& out) {
    Birth mask(false);
    auto reference=founders(1050000013u,mask);
    alignas(64) std::uint8_t row[kStateBytes];
    std::memcpy(row,reference->w.row,kStateBytes);
    const auto key=rng_tick_key(reference->w.header(),0);
    ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
    for (int site=0;site<kSites;++site)
        (void)update_site(row,site,0,key,memory::mask,nullptr,false);
    const auto* evolved=field<std::int32_t>(source.w.row,kExpressedPolicyOffset);
    const auto* prepared=field<std::int32_t>(reference->w.row,kExpressedPolicyOffset);
    auto* test=field<std::int32_t>(row,kExpressedPolicyOffset);
    int count=0,tally[2][4]{};
    for (int j=0;j<kCapacity;++j) if (source.w.alive(j)) {
        ++count;
        Circuit net;
        net.express(source.genes[j],false);
        assert(net.size()<=6 && net.size()==source.net[j].size());
        for (int e:{24,40,56,72,88,104}) {
            int score[4][kActions];
            for (int group=0;group<4;++group) {
                const int x=(group&2) ? -6 : 6,y=(group&1) ? -6 : 6;
                std::fill(net.h.begin(),net.h.end(),0);
                for (int i=0;i<4;++i) net.step(e+2-x-y,limit);
                net.step(e+1-y,limit);
                net.step(e,limit);
                net.scores(net.h.data(),source.env.gain,score[group]);
            }
            for (int k=0;k<8;++k) {
                const int slot=17*k;
                field<std::int16_t>(row,kEnergyOffset)[slot]=std::int16_t(e);
                for (int fixed:{0,1}) {
                    for (int a=0;a<kActions;++a) for (int g=0;g<4;++g) {
                        auto pos=expressed_policy_index(a,g,slot);
                        test[pos]=fixed ? prepared[pos] : evolved[expressed_policy_index(a,g,j)];
                        if (g==3) assert((test[pos]&0x00ff0000)==0);
                    }
                    bool gathered[4];
                    for (int g=0;g<4;++g) {
                        gathered[g]=controller_action(row,slot,memory::mask,key,0,score[g])==5;
                        tally[fixed][g]+=gathered[g];
                    }
                    if (net.size()<3) {
                        assert(gathered[0]==gathered[2] && gathered[1]==gathered[3]);
                        if (net.size()<2) assert(gathered[0]==gathered[1]);
                    }
                }
            }
        }
    }
    for (int fixed:{0,1}) {
        out << seed << ',' << name << ',' << (fixed ? "fixed" : "own")
            << ',' << count << ',' << count*48;
        for (int v:tally[fixed]) out << ',' << v;
        out << '\n';
    }
}
}
