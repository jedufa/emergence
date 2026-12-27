#pragma once
#include "environment.hpp"
namespace {
void matched(Arena& w,bool source,int part) {
    long eligible=0,older=0,newer=0,both=0;
    if (source && part>=22 && w.live()) {
        alignas(64) std::uint8_t shadow[kStateBytes];
        std::memcpy(shadow,w.w.row,kStateBytes);
        const auto tick=w.w.header()[kNextAbsoluteTick];
        const auto key=rng_tick_key(w.w.header(),tick);
        ecology::diffuse(field<std::uint16_t>(shadow,kWasteOffset),4);
        for (int i=0;i<kSites;++i)
            (void)update_site(shadow,i,tick,key,memory::mask,nullptr,false);
        for (int j=0;j<kCapacity;++j) if (w.w.alive(j)) {
            const auto& net=w.net[j];
            const auto& h=w.record[j];
            if (h.age<3) continue;
            const auto e=h.back(1);
            assert(e==field<std::int16_t>(shadow,kEnergyOffset)[j]);
            if (e-5<1 || e+7>limit) continue;
            ++eligible;
            int values[128];
            h.replay(net,limit,values,128);
            assert(std::equal(net.h.begin(),net.h.end(),values));
            auto gather=[&](int gain) {
                auto copy=h;
                copy.value[(h.age-3)%128]=e+2;
                copy.value[(h.age-2)%128]=e+1+gain;
                copy.replay(net,limit,values,128);
                int extra[kActions];
                net.scores(values,w.env.gain,extra);
                return controller_action(shadow,j,memory::mask,key,0,extra)==5;
            };
            const bool first=gather(6),last=gather(-6);
            if (net.size()<2) assert(first==last);
            older+=first && !last;
            newer+=last && !first;
            both+=last && first;
        }
    }
    std::cout << ',' << eligible << ',' << older << ',' << newer << ',' << both;
}
}
