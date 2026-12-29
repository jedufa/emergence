#pragma once
#include "observe.hpp"

namespace {
enum Reading { replay, one, two, three, six, constant, without_loss, without_gain, without_bite, count };

// Before the first different action the complete physical states match.
// Non-actors are represented by 255, including vacant slots.
std::uint8_t control[challenge][kCapacity];

struct Rescore : Census {
    int code;
    struct Clock {
        std::uint64_t id{};
        int age{},h[6]{};
    } clocks[kCapacity]{};
    long probes{}, altered{}, first{-1}, uid{-1}, before{-1}, after_action{-1}, amount{};
    int reference[kCapacity][kActions]{}, bite[kCapacity]{};
    bool different[kCapacity]{};
    long identity[kCapacity]{};
    Rescore(const Census& src,int c):Census(src),code(c) {
        pool=false;
        frozen=true;
        q={};
    }
    void charge(Arena& z,uint2 key,int* scores) {
        for (int j=0;j<kCapacity;++j) {
            different[j]=false;
            if (!z.w.alive(j)) continue;
            identity[j]=z.w.ids()[j];
            const auto& net=z.net[j];
            const auto& h=z.record[j];
            const int age=h.age;
            if (!age || !net.size()) continue;
            const int latest=h.back(1);
            bite[j]=h.amounts[(age-1)%2];
            int values[6]{},tmp[6]{};
            if (code==constant) {
                auto& c=clocks[j];
                if (c.id!=z.w.ids()[j]) c=Clock{z.w.ids()[j]};
                assert(c.age<age);
                while (c.age<age) {
                    net.apply(c.h,tmp,30,limit);
                    std::copy_n(tmp,net.size(),c.h);
                    ++c.age;
                }
                std::copy_n(c.h,net.size(),values);
            } else if (code>=one && code<=six) {
                const int depth=code==six ? 6 : code;
                for (int lag=std::min(age,depth);lag>0;--lag) {
                    net.apply(values,tmp,h.back(lag),limit);
                    std::copy_n(tmp,net.size(),values);
                }
            } else {
                if (code!=replay && !(bite[j]<0 && (code==without_loss || code==without_bite))
                                 && !(bite[j]>0 && (code==without_gain || code==without_bite))) continue;
                const int x=code==replay ? latest : std::clamp(latest-bite[j],1,32767);
                net.apply(h.pre(1),values,x,limit);
                if (code==replay) assert(std::equal(net.h.begin(),net.h.end(),values));
            }
            ++probes;
            int* dest=scores+j*kActions;
            std::copy_n(dest,kActions,reference[j]);
            net.scores(values,z.env.gain,dest);
            different[j]=!std::equal(dest,dest+kActions,reference[j]);
            altered+=different[j];
        }
        Census::charge(z,key,scores);
    }
    void after(Arena& z,std::uint64_t tick) {
        assert(tick>=blocks*span && tick<blocks*span+challenge);
        const int t=tick-blocks*span;
        if (first<0) for (int j=0;j<kCapacity;++j) {
            const int a=start[j]<0 ? 255 : gate::action[j];
            if (code==replay) control[t][j]=a;
            else if (control[t][j]!=a) {
                assert(control[t][j]<kActions && a<kActions && different[j]);
                first=t; uid=identity[j]; before=control[t][j]; after_action=a; amount=bite[j];
                break;
            }
        }
        Census::after(z,tick);
    }
};
}
