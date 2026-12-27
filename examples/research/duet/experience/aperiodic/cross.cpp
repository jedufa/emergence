// Carry two exposure histories into each of two identical exogenous futures.
#include "garden.hpp"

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

void episode(unsigned seed,const string& initial,const string& future,std::ostream* assay) {
    Birth trace(false);
    Irregular habitat(seed,initial=="one" ? Timing::one : Timing::two);
    auto z=founders(seed,trace);
    Test t;
    t.inspect=true;
    auto measure=[&](Arena& w,Birth& a,Irregular& env,const string& name,int part) {
        std::cout << seed << ',' << initial << ',' << name << ',' << part;
        record(w,a,env,name=="source",part,t,matched);
    };
    for (int i=1;i<=24;++i) measure(*z,trace,habitat,"source",i);
    if (assay) garden(*z,seed,initial,*assay);
    auto challenge=[&](Arena& w,Birth& a,const string& name) {
        Irregular env(seed,name=="one" ? Timing::one : Timing::two,true);
        for (int i=1;i<=4;++i) measure(w,a,env,name,i);
    };
    if (future=="both") {
        auto other=std::make_unique<Arena>(*z);
        auto h=trace;
        challenge(*other,h,"one");
    }
    challenge(*z,trace,future=="one" ? "one" : "two");
}
}

int main(int argc,char** argv) {
    unsigned seed;
    string initial,future;
    if (!(std::cin>>seed>>initial>>future) || (initial!="one" && initial!="two") ||
        (future!="one" && future!="two" && future!="both")) return 2;
    if (argc==2) {
        std::ofstream out(argv[1]);
        if (!out) return 2;
        episode(seed,initial,future,&out);
        if (!out.flush()) return 1;
    } else if (argc==1) episode(seed,initial,future,nullptr);
    else return 2;
    return std::cout.flush() ? 0 : 1;
}
