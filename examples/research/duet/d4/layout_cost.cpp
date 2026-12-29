// Cost per access on a synthetic, actor-free W32 row. Build via layout_cost.py.
#include "layout.hpp"
#include <chrono>
#include <ctime>

namespace {
constexpr unsigned sample_key=3957669562u, map_key=0xd4ca1000u;
constexpr int count=12, queries=256;
static_assert(kSites==1024 && sizeof(Habitat)==sizeof(d4::Environment));

struct Arm {
    const char* name;
    bool slow,hidden;
    unsigned season;
    int geometry;  // -1 direct Environment, 0..3 as in structure.cpp
    unsigned rate=8;
};
constexpr Arm arms[count]={
    {"baseline",false,false,0,-1}, {"slow",true,false,0,-1},
    {"hidden",false,true,0,-1}, {"seasons",false,false,64,-1},
    {"fixed",true,true,0,-1}, {"seasonal_fixed",true,true,64,-1},
    {"table_fixed",true,true,0,0}, {"scattered",true,true,0,1},
    {"rotating",true,true,0,2}, {"rotating_scattered",true,true,0,3},
    {"both17",true,true,0,3,17}, {"both17_seasonal",true,true,64,3,17}
};

struct Row {
    alignas(64) std::uint8_t data[kStateBytes]{};
    auto* header() {return field<std::uint64_t>(data,kHeaderOffset);}
    Row() {
        header()[kRngKey]=sample_key;
        header()[kWorldUid]=1;
        header()[kRngEpoch]=3;
        for (int i=0;i<kSites;++i) field<std::uint8_t>(data,kTerrainOffset)[i]=i%4;
    }
    int step(int i,std::uint64_t t,uint2 key) {
        auto* stock=field<std::uint16_t>(data,kResourceOffset);
        stock[i]=(i+t)&63;
        field<std::uint16_t>(data,kWasteOffset)[i]=(i+t)&127;
        update_site(data,i,t,key,memory::mask,nullptr,false);
        return stock[i];
    }
};

// Untimed. Recover the exact rank through the public predicate at each probe.
template<class Env>
std::uint64_t probes(const Env& env) {
    std::uint64_t v=0;
    Row row;
    for (unsigned t:{0,1,7,8,16,17,63,64,2047,2048,4351,4352,57599,57600,71999}) {
        auto key=rng_tick_key(row.header(),t);
        for (int i:{0,1,2,7,8,30,31,32,63,64,143,513,701,992,1023}) {
            int lo=0,hi=1024;
            while (hi-lo>1) {
                int mid=(lo+hi)/2;
                if (env.spoiled(i,t,mid)) hi=mid;
                else lo=mid;
            }
            v=v*1000003u+lo*128+row.step(i,t,key);
        }
    }
    return v;
}

struct Mark {
    std::clock_t cpu=std::clock();
    std::chrono::steady_clock::time_point wall=std::chrono::steady_clock::now();
    void since(const Mark& a) const {
        assert(cpu>a.cpu && wall>a.wall);
        std::cout<<','<<(cpu-a.cpu)*1000000000LL/CLOCKS_PER_SEC
                 <<','<<std::chrono::duration_cast<std::chrono::nanoseconds>(wall-a.wall).count();
    }
};

template<class Env>
void trial(const Env& env,const Arm& arm,int rep,int pos,int ticks,std::uint64_t& reference) {
    if (!rep) reference=probes(env);
    Row row;
    const std::uint64_t start=57600-ticks/2;
    std::uint64_t food=0,bad=0;
    const Mark begin;
    for (auto t=start;t<start+ticks;++t) {
        const auto key=rng_tick_key(row.header(),t);
        for (int i=0;i<kSites;++i) food+=row.step(i,t,key);
    }
    const Mark middle;
    for (auto t=start;t<start+ticks;++t) {
        for (int j=0;j<queries;++j)
            bad+=env.spoiled((73*j+31*t)&1023,t,t<57600 ? 144 : 384);
    }
    const Mark end;
    if (!rep) return;
    std::cout<<rep<<','<<pos<<','<<arm.name<<','<<arm.slow<<','<<arm.hidden<<','
             <<arm.season<<','<<arm.geometry<<','<<arm.rate<<','<<ticks*kSites<<','
             <<ticks*queries<<','<<food<<','<<bad<<','<<reference<<','<<sizeof(env);
    middle.since(begin);
    end.since(middle);
    std::cout<<'\n';
}
}

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    const int ticks=std::stoi(argv[1]);
    if (ticks<128 || ticks>4096 || ticks%128) return 2;
    std::cout<<kStateBytes<<' '<<sizeof(d4::Config)<<' '<<sizeof(Habitat)<<' '
             <<sizeof(Layout)<<' '<<sizeof(Layout::sites)+sizeof(Layout::order)+sizeof(Layout::inverse)
             <<' '<<sizeof(std::array<unsigned,6>)<<' '<<sizeof(std::array<unsigned,2>)<<'\n';
    std::cout<<"round,position,arm,regen,hidden,period,geometry,rate,updates,queries,food,bad,"
               "probe,env_bytes,update_cpu,update_wall,quality_cpu,quality_wall\n";
    std::uint64_t reference[count]{};
    // Even Williams square. Round zero warms up every arm and checks tables.
    for (int rep=0;rep<=count;++rep) for (int pos=0;pos<count;++pos) {
        int idx=rep ? (rep-1+(pos%2 ? (pos+1)/2 : count-pos/2))%count : pos;
        const auto& a=arms[idx];
        d4::configure({map_key,a.slow,a.hidden,a.season});
        if (a.geometry<0) {
            d4::Environment env(sample_key);
            trial(env,a,rep,pos,ticks,reference[idx]);
        } else {
            Layout env(sample_key,a.geometry&1,a.geometry&2,a.rate,!rep);
            trial(env,a,rep,pos,ticks,reference[idx]);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
