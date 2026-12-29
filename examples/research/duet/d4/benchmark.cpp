// Build via d4.build.build(external_path, source="benchmark.cpp"). One worker.
// Repeated archived opening, no new assignments. Time only play(), including
// the common Loop audits and prefix writer directed to the null device.
#include "observe.hpp"
#include <chrono>
#include <ctime>

namespace {
constexpr unsigned fixture=3957669562u, field_key=0xd4ca1000u; // calibration slot zero
static_assert(sizeof(d4::Environment)==sizeof(Habitat));

// Compare the native state, living genomes and private histories across
// observers as well as repetitions. Keep D4 metrics out of the Loop comparison.
std::vector<unsigned char> expected[8], meters[8];
void identical(FILE* f,std::vector<unsigned char>& ref) {
    auto n=std::ftell(f);
    assert(n>0 && !std::fseek(f,0,SEEK_SET));
    std::vector<unsigned char> x(n);
    assert(std::fread(x.data(),1,x.size(),f)==x.size() && !std::fclose(f));
    if (ref.empty()) ref=x;
    else assert(ref==x);
}

// Same inputs even when the real trajectories go extinct at different ticks.
// Sweep stocks 0..63, one renewal per site and 256 fixed quality queries per
// step. Includes stock setup and accumulation. No decisions or births.
void sites(int rep,int mode) {
    const d4::Config c{field_key,bool(mode&1),bool(mode&2),mode&4 ? 64u : 0u};
    d4::configure(c);
    auto z=create(fixture,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,fixture,true);
    d4::Environment env(fixture);
    auto& w=z->w;
    auto* stock=field<std::uint16_t>(w.row,kResourceOffset);
    long food=0,bad=0;
    const auto start=std::clock();
    for (int t=0;t<span;++t) {
        const auto key=rng_tick_key(w.header(),t);
        for (int i=0;i<kSites;++i) {
            stock[i]=(i+t)&63;
            update_site(w.row,i,t,key,memory::mask,nullptr,false);
            food+=stock[i];
        }
    }
    const auto middle=std::clock();
    for (int t=0;t<span;++t) for (int j=0;j<kInitialPopulation;++j)
        bad+=env.spoiled(w.positions()[j],t,144);
    const auto stop=std::clock();
    static long totals[8][2]{};
    if (rep==1) { totals[mode][0]=food; totals[mode][1]=bad; }
    assert(food==totals[mode][0] && bad==totals[mode][1] && stop>middle && middle>start);
    std::cout<<rep<<','<<c.regen<<','<<c.hidden<<','<<c.period<<','<<span*kSites<<','
             <<span*kInitialPopulation<<','<<food<<','<<bad<<','
             <<(middle-start)*1000000000LL/CLOCKS_PER_SEC<<','
             <<(stop-middle)*1000000000LL/CLOCKS_PER_SEC<<'\n';
}

template<class Observer>
void sample(int rep,int mode) {
    constexpr bool observe=std::is_same_v<Observer,Census>;
    const d4::Config c{field_key,bool(mode&1),bool(mode&2),mode&4 ? 64u : 0u};
    d4::configure(c);
    gate::stats={};
    gate::duration=span;
    diagonal::enabled=true;
    auto z=create(fixture,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,fixture,true);
    d4::Environment env(fixture);
    auto w=std::make_unique<Observer>("/dev/null");
    w->pool=true;
    w->mode=1;
    Test audit;
    audit.inspect=true;
    using namespace std::chrono;
    const auto cpu=std::clock();
    const auto start=steady_clock::now();
    auto r=play(*z,env,span,144,true,audit,*w);
    const auto wall=duration_cast<nanoseconds>(steady_clock::now()-start).count();
    const auto used=std::clock()-cpu;
    assert(used>0 && wall>0 && w->closed && r.checks==w->q.audited &&
           r.decisions==gate::stats.checked && (r.ticks==span || !r.active));

    FILE* f=std::tmpfile();
    assert(f);
    boundary(*z,f,f);
    Transfer{f,false}(gate::stats,r.ticks,r.active,r.births,r.decisions,r.earned,r.lost,r.risk,w->q.paid);
    identical(f,expected[mode]);
    if constexpr (observe) {
        w->collect(r);
        f=std::tmpfile();
        assert(f);
        Transfer{f,false}(w->m,w->history);
        identical(f,meters[mode]);
    }
    std::cout<<rep<<','<<c.regen<<','<<c.hidden<<','<<c.period<<','<<observe<<','
             <<r.ticks<<','<<r.decisions<<','<<r.births<<','<<r.active<<','<<wall<<','
             <<used*1000000000LL/CLOCKS_PER_SEC<<','<<kStateBytes<<','<<sizeof(c)<<','
             <<sizeof(Observer)-sizeof(Loop)<<','<<(observe ? meters[mode].size() : 0)<<'\n';
}
}

int main(int argc,char** argv) {
    if (argc>2 || (argc==2 && std::string(argv[1])!="sites")) return 2;
    if (argc==2) {
        std::cout<<"repeat,regen,hidden,period,updates,queries,food_sum,bad,update_cpu_ns,quality_cpu_ns\n";
        for (int rep=1;rep<=3;++rep) for (int i=0;i<8;++i) sites(rep,(i+3*(rep-1))%8);
        return std::cout.flush() ? 0 : 1;
    }
    std::cout<<"repeat,regen,hidden,period,census,ticks,decisions,births,active,wall_ns,cpu_ns,"
               "native_row_bytes,config_bytes,extra_observer_bytes,extra_observer_saved_bytes\n";
    for (int rep=1;rep<=3;++rep) for (int i=0;i<8;++i) {
        const int mode=(i+3*(rep-1))%8;
        if ((mode+rep)%2) sample<Loop>(rep,mode);
        sample<Census>(rep,mode);
        if (!((mode+rep)%2)) sample<Loop>(rep,mode);
    }
    return std::cout.flush() ? 0 : 1;
}
