#include "../random_pair/setup.hpp"
#include "../aperiodic/garden.hpp"
#include <bitset>

namespace {
using namespace draw;
constexpr unsigned example=4011361055u;
using Roots=std::bitset<kInitialPopulation>;

// An ancestor contributed to the pedigree. Neither a guaranteed genetic
// contribution nor a surviving founder is implied.
struct Family : Tracker {
    Roots ancestors[kCapacity]{};
    int generation[kCapacity]{},longest{};
    long births{};
    Family() : Tracker(128) {
        for (int j=0;j<kInitialPopulation;++j) ancestors[j].set(j);
    }
    void birth(Arena& w,int j,const LifecycleEventRow& e,uint2 key) {
        Tracker::birth(w,j,e,key);
        const int a=w.by_id.at(e.parent_a_id),b=w.by_id.at(e.parent_b_id);
        assert(a!=j && b!=j && ancestors[a].any() && ancestors[b].any());
        ancestors[j]=ancestors[a]|ancestors[b];
        generation[j]=1+std::max(generation[a],generation[b]);
        longest=std::max(longest,generation[j]);
        ++births;
    }
    void report(Arena& w,std::ostream& out) {
        Roots any,common;
        if (w.live()) common.set();
        int max_alive=0;
        for (int j=0;j<kCapacity;++j) if (w.w.alive(j)) {
            any|=ancestors[j];
            common&=ancestors[j];
            max_alive=std::max(max_alive,generation[j]);
        }
        assert(births==long(w.w.header()[kBirthCount]));
        out<<first<<','<<grand<<','<<two<<','<<births<<','<<longest<<','<<max_alive<<','
           <<any.count()<<','<<common.count()<<','<<any<<','<<common<<'\n';
    }
};
}

int main(int argc,char** argv) {
    if (argc!=5) return 2;
    const string mode=argv[1];
    if (mode!="ABA" && mode!="AAA" && mode!="fixed" && mode!="fork") return 2;
    std::ofstream assay(argv[2]), ancestry(argv[3]), tests(argv[4]);
    if (!assay || !ancestry || !tests) return 1;
    auto z=create(example,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    seed_policy(*z,example,Model::all,false,1);
    Family watch;
    for (int period=0;period<3;++period) {
        const bool alt=period!=1 || mode=="AAA";
        const string label=alt ? "A" : "B";
        Habitat env(example,alt ? interleaved : energy,alt ? 2 : 1,limit,60);
        for (int i=1;i<=28;++i) {
            const bool source=i<=24;
            const int duration=source ? 2400 : 3600;
            const int risk=(!source || (mode=="fixed" && period)) ? 384 : 144;
            if (i==25 && mode=="fork") {
                for (string intervention:{"short","target"}) {
                    auto w=std::make_unique<Arena>(*z);
                    auto b=watch;
                    Test test;
                    if (intervention=="short") {
                        test.keep=env.delay;
                        test.pad=true;
                    } else {
                        test.replace=env.delay+1;
                        test.from=env.delay;
                    }
                    const auto o=play(*w,env,14400,384,true,test,b);
                    tests<<period+1<<','<<label<<','<<intervention<<','<<o.ticks<<','
                         <<o.active<<','<<o.births<<','<<o.decisions<<','<<o.altered<<'\n';
                }
            }
            const auto start=z->w.header()[kNextAbsoluteTick];
            Test test;
            test.inspect=true;
            watch.q={};
            const auto r=play(*z,env,duration,risk,true,test,watch);
            for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
                watch.q.zero_width+=z->net[j].size()==0;
                watch.q.at_cap+=z->net[j].size()==6;
            }
            const int part=source ? i : i-24;
            const int step=period*72000+(source ? 2400*part : 57600+3600*part);
            assert(start+r.ticks==z->w.header()[kNextAbsoluteTick] && (!r.active || start+r.ticks==unsigned(step)));
            std::cout<<period+1<<','<<label<<','<<step<<','<<127<<','<<watch.first<<','<<watch.grand
                     <<','<<watch.two<<','<<risk<<','<<example<<",near,"<<(source?"source":"hard")
                     <<','<<part<<','<<start<<','<<watch.first_unit<<','<<watch.first_deep;
            watch.q.emit();
            r.emit();
            garden(*z,example,std::to_string(step),assay);
            ancestry<<step<<',';
            watch.report(*z,ancestry);
        }
        if (!assay.flush() || !ancestry.flush() || !tests.flush() || !std::cout.flush()) return 1;
    }
    return 0;
}
