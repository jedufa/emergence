// Reuse the archived serialization, including the complete native founder row.
#include "../upkeep/price.hpp"
#define main earlier_recording_main
#include "../bias/replay.cpp"
#undef main
#include <fstream>
#include "common.hpp"
#include "context.hpp"

namespace {
struct Meter : Recorder, Context {
    upkeep::Bill bill{0,false};
    unsigned char fee[kCapacity]{};
    explicit Meter(std::FILE* log):Recorder(log) {}
    void charge(Arena& w,uint2 key,int* scores) {
        bill.charge(w,key,scores);
        std::copy_n(bill.fee,kCapacity,fee);
    }
    void after(Arena& w,std::uint64_t t) {
        if (events) Recorder::after(w,t);
    }
};
}

int main(int argc,char** argv) {
    unsigned seed;
    int gain,price;
    std::string path;
    if ((argc!=2 && argc!=4 && argc!=5 && argc!=6) || !(std::cin>>seed>>gain>>path>>price) || (gain!=0 && gain!=1) ||
        (path!="121" && path!="111") || (price!=0 && price!=128)) return 2;
    const bool solo=argc>=5;
    std::ofstream detail;
    if (argc==6) { detail.open(argv[5]); if (!detail) return 3; }
    if (solo && (std::string(argv[4])!="solo" || gain!=1 || price || seed!=3356398932u)) return 2;
    std::ofstream copies(argv[1]);
    auto* out=argc>=4 ? std::fopen(argv[2],"wbx") : nullptr;
    auto* log=argc>=4 ? std::fopen(argv[3],"wbx") : nullptr;
    if (!copies || (argc>=4 && (!out || !log))) return 3;
    auto z=create(seed,bare,false,false,Rule{0,6,24,24,8,false,false,0});
    Meter a(log);
    int constant=gain;
#ifdef NATIVE_INTERCEPT
    assert(NATIVE_INTERCEPT==gain);
    constant=32;
#endif
    for (int period=0;period<3;++period) {
        a.live[0]=a.live[1]=ChoiceTable{};
        a.assay_constant=constant;
        const int lag=path[period]-'0';
        const Habitat env(seed,lag==1 ? energy : interleaved,lag,1023,60);
        if (!period && out) {
            put(out,env.ordinary.stamp,kSites);
            boundary(*z,out,log);
        }
        if (period) a.bill.denom=price;
        for (int i=1;i<=28;++i) {
            if (!solo && i==25 && period) {
                for (std::string mode:{"short","target"}) {
                    auto w=std::make_unique<Arena>(*z);
                    auto b=a;
                    b.events=nullptr;
                    b.bill.q={};
                    Test test;
                    test.constant=constant;
                    if (mode=="short") { test.pad=true; test.keep=lag; }
                    else { test.replace=lag+1; test.from=lag; }
                    auto r=play(*w,env,14400,384,true,test,b);
                    copies<<period+1<<','<<mode<<','<<r.ticks<<','<<r.active<<','<<r.births<<','
                          <<r.decisions<<','<<r.altered<<','<<b.bill.q.paid<<'\n';
                }
            }
            Test t;
            t.constant=constant;
            t.inspect=true;
            const auto start=z->w.header()[kNextAbsoluteTick];
            const bool source=i<=24;
            a.bill.q={};
            a.watch=argc==6 && i>=27;
            auto q=play(*z,env,source ? 2400 : 3600,source ? 144 : 384,true,t,a);
            assert(a.born==long(z->w.header()[kBirthCount]));
            assert(a.bill.q.billed==a.bill.q.paid);
            long empty=0,loci=0,deep=0;
            for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
                const auto& g=z->genes[j];
                empty+=g.size()==0;
                for (const auto& strand:g.copy) loci+=strand.bases.size();
                deep+=z->net[j].depth()>=3;
            }
            std::cout<<period+1<<','<<lag<<','<<a.bill.q.paid<<','<<deep<<','
                     <<seed<<','<<gain<<','<<(source ? "source" : "hard")<<','<<(source ? i : i-24)
                     <<','<<start<<','<<a.first_unit<<','<<a.first_path<<','<<a.first_needed
                     <<','<<a.born<<','<<a.empty_births<<','<<empty<<','<<loci
                     <<','<<a.first_tick<<','<<a.first_parent_birth<<','<<a.longest;
            q.emit();
            if (argc==6 && i==28) a.assay(*z,detail,(period+1)*72000);
            if (solo) response(*z,constant,copies);
            if (out) boundary(*z,out,log);
        }
    }
    if (out && (std::fclose(out) || std::fclose(log))) return 4;
    if (argc==6 && !detail.flush()) return 4;
    return std::cout.flush() && copies.flush() ? 0 : 1;
}
