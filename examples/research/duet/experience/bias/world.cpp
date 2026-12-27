// Start with an unaltered W32 row. Change the gain of feature 0 only at scoring.
#include "../empty/trace.hpp"
using namespace launch;

int main() {
    unsigned seed;
    int solo;
    if (!(std::cin>>seed>>solo) || (solo!=-1 && solo!=0 && solo!=1 && solo!=32)) return 2;
    const Rule rule{0,6,24,24,8,false,false,0};
    const Habitat env(seed,energy,1,1023,60);
    for (int c:{32,1,0}) {
        if (solo!=-1 && solo!=c) continue;
        auto z=create(seed,bare,false,false,rule); // includes memcmp against initialize_kernel
        TraceBirth trace(2);
        for (int j=0;j<kInitialPopulation;++j) {
            assert(!z->genes[j].size() && z->net[j].h.empty());
            int score[kActions]{};
            adjust_constant(z->w.row,j,c,score);
            const auto* genes=field<std::int8_t>(z->w.row,kPolicyAllelesOffset);
            for (int a=0;a<kActions;++a) {
                int x=genes[policy_allele_index(0,a,j)],y=genes[policy_allele_index(1,a,j)];
                assert(32*((x+y)/2)+score[a]==c*((x+y)/2));
            }
        }
        auto measure=[&](Arena& w,TraceBirth& a,const std::string& phase,int part) {
            const bool source=phase=="source";
            Test t;
            t.constant=c;
            if (phase=="short") { t.keep=1; t.pad=true; }
            else t.inspect=true;
            const auto start=w.w.header()[kNextAbsoluteTick];
            auto q=play(w,env,source ? 2400 : 3600,source ? 144 : 384,true,t,a);
            assert(start+q.ticks==w.w.header()[kNextAbsoluteTick]);
            assert(a.born==long(w.w.header()[kBirthCount]));
            long empty=0,loci=0;
            for (int j=0;j<kCapacity;++j) if (w.w.alive(j)) {
                const auto& g=w.genes[j];
                empty+=g.size()==0;
                for (const auto& strand:g.copy) loci+=strand.bases.size();
            }
            std::cout << seed << ',' << c << ',' << phase << ',' << part << ',' << start
                      << ',' << a.first_unit << ',' << a.first_path << ',' << a.first_needed
                      << ',' << a.born << ',' << a.empty_births << ',' << empty << ',' << loci
                      << ',' << a.first_tick << ',' << a.first_parent_birth << ',' << a.longest;
            q.emit();
        };
        for (int i=1;i<=24;++i) measure(*z,trace,"source",i);
        if (solo==-1) {
            auto alt=std::make_unique<Arena>(*z);
            auto copy=trace;
            for (int i=1;i<=4;++i) measure(*alt,copy,"short",i);
        }
        for (int i=1;i<=4;++i) measure(*z,trace,"hard",i);
    }
    return std::cout.flush() ? 0 : 1;
}
