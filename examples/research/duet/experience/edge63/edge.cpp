#include "../empty/trace.hpp"
using namespace launch;

namespace {
constexpr unsigned seed=3310814471u;
constexpr int address=63, target=155667, tick=49926;
static_assert(growth::link(4,1)==address);
constexpr Rule rule{0,6,24,24,8,false,false,0};
enum Arm { intact,prevent,sham };
constexpr const char* labels[]={"intact","prevent","sham"};

struct Mark {
    bool descendant{},unchanged{},continuous{};
};

// Only the actual surviving copy of address 63 carries a tag. An addition
// after deletion creates a blank locus with no descent from the marked site.
struct Watch : TraceBirth {
    Arm arm;
    Mark tags[kCapacity][2]{};
    int before=-1,after_edit=-1,seen=0,later=0,tag_later=0,first=0,first_tag=0;
    int pre_negative=-1,pre_exact=-1;
    explicit Watch(Arm a):TraceBirth(2),arm(a) {}

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        const auto id=e.agent_id;
        const int time=e.absolute_tick+1;
        const auto bits=counter_rng32(key,0x71cf02u,id,0,0);
        auto& g=z.genes[j];
        Mark next[2]{};
        for (int k:{0,1}) {
            const auto pid=k ? e.parent_b_id : e.parent_a_id;
            const int parent=z.by_id.at(pid),side=(bits>>k)&1u;
            assert(parent!=j && z.w.alive(parent) && z.w.ids()[parent]==pid);
            const auto& original=z.genes[parent].copy[side];
            auto& allele=g.copy[k];
            const bool inherited=original.bases.size()>address && allele.bases.size()>address;
            if (inherited) {
                next[k]=tags[parent][side];
                const int old=original.read(address),now=allele.read(address);
                next[k].unchanged&=old==now;
                next[k].continuous&=now<0;
                if (id>target && old==0 && now==-1) {
                    if (!later++) first=time;
                    if (next[k].descendant && !tag_later++) first_tag=time;
                }
            }
            if (id==target && k==1) {
                assert(!seen++ && time==tick && z.w.header()[kNextAbsoluteTick]==tick);
                assert(e.parent_a_id==154911 && pid==155643 && side==0 && (bits&1u));
                assert(inherited && original.read(address)==0 && allele.read(address)==-1);
                assert(g.copy[0].size==4 && allele.size==6 && g.edge(4,1,false)==-1);
                const auto draw=counter_rng4x32(key,0x71cf03u,id,1,address/4).w;
                assert((draw&1023u)<8 && !(draw&1024u));
                assert(z.record[j].age==0 && z.w.ids()[j]==id);
                for (int h:z.net[j].h) assert(!h);
                before=allele.read(address);
                if (arm!=intact) {
                    allele.bases.at(address)=0;
                    if (arm==sham) allele.bases.at(address)=-1;
                    z.net[j].express(g,false);
                }
                after_edit=allele.read(address);
                assert(g.edge(4,1,false)==(arm==prevent?0:-1));
                next[k]={true,true,after_edit<0};
            }
        }
        for (int h:{0,1}) tags[j][h]=next[h];
        TraceBirth::birth(z,j,e,key);
    }

    void after(Arena& z,std::uint64_t t) {
        if (t+2!=tick) return;
        pre_negative=pre_exact=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            pre_negative+=z.genes[j].edge(4,1,false)<0;
            for (const auto& c:z.genes[j].copy) pre_exact+=c.read(address)==-1;
        }
    }

    void measure(Arena& z,unsigned weather,const std::string& phase,int part) {
        const bool source=phase=="source";
        const auto start=z.w.header()[kNextAbsoluteTick];
        Test test;
        test.constant=1;
        if (phase=="short") { test.keep=1; test.pad=true; }
        else test.inspect=true;
        const auto q=play(z,Habitat(weather,energy,1,1023,60),source?2400:3600,source?144:384,true,test,*this);
        assert(start+q.ticks==z.w.header()[kNextAbsoluteTick] && born==long(z.w.header()[kBirthCount]));
        assert(seen==int(start+q.ticks>=tick));
        int empty=0,loci=0,negative=0,exact=0,tagged=0,stable=0,minus=0,expressed=0,continuous=0,carriers=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& g=z.genes[j];
            empty+=g.size()==0;
            const bool neg=g.edge(4,1,false)<0;
            negative+=neg;
            carriers+=tags[j][0].descendant || tags[j][1].descendant;
            for (int k:{0,1}) {
                const auto& s=g.copy[k];
                loci+=s.bases.size();
                exact+=s.read(address)==-1;
                const auto& tag=tags[j][k];
                if (!tag.descendant) continue;
                assert(s.bases.size()>address);
                ++tagged;
                stable+=tag.unchanged;
                if (tag.unchanged) assert(s.read(address)==after_edit);
                minus+=s.read(address)==-1;
                expressed+=neg;
                continuous+=tag.continuous;
                if (tag.continuous) assert(s.read(address)<0);
            }
        }
        std::cout << labels[arm] << ',' << weather;
        for (int v:{seen,before,after_edit,pre_negative,pre_exact,later,first,tag_later,first_tag,
                    negative,exact,tagged,stable,minus,expressed,continuous,carriers}) std::cout << ',' << v;
        std::cout << ',' << seed << ",1," << phase << ',' << part << ',' << start
                  << ',' << first_unit << ',' << first_path << ',' << first_needed
                  << ',' << born << ',' << empty_births << ',' << empty << ',' << loci
                  << ',' << first_tick << ',' << first_parent_birth << ',' << longest;
        q.emit();
        std::cout.flush();
    }
};
}
#ifndef EDGE_OBSERVE
int main() {
    int a;
    if (!(std::cin>>a) || a<0 || a>2) return 2;
    auto state=create(seed,bare,false,false,rule);
    Watch watch{Arm(a)};
    for (int i=1;i<=24;++i) watch.measure(*state,seed,"source",i);
    for (int k=-1;k<(a==sham?0:32);++k) {
        const unsigned weather=k<0 ? seed : 2030000051u+2203u*k;
        for (const std::string mode:{"short","hard"}) {
            if (k>=0 && mode=="short") continue;
            auto host=std::make_unique<Arena>(*state);
            auto copy=watch;
            for (int i=1;i<=4;++i) copy.measure(*host,weather,mode,i);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
#endif
