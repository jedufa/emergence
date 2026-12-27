// Second implementation of the census using the actual host's alleles and RNG.
// Read only the original life events. No state snapshots or Python transmissions.
#include "../growth/genome.hpp"
#include <iostream>
#include <map>
#include <sstream>

namespace {
using namespace growth;
using Id=std::uint64_t;
constexpr Rule rule{0,6,24,24,8,false,false,0};
constexpr int sites[]={input(0),motor(2,0),link(2,1),link(1,0),link(2,0)};
constexpr Id tag[]={2*63306,2*98476+1,2*101180,2*116174,2*128238+1};
constexpr int full=31;

int orientation(const Pair& g) {
    const int xy=g.edge(1,0,false)*g.edge(2,1,false);
    if (g.get(input(1)) || g.get(input(2)) || g.edge(2,0,false)!=-xy) return 0;
    return sgn(g.get(input(0)))*xy;
}
bool aligned(const Pair& g) {
    return orientation(g)*(g.get(motor(2,0))-g.get(motor(2,5)))>0;
}
std::string pattern(const Pair& g) {
    std::ostringstream s;
    for (int k:{input(0),input(1),input(2),link(1,0),link(2,1),link(2,0)})
        s<<(k ? " " : "")<<sgn(g.get(k));
    return s.str();
}
std::string edits(const Strand& old,const Strand& next) {
    std::ostringstream out;
    bool first=true;
    for (int k=0;k<std::max(22,length(old.size));++k) {
        const int site=legacy(k),x=old.read(site),y=next.read(site);
        if (x==y) continue;
        out<<(first ? "" : " ")<<site<<':'<<x<<'>'<<y;
        first=false;
    }
    return out.str();
}

struct CensusAgent {
    Pair g;
    unsigned ancestry{};
    int tags[2]{};
    bool joint() const { return tags[0]==full || tags[1]==full; }
};
struct Period {
    int start,last,peak{},peak_step{};
    std::string first;
};
struct CensusCounts {
    int births{},hits{},solo{},pair{},edited{},parent{},joint{},failed{},cancelled{};
};

std::map<Id,CensusAgent> living;
std::vector<Period> periods;
CensusCounts window;
int carriers=0,born=0,dead=0;

void birth(const LifecycleEventRow& e,bool empty_at_start) {
    const Id u=e.agent_id;
    ++born;
    ++window.births;
    assert(u==Id(256+born) && e.parent_a_id<e.parent_b_id);
    const auto key=rng_tick_key_values(4130827752u,1,e.absolute_tick);
    const auto bits=counter_rng32(key,0x71cf02u,u,0,0);
    CensusAgent& child=living.at(u);
    Pair before;
    int parents=0;
    for (int h:{0,1}) {
        const auto& p=living.at(h ? e.parent_b_id : e.parent_a_id);
        parents+=aligned(p.g);
        child.ancestry|=p.ancestry;
        const int donor=(bits>>h)&1;
        const auto& old=p.g.copy[donor];
        before.copy[h]=old;
        auto& next=child.g.copy[h];
        next=old;
        next.mutate(key,u,h,rule.point);
        const auto v=counter_rng4x32(key,0x71d101u,u,h,0);
        const int n=move_size(next.size,rule,v.x);
        if (n!=next.size) next.edit(n);
        // A one-step point edit cannot change polarity without crossing zero.
        for (int j=0;j<5;++j) if (next.read(sites[j])) {
            const bool retained=old.read(sites[j]) ? (p.tags[donor]>>j)&1 : 2*u+h==tag[j];
            if (retained) child.tags[h]|=1<<j;
        }
    }
    if (!aligned(child.g)) return;
    Pair lone;
    lone.reset(0);
    int solo=0;
    for (const auto& strand:before.copy) {
        lone.copy[0]=strand;
        solo+=aligned(lone);
    }
    const bool paired=aligned(before);
    ++window.hits;
    window.solo+=solo>0;
    window.pair+=!solo && paired;
    window.edited+=!solo && !paired;
    window.parent+=parents>0;
    window.joint+=child.joint();
    window.failed+=!paired;
    window.cancelled+=solo && !paired;
    ++carriers;
    if (carriers!=1 || !empty_at_start) return;
    assert(periods.size()<32);
    child.ancestry|=1u<<periods.size();
    std::ostringstream info;
    info<<u<<','<<e.parent_a_id<<','<<e.parent_b_id<<','<<(bits&1)<<','<<((bits>>1)&1)
        <<','<<parents<<','<<solo<<','<<paired<<','<<(solo?"single":paired?"pair":"edited")
        <<','<<pattern(before)<<','<<pattern(child.g);
    // Replay the point draws before any width deletion hides an edit.
    for (int h:{0,1}) {
        auto after=before.copy[h];
        after.mutate(key,u,h,rule.point);
        info<<','<<edits(before.copy[h],after);
    }
    for (int h:{0,1}) info<<','<<child.g.copy[h].size-before.copy[h].size;
    info<<','<<child.joint();
    periods.push_back({int(e.absolute_tick+1),0,0,0,info.str()});
}

void census(int step) {
    int n=0,detector=0,both=0,joint=0,counts[5]{};
    for (const auto& [id,a]:living) {
        n+=aligned(a.g);
        detector+=orientation(a.g)!=0;
        joint+=a.joint();
        both+=a.joint() && aligned(a.g);
        for (int j=0;j<5;++j) counts[j]+=((a.tags[0]|a.tags[1])>>j)&1;
    }
    assert(n==carriers);
    std::cout<<"W,"<<step<<','<<living.size();
    for (int v:counts) std::cout<<','<<v;
    for (int v:{detector,n,joint,both,window.births,window.hits,window.solo,window.pair,
                window.edited,window.parent,window.joint,window.failed,window.cancelled})
        std::cout<<','<<v;
    std::cout<<'\n';
    window={};
}
} // namespace

int main() {
    static_assert(sizeof(LifecycleEventRow)==48);
    for (Id u=1;u<=256;++u) living[u].g.reset(0);
    LifecycleEventRow e{};
    auto read=[&] { return bool(std::cin.read(reinterpret_cast<char*>(&e),sizeof(e))); };
    bool have=read();
    for (int step=1;step<=72000;++step) {
        const bool empty=!carriers;
        while (have && e.absolute_tick==unsigned(step-1)) {
            if (e.event_kind==1) {
                carriers-=aligned(living.at(e.agent_id).g);
                living.erase(e.agent_id);
                ++dead;
            } else {
                assert(e.event_kind==2 && !living.count(e.agent_id));
                living.try_emplace(e.agent_id);
                birth(e,empty);
            }
            have=read();
        }
        if (carriers) {
            auto& p=periods.back();
            p.last=step;
            if (carriers>p.peak) { p.peak=carriers; p.peak_step=step; }
        }
        if (step%(step<=57600 ? 2400 : 3600)==0) census(step);
    }
    assert(!have && std::cin.eof() && !std::cin.gcount() && born==204175 && dead==203923);
    for (unsigned i=0;i<periods.size();++i) {
        const auto& p=periods[i];
        int descendants=0,n=0;
        for (const auto& [id,a]:living) if ((a.ancestry>>i)&1) {
            ++descendants;
            n+=aligned(a.g);
        }
        std::cout<<"P,"<<p.start<<','<<p.first<<','<<p.last<<','<<p.peak<<','<<p.peak_step
                 <<','<<p.last-p.start+1<<','<<descendants<<','<<n<<'\n';
    }
    return std::cout.flush() ? 0 : 1;
}
