// Explanatory run for one selected expensive world. No choices depend on the probes.
#include "../upkeep/episode.hpp"
#include <fstream>
using namespace upkeep;

namespace {
constexpr unsigned selected=3710088572;
using Score=std::array<int,kActions>;

// Decode the native features in a separate implementation for the witness.
Score native(const std::uint8_t* row,int j) {
    const auto p=field<std::uint16_t>(row,kPositionOffset)[j];
    auto site=[&](int off){return int(field<std::uint16_t>(row,off)[p]);};
    auto level=[&](int off){return int(field<std::int16_t>(row,off)[j]);};
    const auto* occ=field<std::uint16_t>(row,kOccupancyOffset);
    const int v[]={32,level(kEnergyOffset)/8-16,level(kHealthOffset)/4-16,
        site(kResourceOffset)/4-16,8*field<std::uint8_t>(row,kWdlActiveOffset)[p]-16,
        field<std::uint8_t>(row,kJungleOffset)[p]-16,site(kEedImpactOffset)/4-16,
        site(kEedPendingOffset)/4-16,site(kScentOffset)/4-16,site(kWasteOffset)/4-16,
        field<std::uint16_t>(row,kAgeOffset)[j]/8-16,occ[(p+992)%1024]==kEmpty?16:-16,
        occ[(p&~31)+((p+1)&31)]==kEmpty?16:-16,
        field<std::uint64_t>(row,kAgentIdOffset)[j]%2?16:-16,
        field<std::uint64_t>(row,kHeaderOffset)[kNextAbsoluteTick]%2?16:-16,
        site(kResourceOffset)-site(kEedImpactOffset)-8*field<std::uint8_t>(row,kTerrainOffset)[p]};
    const auto* raw=field<std::int8_t>(row,kPolicyAllelesOffset);
    Score ans{};
    for (int k=0;k<kActions;++k) for (int f=0;f<kFeatures;++f) {
        const int locus=f*kActions+k;
        const int x=raw[policy_allele_index(0,locus,j)], y=raw[policy_allele_index(1,locus,j)];
        ans[k]+=clamp_i8(v[f])*((x+y)/2);
    }
    return ans;
}

struct Witness : Bill {
    std::ostream& out;
    int slot=-1;
    bool seen=false;
    explicit Witness(std::ostream& o) : Bill{32,false},out(o) {}
    void value(const Arena& z,int j,const std::uint8_t* row,uint2 key,int action,bool bad) {
        Bill::value(z,j,row,key,action,bad);
        const auto tick=field<std::uint64_t>(row,kHeaderOffset)[kNextAbsoluteTick];
        const auto& h=z.record[j];
        const auto& net=z.net[j];
        if (seen || tick<68400 || tick>=72000 || net.size()!=3 || h.age<3 ||
            action!=5 || expected[j]<=1) return;
        const int p=field<std::uint16_t>(row,kPositionOffset)[j], a=h.age%2;
        const int x=h.amounts[a],d=h.fees[a]+1;
        if (x<=d || h.sites[a]!=p || h.back(3)+x-d!=h.back(2) ||
            h.back(2)+x+d>limit) return;
        const auto prior=native(row,j);
        const auto& g=z.genes[j];
        // Inspect the factual circuit, then delete one expressed edge
        // at a time by reverting both copies at that coordinate.
        for (int drop=-1;drop<int(net.edges.size());++drop) {
            Circuit c=net;
            int dest=-1,from=-1;
            if (drop>=0) {
                for (int i=0;i<3;++i)
                    if (drop>=net.units[i].begin && drop<net.units[i].end) dest=i;
                from=net.edges[drop].from;
                auto pair=g;
                for (auto& strand:pair.copy)
                    if (strand.size>dest) strand.bases[link(dest,from)]=0;
                c.express(pair,false);
            }
            int state[2][3]{},acts[2]{},unique[2]{};
            Score scores[2]{};
            for (int alt=0;alt<2;++alt) {
                h.replay(c,limit,state[alt],128,3,h.back(3)+(alt ? 2*x : 0));
                if (!alt && drop<0) assert(std::equal(net.h.begin(),net.h.end(),state[alt]));
                Score extra{};
                c.scores(state[alt],z.env.gain,extra.data());
                acts[alt]=controller_action(row,j,memory::mask,key,0,extra.data());
                for (int k=0;k<kActions;++k) scores[alt][k]=prior[k]+extra[k];
                const auto best=*std::max_element(scores[alt].begin(),scores[alt].end());
                assert(scores[alt][acts[alt]]==best);
                unique[alt]=std::count(scores[alt].begin(),scores[alt].end(),best)==1;
            }
            if (drop<0 && (acts[1]!=0 || !unique[0] || !unique[1])) return;
            assert(drop>=0 || acts[0]==action);
            for (int alt=0;alt<2;++alt) {
                out<<tick<<','<<field<std::uint64_t>(row,kAgentIdOffset)[j]<<','<<p<<','
                   <<h.age<<','<<x<<','<<d-1<<','<<expected[j]<<','<<from<<','<<dest<<','<<alt
                   <<','<<h.back(3)+(alt ? 2*x : 0)<<','<<h.back(2)<<','<<h.back(1);
                for (int i=0;i<3;++i) out<<','<<net.units[i].sense;
                for (int i=1;i<3;++i) for (int l=0;l<i;++l)
                    out<<','<<((i==dest && l==from) ? 0 : g.edge(i,l,false));
                for (const auto& u:net.units) for (int m:u.out) out<<','<<m;
                for (int v:state[alt]) out<<','<<v;
                for (int v:prior) out<<','<<v;
                for (int v:scores[alt]) out<<','<<v;
                out<<','<<acts[alt]<<','<<unique[alt]<<'\n';
            }
        }
        seen=true;
        slot=j;
    }
    void charge(Arena& z,uint2 key,int* scores) {
        Bill::charge(z,key,scores);
        if (slot>=0) {
            out<<"payment,"<<int(fee[slot])<<'\n';
            slot=-1;
        }
    }
};

void census(Arena& z,std::ostream& out,int boundary) {
    const auto tick=z.w.header()[kNextAbsoluteTick];
    assert(tick==unsigned(boundary) || !z.live());
    const auto key=rng_tick_key(z.w.header(),tick);
    alignas(64) std::uint8_t row[kStateBytes];
    std::memcpy(row,z.w.row,kStateBytes);
    ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
    for (int i=0;i<kSites;++i) (void)update_site(row,i,tick,key,memory::mask,nullptr,false);
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        const auto& net=z.net[j];
        out<<tick<<','<<z.w.ids()[j]<<','<<net.size()<<','<<net.depth();
        field<std::int16_t>(row,kEnergyOffset)[j]=64;
        for (int f:{0,1}) for (int g:{0,1}) for (int x:{6,-6}) for (int y:{6,-6}) {
            const int mid=64+1+g-y,old=mid+1+f-x;
            Trace h;
            for (int i=0;i<4;++i) h.push(old);
            h.push(mid);
            h.push(64);
            int state[6]{},adj[kActions];
            h.replay(net,limit,state,128);
            net.scores(state,z.env.gain,adj);
            out<<','<<controller_action(row,j,memory::mask,key,0,adj);
        }
        out<<'\n';
    }
}
}

int main(int argc,char** argv) {
    if (argc!=4) return 2;
    std::ofstream examples(argv[1]), measured(argv[2]), futures(argv[3]);
    if (!examples || !measured || !futures) return 2;
    auto z=create(selected,forager,true,true,Rule{0,6,24,24,8,false,false,0});
    const Habitat env(selected,interleaved,2,limit,60);
    Witness w(examples);
    for (int i=1;i<=24;++i) record_window(selected,"own32",*z,w,env,"source",i);
    auto source=std::make_unique<Arena>(*z);
    const Bill before=w;
    census(*z,measured,57600);
    for (int i=1;i<=48;++i) {
        record_window(selected,"own32",*z,w,env,"hard",i);
        if (i==4 || i==16 || i==48) census(*z,measured,57600+i*3600);
    }
    if (!std::cout.flush() || !examples.flush() || !measured.flush()) return 1;
    int count=0;
    if (!(std::cin>>count) || (count!=0 && count!=32)) return 2;
    for (int i=0;i<count;++i) {
        const unsigned hazard=3780000053u+9871u*i;
        const Habitat field(hazard,interleaved,2,limit,60);
        for (std::string mode:{"intact","short","third","fourth"}) {
            auto a=std::make_unique<Arena>(*source);
            auto b=before;
            Test test;
            if (mode=="short") { test.keep=2; test.pad=true; }
            if (mode=="third" || mode=="fourth") {
                test.replace=mode=="third" ? 3 : 4;
                test.from=test.replace-1;
            }
            const auto o=play(*a,field,14400,384,true,test,b);
            futures<<hazard<<','<<mode<<','<<o.ticks<<','<<o.active<<','<<o.births<<','
                   <<o.breeders<<','<<o.earned<<','<<o.lost<<','<<o.decisions<<','<<o.altered<<'\n';
        }
        if (!futures.flush()) return 1;
    }
    return 0;
}
