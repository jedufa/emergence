// CPU-only observer; includes the unchanged discovery comparator.
#include "../world.cpp"
#include <array>
#include <fstream>
#include <vector>

namespace {
constexpr int row=2;
constexpr int third_sites[]={input(row),link(row,0),link(row,1)};
struct Node {
    std::uint64_t child,tick;
    std::uint32_t prev,root,hops;
    int side,site,src,value;
};
using Ids=std::array<std::array<std::uint32_t,3>,2>;

struct Lineage : Spare {
    using Spare::Spare;
    Ids id[kCapacity]{};
    std::vector<Node> nodes{{}};
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Spare::birth(z,j,e,key);
        id[j]={};
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        auto& g=z.genes[j];
        const auto tick=z.w.header()[kNextAbsoluteTick];
        for (int a:{0,1}) {
            const auto p=z.by_id.at(a ? e.parent_b_id : e.parent_a_id);
            const auto which=(bits>>a)&1u;
            const auto& donor=z.genes[p].copy[which];
            const auto& out=g.copy[a];
            for (int l=0;l<3;++l) {
                const int site=third_sites[l];
                if (!family[j].side[a][site]) continue;
                assert(out.read(site));
                const auto next=static_cast<std::uint32_t>(nodes.size());
                assert(next==nodes.size());
                Node n{e.agent_id,tick,0,next,0,a,site,-1,out.read(site)};
                if (site<length(donor.size)) {
                    n.prev=id[p][which][l];
                    assert(n.prev && family[p].side[which][site] && donor.read(site)==n.value);
                    const auto& previous=nodes[n.prev];
                    assert(previous.child==z.w.ids()[p] && previous.side==int(which)
                           && previous.site==site && previous.value==n.value && previous.tick<tick);
                    n.root=previous.root;
                    n.hops=previous.hops+1;
                    n.src=previous.src;
                } else {
                    assert(donor.size==row && out.size==row+1 && g.copy[1-a].size<=row);
                    const auto draw=counter_rng4x32(key,0x71d101u,e.agent_id,a,0);
                    n.src=int(high_product(draw.y,unsigned(row)));
                    assert(n.value==(l==0 ? sgn(g.get(input(n.src))) :
                                     g.edge(n.src,l-1,false)));
                    assert(l==0 || l-1<n.src);
                }
                id[j][a][l]=next;
                nodes.push_back(n);
            }
            for (int k=length(row);k<length(row+1);++k)
                if (family[j].side[a][k]) assert(k==third_sites[0] || k==third_sites[1] || k==third_sites[2]);
        }
    }

    void inventory(Arena& z,const std::string& base) {
        std::ofstream final(base+".marks.csv"), ancestry(base+".ancestry.csv");
        final<<"agent,slot,side,site,value,leaf,writer,write_tick,write_side,source_row,hops\n";
        ancestry<<"node,agent,tick,side,site,value,source_row,parent,root,hops\n";
        std::vector<bool> retain(nodes.size());
        int count=0,agents=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            bool carrying=false;
            for (int a:{0,1}) for (int l=0;l<3;++l) {
                const auto index=id[j][a][l];
                assert(bool(index)==family[j].side[a][third_sites[l]]);
                if (!index) continue;
                ++count;
                carrying=true;
                const auto& n=nodes[index];
                assert(n.child==z.w.ids()[j] && n.side==a && n.value==z.genes[j].copy[a].read(third_sites[l]));
                const auto& root=nodes[n.root];
                final<<n.child<<','<<j<<','<<a<<','<<n.site<<','<<n.value<<','<<index<<','
                     <<root.child<<','<<root.tick<<','<<root.side<<','<<root.src<<','<<n.hops<<'\n';
                for (auto v=index;v && !retain[v];v=nodes[v].prev) retain[v]=true;
            }
            agents+=carrying;
        }
        assert(count==365 && agents==246);
        for (std::size_t i=1;i<nodes.size();++i) if (retain[i]) {
            const auto& n=nodes[i];
            ancestry<<i<<','<<n.child<<','<<n.tick<<','<<n.side<<','<<n.site<<','<<n.value<<','
                    <<n.src<<','<<n.prev<<','<<n.root<<','<<n.hops<<'\n';
        }
        assert(final && ancestry);
    }
};

// A treatment removes exactly the requested marked alleles; unmarked
// alleles and the opposite strand's contribution are untouched.
bool remove_site(int kind,int site) {
    const bool third=site>=length(row) && site<length(row+1);
    switch (kind) {
        case 0: return false;
        case 1: return third;
        case 2: return !third;
        case 3: return site==input(row);
        case 4: return third && site!=input(row);
        case 5: return true;
    }
    std::abort();
}
struct ForkAudit : Spare {
    explicit ForkAudit(const Spare& s,const std::string& path):Spare(s),out(path) {
        out<<"agent,slot,width,strand_a,strand_b,depth,age,carried_third,actual,"
           "remove_third,remove_complement,remove_sensor,remove_links,remove_all,replace_lag3,"
           "score_delta_third,score_delta_complement,score_delta_sensor,score_delta_links,score_delta_all,"
           "lag1,lag2,lag3,lag4,lag5,lag6\n";
        assert(out);
        pool=false;
        frozen=true;
        q={};
    }
    std::ofstream out;
    int acts[kCapacity]{};
    bool live[kCapacity]{};
    void charge(Arena& z,uint2 key,int* adj) {
        // Compute original circuit scores before fees; the exact adjustment
        // made by the native fee routine is shared by width-preserving variants.
        int scores[kCapacity][kActions]{};
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& net=z.net[j];
            int h[128];
            z.record[j].replay(net,limit,h,128);
            net.scores(h,z.env.gain,scores[j]);
            adjust_constant(z.w.row,j,32,scores[j]);
            assert(std::equal(scores[j],scores[j]+kActions,adj+j*kActions));
        }
        Watch::charge(z,key,adj);
        alignas(64) std::uint8_t sites[kStateBytes];
        std::memcpy(sites,z.w.row,kStateBytes);
        const auto tick=z.w.header()[kNextAbsoluteTick];
        for (int i=0;i<kSites;++i) (void)update_site(sites,i,tick,key,memory::mask,nullptr,false);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            live[j]=true;
            const auto* actual=adj+j*kActions;
            auto action=[&](const int* s){return controller_action(sites,j,memory::mask,key,0,s);};
            acts[j]=action(actual);
            int marked=0;
            for (const auto& s:family[j].side) for (int k:third_sites) marked+=s[k];
            const auto& net=z.net[j];
            const auto& g=z.genes[j];
            const auto& history=z.record[j];
            out<<z.w.ids()[j]<<','<<j<<','<<net.size()<<','<<g.copy[0].size<<','
               <<g.copy[1].size<<','<<net.depth()<<','<<history.age<<','<<marked<<','<<acts[j];
            bool delta[5]{};
            for (int kind=1;kind<=6;++kind) {
                Pair alt=g;
                Circuit c;
                if (kind!=6) for (int a:{0,1}) for (int k=0;k<length(alt.copy[a].size);++k)
                    if (family[j].side[a][k] && remove_site(kind,k)) alt.copy[a].bases[k]=0;
                c.express(alt,false);
                int h[128],score[kActions];
                history.replay(c,limit,h,128,kind==6 && history.age>=3 ? 3 : 0,
                               kind==6 && history.age>=3 ? history.back(2) : 0);
                c.scores(h,z.env.gain,score);
                // Adjusted constant uses the unchanged native genotype, so
                // apply the exact offset from the pre-fee reference scores.
                // Recreate the pre-fee memory-only score for this offset.
                int raw[kActions];
                net.scores(net.h.data(),z.env.gain,raw);
                for (int k=0;k<kActions;++k) score[k]+=actual[k]-raw[k];
                out<<','<<action(score);
                if (kind<=5) delta[kind-1]=!std::equal(score,score+kActions,actual);
            }
            for (bool v:delta) out<<','<<v;
            for (int i=1;i<=6;++i) out<<','<<(history.age>=i ? history.back(i) : 0);
            out<<'\n';
        }
    }
    void after(Arena&,std::uint64_t) {
        for (int j=0;j<kCapacity;++j) if (live[j]) assert(acts[j]==gate::action[j]);
        out.flush();
        assert(out);
    }
};

void subsets(const Arena& z,const Spare& w,const Habitat& env,const std::string& base) {
    for (int kind=1;kind<=4;++kind) {
        auto sub=std::make_unique<Spare>(w);
        long removed=0,agents=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto before=removed;
            for (auto& side:sub->family[j].side) {
                for (int k=0;k<int(side.size());++k)
                    if (!remove_site(kind,k)) side.reset(k);
                removed+=side.count();
            }
            agents+=removed>before;
        }
        std::cout<<kind<<','<<removed<<','<<agents;
        trial(z,*sub,env,2,base+".split"+std::to_string(kind),removed);
        std::cout<<'\n';
    }
}
}
int main(int argc,char** argv) {
    unsigned seed;
    int mode;
    if (argc!=2 || !(std::cin>>seed>>mode) || seed!=3957669562u || mode!=1) return 2;
    gate::duration=2400;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    Lineage w(argv[1]);
    w.pool=true;
    w.mode=mode;
    Test test;
    test.inspect=true;
    long born=0,ticks=0,decisions=0,paid=0,growths=0,probes=0,changes=0;
    ReadingCounts c;
    std::cout<<seed<<','<<mode;
    for (int i=1;i<=24;++i) {
        w.q={};
        c=play(*z,env,2400,144,true,test,w);
        assert(c.checks==w.q.audited && w.closed);
        born+=c.births; ticks+=c.ticks; decisions+=c.decisions; paid+=w.q.paid;
        growths+=c.changes.additions;
        if (i==1 || i==2) std::cout<<','<<c.active;
        if (i>=22) { probes+=c.probes; changes+=c.different; }
    }
    assert(w.donated==w.inherited+w.lost && born==long(z->w.header()[kBirthCount]));
    long carriers=0,marks=0;
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
        carriers+=w.family[j].any();
        for (const auto& m:w.family[j].side) marks+=m.count();
    }
    for (long a:{ticks,decisions,born,paid,growths,w.eligible,w.populated,w.placed,
                w.inherited,w.lost,w.twin_checks,w.first_mark,w.first_inherited,w.first_open,
                c.active,c.power,c.deep,probes,changes,carriers,marks})
        std::cout<<','<<a;
    const std::string base=argv[1];
    snapshot(*z,base+".entry");

    w.inventory(*z,base);
    {
        auto copy=std::make_unique<Arena>(*z);
        auto audit=std::make_unique<ForkAudit>(w,base+".actions.csv");
        const auto q=play(*copy,env,1,384,false,Test{},*audit);
        assert(q.ticks==1 && q.decisions==512);
    }
    for (int b=0;b<=2;++b) trial(*z,w,env,b,base,marks);
    std::cout<<'\n';
    subsets(*z,w,env,base);
    return std::cout.flush() ? 0 : 1;
}
