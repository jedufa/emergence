// Follow the two physical circuit chromosomes independently. No labels go
// into the controller, the environment or the parental copy draws.
#pragma once
#include "../memory/cell.hpp"
#include <tuple>

namespace {
namespace ancestry {
using namespace memory;
static_assert(n==2 && loci==22);
constexpr Config cfg{1023,0,0,1,1,2,7,1,1};
constexpr int donor_ticks=14400;
constexpr const char* motifs[]={"delta","motor"};
enum Route { required_new, required_parent, assembled, sufficient, inherited, maintained, routes };
constexpr const char* labels[]={"required_new","required_parent","assembled","sufficient",
                                "inherited","maintained","absent"};

struct Features {
    bool connected{},carry{};
    int receiver=-1;
    bool varied{};
    bool has(int m) const { return receiver>=0 && (!m || varied); }
    explicit Features(const Genes& g) {
        const auto d=differences(cfg,g);
        for (int i=0;i<2;++i) {
            const int link=cfg.incoming(g,i,1-i);
            connected|=link!=0;
            carry|=link && g.get(1-i);
            if (!d[i]) continue;
            assert(receiver<0 && carry);
            receiver=i;
            for (int k=1;k<kActions;++k) varied|=g.get(out+k*n+i)!=g.get(out+i);
        }
    }
};

inline Route classify(bool possible,bool parent,int changed) {
    if (!possible) {
        assert(changed);
        return parent ? required_parent : required_new;
    }
    if (parent) return changed ? maintained : inherited;
    return changed ? sufficient : assembled;
}

struct Birth {
    int tick{},changes{};
    std::uint64_t id{},parents[2]{};
    unsigned selected[2]{};
    Genes p[2]{},child{};
    Route how[2]{routes,routes};
    Genes before() const {
        Genes base;
        for (int k:{0,1}) base.copy[k]=p[k].copy[selected[k]];
        return base;
    }
    void assign() {
        const auto base=before();
        for (int k:{0,1}) for (int i=0;i<loci;++i) changes+=base.copy[k][i]!=child.copy[k][i];
        const Features a(p[0]),b(p[1]),pre(base),post(child);
        for (int m:{0,1}) if (post.has(m))
            how[m]=classify(pre.has(m),a.has(m)||b.has(m),changes);
    }
};

// Indices into the origin's own birth register. Zero means no carrier yet.
// A record describes the individual containing this chromosome at birth.
// The property depends on both homologs, even when only one persists.
struct Thread {
    int any{},continuous{},unchanged{};
    Thread child(int index,bool expresses,bool same) const {
        return {any ? any : (expresses ? index : 0),
                expresses ? (continuous ? continuous : index) : 0,
                expresses ? (same && unchanged ? unchanged : index) : 0};
    }
};
struct Individual {
    Thread strand[2][2]{};  // motif, copy
};
using Population = std::array<Individual,kCapacity>;
struct Origin {
    std::vector<Birth> events{Birth{}};
    Population living{};
    int first[2]{};
    long counts[2][routes]{};

    int earlier(int a,int b) const {
        if (!a || !b) return a ? a : b;
        const auto& p=events.at(a);
        const auto& q=events.at(b);
        return std::tie(p.tick,p.id)<std::tie(q.tick,q.id) ? a : b;
    }

    int observe(State& z,int j,const LifecycleEventRow& e,uint2 key,int tick) {
        Birth b{};
        b.tick=tick;
        b.id=e.agent_id;
        b.child=z.agents[j].g;
        b.parents[0]=e.parent_a_id;
        b.parents[1]=e.parent_b_id;
        const unsigned bits=counter_rng32(key,0x71cf02u,b.id,0,0);
        int slots[2]{};
        for (int k:{0,1}) {
            slots[k]=z.by_id.at(b.parents[k]);
            assert(slots[k]!=j && z.w.ids()[slots[k]]==b.parents[k] && z.w.alive(slots[k]));
            b.p[k]=z.agents[slots[k]].g;
            b.selected[k]=(bits>>k)&1u;
        }
        b.assign();
        const int index=int(events.size());
        events.push_back(b);
        Individual newborn;
        for (int m:{0,1}) {
            const bool expressed=b.how[m]!=routes;
            if (expressed) {
                ++counts[m][b.how[m]];
                first[m]=earlier(first[m],index);
            }
            for (int k:{0,1}) {
                const auto& parent=living[slots[k]].strand[m][b.selected[k]];
                const bool same=b.p[k].copy[b.selected[k]]==b.child.copy[k];
                newborn.strand[m][k]=parent.child(index,expressed,same);
            }
        }
        living[j]=newborn;
        return b.changes;
    }

    void transfer(State& src,State& host) {
        std::vector<int> slots;
        for (int j=0;j<kCapacity;++j) if (src.w.alive(j)) slots.push_back(j);
        Population founders{};
        const auto key=rng_tick_key(host.w.header(),0);
        for (int j=0;j<kCapacity;++j) if (host.w.alive(j)) {
            const auto bits=counter_rng32(key,0x71cf07u,host.w.ids()[j],0,0);
            const int parent=slots.at(high_product(bits,unsigned(slots.size())));
            for (int k:{0,1})
                assert(host.agents[j].g.copy[k]==src.agents[parent].g.copy[k]);
            founders[j]=living[parent];
        }
        living=founders;
    }
};

struct Endpoint {
    int carriers{},roots[3]{},descendants[3]{};
    Endpoint(const Origin& tree,State& z,int m) {
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            if (!Features(z.agents[j].g).has(m)) continue;
            ++carriers;
            const auto& p=tree.living[j].strand[m][0];
            const auto& q=tree.living[j].strand[m][1];
            int a[]={p.any,p.continuous,p.unchanged},b[]={q.any,q.continuous,q.unchanged};
            for (int k=0;k<3;++k) {
                assert(a[k] && b[k]);
                roots[k]=tree.earlier(roots[k],tree.earlier(a[k],b[k]));
                descendants[k]+=tree.first[m]==a[k] || tree.first[m]==b[k];
            }
        }
        assert(descendants[0]>=descendants[1] && descendants[1]>=descendants[2]);
    }
};

void chromosome(const Copy& g) {
    std::cout << ',';
    for (int x:g) {
        assert(x>=-3 && x<=3);
        std::cout << x+3;
    }
}

void write(unsigned seed,unsigned host,const char* stage,const Origin& tree,State& z) {
    for (int m:{0,1}) {
        const Endpoint sample(tree,z,m);
        int i=0;
        for (auto k:{tree.first[m],sample.roots[0],sample.roots[1],sample.roots[2]}) {
            const auto& b=tree.events.at(k);
            std::cout << "event," << seed << ',' << host << ',' << stage << ',' << motifs[m]
                      << ',' << (i++) << ',' << z.live() << ',' << sample.carriers;
            for (auto value:sample.descendants) std::cout << ',' << value;
            for (auto value:tree.counts[m]) std::cout << ',' << value;
            const Features f(b.child);
            std::cout << ',' << b.tick << ',' << b.id << ',' << labels[b.how[m]] << ',' << b.changes
                      << ',' << f.receiver << ',' << int(f.varied);
            for (int p:{0,1}) {
                std::cout << ',' << b.parents[p] << ',' << b.selected[p];
                chromosome(b.p[p].copy[0]);
                chromosome(b.p[p].copy[1]);
            }
            chromosome(b.child.copy[0]);
            chromosome(b.child.copy[1]);
            std::cout << '\n';
        }
    }
}
}
}
