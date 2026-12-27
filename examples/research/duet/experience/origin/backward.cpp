// Independent audit. Retain the birth graph, then walk backwards from
// living endpoints. This code never reads the forward ancestry labels.
#include "../memory/cell.hpp"
#include <bitset>
#include <tuple>

namespace {
using namespace memory;
static_assert(n==2 && loci==22);
constexpr Config law{1023,0,0,1,1,2,7,1,1};

int polarity(int x) { return (x>0)-(x<0); }
int level(const Genes& g) {
    // Unit 1 may receive only if its rank exceeds that of unit 0.
    if (g.get(2)==g.get(3)) return 0;
    const int i=g.get(2)<g.get(3);
    const int own=polarity(g.get(i));
    if (!own || own!=-polarity(g.get(5+i))*polarity(g.get(1-i))) return 0;
    for (int k=1;k<7;++k) if (g.get(8+2*k+i)!=g.get(8+i)) return 2;
    return 1;
}

struct Edge {
    std::uint64_t id{};
    int tick{},type{},parent[2]{},copy[2]{};
    bool changed[2]{};
};

struct Graph {
    std::vector<Edge> nodes{Edge{}};
    // The slot points at its occupant's birth. Founders with blank genes
    // have no ancestral event carrying either property.
    std::array<int,kCapacity> slots{};
    int first[3]{};
    int earlier(int a,int b) const {
        if (!a || !b) return a ? a : b;
        const auto& x=nodes[a];
        const auto& y=nodes[b];
        return std::tie(x.tick,x.id)<std::tie(y.tick,y.id) ? a : b;
    }

    void advance(State& z,unsigned seed,int steps,bool transfer) {
        Run r(law);
        WorldRisk site(seed,8);
        for (int t=1;t<=steps && z.live();++t) {
            const auto key=rng_tick_key(z.w.header(),t-1);
            r.play(z,site,1,transfer ? 384 : 224,transfer ? 0 : 8,31);
            const int tick=transfer ? t+14400 : t;
            for (int j=0;j<kCapacity;++j) {
                const auto& b=z.w.events[kCapacity+j];
                if (b.event_kind!=2) continue;
                Edge e{};
                e.tick=tick;
                e.id=b.agent_id;
                const auto& child=z.agents[j].g;
                e.type=level(child);
                const auto bits=counter_rng32(key,0x71cf02u,e.id,0,0);
                for (int k:{0,1}) {
                    const auto id=k ? b.parent_b_id : b.parent_a_id;
                    const int p=z.by_id.at(id);
                    assert(z.w.ids()[p]==id && z.w.alive(p) && j!=p);
                    const int previous=slots[p];
                    assert(nodes[previous].tick<tick);
                    const int copy=(bits>>k)&1;
                    e.parent[k]=previous;
                    e.copy[k]=copy;
                    e.changed[k]=child.copy[k]!=z.agents[p].g.copy[copy];
                    if (transfer) assert(!e.changed[k]);
                }
                slots[j]=int(nodes.size());
                nodes.push_back(e);
                for (int m=1;m<=e.type;++m) first[m]=earlier(first[m],slots[j]);
            }
        }
    }

    void transfer(State& z,State& host) {
        std::vector<int> living;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) living.push_back(j);
        std::array<int,kCapacity> sample{};
        const auto key=rng_tick_key(host.w.header(),0);
        for (int j=0;j<kCapacity;++j) if (host.w.alive(j)) {
            const auto draw=counter_rng32(key,0x71cf07u,host.w.ids()[j],0,0);
            const int p=living.at((std::uint64_t(draw)*living.size())>>32);
            for (int k:{0,1}) assert(host.agents[j].g.copy[k]==z.agents[p].g.copy[k]);
            sample[j]=slots[p];
        }
        slots=sample;
    }

    void report(unsigned seed,unsigned host,const std::string& stage,State& z) const {
        // Each live endpoint gets one bit, even for replicated founders.
        // Taking unions at both parents recovers ordinary family descent.
        using Set=std::bitset<kCapacity>;
        std::vector<Set> reached(nodes.size());
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) reached[slots[j]].set(j);
        for (int node=int(nodes.size())-1;node>0;--node) {
            if (reached[node].none()) continue;
            for (int p:nodes[node].parent) if (p) reached[p]|=reached[node];
        }
        for (int m:{1,2}) {
            const int start=first[m];
            int children=0;
            if (start) for (const auto& edge:nodes)
                children+=edge.parent[0]==start || edge.parent[1]==start;
            Set carriers,strands;
            int roots[3]{};
            for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
                const int endpoint=slots[j];
                assert(level(z.agents[j].g)==nodes[endpoint].type);
                const bool carrier=nodes[endpoint].type>=m;
                if (carrier) carriers.set(j);
                for (int copy:{0,1}) {
                    bool continuous=true,unchanged=true;
                    int node=endpoint;
                    while (node) {
                        const auto& e=nodes.at(node);
                        if (node==start) strands.set(j);
                        continuous&=e.type>=m;
                        if (carrier && e.type>=m) {
                            roots[0]=earlier(roots[0],node);
                            if (continuous) roots[1]=earlier(roots[1],node);
                            if (continuous && unchanged) roots[2]=earlier(roots[2],node);
                        }
                        unchanged&=!e.changed[copy];
                        node=e.parent[copy];
                        copy=e.copy[copy];
                    }
                }
            }
            const Set relatives=start ? reached[start] : Set{};
            assert((strands & ~relatives).none());
            std::cout << seed << ',' << host << ',' << stage << ',' << (m==1?"delta":"motor")
                      << ',' << z.live() << ',' << carriers.count() << ',' << children
                      << ',' << relatives.count() << ',' << (relatives & carriers).count()
                      << ',' << strands.count() << ',' << (strands & carriers).count();
            for (int k:{start,roots[0],roots[1],roots[2]})
                std::cout << ',' << nodes[k].tick << ',' << nodes[k].id;
            std::cout << '\n';
        }
    }
};
}

int main() {
    unsigned seed,host;
    if (!(std::cin>>seed>>host) || seed==host) return 2;
    auto z=std::make_unique<State>(seed,Env{1,1,1,96});
    Graph graph;
    graph.advance(*z,seed,14400,false);
    graph.report(seed,host,"donor",*z);
    auto sample=transplant(*z,host,entire);
    auto& recipient=z->live() ? *sample : *z;
    if (z->live()) graph.transfer(*z,*sample);
    graph.report(seed,host,"founders",recipient);
    graph.advance(recipient,host,7200,true);
    graph.report(seed,host,"host",recipient);
    return std::cout.flush() ? 0 : 1;
}
