// Build with opening.run.build in a disposable tree. No policy sees this observer.
#define main unused_opening_main
#include "../../opening/world.cpp"
#undef main
#include <bitset>
namespace {
#include "../spare.hpp"
}

namespace {
struct Tag {
    std::uint64_t who{},when{};
    int src{},hops{},original[6]{};
};

bool contrast(const Strand& s,int i) {
    for (int k=1;k<7;++k) if (s.read(motor(i,k))!=s.read(motor(i,0))) return true;
    return false;
}

template<class T>
void vector_out(const T* values,int n) {
    std::cout<<',';
    for (int k=0;k<n;++k) {
        if (k) std::cout<<' ';
        std::cout<<int(values[k]);
    }
}

struct Stop {};
struct Follow : Spare {
    using Spare::Spare;
    Pair blank[kCapacity];
    Tag tags[kCapacity][2][6]{};
    bool different[kCapacity]{};
    int slot=-1,real=-1,other=-1,decision=0;
    alignas(64) std::uint8_t before[kStateBytes],sites[kStateBytes];

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Spare::birth(z,j,e,key);
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        const auto& g=z.genes[j];
        different[j]=false;
        for (int a:{0,1}) {
            const int p=z.by_id.at(a ? e.parent_b_id : e.parent_a_id);
            const int which=(bits>>a)&1u;
            auto& plain=blank[j].copy[a];
            plain=blank[p].copy[which];
            const int n=plain.size;
            assert(n==z.genes[p].copy[which].size);
            plain.mutate(key,e.agent_id,a,z.rule.point);
            const auto draw=counter_rng4x32(key,0x71d101u,e.agent_id,a,0);
            const int next=move_size(n,z.rule,draw.x);
            if (next!=n) plain.edit(next);
            const auto& actual=g.copy[a];
            assert(next==actual.size);
            for (int i=0;i<next;++i) {
                auto& tag=tags[j][a][i];
                tag={};
                if (i<n) {
                    tag=tags[p][which][i];
                    if (tag.who) ++tag.hops;
                } else if (n && g.copy[1-a].size<=n) {
                    tag.who=e.agent_id;
                    tag.when=z.w.header()[kNextAbsoluteTick];
                    tag.src=int(high_product(draw.y,unsigned(n)));
                    tag.original[0]=actual.read(input(n));
                    for (int k=0;k<n;++k) tag.original[k+1]=actual.read(link(n,k));
                }
                for (int k=length(i);k<length(i+1);++k) if (actual.read(k)!=plain.read(k)) {
                    assert(tag.who);
                    different[j]=true;
                }
            }
        }
    }

    void scores(const Arena& z,int j,const Pair& g,int* out) const {
        Circuit net;
        net.express(g,false);
        int hidden[128];
        z.record[j].replay(net,limit,hidden,128);
        net.scores(hidden,z.env.gain,out);
    }

    void charge(Arena& z,uint2 key,int* adj) {
        const auto tick=z.w.header()[kNextAbsoluteTick];
        bool ready=false;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j) && different[j]) {
            int alt[7],check[7];
            scores(z,j,blank[j],alt);
            auto* actual=adj+7*j;
            if (std::equal(alt,alt+7,actual)) continue;
            if (!ready) {
                std::memcpy(sites,z.w.row,kStateBytes);
                for (int i=0;i<kSites;++i)
                    (void)update_site(sites,i,tick,key,memory::mask,nullptr,false);
                ready=true;
            }
            auto act=[&](int* s){return controller_action(sites,j,memory::mask,key,0,s);};
            if (act(actual)==act(alt)) continue;
            slot=j; real=act(actual); other=act(alt); decision=int(tick+1);
            std::memcpy(before,z.w.row,kStateBytes);
            scores(z,j,z.genes[j],check);
            assert(std::equal(check,check+7,actual));
            const auto& rec=z.record[j];
            std::cout<<decision<<','<<j<<','<<z.w.ids()[j]<<','<<rec.age<<','<<real<<','<<other;
            int hist[6];
            for (int k=0;k<std::min(6,rec.age);++k) hist[k]=rec.back(k+1);
            vector_out(hist,std::min(6,rec.age));
            vector_out(actual,7); vector_out(alt,7);
            std::cout<<'\n';
            for (int a:{0,1}) {
                const auto& x=z.genes[j].copy[a];
                const auto& y=blank[j].copy[a];
                for (int i=0;i<x.size;++i) {
                    const auto& tag=tags[j][a][i];
                    Pair restore=z.genes[j],add=blank[j];
                    bool delta=false;
                    for (int k=length(i);k<length(i+1);++k) {
                        delta|=x.read(k)!=y.read(k);
                        std::swap(restore.copy[a].bases[k],add.copy[a].bases[k]);
                    }
                    if (!delta) continue;
                    assert(tag.who);
                    int left[7],right[7],now[6],plain[6];
                    scores(z,j,restore,left);
                    scores(z,j,add,right);
                    if (!tag.hops) {
                        // A fresh terminal row can coexist with an older effective copy.
                        assert(tag.who==z.w.ids()[j] && i+1==z.genes[j].size());
                        assert(std::equal(left,left+7,actual) && std::equal(right,right+7,alt));
                    }
                    std::cout<<a<<','<<i<<','<<tag.who<<','<<tag.when<<','<<tag.src<<','<<tag.hops
                             <<','<<contrast(x,i)<<','<<contrast(z.genes[j].copy[1-a],i)
                             <<','<<act(left)<<','<<act(right);
                    for (int k=0;k<=i;++k) {
                        const int pos=k ? link(i,k-1) : input(i);
                        now[k]=x.read(pos);
                        plain[k]=y.read(pos);
                    }
                    vector_out(tag.original,i+1); vector_out(now,i+1); vector_out(plain,i+1);
                    for (const auto& strand:z.genes[j].copy) {
                        int out[7];
                        for (int k=0;k<7;++k) out[k]=strand.read(motor(i,k));
                        vector_out(out,7);
                    }
                    std::cout<<'\n';
                }
            }
            break;
        }
        Watch::charge(z,key,adj);
    }
    void after(Arena&,std::uint64_t tick) {
        if (slot>=0) {
            assert(int(tick+1)==decision && gate::action[slot]==real);
            throw Stop{};
        }
    }
};

struct Control : Watch {
    using Watch::Watch;
    const Follow* test{};
    bool hit{};
    void charge(Arena& z,uint2 key,int* adj) {
        if (test->decision==int(z.w.header()[kNextAbsoluteTick]+1)) {
            const int j=test->slot;
            assert(!std::memcmp(test->before,z.w.row,kStateBytes));
            for (int a:{0,1}) assert(test->blank[j].copy[a].bases==z.genes[j].copy[a].bases);
            int check[7];
            test->scores(z,j,z.genes[j],check);
            assert(std::equal(check,check+7,adj+7*j));
            hit=true;
        }
        Watch::charge(z,key,adj);
    }
    void after(Arena&,std::uint64_t) {
        if (hit) assert(gate::action[test->slot]==test->other);
    }
};
}

int main(int argc,char** argv) {
    unsigned seed;
    int mode;
    if (argc!=2 || !(std::cin>>seed>>mode) || (mode!=1 && mode!=2)) return 2;
    gate::duration=2400;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    auto clean=std::make_unique<Arena>(*z);
    const Habitat env(seed,interleaved,2,limit,60);
    auto w=std::make_unique<Follow>(argv[1]);
    w->mode=mode;
    w->pool=true;
    for (auto& pair:w->blank) pair.reset(0);
    try {
        play(*z,env,4800,144,true,Test{},*w);
        assert(w->slot<0);
    } catch (Stop&) { assert(w->slot>=0); }
    gate::stats={};
    Control c(std::string(argv[1])+".control");
    c.pool=true;
    c.test=w.get();
    play(*clean,env,w->decision ? w->decision : 4800,144,true,Test{},c);
    assert(c.hit==bool(w->decision));
    if (!c.hit) {
        assert(!std::memcmp(clean->w.row,z->w.row,kStateBytes));
        std::cout<<"0,-1,0,0,-1,-1,,,\n";
    }
    std::cout<<clean->w.header()[kNextAbsoluteTick]<<','<<clean->live()<<','<<w->eligible
             <<','<<w->populated<<','<<w->first_mark<<','<<w->first_open<<'\n';
    return std::cout.flush() ? 0 : 1;
}
