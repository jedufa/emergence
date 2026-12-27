// Read-only replay. Compute the influence of each channel at real decisions.
#include "cell.hpp"

namespace {
using namespace memory;
static_assert(n==2);
struct Signature {
    long count{},up{},down{},off_up{},off_down{},fixed_up{},fixed_down{},mismatch{},broken{};
    bool example=false;
    std::array<long,19> sample{};
    void emit() const {
        for (auto v:{count,up,down,off_up,off_down,fixed_up,fixed_down,mismatch,broken})
            std::cout << ',' << v;
        for (auto v:sample) std::cout << ',' << v;
    }
};
struct Inspect : State {
    using State::State;
    explicit Inspect(const State& state):State(state) {}
    Signature types[2]{};
    void inspect(const Config& net,int j,const std::uint8_t* row,uint2 key,
                 const History& h,unsigned actual) {
        const auto& g=agents[j].g;
        const auto ch=differences(net,g);
        if (!ch[0] && !ch[1]) return;
        assert(ch[0]!=ch[1]);
        const int i=ch[1],other=1-i;
        const int u=net.weight(g.get(i)),v=net.weight(g.get(other));
        const int a=net.incoming(g,i,i),b=net.incoming(g,i,other);
        const int c=net.incoming(g,other,i),d=net.incoming(g,other,other);
        const bool loop=a!=0;
        if (loop) assert(!v && a==-1 && d==1 && b*c==-1);
        else assert(v && !c && !d && b*v==-u);
        auto& m=types[loop];
        ++m.count;
        m.up+=actual==2;
        m.down+=actual==1;
        auto action=[&](const Hidden& state) {
            int scores[kActions];
            net.scores(g,state,env.gain,scores);
            return controller_action(row,j,mask & ~kMutation,key,0,scores);
        };
        // For each decision hold both non-circuit state and the actual
        // earlier memory fixed. Change only values scored at this tick.
        unsigned off=0,fixed=0;
        bool mismatch=false;
        int choice[2]{};
        for (int k:{0,1}) {
            const int start=h.to+1+(k ? -abs(h.amount) : abs(h.amount));
            const int x=net.input(h.to),y=net.input(start);
            const auto state=h.replay(net,g,start,normal);
            const int w=loop ? c*u : v;
            mismatch|=state[i]!=u*(x-y) || state[other]!=w*(loop ? y : x);
            choice[k]=action(state);
            assert((choice[k]==5)==bool(actual&(1u<<k)));
            auto without=state;
            without[i]=0;  // Difference channel alone set to the tie value.
            off|=unsigned(action(without)==5)<<k;
            auto constant=state;
            constant[other]=w*x;  // Keep the other channel at current-level response.
            fixed|=unsigned(action(constant)==5)<<k;
        }
        m.mismatch+=mismatch;
        m.off_up+=off==2;
        m.off_down+=off==1;
        m.fixed_up+=fixed==2;
        m.fixed_down+=fixed==1;
        m.broken+=actual==2 && off!=2;
        if (!m.example && actual==2 && off!=2 && !mismatch) {
            m.example=true;
            const auto& factual=agents[j].h;
            m.sample={long(w.header()[kNextAbsoluteTick]),long(w.ids()[j]),i,u,v,a,b,c,d,
                      h.from,h.to,h.amount,factual[i],factual[other],choice[0],choice[1],
                      off,fixed,long(h.age)};
        }
    }
};
}

int main() {
    unsigned seed,host;
    int model;
    if (!(std::cin>>seed>>host>>model) || (model!=0 && model!=1)) return 2;
    Config cfg{1023,model ? 0 : 32,0,1,1,2,0,1,1};
    auto src=std::make_unique<State>(seed,Env{1,1,1,96});
    Run r(cfg);
    const WorldRisk landscape(seed,8),challenge(host,8);
    auto print=[&](State& z,Run& run,int time,const Signature* m) {
        std::cout << seed << ',' << host << ',' << n << ',' << model << ',' << time;
        for (int i=0;i<2;++i) (m ? m[i] : Signature{}).emit();
        run.q.emit(z,true);
    };
    for (int k=1;k<=6;++k) {
        r.play(*src,landscape,2400,224,8,31);
        print(*src,r,k,nullptr);
    }
    auto donor=transplant(*src,host,entire);
    auto z=std::make_unique<Inspect>(*donor);
    Run observe(cfg);
    for (int steps:{1800,5400}) {
        for (auto& m:z->types) m={};
        if (src->live()) observe.play(*z,challenge,steps,384,0,31,normal,true);
        assert(z->types[0].count+z->types[1].count==observe.q.coded);
        print(src->live() ? static_cast<State&>(*z) : *src,observe,steps,z->types);
    }
    return std::cout.flush() ? 0 : 1;
}
