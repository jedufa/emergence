// Single ending-energy readings. Both source and primary host founders
// start with exactly the same 30 energy as every newborn.
#include "cell.hpp"
#ifdef RECORD_BALANCES
#include "../founding/payments.hpp"
#endif
namespace {
using namespace memory;
static_assert(n==2);
Config config(int model) {
    // Match acquire.cpp's raw ordered model and open.cpp's centered dense model 0.
    assert(model==0 || model==1);
    return Config{1023,model==0 ? 0 : 32,0,1,1,2,model==0 ? 7 : 0,1,1};
}

void start_at_thirty(State& z, bool source) {
    assert(!z.w.header()[kNextAbsoluteTick] && z.live()==kInitialPopulation);
    auto* genes=field<std::int8_t>(z.w.row,kPolicyAllelesOffset);
    auto* energy=field<std::int16_t>(z.w.row,kEnergyOffset);
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        energy[j]=30;
        if (source) {
            for (int h : {0,1}) genes[policy_allele_index(h,5,j)]=64/8-16;
            express_genome(z.w.row,j);
        }
    }
}

struct Experiment {
    unsigned seed,host;
    int model,risk,phases;
    void print(const std::string& stage,int phase,State& z,Run& run) const {
        long connected{},cycles{},compares{},varied{};
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& g=z.agents[j].g;
            auto edge=[&](int i,int k) {return run.net.incoming(g,i,k)!=0;};
            const bool self=edge(0,0)||edge(1,1);
            cycles+=self || (edge(0,1) && edge(1,0));
            connected+=self || edge(0,1) || edge(1,0);
            const auto channels=differences(run.net,g);
            compares+=channels[0] || channels[1];
            bool motor=false;
            for (int i=0;i<2;++i) if (channels[i])
                for (int k=1;k<kActions;++k) motor|=g.get(out+k*n+i)!=g.get(out+i);
            varied+=motor;
        }
        assert(varied<=compares && compares<=connected && connected<=z.live());
        if (!model) assert(!cycles);
        std::cout << seed << ',' << host << ',' << model << ',' << risk << ',' << phase
                  << ',' << stage << ',' << connected << ',' << cycles << ',' << compares
                  << ',' << varied << ',';
#ifdef RECORD_BALANCES
        payments.emit(z);
#endif
        std::cout << n;
        run.q.emit(z,true);
    }

    void play(State& z,Run& run,const WorldRisk& env,const std::string& stage,
              int phase,int steps,int mu,Change op,bool observe=false) const {
#ifdef RECORD_BALANCES
        payments.begin(z,60);
#endif
        run.play(z,env,steps,stage=="source" ? risk : 384,mu,60,op,observe);
#ifdef RECORD_BALANCES
        if (stage!="reserve_start") assert(payments.f0gain>=30*payments.f0first);
#endif
        print(stage,phase,z,run);
    }

    void test(State& src,int phase) const {
        const auto environment=WorldRisk(host,8);
        auto garden=transplant(src,host,entire);
        auto arm=[&](const std::string& name,Change op,int mu=0,bool observe=false) {
            auto z=std::make_unique<State>(src.live() ? *garden : src);
            if (src.live() && name!="reserve") start_at_thirty(*z,false);
            Run run(config(model));
            play(*z,run,environment,name+"_start",phase,1800,mu,op,observe);
            play(*z,run,environment,name,phase,5400,mu,op,observe);
        };
        arm("intact",normal,0,true);
        arm("ongoing",normal,8);
#ifndef PILOT
        if (phase==phases) {
            arm("same",duplicate);
            arm("cut",disconnect,0,true);
            arm("drop",disable_delta);
            arm("keep",preserve_delta);
            arm("same_on",duplicate,8);
            arm("cut_on",disconnect,8);
            arm("drop_on",disable_delta,8);
            arm("reserve",normal);
        }
#endif
    }

    void run() const {
        auto z=std::make_unique<State>(seed,Env{1,1,1,96});
        start_at_thirty(*z,true);
        Run r(config(model));
        const WorldRisk landscape(seed,8);
        for (int k=1;k<=phases;++k) {
            play(*z,r,landscape,"source",k,2400,8,normal);
#ifdef PILOT
            if (k%6==0) test(*z,k);
#else
            if (k==6 || k==phases) test(*z,k);
#endif
        }
    }
};
}
#ifndef TEST_INDEPENDENT
int main() {
    Experiment s{};
    if (!(std::cin>>s.seed>>s.host>>s.model>>s.risk>>s.phases) || s.seed==s.host ||
          s.model<0 || s.model>1 || s.risk<1 || s.risk>384 || s.phases<=0 || s.phases%6) return 2;
    s.run();
    return std::cout.flush() ? 0 : 1;
}
#endif
