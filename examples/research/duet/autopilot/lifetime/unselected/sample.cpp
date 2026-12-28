#include "../../../experience/duplication/recurrence/experiment.cpp"

namespace {
constexpr int sample_tick=2382;
struct Sample : Loop {
    using Loop::Loop;
    unsigned seed{};
    bool scanned{};
    int chosen=-1,eligible{},at_sample{};
    std::string capture;
    void value(const Arena& z,int j,const std::uint8_t* sites,uint2 key,int action,bool bad) {
        const auto tick=field<std::uint64_t>(z.w.row,kHeaderOffset)[kNextAbsoluteTick];
        if (tick==sample_tick) {
            if (!scanned) {
                scanned=true; unsigned best=0; std::uint64_t best_uid=0;
                for (int k=0;k<kCapacity;++k) if (z.w.alive(k)) {
                    ++at_sample;
                    const int age=z.record[k].age;
                    if (age<7 || age>128) continue;
                    ++eligible;
                    const auto uid=field<std::uint64_t>(z.w.row,kAgentIdOffset)[k];
                    const unsigned draw=counter_rng32({seed,1u},0x71dfeeu,uid,0,0);
                    if (chosen<0 || draw<best || (draw==best && uid<best_uid)) {
                        chosen=k; best=draw; best_uid=uid;
                    }
                }
            }
            if (j==chosen) {
                const auto& net=z.net[j]; const auto& h=z.record[j];
                const int n=net.size();
                int fact[6]{},alt[6]{},v[kActions]{},w[kActions]{};
                h.replay(net,limit,fact,128);
                h.replay(net,limit,alt,128,7,h.back(6));
                assert(std::equal(net.h.begin(),net.h.end(),fact));
                net.scores(fact,z.env.gain,v); net.scores(alt,z.env.gain,w);
                assert(controller_action(sites,j,memory::mask,key,0,v)==action);
                const int other=controller_action(sites,j,memory::mask,key,0,w);
                assert(!(memory::mask & kRandomTies));
                std::ostringstream s;
                s<<field<std::uint64_t>(z.w.row,kAgentIdOffset)[j]<<','<<j<<','<<h.age<<','<<field<std::uint16_t>(z.w.row,kPositionOffset)[j]<<','<<n
                 <<','<<action<<','<<other<<','<<z.env.gain;
                auto list=[&](const int* a,int n) {
                    s<<',';
                    for (int k=0;k<n;++k) { if (k) s<<' '; s<<a[k]; }
                };
                int history[7]; for (int k=0;k<7;++k) history[k]=h.back(7-k);
                list(history,7); list(h.pre(7),n); list(fact,n); list(alt,n); list(score_capture,kActions);
                for (const auto& strand:z.genes[j].copy) {
                    s<<',';
                    for (int k=0;k<length(strand.size);++k) { if (k) s<<' '; s<<strand.read(k); }
                }
                capture=s.str();
            }
        }
        Loop::value(z,j,sites,key,action,bad);
    }
};
}

int main(int argc,char** argv) {
    unsigned seed;
    if (argc!=2 || !(std::cin>>seed)) return 2;
    diagonal::enabled=true; gate::duration=2400;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    auto meter=std::make_unique<Sample>(argv[1]);
    auto& w=*meter;
    w.seed=seed; w.pool=true; w.mode=1;
    Test test; test.inspect=true;
    const auto c=play(*z,env,sample_tick+1,144,true,test,w);
    assert(c.checks==w.q.audited && w.closed && c.births==long(z->w.header()[kBirthCount]));
    assert(w.scanned==(c.ticks==sample_tick+1));
    assert(w.capture.empty()==(w.eligible==0));
    std::cout<<seed<<','<<c.ticks<<','<<c.decisions<<','<<c.births<<','<<c.active<<','
             <<w.at_sample<<','<<w.eligible<<','<<w.q.paid<<'\n';
    if (!w.capture.empty()) std::cout<<w.capture<<'\n';
    keep_state(*z,std::string(argv[1])+".entry");
}
