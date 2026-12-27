// Use the original recovery evolution and counting functions unchanged.
#define main archived_recovery_main
#include "../recovery.cpp"
#undef main
#include <fstream>
#include <map>

namespace {
using namespace duet;
static_assert(n==3 && loci==36 && !(laws & kRandomTies));
constexpr unsigned seed=980168897, original=990174339;
constexpr unsigned fresh(int i) { return 995000053u + i*1987u; }

struct Census {
    World ref{original};
    std::map<Copy, int> copies;
    std::ofstream hap, agents;
    explicit Census(const std::string& path)
        : hap(path+"/copies.csv"), agents(path+"/agents.csv") {
        assert(ref.alive(0));
        hap << "copy";
        for (int k=0;k<loci;++k) hap << ",w" << k;
        hap << '\n';
        agents << "host,arm,tick,uid,left,right,actions\n";
    }

    int identify(const Copy& c, bool donor) {
        auto [p, novel]=copies.try_emplace(c,int(copies.size()));
        if (novel) {
            assert(donor);
            hap << p->second;
            for (auto v:c) hap << ',' << int(v);
            hap << '\n';
        }
        return p->second;
    }

    // Standardized policy inputs. Only the expressed policy and chromosome
    // pair come from the individual. Leave the observed world untouched.
    void observe(State& z, unsigned host, const char* arm, int t) {
        const auto key=rng_tick_key(ref.header(),0);
        const auto* src=field<std::int8_t>(z.w.row,kPolicyAllelesOffset);
        auto* dst=field<std::int8_t>(ref.row,kPolicyAllelesOffset);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& g=z.agents[j].g;
            if (t==0) assert(z.agents[j].h==Hidden{});
            for (int h:{0,1}) for (int k=0;k<kPolicyLoci;++k)
                dst[policy_allele_index(h,k,0)] = src[policy_allele_index(h,k,j)];
            express_genome(ref.row,0);
            agents << host << ',' << arm << ',' << t << ',' << z.w.ids()[j] << ','
                   << identify(g.copy[0],host==0) << ',' << identify(g.copy[1],host==0) << ',';
            for (int e=8;e<=56;e+=8) {
                field<std::int16_t>(ref.row,kEnergyOffset)[0]=e;
                for (int s=0;s<27;++s) {
                    const Hidden h{s%3-1,s/3%3-1,s/9-1};
                    int extra[kActions];
                    g.scores(h,z.env.gain,extra);
                    agents << controller_action(ref.row,0,laws,key,0,extra);
                }
            }
            agents << '\n';
        }
        assert(agents.flush() && hap.flush());
    }
};

struct Arm { const char* name; int da{},db{}; bool noise_a{},noise_b{},cut{}; };
constexpr Arm common[] = {{"flux"},{"a1",-1},{"a3",1},{"a1_noise_a",-1,0,true},
                          {"a1_noise_b",-1,0,false,true},{"a1_cut",-1,0,false,false,true},
                          {"a1_b2",-1,1}};
constexpr Arm archived[] = {{"noise_a",0,0,true},{"noise_b",0,0,false,true},
                            {"cut",0,0,false,false,true},{"b0",0,-1},{"b2",0,1}};

void run(Census& c, State& donor, unsigned host) {
    const Study study{seed,host,1,1};
    auto base=transplant(donor,host,entire);
    c.observe(*base,host,"fresh",0);
    const auto arm=[&](Arm a) {
        auto z=std::make_unique<State>(*base);
        Trial q{1800,1024,1024,0,0,a.noise_a,a.noise_b,a.cut,true,a.da,a.db};
        const bool detail=std::string(a.name)=="flux" || std::string(a.name)=="a1";
        if (host==original && detail) {
            // Diagnostics on a disposable copy leave the original counters intact.
            auto early=std::make_unique<State>(*base);
            auto pulse=q;
            pulse.ticks=128;
            for (int t=128;t<=1024;t+=128) {
                Study::evolve(*early,pulse,4);
                c.observe(*early,host,a.name,t);
            }
        }
        Study::evolve(*z,q,4);
        study.record(*z,"transport",(std::string(a.name)+"_start").c_str());
        if (detail) c.observe(*z,host,a.name,1800);
        q.ticks=5400;
        Study::evolve(*z,q,4);
        study.record(*z,"transport",a.name);
        if (detail) c.observe(*z,host,a.name,7200);
    };
    for (auto a:common) arm(a);
    if (host==original) for (auto a:archived) arm(a);
    std::cout.flush();
}

// Post-hoc interventions on the rare chromosome enriched in the original A1 host.
constexpr Copy candidate{1,-1,2,-2,0,1, 0,0,0,0,0,0,2,-3,1,
                          1,0,-1,1,0,0,1,0,-1,-1,1,-1,2,1,0,-2,-1,0,2,1,1};
constexpr Copy second{1,-3,2,-2,0,1, 0,1,0,1,0,0,2,-3,1,
                      1,-1,-1,0,0,1,1,0,1,-1,-1,1,0,1,0,-1,-3,0,1,0,0};
Copy nearest(State& donor) {
    int best=1000, copies=0;
    std::map<Copy, int> distances;
    for (int j=0;j<kCapacity;++j) if (donor.w.alive(j))
        for (const auto& c:donor.agents[j].g.copy) {
            if (c==candidate) { ++copies; continue; }
            int d=0;
            for (int k=0;k<loci;++k) d+=std::abs(int(c[k])-candidate[k]);
            best=std::min(best,d);
            distances[c]=d;
        }
    Copy control{};
    int ties=0;
    for (const auto& [c,d]:distances) if (d==best) { control=c; ++ties; }
    assert(copies==4 && best==9 && ties==1);
    return control;
}

void challenge(State& donor, unsigned host, bool doses) {
    const Study study{seed,host,1,1};
    auto base=transplant(donor,host,entire);
    const auto control=nearest(donor);
    auto link=candidate;
    link[7]=1;
    auto other=second;
    other[31]=-1;
    int observed=0,controls=0;
    for (int j=0;j<kCapacity;++j) if (donor.w.alive(j))
        for (const auto& c:donor.agents[j].g.copy) {
            observed+=c==second;
            controls+=c==other;
        }
    assert(observed==4 && controls>0);
    const auto test=[&](Arm a, int dose, const Copy& replacement, const Copy& insert,
                         bool remove_second=false) {
        auto z=std::make_unique<State>(*base);
        int changed=0;
        for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
            const bool set=z->w.ids()[j]<=unsigned(dose);
            changed+=set;
            for (auto& copy:z->agents[j].g.copy) {
                if (copy==candidate) copy=replacement;
                if (remove_second && copy==second) copy=other;
                if (set) copy=insert;
            }
        }
        assert(changed==dose);
        Trial q{1800,1024,1024,0,0,a.noise_a,a.noise_b,a.cut,true,a.da,a.db};
        Study::evolve(*z,q,4);
        study.record(*z,"transport",(std::string(a.name)+"_start").c_str());
        q.ticks=5400;
        Study::evolve(*z,q,4);
        study.record(*z,"transport",a.name);
    };
    test({"removed",-1},0,control,control);
    test({"link",-1},0,link,link);
    test({"removed_second",-1},0,candidate,control,true);
    test({"both",-1},0,control,control,true);
    if (doses) {
        test({"one",-1},1,control,candidate);
        test({"eight",-1},8,control,candidate);
        test({"eight_control",-1},8,control,control);
        test({"all",-1},256,control,candidate);
        test({"all_control",-1},256,control,control);
        test({"all_link",-1},256,control,link);
        test({"all_a2"},256,control,candidate);
        test({"all_noise_a",-1,0,true},256,control,candidate);
        test({"all_noise_b",-1,0,false,true},256,control,candidate);
        test({"second",-1},256,control,second);
        test({"second_control",-1},256,control,other);
        test({"second_a2"},256,control,second);
    }
    std::cout.flush();
}

// Does chromosome 161 implement a conservative joint gate? Test its
// dependence on information at both timings with controlled native policies.
void dual(Census& c, State& donor, unsigned host) {
    const Study study{seed,host,1,1};
    auto base=transplant(donor,host,entire);
    auto pure=[&](const Copy& copy, const char* name) {
        for (int j=0;j<kCapacity;++j) if (base->w.alive(j))
            for (auto& h:base->agents[j].g.copy) h=copy;
        c.observe(*base,host,name,0);
    };
    auto other=second;
    other[31]=-1;
    pure(candidate,"pure50");
    pure(nearest(donor),"pure196");
    pure(other,"pure59");
    pure(second,"pure161");
    for (Arm a : {Arm{"first_noise_a",-1,0,true},Arm{"first_noise_b",-1,0,false,true},
                  Arm{"first_cut",-1,0,false,false,true},Arm{"second_noise_a",0,0,true},
                  Arm{"second_noise_b",0,0,false,true},Arm{"second_cut",0,0,false,false,true}}) {
        auto z=std::make_unique<State>(*base);
        Trial q{1800,1024,1024,0,0,a.noise_a,a.noise_b,a.cut,true,a.da,a.db};
        Study::evolve(*z,q,4);
        study.record(*z,"transport",(std::string(a.name)+"_start").c_str());
        q.ticks=5400;
        Study::evolve(*z,q,4);
        study.record(*z,"transport",a.name);
    }
    std::cout.flush();
}
}

int main(int argc, char** argv) {
    if (argc!=2 && !(argc==3 && std::string(argv[2])=="--dual")) return 2;
    const Study study{seed,original,1,1};
    auto donor=std::make_unique<State>(seed,Env{1,1,1,96});
    const char* stages[]={"warm","first","add","rise","hard"};
    int k=0;
    for (auto q : {Trial{3600,256,0,8,0},Trial{2400,640,0,8,0},Trial{3000,576,288,8,0},
                   Trial{3000,704,576,8,0},Trial{2400,1024,1024,8,0}}) {
        Study::evolve(*donor,q,4);
        study.record(*donor,"transport",stages[k++]);
    }
    assert(donor->live()==512);
    if (std::string(argv[1])=="--challenge") {
        challenge(*donor,original,false);
        for (int i=0;i<32;++i) challenge(*donor,fresh(i),i<8);
        return std::cout.flush() ? 0 : 1;
    }
    Census census(argv[1]);
    census.observe(*donor,0,"source",14400);
    if (argc==3) {
        for (int i=0;i<8;++i) dual(census,*donor,fresh(i));
        return std::cout.flush() ? 0 : 1;
    }
    run(census,*donor,original);
    for (int i=0;i<32;++i) run(census,*donor,fresh(i));
    return std::cout.flush() ? 0 : 1;
}
