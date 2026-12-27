// Static and synthetic checks only. No population, world initialization or tick.
// Build instructions are in README.md.
#define DUET_UNITS 2
#include "../memory/acquisition.hpp"
#include "../../../../../engine/perf/cuda_full_evolution_v2/workhorse/native/science_effects_v2.cuh"
#include "../../../../../engine/perf/native/recurrent/modular_recurrent_v1.hpp"

namespace {
static_assert(kCapacity==512 && kFeatures==16 && kActions==7);
static_assert(kPolicyLoci==112 && kTraitLoci==16 && kLinkedLoci==128);
static_assert(kMutationThresholdV2==2048 && kRecombinationBlocks==16);
static_assert(n==2 && loci==22);

void native_masking() {
    alignas(64) std::uint8_t row[kStateBytes]{};
    auto* a=field<std::int8_t>(row,kPolicyAllelesOffset);
    constexpr int gather=5;
    const auto index=policy_allele_index(0,gather,0);
    const auto action=[&] {
        express_genome(row,0);
        return controller_action(row,0,kFullCapabilityMask,uint2{});
    };
    constexpr unsigned up=1u<<16;
    assert(action()==0);
    assert(!apply_mutation_draw(row,0,0,gather,up+2048));
    assert(apply_mutation_draw(row,0,0,gather,up));
    assert(a[index]==1 && action()==0); // One changed allele still expresses zero.
    assert(apply_mutation_draw(row,0,1,gather,up));
    assert(action()==gather);
    a[index]=127;
    assert(apply_mutation_draw(row,0,0,gather,up));
    assert(a[index]==127); // Selected and counted at the clamp, no new value.
    // 64 equal mass classes per allele under the independent uniform-draw
    // calculation. These represent probabilities, not measured frequencies.
    int changes_zero=0,changes_nonzero=0;
    for (int i=0;i<64;++i) for (int j=0;j<64;++j) {
        auto step=[](int d) {return (d==0)-(d==1);};
        changes_zero+=midpoint_i8(step(i),step(j))!=0;
        changes_nonzero+=midpoint_i8(-8+step(i),-8+step(j))!=-8;
    }
    assert(changes_zero==2 && changes_nonzero==126);
    Genes g{};
    g.copy[0][0]=1;
    assert(g.get(0)==1 && cfg.weight(g.get(0))==1);
    std::cout << "W32 changed expression from homozygous 0 and -8: "
              << changes_zero << "/4096, " << changes_nonzero << "/4096\n";
}

void ranked_bounds() {
    // All distinct signed input/link maps, omitting the motor coefficients.
    int maps=0,comparisons=0;
    for (int a:{-1,0,1}) for (int b:{-1,0,1}) for (int e:{-2,-1,0,1,2}) {
        Genes g{};
        g.copy[0][0]=a;
        g.copy[0][1]=b;
        if (e) {
            const int dest=std::abs(e)-1;
            g.copy[0][n+dest]=1;
            g.copy[0][rec+dest*n+(1-dest)]=(e>0 ? 1 : -1);
        }
        auto ch=differences(cfg,g);
        ++maps;
        comparisons+=ch[0] || ch[1];
        for (int prior:{1,30,1024,32767}) for (int current:{1,30,1024,32767}) {
            auto after=[&](Hidden h) {return cfg.next(g,cfg.next(g,h,prior),current);};
            const auto v=after(Hidden{});
            assert(v==after({-1023,1023}) && v==after({1023,-1023}));
            const auto duplicate=cfg.next(g,cfg.next(g,Hidden{},current),current);
            for (int i=0;i<n;++i) if (!ch[i]) {
                assert(clamp_int(v[i],-1,1)==clamp_int(duplicate[i],-1,1));
            }
        }
    }
    assert(maps==45 && comparisons==8);
    // A witness that the separately configured dense model can retain
    // an older signal when the latest two inputs and native scores agree.
    Config dense=cfg;
    dense.topology=0;
    dense.offset=32;
    Genes g{};
    g.copy[0][0]=1;
    g.copy[0][rec]=1;
    g.copy[0][out+5*n]=1;
    alignas(64) std::uint8_t row[kStateBytes]{};
    field<std::int16_t>(row,kEnergyOffset)[0]=32;
    auto decide=[&](int earlier) {
        Hidden h{};
        for (int x:{earlier,32,32}) h=dense.next(g,h,x);
        int score[kActions];
        dense.scores(g,h,96,score);
        return controller_action(row,0,kFullCapabilityMask,uint2{},0,score);
    };
    assert(decide(40)==5 && decide(24)==0);
    std::cout << "Ranked maps: " << maps << ", comparison maps: " << comparisons
              << ". Dense lag-two witness passed.\n";
}

void workhorse_targets() {
    // Mirror the original default draw gate and modulus over the low bits.
    // The opt-in sampler is a separate host/device helper in Workhorse.
    std::array<bool,32> legacy{};
    std::array<bool,512> separate{};
    for (unsigned draw=0;draw<512;++draw) {
        if ((draw&7u)==0) legacy[draw%32]=true;
        auto t=workhorse_effects_v2::mutation_target(draw);
        separate.at(t.locus+32*t.copy+64*t.bit)=true;
    }
    for (int j=0;j<32;++j) assert(legacy[j]==(j%8==0));
    for (auto v:separate) assert(v);
    std::cout << "Workhorse default target loci: 0, 8, 16, 24. "
              << "Opt-in helper covers all 512 bit positions.\n";
}

void separate_modular_api() {
    namespace m=eiel::recurrent::modular_v1;
    m::FixedEnvelope bank{};
    m::initialize_empty(&bank,m::CapacityProfile::kLegacy12x32);
    m::ModuleRecord first{};
    first.module_instance_id=1;
    first.homology_id=10;
    first.topology_key=20;
    first.op=m::Operator::kIntegrator;
    first.integrator={1.0F,0.5F,0.5F,0.5F};
    std::uint16_t original=0,copy=0;
    assert(m::activate_module(&bank,first,false,&original)==m::Status::kOk);
    for (int op=0;op<4;++op) {
        auto test=bank;
        const auto result=m::mutate_two_draws(&test,op/4.0F,0.5F);
        assert(static_cast<int>(result.operation)==op && test.module_count==1);
    }
    assert(m::neutral_duplicate(&bank,original,2,11,21,&copy)==m::Status::kOk);
    assert(bank.module_count==2 && bank.modules[copy].integrator.output_gain==0);
    m::ModuleStep step{};
    assert(m::step_module(&bank,copy,1.0F,0,&step)==m::Status::kOk);
    assert(step.state_after!=0 && step.output==0);
    std::cout << "Separate modular API: duplication changed module count; "
              << "the new state changed with zero output.\n";
}
}

int main() {
    native_masking();
    ranked_bounds();
    workhorse_targets();
    separate_modular_api();
}
