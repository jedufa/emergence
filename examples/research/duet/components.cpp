// Factor transfers and substitutions in a common fresh population.
// All interventions start from corresponding donors drawn with the same keys.
#include "model.hpp"

namespace {
using namespace duet;

void retain(State& dst, State& src, unsigned policy_bits, unsigned trait_bits) {
    for (int j = 0; j < kCapacity; ++j) if (dst.w.alive(j)) {
        assert(src.w.alive(j) && dst.w.ids()[j] == src.w.ids()[j]);
        for (int h : {0,1}) {
            for (int l = 0; l < kPolicyLoci; ++l) if ((policy_bits >> (l/kActions)) & 1u) {
                int i = policy_allele_index(h,l,j);
                field<std::int8_t>(dst.w.row,kPolicyAllelesOffset)[i] =
                    field<std::int8_t>(src.w.row,kPolicyAllelesOffset)[i];
            }
            for (int l = 0; l < kTraitLoci; ++l) if ((trait_bits >> l) & 1u) {
                int i = trait_allele_index(h,l,j);
                field<std::int16_t>(dst.w.row,kTraitAllelesOffset)[i] =
                    field<std::int16_t>(src.w.row,kTraitAllelesOffset)[i];
            }
        }
        express_genome(dst.w.row,j);
    }
}

void adjust(State& dst, int threshold) {
    assert(threshold % 8 == 0 && threshold >= -64 && threshold <= 64);
    for (int j = 0; j < kCapacity; ++j) if (dst.w.alive(j)) {
        for (int h : {0,1})
            field<std::int8_t>(dst.w.row,kPolicyAllelesOffset)[policy_allele_index(h,5,j)] =
                threshold/8 - 16;
        express_genome(dst.w.row,j);
    }
}
}

int main() {
    unsigned seed, host;
    int a, b;
    if (!(std::cin >> seed >> host >> a >> b)) return 2;
    auto s = std::make_unique<State>(seed,Env{1,a,b,96});
    for (auto q : {Trial{3600,256,0,8,1}, Trial{2400,640,0,8,1}, Trial{3000,576,288,8,1},
                   Trial{3000,704,576,8,1}, Trial{2400,1024,1024,8,1}}) {
        s->reset();
        s->advance(q);
    }
    auto emit = [&](State& x,const std::string& name) {
        std::cout << seed << ',' << host << ',' << a << ',' << b;
        x.emit(name.c_str());
        std::cout << '\n';
    };
    emit(*s,"hard");
    auto founder = transplant(*s,host,circuit);
    auto all = transplant(*s,host,entire);
    auto assess = [&](State& z, const std::string& name, int noise=0, int clearance=1) {
        z.reset();
        z.advance({1800,1024,1024,0,clearance,noise==1,noise==2,false,true});
        emit(z,name);
    };
    const auto parts = [&](const char* name, unsigned p, unsigned t) {
        auto z = std::make_unique<State>(*founder);
        retain(*z,*all,p,t);
        assess(*z,name);
    };
    constexpr unsigned uptake = 1u<<2;
    parts("intact",0xffff,0xffff);
    parts("circuit",0,0);
    parts("with_policy",0xffff,0);
    parts("with_traits",0,0xffff);
    parts("policy_uptake",0xffff,uptake);
    parts("except_uptake",0xffff,0xffff^uptake);
    parts("bias",1,0xffff);
    parts("energy",2,0xffff);
    parts("bias_energy",3,0xffff);
    parts("other",0xfffc,0xffff);
    parts("no_bias",0xfffe,0xffff);
    parts("no_energy",0xfffd,0xffff);
    for (int level : {-48,-32,-16,0,8,16,24,40}) {
        for (int t = 0; t < 2; ++t) {
            auto z = std::make_unique<State>(*founder);
            if (t) retain(*z,*all,0,uptake);
            adjust(*z,level);
            assess(*z,(t?"uptake_":"level_")+std::to_string(level));
        }
    }
    return std::cout.flush() ? 0 : 1;
}
