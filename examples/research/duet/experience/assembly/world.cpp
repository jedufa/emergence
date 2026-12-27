// One complete 4,800-step run. Use the opening screen's observers, founder
// checks, inheritance of empty controller strands and unchanged clock mask.
#include <cstdint>
#include <set>
#include <array>
namespace assembly {
std::uint64_t native_mask;
bool edit_policy,edit_traits;
}
#ifdef ASSEMBLY_LINKAGE
namespace linkage {
int address(int block);
void capture(const std::uint8_t* row,std::uint64_t tick);
}
#endif
#define main opening_screen_main
#include "../opening/world.cpp"
#undef main
#ifdef ASSEMBLY_LINKAGE
#include "linkage.hpp"
#endif

namespace {
struct RuleSet {
    bool mirror, founder, whole, edit_native, edit_extra;
    explicit RuleSet(const std::string& arm, int part)
        : mirror(arm=="mirror"), founder(mirror || arm=="founder"), whole(founder || arm=="whole" || arm=="linked"),
          edit_native(arm=="native" || arm=="policy" || arm=="trait"), edit_extra(arm=="memory") {
        if (arm=="full" || arm=="linked" || (arm=="early" && part==1) || (arm=="late" && part==2))
            edit_native=edit_extra=true;
    }
    std::uint64_t mask() const {
        auto bits=memory::mask;
        if (!edit_native) bits&=~std::uint64_t(kMutation);
        if (whole) bits=(bits & ~std::uint64_t(kRecombination)) | kWholeCopy;
        return bits;
    }
};

struct CountsHere {
    long first_rest{}, first_two{}, rest_two{}, first_closed{}, closed_two{};
    long policy_hits{}, trait_hits{}, mosaic{}, novel{}, rest_novel{};
    void emit() const {
        for (auto v:{first_rest,first_two,rest_two,first_closed,closed_two,
                     policy_hits,trait_hits,mosaic,novel,rest_novel}) std::cout<<v<<',';
    }
};

// Exact masked packed policy. Equality does not imply matching behavior in
// different agents. Extra units and physical traits do not enter this key.
using Matrix=std::array<std::int32_t,kActions*4>;
Matrix matrix(const std::uint8_t* row,int j) {
    auto* p=field<std::int32_t>(row,kExpressedPolicyOffset);
    Matrix result;
    for (int k=0;k<kActions;++k) for (int g=0;g<4;++g)
        result[4*k+g]=p[expressed_policy_index(k,g,j)];
    return result;
}

struct Census : Watch {
    RuleSet rule;
    CountsHere obs{};
    std::set<Matrix> originals;
    std::array<bool,kCapacity> novel{};
    std::uint64_t last_opening_id{};
    Census(const std::string& path,Arena& z,RuleSet r):Watch(path),rule(r) {
        for (int j=0;j<kInitialPopulation;++j) originals.insert(matrix(z.w.row,j));
    }

    // Independently decode the native segregation and point draws and
    // check every inherited policy and trait copy before any override.
    void check(Arena& z,int j,const LifecycleEventRow& e,uint2 key,const int* parents) {
        auto* policy=field<std::int8_t>(z.w.row,kPolicyAllelesOffset);
        const auto* traits=field<std::int16_t>(z.w.row,kTraitAllelesOffset);
        bool original[2][2]={{true,true},{true,true}};
        for (int block=0;block<kRecombinationBlocks;++block) {
#ifdef ASSEMBLY_LINKAGE
            const int address=linkage::expected[block];
#else
            const int address=rule.whole ? 0:block;
#endif
            const auto v=counter_rng4x32(key,kDomainRecombination |
                (std::uint64_t(address)<<32),e.agent_id,e.parent_a_id,e.parent_b_id);
            const auto bits=v.x^v.y^v.z^v.w;
            for (int k=8*block;k<8*block+8;++k) {
                unsigned draws[2]{};
                if (rule.edit_native) {
                    const auto u=counter_rng4x32(key,kDomainMutation,e.agent_id,k,0);
                    draws[0]=u.x^u.z;
                    draws[1]=u.y^u.w;
                }
                auto inherited=bits;
#ifdef ASSEMBLY_ACTIVE
                if (k>=kPolicyLoci) {
                    constexpr int trait_key[]={14,17,18,19,20,14,22,14,15,15,15,15,15,15,15,15};
                    const auto t=counter_rng4x32(key,kDomainRecombination |
                        (std::uint64_t(trait_key[k-kPolicyLoci])<<32),e.agent_id,e.parent_a_id,e.parent_b_id);
                    inherited=t.x^t.y^t.z^t.w;
                }
#endif
                for (int a=0;a<2;++a) {
                    const int copy=(inherited>>a)&1, p=parents[a];
                    const bool permitted=k<kPolicyLoci ? assembly::edit_policy : assembly::edit_traits;
                    const bool hit=permitted && (draws[a]&65535u)<kMutationThresholdV2;
                    const int delta=hit ? ((draws[a]&65536u) ? 1:-1) : 0;
                    if (k<kPolicyLoci) {
                        const int value=policy[policy_allele_index(copy,k,p)];
                        for (int b=0;b<2;++b) original[a][b]&=value==policy[policy_allele_index(b,k,p)];
                        assert(policy[policy_allele_index(a,k,j)]==clamp_i8(value+delta));
                        obs.policy_hits+=hit;
                    } else {
                        const int l=k-kPolicyLoci;
                        const int value=traits[trait_allele_index(copy,l,p)];
                        assert(traits[trait_allele_index(a,l,j)]==clamp_i16(value+delta));
                        obs.trait_hits+=hit;
                    }
                }
            }
        }
        // Count transmitted policy strands differing from *both* of the
        // transmitting parent's homologs before mutation. Uniform blocks
        // can switch ancestral source without ever changing alleles.
        for (int a=0;a<2;++a) obs.mosaic+=!original[a][0] && !original[a][1];
        assert(!rule.whole || !obs.mosaic);
        if (rule.founder) {
            // No newborn acts or mates again this tick. Preserve native
            // trait transmission and the true IDs of both parents.
            const auto bit=counter_rng32(key,0x71d2e6u,e.agent_id,0,0)&1u;
            const int parent=parents[bit^unsigned(rule.mirror)];
            for (int k=0;k<kPolicyLoci;++k) {
                auto v=policy[policy_allele_index(0,k,parent)];
                assert(v==policy[policy_allele_index(1,k,parent)]);
                for (int a=0;a<2;++a) policy[policy_allele_index(a,k,j)]=v;
            }
            express_genome(z.w.row,j);
            mask_time(z,j);
            assert(matrix(z.w.row,j)==matrix(z.w.row,parent));
        }
    }

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
#ifdef ALTERNATE_LINKAGE
        linkage::recopy(z,j,e,key);
#endif
        Watch::birth(z,j,e,key);
        const int p[]={z.by_id.at(e.parent_a_id),z.by_id.at(e.parent_b_id)};
        check(z,j,e,key,p);
#ifdef ASSEMBLY_LINKAGE
        linkage::record(z,j,e,key,p,last_opening_id);
#endif
        const auto step=z.w.header()[kNextAbsoluteTick];
        const bool rest=!gate::action[p[0]] && !gate::action[p[1]];
        const bool two=std::min(e.parent_a_id,e.parent_b_id)>kInitialPopulation;
        if (rest) {
            if (!obs.first_rest) obs.first_rest=step;
            if (two) {
                if (!obs.first_two) obs.first_two=step;
                ++obs.rest_two;
            }
            obs.rest_novel+=novel[p[0]] || novel[p[1]];
        }
        if (step>2400) {
            assert(last_opening_id>=kInitialPopulation && rest && two);
            if (std::min(e.parent_a_id,e.parent_b_id)>last_opening_id) {
                if (!obs.first_closed) obs.first_closed=step;
                ++obs.closed_two;
            }
        }
        novel[j]=!originals.contains(matrix(z.w.row,j));
        obs.novel+=novel[j];
        assert(!rule.founder || !obs.novel);
    }
};

// Native row, plus every living controller's active hereditary and working
// state and recording buffers. Dead slots' auxiliary objects are discarded
// on reuse. Match the first segment exactly across paired continuations.
void snapshot(const std::string& path,Arena& z) {
    std::ofstream out(path,std::ios::binary);
    assert(out);
    bytes(out,z.w.row,kStateBytes);
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        const auto& g=z.genes[j];
        for (const auto& strand:g.copy) {
            bytes(out,&strand.size,1);
            bytes(out,strand.bases.data(),strand.bases.size());
        }
        bytes(out,g.silent,states);
        const auto& h=z.net[j].h;
        bytes(out,h.data(),h.size());
        const auto& r=z.record[j];
        bytes(out,r.value.data(),r.value.size());
        bytes(out,r.sites,2);
        bytes(out,r.amounts,2);
        bytes(out,r.fees,2);
        bytes(out,&r.age,1);
    }
    out.close();
    assert(out);
}
}

int main(int argc,char** argv) {
#ifdef ASSEMBLY_ACTIVE
    const std::set<std::string> arms={"loose","both"};
#elif defined(ASSEMBLY_LINKAGE)
    const std::set<std::string> arms={"whole","split","bodies","weights","mix","before","after"};
#else
    const std::set<std::string> arms={"founder","whole","mix","linked","native","memory","early","late","full",
                                        "policy","trait","mirror"};
#endif
    unsigned seed;
    std::string name;
    if (argc!=2 || !(std::cin>>seed>>name) || !arms.contains(name)) return 2;
    const std::string path=argv[1];
    gate::duration=2400;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    Census w(path,*z,RuleSet(name,1));
    auto* header=z->w.header();
    for (int i=1;i<=2;++i) {
        auto& m=gate::stats;
        w.q={};
        w.obs={};
        w.rule=RuleSet(name,i);
#ifdef ASSEMBLY_ACTIVE
        linkage::choose(name=="loose" ? "bodies":"mix");
#elif defined(ASSEMBLY_LINKAGE)
        if (name=="before") linkage::choose(i==1 ? "mix":"bodies");
        else if (name=="after") linkage::choose(i==1 ? "bodies":"mix");
        else linkage::choose(name);
#endif
        assembly::native_mask=w.rule.mask();
        assembly::edit_policy=w.rule.edit_native && name!="trait";
        assembly::edit_traits=w.rule.edit_native && name!="policy";
        const auto start=header[kNextAbsoluteTick], hits=header[kMutationCount], blocks=header[kRecombinationCount];
        Test test;
        test.inspect=true;
        const auto c=play(*z,env,2400,144,w.rule.edit_extra,test,w);
        assert(header[kMutationCount]-hits==std::uint64_t(w.obs.policy_hits+w.obs.trait_hits));
        assert(header[kRecombinationCount]-blocks==std::uint64_t(w.rule.whole ? 0:kRecombinationBlocks*c.births));
        for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
            w.q.zero_width+=z->net[j].size()==0;
            w.q.at_cap+=z->net[j].size()==6;
            if (i==2) assert(z->w.ids()[j]>w.last_opening_id);
        }
        if (i==1) w.last_opening_id=header[kNextAgentId]-1;
        assert(w.closed && m.checked==c.decisions && m.spent+m.hurt+m.old==kInitialPopulation);
        assert(m.resting+m.mixed+m.gathering==c.births && m.gather_parents==m.mixed+2*m.gathering);
        assert(m.forage_plus+m.forage_minus+m.forage_zero==m.gather_parents);
        if (i==2) {
            assert(!m.gather_parents && w.obs.rest_two==c.births);
            assert(!z->live() || (w.obs.closed_two && c.breeders>=2));
        }
        snapshot(path+std::to_string(i),*z);
#ifdef ASSEMBLY_LINKAGE
        linkage::emit(w.obs.first_closed);
#endif
        w.obs.emit();
        m.emit();
        std::cout<<gate::duration<<','<<w.first<<','<<w.grand<<','<<w.two<<','
                 <<seed<<",independent,source,"<<i<<','<<start<<','<<w.first_unit<<','<<w.first_deep;
        w.q.emit();
        c.emit();
        m.resting=m.mixed=m.gathering=m.forage_plus=m.forage_minus=m.forage_zero=0;
        m.parent_fees=m.checked=m.gather_parents=0;
    }
    return std::cout.flush() ? 0 : 1;
}
