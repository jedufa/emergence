// Alternate inheritance laws and a read-only probe of ordinary births.
// Included only in the linkage build after the opening screen definitions.
#pragma once
namespace linkage {
static_assert(kPolicyLoci==112 && kTraitLoci==16 && kRecombinationBlocks==16);
static_assert(!(memory::mask & kRandomTies));

std::string mode;
std::array<int,16> expected;
void choose(const std::string& arm) {
    mode=arm;
    if (arm=="whole")   expected={0,0,0,0,0,0,0,0,0,0, 0, 0, 0, 0, 0, 0};
    if (arm=="split")   expected={0,0,0,0,0,0,0,0,0,0, 0, 0, 0, 0,14,14};
    if (arm=="bodies")  expected={0,0,0,0,0,0,0,0,0,0, 0, 0, 0, 0,14,15};
    if (arm=="weights") expected={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,14};
    if (arm=="mix")     expected={0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15};
}

int address(int block) {
    if (block<14 && (mode=="split" || mode=="bodies")) return 0;
    if (block==15 && (mode=="split" || mode=="weights")) return 14;
    return block;
}

#ifdef ALTERNATE_LINKAGE
// The alternate build lets the ordinary kernel inherit first. Before the
// newborn can act, replace the relevant whole class from its parents.
void recopy(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
    const int parents[]={z.by_id.at(e.parent_a_id),z.by_id.at(e.parent_b_id)};
    if (mode=="split" || mode=="bodies") {
        auto* p=field<std::int8_t>(z.w.row,kPolicyAllelesOffset);
        const auto bits=child_recombination_bits(key,e.agent_id,e.parent_a_id,e.parent_b_id,0);
        for (int a=0;a<2;++a) for (int l=0;l<kPolicyLoci;++l)
            p[policy_allele_index(a,l,j)]=p[policy_allele_index((bits>>a)&1u,l,parents[a])];
    }
    if (mode=="split" || mode=="weights") {
        auto* p=field<std::int16_t>(z.w.row,kTraitAllelesOffset);
        const auto bits=child_recombination_bits(key,e.agent_id,e.parent_a_id,e.parent_b_id,14);
        for (int a=0;a<2;++a) for (int l=0;l<kTraitLoci;++l)
            p[trait_allele_index(a,l,j)]=p[trait_allele_index((bits>>a)&1u,l,parents[a])];
    }
#ifdef ASSEMBLY_ACTIVE
    auto* traits=field<std::int16_t>(z.w.row,kTraitAllelesOffset);
    for (int l:{1,2,3,4,6}) {
        const auto bits=child_recombination_bits(key,e.agent_id,e.parent_a_id,e.parent_b_id,16+l);
        for (int a=0;a<2;++a) {
            const int copy=(bits>>a)&1;
            traits[trait_allele_index(a,l,j)]=traits[trait_allele_index(copy,l,parents[a])];
        }
    }
#endif
    express_genome(z.w.row,j);
}
#endif

using Uid=std::uint64_t;
struct Origin {
    Uid id{},born{},source[2]{};
    std::int8_t policy[2][2][kPolicyLoci]{};
} lineage[kCapacity];

struct Decision {
    Uid parent{},born{},site{},energy{},source[2]{},matches{},choices[4]{};
    unsigned inputs[12]{};
    std::string copies;
    void emit() const {
        for (auto v:{parent,born,site,energy,source[0],source[1],matches,
                     choices[0],choices[1],choices[2],choices[3]}) std::cout<<v<<',';
        for (auto v:inputs) std::cout<<v<<',';
    }
} decision[2];
Uid child{};
alignas(64) std::uint8_t before[kStateBytes];

// The disposable build calls this once the site update has completed
// and before any action, move, mortality, or reproduction on this step.
void capture(const std::uint8_t* row,Uid tick) {
    if (tick>=2400 && !child) std::memcpy(before,row,kStateBytes);
}

void examine(int slot,Uid id,uint2 key,Decision& d,Uid step) {
    const auto& g=lineage[slot];
    assert(g.id==id && g.born>2400 && g.born<step);
    assert(field<std::uint64_t>(before,kAgentIdOffset)[slot]==id);
    assert(field<std::uint64_t>(before,kHeaderOffset)[kNextAbsoluteTick]+1==step);
    assert(field<std::uint64_t>(before,kParentAIdOffset)[slot]==g.source[0]);
    assert(field<std::uint64_t>(before,kParentBIdOffset)[slot]==g.source[1]);
    assert(gate::action[slot]==0 && controller_action(before,slot,memory::mask,key)==0);
    d.parent=id;
    d.born=g.born;
    d.site=field<std::uint16_t>(before,kPositionOffset)[slot];
    d.energy=field<std::int16_t>(before,kEnergyOffset)[slot];
    assert(d.energy>=60 && d.energy<=32767);
    std::copy_n(g.source,2,d.source);

    // Enough native input data to rescore the two real choices and all
    // alternatives independently outside the simulator.
    const auto* occupancy=field<std::uint16_t>(before,kOccupancyOffset);
    d.inputs[0]=field<std::int16_t>(before,kHealthOffset)[slot];
    d.inputs[1]=field<std::uint16_t>(before,kResourceOffset)[d.site];
    d.inputs[2]=field<std::uint8_t>(before,kWdlActiveOffset)[d.site];
    d.inputs[3]=field<std::uint8_t>(before,kJungleOffset)[d.site];
    d.inputs[4]=field<std::uint16_t>(before,kEedImpactOffset)[d.site];
    d.inputs[5]=field<std::uint16_t>(before,kEedPendingOffset)[d.site];
    d.inputs[6]=field<std::uint16_t>(before,kScentOffset)[d.site];
    d.inputs[7]=field<std::uint16_t>(before,kWasteOffset)[d.site];
    d.inputs[8]=field<std::uint16_t>(before,kAgeOffset)[slot];
    d.inputs[9]=occupancy[movement_target(d.site,1)]!=kEmpty;
    d.inputs[10]=occupancy[movement_target(d.site,2)]!=kEmpty;
    d.inputs[11]=field<std::uint8_t>(before,kTerrainOffset)[d.site];
    auto add=[&](int v){ assert(v>=-2 && v<=2); d.copies+=char('2'+v); };
    d.copies="w";
    for (int a=0;a<2;++a) for (int l=0;l<kPolicyLoci;++l)
        add(field<std::int8_t>(before,kPolicyAllelesOffset)[policy_allele_index(a,l,slot)]);
    for (const auto& source:g.policy) for (const auto& strand:source) for (int v:strand) add(v);
    alignas(64) std::uint8_t scratch[kStateBytes];
    std::memcpy(scratch,before,kStateBytes);
    auto* p=field<std::int8_t>(scratch,kPolicyAllelesOffset);
    for (int i=0;i<4;++i) {
        bool same=true;
        for (int a=0;a<2;++a) for (int l=0;l<kPolicyLoci;++l) {
            const int pos=policy_allele_index(a,l,slot);
            const auto v=g.policy[a][(i>>(1-a))&1][l];
            assert(l/kActions!=14 || v==0); // physically zero with mutation off
            p[pos]=v;
            same&=v==field<std::int8_t>(before,kPolicyAllelesOffset)[pos];
        }
        express_genome(scratch,slot);
        d.choices[i]=controller_action(scratch,slot,memory::mask,key);
        if (same) {
            d.matches|=Uid(1)<<i;
            assert(!d.choices[i]);
        }
    }
    assert(d.matches || mode=="mix" || mode=="weights");
}

void record(Arena& z,int j,const LifecycleEventRow& e,uint2 key,const int* parents,Uid last_id) {
    const auto step=z.w.header()[kNextAbsoluteTick];
    if (step<=2400) return;
    if (child) {
        assert(child<e.agent_id);
        return;
    }
    assert(!z.net[j].size());
    if (e.parent_a_id>last_id && e.parent_b_id>last_id) {
        child=e.agent_id;
        examine(parents[0],e.parent_a_id,key,decision[0],step);
        examine(parents[1],e.parent_b_id,key,decision[1],step);
        return;
    }
    auto& g=lineage[j];
    g.id=e.agent_id;
    g.born=step;
    g.source[0]=e.parent_a_id;
    g.source[1]=e.parent_b_id;
    const auto* p=field<std::int8_t>(z.w.row,kPolicyAllelesOffset);
    for (int a=0;a<2;++a) for (int c=0;c<2;++c) for (int l=0;l<kPolicyLoci;++l)
        g.policy[a][c][l]=p[policy_allele_index(c,l,parents[a])];
}

void emit(long first_closed) {
    assert(bool(first_closed)==bool(child));
    std::cout<<child<<',';
    for (const auto& d:decision) d.emit();
    for (const auto& d:decision) std::cout<<(d.copies.empty() ? "0" : d.copies)<<',';
}
} // namespace linkage
