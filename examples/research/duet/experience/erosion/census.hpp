// Read-only measurements of the current genotype. The probe's scratch
// world is never returned to the population.
#pragma once
#include "../report.hpp"

namespace {
static_assert(n == 3 && loci == 36 && kActions == 7 && kInitialPopulation == 256);
constexpr auto active_laws = laws | kSymmetricJungle;
constexpr Economy budget{30,true,15};

struct Shape {
    bool opposed{}, gain{}, exact{}, aligned{};
    explicit Shape(const Genes& g) {
        for (int i=0; i<n; ++i) {
            const int b=g.get(i+n);
            if (!b || b != -g.get(i)) continue;
            opposed=true;
            const bool positive = b*(g.get(out+5*n+i)-g.get(out+i)) > 0;
            gain |= positive;
            int radius=0;
            for (int j=0; j<n; ++j) radius += std::abs(g.get(rec+i*n+j));
            if (std::abs(b) > radius) {
                exact=true;
                aligned |= positive;
            }
        }
    }
};

struct ProbeResult {
    int up{},down{};
    int difference() const { return up-down; }
};

struct CommonProbe {
    // All genotypes from this origin face identical native decision inputs,
    // a cleared hidden state and matched changes of +/-5 at fixed end energy.
    World table;
    explicit CommonProbe(unsigned seed) : table(seed) {}

    ProbeResult test(const std::uint8_t* row, int slot, const Genes& g) {
        auto key=rng_tick_key(table.header(),0);
        auto* e=field<std::int16_t>(table.row,kEnergyOffset);
        auto* food=field<std::uint16_t>(table.row,kResourceOffset);
        auto* policy=field<std::int32_t>(table.row,kExpressedPolicyOffset);
        auto* actual=field<std::int32_t>(row,kExpressedPolicyOffset);
        ProbeResult result;
        for (int j : {0,64,128,192}) {
            assert(table.alive(j));
            for (int k=0;k<kActions;++k) for (int group=0;group<4;++group)
                policy[expressed_policy_index(k,group,j)]=actual[expressed_policy_index(k,group,slot)];
            for (int energy : {30,45,59,60,75}) {
                e[j]=energy;
                int score[2][kActions];
                for (int b : {0,1}) {
                    const auto h=g.next({},energy-32-(b ? 5 : -5),energy-32);
                    g.scores(h,96,score[b]);
                }
                for (int stock : {8,64}) {
                    food[table.positions()[j]]=stock;
                    const bool low =controller_action(table.row,j,active_laws,key,0,score[0])==5;
                    const bool high=controller_action(table.row,j,active_laws,key,0,score[1])==5;
                    result.up += high && !low;
                    result.down += low && !high;
                }
            }
        }
        return result;
    }
};

// For an independent 1/32 sample of births, replay the recombination choices
// in a scratch row with all mutations disabled. The two versions have the
// same parents, chromosome choices, child id and standardized contexts.
struct Newborns {
    alignas(64) std::uint8_t shadow[kStateBytes];
    long sampled{}, opposed_gain{}, opposed_loss{}, improved{}, impaired{};
    long before{}, after{}, uptake_up{}, uptake_down{};

    void sample(State& z, int j, const LifecycleEventRow& event, uint2 key,
                CommonProbe& probe, bool native, bool circuit) {
        const auto id=event.agent_id;
        if (counter_rng32(key,0x71cf31u,id,0,0) & 31u) return;
        ++sampled;
        std::memcpy(shadow,z.w.row,kStateBytes);
        const int a=z.by_id.at(event.parent_a_id), b=z.by_id.at(event.parent_b_id);
        inherit_child_genome_reference(shadow,a,b,j,key,active_laws & ~kMutation,id);
        const auto bits=counter_rng32(key,0x71cf02u,id,0,0);
        Genes g{};
        g.copy[0]=z.agents[a].g.copy[bits & 1u];
        g.copy[1]=z.agents[b].g.copy[(bits>>1) & 1u];
        const auto& child=z.agents[j].g;
        if (!circuit) assert(child.copy[0]==g.copy[0] && child.copy[1]==g.copy[1]);
        if (!native) {
            for (int h : {0,1}) {
                for (int k=0;k<kPolicyLoci;++k) {
                    const int x=policy_allele_index(h,k,j);
                    assert(field<std::int8_t>(shadow,kPolicyAllelesOffset)[x] ==
                           field<std::int8_t>(z.w.row,kPolicyAllelesOffset)[x]);
                }
                for (int k=0;k<kTraitLoci;++k) {
                    const int x=trait_allele_index(h,k,j);
                    assert(field<std::int16_t>(shadow,kTraitAllelesOffset)[x] ==
                           field<std::int16_t>(z.w.row,kTraitAllelesOffset)[x]);
                }
            }
        }
        const int x=probe.test(shadow,j,g).difference();
        const int y=probe.test(z.w.row,j,child).difference();
        before+=x;
        after+=y;
        improved+=y>x;
        impaired+=y<x;
        const Shape old(g), current(child);
        opposed_gain+=!old.opposed && current.opposed;
        opposed_loss+=old.opposed && !current.opposed;
        auto uptake=[&](auto* row) {
            return std::abs(int(field<std::int16_t>(row,kExpressedTraitOffset)[expressed_trait_index(2,j)])) & 3;
        };
        uptake_up+=uptake(z.w.row)>uptake(shadow);
        uptake_down+=uptake(z.w.row)<uptake(shadow);
    }
    void emit() const {
        for (long x : {sampled,opposed_gain,opposed_loss,improved,impaired,before,after,uptake_up,uptake_down})
            std::cout << ',' << x;
    }
};

void census(State& z, CommonProbe& probe) {
    auto& w=z.w;
    auto* traits=field<std::int16_t>(w.row,kExpressedTraitOffset);
    auto* policy=field<std::int8_t>(w.row,kPolicyAllelesOffset);
    auto* alleles=field<std::int16_t>(w.row,kTraitAllelesOffset);
    auto* energy=field<std::int16_t>(w.row,kEnergyOffset);
    auto* occupancy=field<std::uint16_t>(w.row,kOccupancyOffset);
    long sex{},mature{},edges{},balance{},health{},ages{},stock{},waste{},impact{};
    long uptake[4]{},wdl{},jungle{},life{},bias{},energy_slope{},food_slope{},waste_slope{};
    long network_het{},native_het{},trait_het{},opposed{},gain{},exact{},aligned{};
    long up{},down{},responsive{},reverse{};
    auto first_sex=[&](int j) { return traits[expressed_trait_index(0,j)]<0; };
    for (int j=0; j<kCapacity; ++j) if (w.alive(j)) {
        const auto& g=z.agents[j].g;
        const Shape shape(g);
        opposed+=shape.opposed;
        gain+=shape.gain;
        exact+=shape.exact;
        aligned+=shape.aligned;
        const auto sample=probe.test(w.row,j,g);
        up+=sample.up;
        down+=sample.down;
        responsive+=sample.difference()>0;
        reverse+=sample.difference()<0;
        sex+=first_sex(j);
        if (energy[j]>=60) {
            ++mature;
            for (int direction : {2,3}) {
                const int k=occupancy[movement_target(w.positions()[j],direction)];
                if (k!=kEmpty && energy[k]>=60 && first_sex(k)!=first_sex(j)) ++edges;
            }
        }
        balance+=energy[j];
        health+=field<std::int16_t>(w.row,kHealthOffset)[j];
        ages+=field<std::uint16_t>(w.row,kAgeOffset)[j];
        auto trait=[&](int i) { return std::abs(int(traits[expressed_trait_index(i,j)])); };
        ++uptake[trait(2)&3];
        wdl+=trait(3)&3;
        jungle+=trait(4)&7;
        life+=trait(6)&127;
        auto contrast=[&](int feature) {
            auto value=[&](int action) {
                int k=kActions*feature+action;
                return int(midpoint_i8(policy[policy_allele_index(0,k,j)],policy[policy_allele_index(1,k,j)]));
            };
            return value(5)-value(0);
        };
        bias+=contrast(0);
        energy_slope+=contrast(1);
        food_slope+=contrast(3);
        waste_slope+=contrast(9);
        for (int k=0;k<loci;++k) network_het+=g.copy[0][k]!=g.copy[1][k];
        for (int k=0;k<kPolicyLoci;++k)
            native_het+=policy[policy_allele_index(0,k,j)]!=policy[policy_allele_index(1,k,j)];
        for (int k=0;k<kTraitLoci;++k)
            trait_het+=alleles[trait_allele_index(0,k,j)]!=alleles[trait_allele_index(1,k,j)];
    }
    if (z.live()) for (int site=0;site<kSites;++site) {
        stock+=field<std::uint16_t>(w.row,kResourceOffset)[site];
        waste+=field<std::uint16_t>(w.row,kWasteOffset)[site];
        impact+=field<std::uint16_t>(w.row,kEedImpactOffset)[site];
    }
    for (long x : {sex,mature,edges,balance,health,ages,stock,waste,impact,
                   uptake[0],uptake[1],uptake[2],uptake[3],wdl,jungle,life,
                   bias,energy_slope,food_slope,waste_slope,network_het,native_het,trait_het,
                   opposed,gain,exact,aligned,up,down,responsive,reverse})
        std::cout << ',' << x;
}
}  // namespace
