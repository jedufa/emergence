// Included inside the private opening driver. No change to a population.
struct NoNew {
    bool frozen{};
    long verified{},eligible{},different_reading{};

    void observe_birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        if (!frozen) return;
        static_assert(memory::mask & kMutation);
        static_assert(kPolicyLoci+kTraitLoci==8*kRecombinationBlocks);
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        const auto& g=z.genes[j];
        const auto* policy=field<std::int8_t>(z.w.row,kPolicyAllelesOffset);
        const auto* traits=field<std::int16_t>(z.w.row,kTraitAllelesOffset);
        for (int side:{0,1}) {
            const auto pid=side ? e.parent_b_id : e.parent_a_id;
            const auto p=z.by_id.at(pid);
            assert(p!=j && z.w.ids()[p]==pid);
            // Recover each parent's chosen whole extra strand and silent loci.
            const int src=(bits>>side)&1u;
            const auto& parent=z.genes[p];
            assert(g.copy[side].size==parent.copy[src].size &&
                   g.copy[side].bases==parent.copy[src].bases);
            for (int i=0;i<states;++i) assert(g.silent[i][side]==parent.silent[i][src]);

            // Recover every native policy and trait allele block by block as well.
            for (int block=0;block<kRecombinationBlocks;++block) {
                unsigned hap=0;
                if (memory::mask & (kRecombination | kWholeCopy)) {
                    const unsigned r=child_recombination_bits(key,e.agent_id,e.parent_a_id,e.parent_b_id,
                        (memory::mask & kWholeCopy) ? 0 : block);
                    hap=(r>>side)&1u;
                }
                for (int k=8*block;k<8*block+8;++k) {
                    if (k<kPolicyLoci)
                        assert(policy[policy_allele_index(side,k,j)]==policy[policy_allele_index(hap,k,p)]);
                    else {
                        const int l=k-kPolicyLoci;
                        assert(traits[trait_allele_index(side,l,j)]==traits[trait_allele_index(hap,l,p)]);
                    }
                }
            }
            ++verified;
        }
    }

    template<class History>
    void restriction(const History& h,const Test& t) {
        assert(frozen && (t.replace==3 || t.replace==4) && t.from+1==t.replace);
        ++eligible;
        different_reading+=h.back(t.replace)!=h.back(t.from);
    }
};
