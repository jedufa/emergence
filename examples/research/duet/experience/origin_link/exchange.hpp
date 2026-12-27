// Immediately after the serial agent plans are computed. No movement or birth yet.
inline void distribute(std::uint8_t* row, int* plan, int* actions, const int* adjust,
                       const std::uint8_t* spoiled, std::uint64_t mask, uint2 key) {
    auto& p=allocation::study;
    if (!p.active) return;
    const auto* pos=field<std::uint16_t>(row,kPositionOffset);
    const auto* resources=field<std::uint16_t>(row,kResourceOffset);
    const auto* e=field<std::int16_t>(row,kEnergyOffset);
    const auto* traits=field<std::int16_t>(row,kExpressedTraitOffset);
    const auto* live=field<std::uint32_t>(row,kAliveWordsOffset);
    const auto* ids=field<std::uint64_t>(row,kAgentIdOffset);
    int order[kCapacity],n=0;
    for (int j=0;j<kCapacity;++j) if (is_alive(live,j)) {
        auto& m=p.r[j];
        ++p.decisions;
        if (!m.check) continue;
        ++p.aligned;
        m.check=false;
        if (actions[j]!=0 && actions[j]!=5) continue;
        auto choice=[&](int direction) {
            int alternative[kActions];
            for (int a=0;a<kActions;++a)
                alternative[a]=adjust[j*kActions+a]+(direction-m.observed)*m.votes[a];
            return controller_action(row,j,mask,key,0,alternative);
        };
        if (choice(-1)!=5 || choice(1)!=0) continue;
        assert(choice(m.observed)==actions[j] && (plan[j]&65535)==pos[j]);
        ++p.pairable;
        m.check=true;
        const int uptake=std::min(int(resources[pos[j]]),
                                 4+(std::abs(int(traits[expressed_trait_index(2,j)]))&3));
        const int sex=traits[expressed_trait_index(0,j)]<0;
        m.group=32*sex+8*(e[j]>=60)+uptake;
        m.uid=ids[j];
        m.rank=(std::uint64_t(counter_rng32(key,0x71d2eau,m.uid,0,0))<<32) |
               counter_rng32(key,0x71d2eau,m.uid,0,1);
        m.value=uptake;
        order[n++]=j;
    }
    std::sort(order,order+n,[&](int j,int k) {
        const auto& a=p.r[j]; const auto& b=p.r[k];
        if (a.group!=b.group) return a.group<b.group;
        if (a.rank!=b.rank) return a.rank<b.rank;
        return a.uid<b.uid;
    });
    for (int h=0;h<n;) {
        const auto& a=p.r[order[h]];
        int end=h,gathers=0;
        while (end<n && p.r[order[end]].group==a.group) {
            gathers+=actions[order[end]]==5;
            ++end;
        }
        // The ranked membership and number of gathers are fixed before any
        // access to the realized spoilage field.
        const int size=end-h;
        auto& b=p.bins[size];
        ++b.groups;
        b.mixed+=gathers>0 && gathers<size;
        b.gathers+=gathers;
        b.available+=a.value*gathers;
        int net=0,ng=0,potential=0,flips=0;
        for (int i=h;i<end;++i) {
            const int j=order[i];
            auto& m=p.r[j];
            const bool before=actions[j]==5;
            const bool after=p.shuffle ? i-h<gathers : before;
            const bool bad=spoiled[pos[j]];
            const int amount=bad ? -m.value : m.value;
            assert(m.value==a.value);
            ng+=after;
            potential+=after*m.value;
            net+=amount;
            flips+=before!=after;
            b.before+=before*amount;
            b.after+=after*amount;
            b.bad_before+=before && bad && m.value;
            b.bad_after+=after && bad && m.value;
            m.intake=after*amount;
            actions[j]=after ? 5 : 0;
            plan[j]=(actions[j]<<16)|int(pos[j]);
        }
        assert(ng==gathers && potential==gathers*a.value && flips%2==0);
        b.changed+=flips;
        b.numerator+=gathers*net;
        h=end;
    }
}
