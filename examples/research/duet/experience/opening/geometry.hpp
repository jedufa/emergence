// See local.py. Included in the disposable study build only.
template<class Get>
void gate::prepare(const std::uint8_t* row,Get get,int minimum) {
    const auto* energy=field<std::int16_t>(row,kEnergyOffset);
    const auto* live=field<std::uint32_t>(row,kAliveWordsOffset);
    const auto* pos=field<std::uint16_t>(row,kPositionOffset);
    const auto* occupied=field<std::uint16_t>(row,kOccupancyOffset);
    for (int j=0;j<kCapacity;++j) if (is_alive(live,j) && get(j)==5) {
        unsigned n=0;
        for (int d=1;d<=4;++d) n+=occupied[movement_target(pos[j],d)]!=kEmpty;
        degree[j]=n;
        if (energy[j]>=minimum) ++proximity.ready[n];
    }
}

// Second implementation. Count empty sites directly on the torus instead
// of consulting the prepared occupancy counts or movement_target.
bool gate::direct(const std::uint8_t* row,int j,int act) {
    if (!act) return true;
    if (act!=5) return false;
    const auto* at=field<std::uint16_t>(row,kOccupancyOffset);
    const int site=field<std::uint16_t>(row,kPositionOffset)[j];
    const int base=32*(site/32);
    const int free=(at[base+(site+1)%32]==kEmpty)+(at[base+(site+31)%32]==kEmpty)
                   +(at[(site+32)%1024]==kEmpty)+(at[(site+992)%1024]==kEmpty);
    assert(degree[j]==unsigned(4-free));
    return free+ceiling>=4;
}

template<class Get>
void gate::observe(const std::uint8_t* row,std::uint64_t tick,Get get,const int* choice,int minimum) {
    const auto* energy=field<std::int16_t>(row,kEnergyOffset);
    const auto* live=field<std::uint32_t>(row,kAliveWordsOffset);
    const auto* traits=field<std::int16_t>(row,kExpressedTraitOffset);
    const auto* pos=field<std::uint16_t>(row,kPositionOffset);
    const auto* occupied=field<std::uint16_t>(row,kOccupancyOffset);
    auto note=[&](long& t) { if (!stats.birth && !t) t=tick+1; };
    for (int j=0;j<kCapacity;++j) if (is_alive(live,j) && energy[j]>=minimum) {
        note(stats.rich);
        for (int d=1;d<=4;++d) {
            const int k=occupied[movement_target(pos[j],d)];
            if (k==kEmpty || k<=j || energy[k]<minimum ||
                (traits[expressed_trait_index(0,j)]<0)==(traits[expressed_trait_index(0,k)]<0)) continue;
            assert(is_alive(live,k) && get(j)==action[j] && get(k)==action[k]);
            note(stats.adjacent);
            const int a=get(j),b=get(k);
            const bool pass=allowed(a,j) && allowed(b,k);
            const bool pair=choice[j]==k && choice[k]==j;
            if (!a && !b) {
                note(stats.rest);
                ++proximity.rest_pairs;
                proximity.rest_mutual+=pair;
            } else if ((a==0 || a==5) && (b==0 || b==5)) {
                note(stats.with_gather);
                ++proximity.potential;
                proximity.admitted+=pass;
                proximity.mutual+=pair;
                if (pass) note(first_allowed);
            }
            if (pass) note(stats.eligible);
            if (pair) {
                assert(pass);
                note(stats.mutual);
            }
        }
    }
}
