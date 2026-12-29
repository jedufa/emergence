// Immediately after the mate choices, before competition for sites or slots.
// Little endian without padding. Header <IIHH, then one <HIHBhhI per actor.
if (tick >= 57600 && tick < 72000) {
    static_assert(kWorldWidth==32 && kSites==1024 && kCapacity==512);
    assert(header[kNextAbsoluteTick]==tick && minimum_energy==60);
    const auto* traits=field<std::int16_t>(row,kExpressedTraitOffset);
    std::uint8_t record[12+17*kCapacity];
    int used=0;
    const auto put=[&](std::uint64_t x,int n) {
        assert(used+n<=int(sizeof(record)));
        while (n--) {
            record[used++]=std::uint8_t(x);
            x>>=8;
        }
        assert(x==0);
    };
    int count=0;
    for (int j=0;j<kCapacity;++j) count+=is_alive(alive,j) ? 1 : 0;
    put(tick+1,4);
    put(header[kNextAgentId],4);
    put(minimum_energy,2);
    put(count,2);
    for (int j=0;j<kCapacity;++j) if (is_alive(alive,j)) {
        const int mate=site_winner_slots[j];
        const int action=action_get(j);
        assert(position[j]<kSites && occupancy[position[j]]==j);
        assert(ids[j]>0 && ids[j]<header[kNextAgentId] && energy[j]>0);
        assert(action>=0 && action<kActions);
        assert(mate==kEmpty || (mate>=0 && mate<kCapacity && is_alive(alive,mate)));
        put(j,2);
        put(ids[j],4);
        put(position[j],2);
        put(action,1);
        put(std::uint16_t(energy[j]),2);
        put(std::uint16_t(traits[expressed_trait_index(0,j)]),2);
        put(mate==kEmpty ? 0 : ids[mate],4);
    }
    assert(used==12+17*count);
    mating_census.write(reinterpret_cast<const char*>(record),used);
    assert(mating_census);
}
