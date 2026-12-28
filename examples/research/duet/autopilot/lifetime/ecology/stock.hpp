// Fixed stock immediately after W32 site update. Called on a pre-tick
// input row. Only the return value is written back, as initial food.
int supply(World& w,int site,int target) {
    alignas(64) std::uint8_t shadow[kStateBytes];
    const auto tick=w.header()[kNextAbsoluteTick];
    const auto key=rng_tick_key(w.header(),tick);
    const auto mask=memory::mask & ~kMutation;
    // At fixed site state the native update is monotone in starting stock.
    // Every target is above maximum growth (5) and below minimum capacity
    // (72). The native decision also independently checks exact delivery.
    int lo=0,hi=512;
    while (lo<=hi) {
        const int initial=(lo+hi)/2;
        std::memcpy(shadow,w.row,kStateBytes);
        ecology::diffuse(field<std::uint16_t>(shadow,kWasteOffset),4);
        auto* resource=field<std::uint16_t>(shadow,kResourceOffset);
        resource[site]=initial;
        (void)update_site(shadow,site,tick,key,mask,nullptr,false);
        if (resource[site]==target) return initial;
        if (resource[site]<target) lo=initial+1;
        else hi=initial-1;
    }
    std::abort();
}
