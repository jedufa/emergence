// The site contest is over. Apply a mask to the set of leaders who won
// a birth site before the unmodified commit loop visits winners in ID order.
static std::uint64_t rank_for(std::uint64_t uid) {
    auto& p=ration::r;
    assert(uid && uid<=0xffffffffu);
    if (!p.active) return uid;
    if (p.active==2) return ~uid;
    const auto rank=counter_rng32({p.seed,1u},0x71d2e7u,uid,p.tick,0);
    return (std::uint64_t(rank)<<32) | uid;
}

static void ration_seats(const std::uint64_t* ids, const std::uint16_t* age,
                         int* plans, const int* sites) {
    auto& g=opportunity::current;
    auto& q=ration::r.t;
    q.excess_ticks+=g.winners>g.left;
    if (!g.left || !g.winners) return;
    struct Offer {
        int leader;
        std::uint64_t rank;
    };
    Offer list[256];
    int n=0;
    for (int j=0;j<kCapacity;++j) if (plans[j]>=0 && sites[plans[j]&0xffff]==j) {
        assert(n<256);
        list[n++]={j,0};
    }
    assert(n==g.winners);
    const int count=std::min(n,g.left);
    q.seats+=count;
    if (count==n) {
        for (int i=0;i<n;++i) q.native_age+=age[list[i].leader];
        return;
    }
    ++q.binding;
    q.scarce+=count;
    auto earliest=[ids](const Offer& x,const Offer& y) { return ids[x.leader]<ids[y.leader]; };
    std::nth_element(list,list+count,list+n,earliest);
    const auto cutoff=ids[list[count].leader];
    for (int i=0;i<count;++i) q.native_age+=age[list[i].leader];
    if (!ration::r.active) return;
    for (int i=0;i<n;++i) list[i].rank=rank_for(ids[list[i].leader]);
    std::nth_element(list,list+count,list+n,[](const Offer& x,const Offer& y) {
        return x.rank<y.rank;
    });
    for (int i=0;i<count;++i) q.replaced+=ids[list[i].leader]>=cutoff;
    for (int i=count;i<n;++i) plans[list[i].leader]=-1;
}

// Independent sorted list for the shadow enumerator. Keep original
// ascending ID order in the final selection, irrespective of how seats were awarded.
static void ordered_subset(std::vector<opportunity::Pair>& all,const std::uint64_t* ids,int left) {
    if (int(all.size())<=left) return;
    const auto& p=ration::r;
    if (p.active==2) {
        all.erase(all.begin(),all.end()-left);
        return;
    }
    if (p.active==1 && left>0) {
        auto key=[&](opportunity::Pair v) {
            return std::pair{counter_rng32({p.seed,1u},0x71d2e7u,ids[v.a],p.tick,0),ids[v.a]};
        };
        std::sort(all.begin(),all.end(),[&](auto x,auto y){return key(x)<key(y);});
        std::sort(all.begin(),all.begin()+left,[&](auto x,auto y){return ids[x.a]<ids[y.a];});
    }
    all.resize(left);
}
