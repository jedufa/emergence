// Included inside a disposable copy of the serial native translation unit.
// No call to the mating or placement functions under test in this reference.
struct Audit {
    int active{}, rest{}, ready{}, directed{}, edges{}, mutual{}, sites{}, winners{};
    std::vector<opportunity::Pair> born;
};

static Audit gate_reference;

template<class Actions>
static Audit enumerate_pairs(const std::uint8_t* row, Actions action, int minimum,
                             int neighborhood, int capacity) {
    const auto* energy=field<std::int16_t>(row,kEnergyOffset);
    const auto* born=field<std::uint64_t>(row,kAgentIdOffset);
    const auto* pos=field<std::uint16_t>(row,kPositionOffset);
    const auto* traits=field<std::int16_t>(row,kExpressedTraitOffset);
    const auto* alive=field<std::uint32_t>(row,kAliveWordsOffset);
    Audit a;
    bool occupied[kSites]{};
    int sex[kCapacity]{}, mate[kCapacity];
    std::fill_n(mate,kCapacity,-1);
    std::vector<int> eligible;
    for (int j=0;j<kCapacity;++j) if (is_alive(alive,j)) {
        ++a.active;
        assert(!occupied[pos[j]]);
        occupied[pos[j]]=true;
        if (action(j)==0) {
            ++a.rest;
            if (energy[j]>=minimum) {
                ++a.ready;
                sex[j]=traits[expressed_trait_index(0,j)]<0;
                eligible.push_back(j);
            }
        }
    }
    auto delta=[](int x,int y) { return std::min(std::abs(x-y),32-std::abs(x-y)); };
    // Visit eligible partners in UID order instead of scanning the four/eight sites.
    std::sort(eligible.begin(),eligible.end(),[&](int x,int y){return born[x]<born[y];});
    for (int j:eligible) {
        for (int p:eligible) {
            if (sex[j]==sex[p]) continue;
            const int dx=delta(pos[j]%32,pos[p]%32), dy=delta(pos[j]/32,pos[p]/32);
            if ((neighborhood==8 ? std::max(dx,dy) : dx+dy)!=1) continue;
            if (mate[j]<0) {
                mate[j]=p;
                ++a.directed;
            }
            a.edges+=j<p;
        }
    }
    bool reserved[kSites]{};
    for (int j:eligible) {
        const int p=mate[j];
        if (p<0 || mate[p]!=j || born[j]>born[p]) continue;
        ++a.mutual;
        // Ascending site number, as opposed to iterating neighbor directions.
        int site=-1;
        for (int s=0;s<kSites;++s) if (!occupied[s]) {
            auto adjacent=[&](int z){
                return delta(s%32,pos[z]%32)+delta(s/32,pos[z]/32)==1;
            };
            if (adjacent(j) || adjacent(p)) {
                site=s;
                break;
            }
        }
        if (site<0) continue;
        ++a.sites;
        if (reserved[site]) continue;
        reserved[site]=true;
        ++a.winners;
        if (a.active+int(a.born.size())<capacity) a.born.push_back({j,p,site});
    }
    return a;
}

static int partner_site(int p,int direction) {
    if (direction<=4) return movement_target(p,direction);
    const int vertical=direction<=6 ? 1:3;
    const int horizontal=direction%2 ? 2:4;
    return movement_target(movement_target(p,vertical),horizontal);
}

template<class Actions>
static void gate_start(const std::uint8_t* row, Actions action, int minimum, std::uint64_t tick) {
    auto& g=opportunity::current;
    assert(g.ledger && g.capacity<=kCapacity && (g.neighbors==4 || g.neighbors==8));
    auto& f=g.ledger->q;
    const auto* alive=field<std::uint32_t>(row,kAliveWordsOffset);
    const auto* h=field<std::uint64_t>(row,kHeaderOffset);
    g.n=0;
    for (int i=0;i<kCapacity/32;++i) g.n+=std::popcount(alive[i]);
    assert(g.n<=g.capacity && g.n+h[kDeathCount]==kInitialPopulation+h[kBirthCount]);
    g.left=g.capacity-g.n;
    g.rests=g.eligible=g.directed=g.edges=g.mutual=g.sites=g.winners=0;
    g.audit=(tick+g.offset)%1021==0;
    if (!g.audit) return;
    ++f.sample;
    g.next=0;
    const auto* waste=field<std::uint16_t>(row,kWasteOffset);
    const auto* food=field<std::uint16_t>(row,kResourceOffset);
    for (int i=0;i<kSites;++i) {
        f.waste+=waste[i];
        f.inhibited+=waste[i]>=32;
        f.resource+=food[i];
    }
    const auto actual=enumerate_pairs(row,action,minimum,g.neighbors,g.capacity);
    g.expected=actual.born;
    assert(actual.active==g.n);
    gate_reference=actual;
    if (!g.inspect) return;
    int index=0;
    for (int m:{40,60}) for (int n:{4,8}) {
        auto& out=g.ledger->alt[index++];
        const auto v=enumerate_pairs(row,action,m,n,g.capacity);
        out.edges+=v.edges;
        out.mutual+=v.mutual;
        out.winners+=v.winners;
        out.births+=v.born.size();
        for (const auto& pair:v.born) {
            for (const auto& b:actual.born) {
                out.same_leader+=pair.a==b.a;
                out.same_pair+=pair.same(b);
                out.same_site+=pair==b;
            }
        }
    }
}

static void gate_end() {
    auto& g=opportunity::current;
    auto& f=g.ledger->q;
    assert(g.n>=g.rests && g.rests>=g.eligible && g.eligible>=g.directed);
    assert(g.directed>=2*g.mutual && 2*g.edges>=g.directed);
    assert(g.mutual>=g.sites && g.sites>=g.winners);
    assert(g.left==std::max(0,g.capacity-g.n-g.winners));
    f.live+=g.n;
    f.rest+=g.rests;
    f.ready+=g.eligible;
    f.edges+=g.edges;
    f.directed+=g.directed;
    f.mutual+=g.mutual;
    f.sites+=g.sites;
    f.winners+=g.winners;
    f.free_before+=g.capacity-g.n;
    f.free_after+=g.left;
    f.full+=!g.left;
    if (g.audit) {
        const auto& a=gate_reference;
        assert(g.rests==a.rest && g.eligible==a.ready && g.edges==a.edges);
        assert(g.directed==a.directed && g.mutual==a.mutual && g.sites==a.sites);
        assert(g.winners==a.winners && g.next==g.expected.size());
    }
}
