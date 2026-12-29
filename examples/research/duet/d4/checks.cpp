// Isolated W32 kernel calls on one archived fixture. No population is advanced.
#include "native.hpp"

namespace {
constexpr unsigned fixture=3957669562u;
constexpr unsigned map_key=0xd4ca1003u;
static_assert(kSites==32*32 && (memory::mask & kEed) && (memory::mask & kPatch));

// Independent calendar: move a boundary by eight columns per season.
int band(d4::Config c,int site,unsigned tick) {
    if (!c.period) return 0;
    const auto column=(site%32+c.field%16+8*(tick/c.period))%16;
    return column<8 ? -1 : 1;
}

void quality(d4::Config c) {
    const d4::Environment env(fixture);
    const Habitat native(fixture,interleaved,2,limit,60);
    int changed=0,shifted=0;
    for (unsigned t:{0,16,17,18,33,34,57599,57600,71999}) {
        const unsigned epoch=c.period ? t/c.period : 0;
        assert(d4::Schedule::epoch(c,t)==epoch);
        int sum=0;
        for (int y=0;y<32;++y) for (int x=0;x<32;++x) {
            const int site=32*y+x;
            const auto v=counter_rng4x32({c.field,1u},0xd4000001u,16*(y/2)+x/2,epoch,0);
            const int threshold=(v.x^v.y^v.z^v.w)%1024;
            assert(d4::Schedule::delta(c,site,t)==band(c,site,t));
            sum+=band(c,site,t);
            for (int risk:{0,144,384,1024,threshold,threshold+1}) {
                const bool bad=env.spoiled(site,t,risk);
                assert(bad==(c.hidden ? threshold<risk : native.spoiled(site,t,risk)));
                if (c.hidden) assert(bad==env.spoiled(64*(y/2)+2*(x/2),t,risk));
            }
            const bool bad=env.spoiled(site,t,384);
            if (t==17) changed+=bad!=env.spoiled(site,16,384);
            auto other=c;
            other.field^=0x80000000u;
            other.regen=!c.regen;
            d4::configure(other);
            shifted+=bad!=env.spoiled(site,t,384);
            d4::configure(c);
            assert(env.spoiled(site,t,384)==bad);
        }
        assert(sum==0);
    }
    assert((shifted>0)==c.hidden);
    if (c.hidden) assert((changed>0)==bool(c.period));
}

// Reconstruct the native site ledger independently of the D4 renewal helper.
// The impact debit precedes growth. Native patch accounting compares against
// this debited stock, even when the new capacity clips existing surplus.
void sites(Arena& z,d4::Config c) {
    auto* row=z.w.row;
    auto* head=z.w.header();
    auto* food=field<std::uint16_t>(row,kResourceOffset);
    auto* waste=field<std::uint16_t>(row,kWasteOffset);
    auto* pending=field<std::uint16_t>(row,kEedPendingOffset);
    auto* impact=field<std::uint16_t>(row,kEedImpactOffset);
    const auto* terrain=field<std::uint8_t>(row,kTerrainOffset);
    int clipped=0,limited=0,stalled=0;
    constexpr int stocks[]={0,1,7,31,32,33,96,160};
    constexpr int residues[]={0,1,32,33,64,65,191,4095};
    for (unsigned t:{0,16,17,34,57599,57600,71999}) {
        const auto key=rng_tick_key(head,t);
        for (int i=0;i<kSites;++i) {
            const int initial=food[i]=stocks[i%8];
            const int dirt=waste[i]=residues[(i/8)%8];
            const int old=impact[i]=residues[(i/64)%8];
            const int due=pending[i]=(i/512)*32;
            const auto draws=counter_rng4x32(key,kDomainSiteEnvironment,i,0,0);
            const int cap=96+int(draws.x&63)-8*terrain[i];
            const int load=std::min(4095,old+due);
            const int available=std::max(0,initial-(load ? std::max(1,load/32) : 0));
            const int potential=1+int(draws.y&3)+(terrain[i]==0)+band(c,i,t);
            const int net=std::max(0,potential-std::max(0,dirt-1)/32);
            const int growth=c.regen && available<32 ? net-net/2 : net;
            const int expected=std::min(cap,available+growth);
            const auto patches=head[kPatchCounter],charges=head[kEedCounter];
            update_site(row,i,t,key,memory::mask,nullptr,false);
            assert(food[i]==expected && waste[i]==std::max(0,dirt-1));
            assert(!pending[i] && impact[i]==std::max(0,load-1));
            assert(head[kPatchCounter]-patches==unsigned(expected!=available));
            assert(head[kEedCounter]-charges==unsigned(due!=0));
            clipped+=expected<available;
            limited+=growth<net;
            stalled+=!growth;
        }
    }
    assert(clipped && stalled && (limited>0)==c.regen);
}

// Poison changes only the sign of the physical return. Consumption, waste
// and pending impact are charged equally, including partially empty sites.
void harvest(Arena& z) {
    auto* row=z.w.row;
    const int site=z.w.positions()[0];
    const int trait=field<std::int16_t>(row,kExpressedTraitOffset)[expressed_trait_index(2,0)];
    auto& stock=field<std::uint16_t>(row,kResourceOffset)[site];
    auto& waste=field<std::uint16_t>(row,kWasteOffset)[site];
    auto& pending=field<std::uint16_t>(row,kEedPendingOffset)[site];
    auto& energy=field<std::int16_t>(row,kEnergyOffset)[0];
    field<std::uint8_t>(row,kWdlActiveOffset)[site]=0;
    field<std::uint8_t>(row,kJungleOffset)[site]=0;
    for (int risk:{0,1024}) for (int start:{0,3,32}) for (int residue:{0,4094}) {
        int intake[kCapacity]{};
        std::uint8_t bad[kSites]{};
        bad[site]=d4::Environment(fixture).spoiled(site,17,risk);
        stock=start;
        pending=waste=residue;
        gate::before[0]=energy=30;
        const auto charges=z.w.header()[kEedCounter];
        apply_agent_effects(row,0,5,memory::mask,nullptr,false,nullptr,nullptr,
                            0,0,17,bad,intake);
        const int taken=std::min(start,4+std::abs(trait)%4);
        assert(stock==start-taken && intake[0]==(risk ? -taken : taken));
        assert(energy==29+intake[0] && gate::amount[0]==intake[0]);
        assert(waste==std::min(4095,residue+1+taken));
        assert(pending==std::min(4095,residue+taken));
        assert(z.w.header()[kEedCounter]-charges==unsigned(taken!=0));
    }
}
}

int main() {
    auto source=create(fixture,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*source,fixture,true);
    for (int arm=0;arm<8;++arm) {
        const d4::Config c{map_key,bool(arm&1),bool(arm&2),arm&4 ? 17u : 0u};
        d4::configure(c);
        auto copy=std::make_unique<Arena>(*source);
        quality(c);
        sites(*copy,c);
        harvest(*copy);
    }
    d4::configure({});
    std::cout<<"8 configurations, "<<8*9*kSites<<" site/clock quality checks, "
             <<8*7*kSites<<" site updates, "<<gate::stats.checked<<" harvests passed\n";
}
