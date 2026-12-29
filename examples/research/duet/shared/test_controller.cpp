#include <cassert>
#include "host.cpp"

// Detached diagnostic only. This table is never used to initialize a world.
int main() {
    using namespace duet;
    Genome g{};
    for (unsigned n:{2u,4u,8u}) {
        for (int action=0;action<7;++action) {
            for (unsigned state=0;state<n;++state) {
                for (int cue=-1;cue<=1;++cue) {
                    const unsigned site=3*state+cue+1;
                    g.table[72+site]=action;
                    assert(readout(g,active,state,cue)==action);
                    assert(readout(g,inactive,state,cue)==-1);
                    assert(readout(g,baseline,state,cue)==-1);
                    assert(readout(g,masked,state,cue)==readout(g,active,0,cue));
                    for (int f=-1;f<=1;++f) {
                        auto v=(state+cue*f+n)%n;
                        g.table[3*site+f+1]=v;
                        assert(transition(g,active,state,cue,f)==v);
                        assert(transition(g,baseline,state,cue,f)==0);
                        assert(transition(g,uninformative,state,cue,f)==transition(g,active,state,cue,0));
                    }
                }
            }
        }
    }
    Config c{};
    c.gaps=3; c.gap[0]=1; c.gap[1]=7; c.gap[2]=256;
    bool reverse=false;
    for (unsigned tick=0;tick<1024;++tick) {
        auto p=phase(c,tick);
        assert(reverse==p.reversed);
        assert(p.blank==(tick%267==1 || tick%267==9 || tick%267==266));
        if (p.blank) reverse=!reverse;
    }
    // A previous double reversal on alternate timing must never recur.
    assert(phase(c,1).blank && phase(c,2).reversed && phase(c,3).reversed);
    assert(phase(c,9).reversed && !phase(c,10).reversed);
    alignas(64) std::uint8_t row[kStateBytes]{};
    Overlay s{};
    s.config=c; s.config.states=4;
    s.genome[0].table[72]=5;
    s.genome[0].table[75]=1;
    set_alive(field<std::uint32_t>(row,kAliveWordsOffset),0);
    assert(controller_action(row,0,0,{0,0})==0);
    bool different=false;
    for (int site=0;site<kSites;++site) {
        field<std::uint16_t>(row,kPositionOffset)[0]=site;
        s.state[0]=1;
        decide(s,row,0,{0,0},0,0);
        const auto& d=s.last[0];
        if (d.cue<0) {
            assert(d.action==1 && d.masked_action==5 && d.feedback==0);
            different=true;
            break;
        }
    }
    assert(different);

    // No food means no consequence even when the gather bonus wins.
    s.state[0]=0;
    assert(decide(s,row,0,{0,0},0,0)==5 && !s.last[0].feedback);
    field<std::uint16_t>(row,kResourceOffset)[field<std::uint16_t>(row,kPositionOffset)[0]]=1;
    assert(decide(s,row,0,{0,0},0,0)==5 && s.last[0].feedback);
    assert(clamp_i16(-100000)==-32767 && clamp_i16(100000)==32767);
    assert(clamp_i8(-128)==-127 && clamp_i8(128)==127);

    // Every legal mutation changes exactly one expressed locus. Private
    // state, including that of a previous occupant, never passes to a child.
    for (unsigned n:{2u,4u,8u}) {
        s.config.states=n;
        s.genome[0]=s.genome[1]=Genome{};
        unsigned changed=0, actions=0;
        for (int j=0;j<512;++j) {
            field<std::uint64_t>(row,kAgentIdOffset)[2]=1000+j;
            s.state[0]=s.state[1]=s.state[2]=n-1;
            born(s,row,0,1,2,{1234,5678},true);
            assert(!s.state[2] && s.state[0]==n-1 && s.state[1]==n-1);
            unsigned edits=0;
            for (unsigned k=0;k<96;++k) {
                unsigned v=s.genome[2].table[k];
                if (!v) continue;
                assert(k<72 ? k<9*n && v<n : k<72+3*n && v<7);
                ++edits;
                actions+=k>=72;
            }
            assert(edits<=1);
            changed+=edits;
        }
        assert(actions && changed>actions);
        born(s,row,0,1,2,{1234,5678},false);
        for (auto v:s.genome[2].table) assert(!v);
    }

    // A full world with adjacent eligible mates may not overwrite a slot.
    std::fill_n(row,kStateBytes,std::uint8_t{0});
    s=Overlay{};
    s.config=c; s.config.states=2; s.config.arm=baseline;
    auto* h=field<std::uint64_t>(row,kHeaderOffset);
    h[kActiveCount]=kCapacity;
    h[kNextAgentId]=kCapacity+1;
    auto* occupancy=field<std::uint16_t>(row,kOccupancyOffset);
    std::fill_n(occupancy,kSites,kEmpty);
    for (int i=0;i<kCapacity;++i) {
        set_alive(field<std::uint32_t>(row,kAliveWordsOffset),i);
        field<std::uint64_t>(row,kAgentIdOffset)[i]=i+1;
        const int site=2*(i/32)*32+i%32;
        field<std::uint16_t>(row,kPositionOffset)[i]=site;
        occupancy[site]=i;
        field<std::int16_t>(row,kEnergyOffset)[i]=120;
        field<std::int16_t>(row,kHealthOffset)[i]=100;
        field<std::int16_t>(row,kExpressedTraitOffset)[expressed_trait_index(0,i)]=i%2 ? 1 : -1;
    }
    assert(serial(row,&s,1)==0 && h[kActiveCount]==kCapacity && h[kBirthCount]==0);
    std::fill_n(field<std::int16_t>(row,kHealthOffset),kCapacity,-10);
    assert(serial(row,&s,1)==0 && !h[kActiveCount] && h[kDeathCount]==kCapacity);
    const auto stopped=h[kNextAbsoluteTick];
    assert(serial(row,&s,8)==0 && h[kNextAbsoluteTick]==stopped);
}
