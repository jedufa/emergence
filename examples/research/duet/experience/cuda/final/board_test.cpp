// Packed environmental state vs the native W32 operations, without a
// campaign or device. c++ -O2 -std=c++20 board_test.cpp -o /tmp/duet-board-test
#include "../protocol.hpp"
#define EIEL_W32_DUET
#include "../../../../w32_host_lanes.hpp"
#undef EIEL_W32_DUET
#define __device__
#define __global__
#define __forceinline__ inline
#include "../stream/weather.cuh"
#include "board.cuh"
#include "effects.cuh"

int main() {
    constexpr auto mask=kFullCapabilityMask|kBalancedTransfer|kSymmetricJungle;
    alignas(64) static std::uint8_t row[row_bytes],out[row_bytes];
    static std::uint8_t spoiled[kSites];
    std::mt19937 rng(17011);
    std::array<bool,4096> draws{};
    std::array<bool,8> visits{};
    std::array<bool,5> timers{};
    const auto check=[&](bool ok,const char* stage,int tick,int i) {
        if (!ok) throw std::runtime_error(std::string(stage)+" mismatch at tick "+
                                         std::to_string(tick)+", index "+std::to_string(i));
    };
    Board board;
    const auto compare=[&](unsigned tick) {
        // Terrain is constant. Poison every mutable destination before write.
        std::memset(out,0xa5,sizeof out);
        std::memcpy(out+kTerrainOffset,row+kTerrainOffset,kSites);
        for (int i=0;i<kSites;++i) {
            check(board.get(i).terrain()==row[kTerrainOffset+i],"terrain",tick,i);
            board.get(i).write(out,i,tick);
        }
        for (int i=kResourceOffset;i<kPositionOffset;++i)
            check(out[i]==row[i],"site bytes",tick,i);
    };
    constexpr unsigned firsts[]={0,1,2,63,64,57599,65535,71936};
    constexpr unsigned edge[]={0,1,2,3,7,30,31,32,33,63,64,65,4093,4094,4095};
    int steps=0;
    for (int rep=0;rep<1024;++rep) {
        const unsigned start=firsts[rep%std::size(firsts)];
        const unsigned seed=rng();
        auto sample=[&](){ return rng()&1 ? rng()%4096 : edge[rng()%std::size(edge)]; };
        for (int i=0;i<kSites;++i) {
            field<std::uint16_t>(row,kResourceOffset)[i]=(i+rep)%160;
            field<std::uint16_t>(row,kScentOffset)[i]=sample();
            field<std::uint16_t>(row,kWasteOffset)[i]=sample();
            field<std::uint16_t>(row,kEedImpactOffset)[i]=sample();
            field<std::uint16_t>(row,kEedPendingOffset)[i]=rng()%8;
            field<std::uint8_t>(row,kTerrainOffset)[i]=rng()%4;
            field<std::uint8_t>(row,kJungleOffset)[i]=rng()%64;
            field<std::uint8_t>(row,kWdlActiveOffset)[i]=rng()%5;
            const unsigned timer=rng()%5;
            field<std::uint64_t>(row,kWdlDueOffset)[i]=timer ? start+timer-1 : 0;
            const Cell cell=Cell::read(row,i,start);
            timers.at(cell.timer())=true;
            board.put(i,cell);
        }
        compare(start);
        // Keep the board packed for up to 64 consecutive steps, including
        // new alarms scheduled across a clock or dispatch boundary.
        for (unsigned r=0;r<(rep%32 ? 1u : 64u);++r) {
            const unsigned tick=start+r;
            const auto key=rng_tick_key_values(seed,1u,tick);
            std::uint16_t bits[kSites],waste[kSites];
            for (threadIdx.x=0;threadIdx.x<kThreads;++threadIdx.x) site_draws(bits,seed,tick);
            auto* old=field<std::uint16_t>(row,kWasteOffset);
            for (int i=0;i<kSites;++i) {
                waste[i]=duet::transport(old,i);
                check(waste[i]==board.diffuse(i),"diffusion",tick,i);
            }
            for (int i=0;i<kSites;++i) {
                old[i]=waste[i];
                auto c=board.get(i);
                draws.at(bits[i])=true;
                const auto ref=update_site(row,i,tick,key,mask,nullptr,true);
                check(ref==c.step(waste[i],bits[i]),"delta",tick,i);
                board.put(i,c);
            }
            compare(tick+1);
            // Isolated visits; recycle the native slot to cover all sites.
            // Compare only the site fields and EED contribution here.
            for (int i=0;i<kSites;++i) {
                const int slot=i%kCapacity;
                const int action=(rng()&1) ? 5 : int(rng()%7);
                const std::int16_t trait=std::int16_t(rng());
                field<std::int16_t>(row,kExpressedTraitOffset)[expressed_trait_index(2,slot)]=trait;
                field<std::uint16_t>(row,kPositionOffset)[slot]=i;
                field<std::int16_t>(row,kEnergyOffset)[slot]=200;
                field<std::int16_t>(row,kHealthOffset)[slot]=200;
                field<std::uint16_t>(row,kAgeOffset)[slot]=1;
                spoiled[i]=rng()&1;
                auto c=board.get(i);
                const int amount=action==5 ? min(c.resource(),4+(abs(int(trait))&3)) : 0;
                visits.at(amount)=true;
                c.visit(amount);
                board.put(i,c);
                const auto delta=apply_agent_effects(row,slot,action,mask,nullptr,true,
                                                     nullptr,nullptr,0,slot,tick,spoiled);
                check(delta==(unsigned(amount!=0)<<kEedDeltaShift),"visit delta",tick,i);
            }
            compare(tick+1);
            ++steps;
        }
    }
    const auto all=[](const auto& a){return std::find(a.begin(),a.end(),false)==a.end();};
    check(all(draws)&&all(visits)&&all(timers),"coverage",0,0);
    std::cout<<steps*kSites<<" site updates and visits matched. All 4096 weather packets, "
             <<"timers 0..4 and uptake 0..7 covered.\n";

    // Random post-move populations compare fused attack, debit, mortality,
    // mate eligibility and nursery selection to the separate native passes.
    const unsigned ticks[]={0,1,2399,2400,57599,57600,65535,71999};
    const int energy_edges[]={0,1,2,7,59,60,61,62,32766,32767};
    unsigned pairs=0,deaths=0,attacks_landed=0;
    for (int rep=0;rep<1024;++rep) {
        const unsigned tick=ticks[rep%std::size(ticks)];
        std::memset(row,0,sizeof row);
        field<std::uint64_t>(row,kHeaderOffset)[kNextAbsoluteTick]=tick;
        auto* occ=field<std::uint16_t>(row,kOccupancyOffset);
        auto* pos=field<std::uint16_t>(row,kPositionOffset);
        auto* traits=field<std::int16_t>(row,kExpressedTraitOffset);
        std::array<int,kSites> sites;
        std::iota(sites.begin(),sites.end(),0);
        std::shuffle(sites.begin(),sites.end(),rng);
        int action[kCapacity],intake[kCapacity];
        unsigned tickets[kCapacity]{},attacks[kSites/32]{};
        for (int i=0;i<kSites;++i) {
            occ[i]=kEmpty;
            spoiled[i]=rng()&1;
            const Cell c{Cell::pack(rng()%160,rng()%4096,rng()%4096),
                         Cell::encode(rng()%4096,rng()%4,rng()%64,rng()%5,0,0)};
            board.put(i,c);
            row[kTerrainOffset+i]=c.terrain();
            c.write(row,i,tick+1);
        }
        for (int j=0;j<kCapacity;++j) {
            const int i=sites[j];
            const Cell c=board.get(i);
            occ[i]=j;
            pos[j]=i;
            field<std::uint32_t>(row,kAliveWordsOffset)[j/32]|=1u<<(j&31);
            field<std::uint64_t>(row,kAgentIdOffset)[j]=18000000u+sites[kCapacity+j];
            for (int t:{0,1,2,3,4,6})
                traits[expressed_trait_index(t,j)]=std::int16_t(rng());
            field<std::int16_t>(row,kEnergyOffset)[j]=energy_edges[rng()%std::size(energy_edges)];
            field<std::int16_t>(row,kHealthOffset)[j]=1+rng()%17;
            const unsigned lifespan=384+(abs(int(traits[expressed_trait_index(6,j)]))&127);
            field<std::uint16_t>(row,kAgeOffset)[j]=(rng()%9==0) ? lifespan : rng()%lifespan;
            action[j]=rng()%7;
            if (action[j]==6) {
                const int dst=movement_target(i,2);
                attacks[dst>>5]|=1u<<(dst&31);
            }
            const int gain=4+(abs(int(traits[expressed_trait_index(2,j)]))&3);
            intake[j]=action[j]==5 ? min(gain,c.resource())*(spoiled[i] ? -1 : 1) : 0;
        }
        std::memcpy(out,row,sizeof row);
        auto* other=field<std::uint16_t>(out,kOccupancyOffset);
        const auto get=[&](int j){ return action[j]; };
#ifdef FINAL_FRAME
        Frame frame;
#else
        Frame frame(out);
#endif
        for (int j=0;j<kCapacity;++j) frame.load(out,j);
        commit_attacks_serial(row,get);
        for (int j=0;j<kCapacity;++j) {
            const int i=pos[j];
            attacks_landed+=(attacks[i>>5]>>(i&31))&1u;
            const auto delta=apply_agent_effects(row,j,action[j],mask,nullptr,true,
                                                  nullptr,nullptr,0,j,tick,spoiled);
            const auto got=effects(out,frame,board,other,attacks,tickets[j],j,action[j],intake[j],tick);
#ifdef FINAL_REUSE
            tickets[j]|=1u<<30;
#endif
            frame.flush(out,j);
            deaths+=delta>>kDeathDeltaShift;
            check(got==delta,"agent delta",tick,j);
            board.get(i).write(out,i,tick+1);
        }
        check(!std::memcmp(out,row,sizeof row),"post-effects bytes",tick,rep);
        for (int j=0;j<kCapacity;++j) {
            const auto m=choose_min_uid_mate(row,j,get,60);
            check(m==mate(j,pos,other,tickets),"mate",tick,j);
            if (m==kEmpty) continue;
            ++pairs;
            check(minimum_empty_birth_site(row,j,m)==nursery(j,m,pos,other),"nursery",tick,j);
        }
    }
    std::cout<<1024*kCapacity<<" effects and mate queries, "<<attacks_landed<<" landed attacks, "
             <<deaths<<" deaths, "<<pairs<<" nursery queries matched.\n";
}
