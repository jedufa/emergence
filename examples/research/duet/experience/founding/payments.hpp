// UID-based observers run after the native tick and the existing fee adjustment.
// They never change the simulation. Each measurement window starts a new cohort.
#pragma once
#include "report.hpp"
namespace {
namespace experience {
enum Origin { earlier, founder, child, direct };
struct Wallet {
    std::uint64_t id{};
    Origin origin{earlier};
    int credit{}, gain{};
    bool reached{}, ready{}, paired{}, paid{};
};
struct Payments {
    Wallet account[kCapacity]{};
    int threshold{}, start{}, n384{}, n1024{};
    long births{}, first{}, repeat{}, outside{}, f0{}, f0first{}, f0gain{};
    long f1{}, f1reached{}, f1ready{}, f1paired{}, f1first{}, f1max{};
    long reached{}, ready{}, paired{}, net{}, full{}, age_sum{}, at_limit{};
    long gap{}, gathering{}, idle{};
    int least{}, most{};

    void begin(State& z,int minimum) {
        *this=Payments{};
        threshold=minimum;
        start=int(z.w.header()[kNextAbsoluteTick]);
        if (start) return;
        auto* e=field<std::int16_t>(z.w.row,kEnergyOffset);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            assert(z.w.ids()[j]>0 && z.w.ids()[j]<=kInitialPopulation);
            account[j]={z.w.ids()[j],founder,e[j]};
            ++f0;
        }
    }

    // Mating occurs between surviving idle agents. Their pre-tick balances
    // equal their balances just before any payments. A newborn in the same
    // spatial neighborhood did not participate in this action competition.
    static bool neighbor(World& w,int j,int threshold,const std::uint64_t* ids,
                         const int* sites,const int* old,const int* actions) {
        const auto* occupancy=field<std::uint16_t>(w.row,kOccupancyOffset);
        const auto* traits=field<std::int16_t>(w.row,kExpressedTraitOffset);
        const bool sex=traits[expressed_trait_index(0,j)]<0;
        for (int d=1;d<=4;++d) {
            const int mate=occupancy[movement_target(w.positions()[j],d)];
            if (mate==kEmpty || sites[mate]<0 || ids[mate]!=w.ids()[mate] ||
                actions[mate]!=0 || old[mate]<threshold) continue;
            if ((traits[expressed_trait_index(0,mate)]<0)!=sex) return true;
        }
        return false;
    }

    void observe(State& z,const std::uint64_t* ids,const int* sites,
                 const int* old,const int* actions,const int* intake) {
        auto& w=z.w;
        const int time=int(w.header()[kNextAbsoluteTick]);
        if (time==start+384) n384=z.live();
        if (time==start+1024) n1024=z.live();
        const auto* energy=field<std::int16_t>(w.row,kEnergyOffset);
        const auto* age=field<std::uint16_t>(w.row,kAgeOffset);
        const auto* born=field<std::uint64_t>(w.row,kAbsoluteBirthTickOffset);
        for (int j=0;j<kCapacity;++j) {
            auto& a=account[j];
            if (a.origin==earlier || a.paid || sites[j]<0) continue;
            assert(a.id==ids[j] && old[j]==a.credit+a.gain);
            const int action=actions[j];
            if (a.origin==direct && old[j]>=40 && old[j]<60) {
                ++gap;
                gathering+=action==5;
                idle+=action==0;
            }
            if (!w.alive(j) || ids[j]!=w.ids()[j]) continue;
            a.gain+=intake[j]-(action!=0);
            if (action>=1 && action<=4) a.gain-=movement_debit(w.row,j,nullptr);
            if (a.origin==founder) continue;
            const int balance=a.credit+a.gain;
            const bool f=a.origin==direct;
            if (f) f1max=std::max(f1max,long(balance));
            if (balance<threshold) continue;
            if (!a.reached) {
                a.reached=true;
                ++reached;
                f1reached+=f;
            }
            if (action!=0) continue;
            if (!a.ready) {
                a.ready=true;
                ++ready;
                f1ready+=f;
            }
            if (!a.paired && neighbor(w,j,threshold,ids,sites,old,actions)) {
                a.paired=true;
                ++paired;
                f1paired+=f;
            }
        }
        for (int j=0;j<kCapacity;++j) {
            const auto& b=w.events[kCapacity+j];
            if (b.event_kind!=2) continue;
            const bool f=b.parent_a_id<=kInitialPopulation && b.parent_b_id<=kInitialPopulation;
            assert(energy[j]==30 && age[j]==0 && w.ids()[j]==b.agent_id);
            account[j]={b.agent_id,f?direct:child,30};
            ++births;
            f1+=f;
            if (f) f1max=std::max(f1max,30L);
            for (auto id : {b.parent_a_id,b.parent_b_id}) {
                const int p=z.by_id.at(id);
                assert(w.alive(p) && ids[p]==id && actions[p]==0 && old[p]==energy[p]+15);
                auto& a=account[p];
                if (a.origin==earlier) { ++outside; continue; }
                assert(a.id==id && old[p]>=threshold);
                if (a.paid) { ++repeat; continue; }
                assert(a.gain==old[p]-a.credit);
                a.paid=true;
                if (a.origin==founder) {
                    ++f0first;
                    f0gain+=a.gain;
                    continue;
                }
                assert(a.paired && a.gain>=threshold-30);
                assert(born[p]>=unsigned(start) && born[p]+age[p]==unsigned(time-1));
                f1first+=a.origin==direct;
                net+=a.gain;
                full+=a.gain>=30;
                age_sum+=age[p];
                at_limit+=old[p]==threshold;
                if (!first || a.gain<least) least=a.gain;
                most=std::max(most,a.gain);
                ++first;
            }
        }
    }
    void emit(State& z) const {
        assert(first==z.m.breeders && births==z.m.births);
        assert(first+repeat+outside+f0first==2*births);
        std::cout << n384 << ',' << n1024 << ',' << f0 << ',' << f0first << ',' << f0gain << ','
                  << f1 << ',' << f1reached << ',' << f1ready << ',' << f1paired << ','
                  << f1first << ',' << f1max << ',' << gap << ',' << gathering << ',' << idle << ','
                  << reached << ',' << ready << ',' << paired << ',' << repeat << ',' << outside << ','
                  << net << ',' << full << ',' << at_limit << ',' << age_sum << ',' << least << ','
                  << most << ',';
    }
};
Payments payments;
void first_payment_tick(State& z,const std::uint64_t* ids,const int* sites,
                        const int* old,const int* actions,const int* intake) {
    payments.observe(z,ids,sites,old,actions,intake);
}
} // namespace experience
} // namespace
