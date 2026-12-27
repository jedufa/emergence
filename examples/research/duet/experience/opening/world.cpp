// W32 host study. Only the private build in run.py changes the mating predicate.
#include <cassert>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <string>

namespace gate {
unsigned duration;
int before[512],fee[512],action[512],ready[512],amount[512];

struct Totals {
    long rich{},adjacent{},rest{},with_gather{},eligible{},mutual{},birth{},first_gathers{};
    long spent{},hurt{},old{},overlap{};
    long resting{},mixed{},gathering{},forage_plus{},forage_minus{},forage_zero{};
    long parent_fees{},checked{},gather_parents{};
    void emit() const {
        for (auto v:{rich,adjacent,rest,with_gather,eligible,mutual,birth,first_gathers,
                     spent,hurt,old,overlap,resting,mixed,gathering,forage_plus,
                     forage_minus,forage_zero,parent_fees,checked,gather_parents}) std::cout<<v<<',';
    }
} stats;

inline bool allowed(int act,std::uint64_t tick) {
    return act==0 || (act==5 && tick<duration);
}

void death(std::uint64_t id,bool energy,bool health,bool age) {
    if (id>256) return;
    assert(energy || health || age);
    if (energy) ++stats.spent;
    else if (health) ++stats.hurt;
    else ++stats.old;
    stats.overlap+=int(energy)+int(health)+int(age)>1;
}

void meter(int j,int current,int act,int movement,int intake) {
    action[j]=act;
    amount[j]=intake;
    assert((!intake || act==5) && (movement==0 || (act>=1 && act<=4)));
    assert(current==before[j]-fee[j]-(act!=0)-movement+intake);
    ready[j]=current;
    ++stats.checked;
}

template<class Get>
void observe(const std::uint8_t*,std::uint64_t,Get,const int*,int);
}

#include "../random_pair/setup.hpp"
using namespace draw;

// The funnel is measured before the first birth and includes its decision.
template<class Get>
void gate::observe(const std::uint8_t* row,std::uint64_t tick,Get get,const int* choice,int minimum) {
    if (stats.birth) return;
    const auto* energy=field<std::int16_t>(row,kEnergyOffset);
    const auto* live=field<std::uint32_t>(row,kAliveWordsOffset);
    const auto* traits=field<std::int16_t>(row,kExpressedTraitOffset);
    const auto* pos=field<std::uint16_t>(row,kPositionOffset);
    const auto* occupied=field<std::uint16_t>(row,kOccupancyOffset);
    auto note=[&](long& t) { if (!t) t=tick+1; };
    for (int j=0;j<kCapacity;++j) if (is_alive(live,j) && energy[j]>=minimum) {
        note(stats.rich);
        for (int d=1;d<=4;++d) {
            int k=occupied[movement_target(pos[j],d)];
            if (k==kEmpty || k<=j || energy[k]<minimum ||
                (traits[expressed_trait_index(0,j)]<0)==(traits[expressed_trait_index(0,k)]<0)) continue;
            assert(is_alive(live,k) && get(j)==action[j] && get(k)==action[k]);
            note(stats.adjacent);
            const int a=get(j),b=get(k);
            if (!a && !b) note(stats.rest);
            if ((a==0 || a==5) && (b==0 || b==5) && (a==5 || b==5)) note(stats.with_gather);
            if (allowed(a,tick) && allowed(b,tick)) note(stats.eligible);
            if (choice[j]==k && choice[k]==j) {
                assert(allowed(a,tick) && allowed(b,tick));
                note(stats.mutual);
            }
        }
    }
}

namespace {
template<class T>
void bytes(std::ofstream& out,const T* data,std::size_t n) {
    if (n) out.write(reinterpret_cast<const char*>(data),sizeof(T)*n);
}

struct Watch : Tracker {
    std::ofstream prefix;
    bool closed{};
    // The first 512 ticks have already been recorded when the challenge branches.
    Watch(const Watch& source):Tracker(source),closed(true) { assert(source.closed); }
    explicit Watch(const std::string& path):Tracker(128) {
        prefix.open(path,std::ios::binary);
        assert(prefix);
    }
    void charge(Arena& z,uint2 key,int* scores) {
        const auto* e=field<std::int16_t>(z.w.row,kEnergyOffset);
        std::copy_n(e,kCapacity,gate::before);
        Tracker::charge(z,key,scores);
        std::copy_n(fee,kCapacity,gate::fee);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j))
            assert(e[j]==gate::before[j]-fee[j]);
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Tracker::birth(z,j,e,key);
        auto& m=gate::stats;
        const auto step=z.w.header()[kNextAbsoluteTick];
        const auto* energy=field<std::int16_t>(z.w.row,kEnergyOffset);
        int gathers=0;
        for (auto uid:{e.parent_a_id,e.parent_b_id}) {
            const int p=z.by_id.at(uid);
            const int act=gate::action[p];
            assert(gate::allowed(act,step-1) && gate::ready[p]>=60 && energy[p]==gate::ready[p]-15);
            m.parent_fees+=fee[p];
            if (act==5) {
                ++gathers;
                m.forage_plus+=gate::amount[p]>0;
                m.forage_minus+=gate::amount[p]<0;
                m.forage_zero+=gate::amount[p]==0;
            }
        }
        assert(energy[j]==30);
        m.gather_parents+=gathers;
        m.resting+=gathers==0;
        m.mixed+=gathers==1;
        m.gathering+=gathers==2;
        if (!m.birth) {
            m.birth=step;
            m.first_gathers=gathers;
        }
    }
    void after(Arena& z,std::uint64_t tick) {
        if (closed) return;
        // Exact chronological lifecycle records, then native and living memory state at 512 or death.
        auto& w=z.w;
        bytes(prefix,&w.count,1);
        for (auto& ev:w.events) if (ev.event_kind) bytes(prefix,&ev,1);
        if (tick+1<512 && z.live()) return;
        bytes(prefix,w.row,kStateBytes);
        for (int j=0;j<kCapacity;++j) if (w.alive(j)) {
            const auto& g=z.genes[j];
            for (const auto& h:g.copy) {
                bytes(prefix,&h.size,1);
                bytes(prefix,h.bases.data(),h.bases.size());
            }
            bytes(prefix,g.silent,states);
            const auto& v=z.net[j].h;
            bytes(prefix,v.data(),v.size());
            const auto& r=z.record[j];
            bytes(prefix,r.value.data(),r.value.size());
            bytes(prefix,r.sites,2);
            bytes(prefix,r.amounts,2);
            bytes(prefix,r.fees,2);
            bytes(prefix,&r.age,1);
        }
        prefix.close();
        assert(prefix);
        closed=true;
    }
};

void initialize(Arena& z,unsigned seed,bool independent) {
    seed_policy(z,seed,Model::all,false,1);
    auto* genes=field<std::int8_t>(z.w.row,kPolicyAllelesOffset);
    const auto* traits=field<std::int16_t>(z.w.row,kExpressedTraitOffset);
    int neighbors=0;
    for (int j=0;j<kInitialPopulation;++j) {
        assert(z.w.ids()[j]==unsigned(1+j) && !z.net[j].size());
        assert(field<std::int16_t>(z.w.row,kEnergyOffset)[j]==30);
        if (!(j%2)) {
            assert((traits[expressed_trait_index(0,j)]<0)!=(traits[expressed_trait_index(0,j+1)]<0));
            neighbors+=sites_are_cardinal_neighbors(z.w.positions()[j],z.w.positions()[j+1]);
        }
        const int family=j/2+(independent && j%2 ? 128 : 0);
        for (int l=0;l<kPolicyLoci;++l) {
            const auto bits=counter_rng32({seed,1u},0x71d2e2u,family,l,0);
            const int expected=l/kActions==14 ? 0 : int(bits%5)-2;
            for (int h:{0,1}) {
                auto& v=genes[policy_allele_index(h,l,j)];
                if (independent && j%2) v=std::int8_t(expected);
                assert(v==expected);
            }
        }
        express_genome(z.w.row,j);
        mask_time(z,j);
    }
    assert(neighbors==127);
}
}

int main(int argc,char** argv) {
    unsigned seed;
    std::string name;
    if (argc!=2 || !(std::cin>>seed>>name>>gate::duration) ||
        (name!="paired" && name!="independent") ||
        (gate::duration && gate::duration!=512 && gate::duration!=2400)) return 2;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,name=="independent");
    const Habitat env(seed,interleaved,2,limit,60);
#ifdef OPENING_CLEAN
    if (gate::duration) return 2;
    Tracker w(128);
#else
    Watch w(argv[1]);
#endif
    for (int i=1;i<=2;++i) {
        auto& m=gate::stats;
        w.q={};
        const auto start=z->w.header()[kNextAbsoluteTick];
        Test test;
        test.inspect=true;
        const auto c=play(*z,env,2400,144,true,test,w);
        for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
            w.q.zero_width+=z->net[j].size()==0;
            w.q.at_cap+=z->net[j].size()==6;
        }
#ifndef OPENING_CLEAN
        assert(w.closed && m.checked==c.decisions);
        assert(m.spent+m.hurt+m.old==kInitialPopulation);
        assert(m.resting+m.mixed+m.gathering==c.births);
        assert(m.gather_parents==m.mixed+2*m.gathering);
        assert(m.forage_plus+m.forage_minus+m.forage_zero==m.gather_parents);
        assert(!m.gather_parents || (gate::duration && i==1));
        m.emit();
#endif
        std::cout<<gate::duration<<','<<w.first<<','<<w.grand<<','<<w.two<<','
                 <<seed<<','<<name<<",source,"<<i<<','<<start<<','<<w.first_unit<<','<<w.first_deep;
        w.q.emit();
        c.emit();
        m.resting=m.mixed=m.gathering=m.forage_plus=m.forage_minus=m.forage_zero=0;
        m.parent_fees=m.checked=m.gather_parents=0;
    }
    return std::cout.flush() ? 0 : 1;
}
