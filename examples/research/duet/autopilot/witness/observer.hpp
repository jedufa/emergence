#include <bitset>
#include <vector>
#include <algorithm>
namespace {
struct FutureField : Habitat {
    Habitat later;
    unsigned split;
    FutureField(unsigned initial,unsigned suffix,int tick)
        : Habitat(initial,interleaved,2,limit,60),
          later(suffix ? suffix : initial,interleaved,2,limit,60),split(57600u+unsigned(tick)) {}
    bool spoiled(int site,std::uint64_t tick,int risk) const {
        return tick<split ? Habitat::spoiled(site,tick,risk) : later.spoiled(site,tick,risk);
    }
};

struct TraceBirth {
    witness_gate::Birth event;
    int parent[2],side[2];
    int copies3600{},pedigree3600{},copies[2]{},pedigree{};
};
struct Frame {
    int tick,living,energy,births,deaths,rich;
};
struct BirthWitness : Vote {
    std::vector<TraceBirth> events;
    std::vector<Frame> frames;
    int index[kCapacity]{};
    int until,prior{},born{};
    BirthWitness(const LongWatch& w,int mode,int until):Vote(w,mode),until(until) {
        std::fill_n(index,kCapacity,-1);
        frames.reserve(until+1);
    }
    void frame(Arena& z,int t) {
        const auto* energy=field<std::int16_t>(z.w.row,kEnergyOffset);
        int n=z.live(),total=0,rich=0;
        for(int j=0;j<kCapacity;++j) if(z.w.alive(j)){
            total+=energy[j];
            rich+=energy[j]>=60;
        }
        frames.push_back({t,n,total,born,t ? prior+born-n : 0,rich});
        prior=n;
        born=0;
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Vote::birth(z,j,e,key);
        const int t=int(z.w.header()[kNextAbsoluteTick]-57600);
        const auto a=z.by_id.at(e.parent_a_id),b=z.by_id.at(e.parent_b_id);
        assert(z.w.ids()[a]==e.parent_a_id && z.w.ids()[b]==e.parent_b_id);
        const witness_gate::Birth evt{t,int(e.agent_id),int(e.parent_a_id),int(e.parent_b_id),
                                      z.w.positions()[j],gate::ready[a],gate::ready[b]};
        if(t<=until) ++born;
        auto& control=witness_gate::request;
        if(control.op!=witness_gate::trace){
            if(evt==control.target) {
                assert(control.hit && !control.drop() && !control.committed);
                control.committed=true;
            }
            return;
        }
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        const int l=bits&1,r=(bits>>1)&1;
        for(int i=0;i<2;i++) {
            // Validate transmission with the original counter draws.
            auto copy=z.genes[i?b:a].copy[i?r:l];
            copy.mutate(key,e.agent_id,i,z.rule.point);
            const auto draw=counter_rng4x32(key,0x71d101u,e.agent_id,i,0);
            const int width=move_size(copy.size,z.rule,draw.x);
            if(width!=copy.size) copy.edit(width);
            assert(!z.rule.duplicate && copy.size==z.genes[j].copy[i].size &&
                   copy.bases==z.genes[j].copy[i].bases);
        }
        events.push_back({evt,{index[a],index[b]},{l,r}});
        index[j]=int(events.size())-1;
    }
    void ancestry(Arena& z,bool early) {
        // Count distinct living descendants per birth. Both parents contribute
        // to the pedigree, whereas each memory copy has only one source.
        struct Desc { std::bitset<kCapacity> kin; int copies[2]{}; };
        std::vector<Desc> records(events.size());
        for(int j=0;j<kCapacity;++j) if(z.w.alive(j) && index[j]>=0) {
            Desc& q=records[index[j]];
            q.kin.set(j);
            ++q.copies[0]; ++q.copies[1];
        }
        for(int i=int(events.size())-1;i>=0;--i) {
            auto& e=events[i];
            const auto& d=records[i];
            if(early){
                e.copies3600=d.copies[0]+d.copies[1];
                e.pedigree3600=int(d.kin.count());
            }else{
                e.copies[0]=d.copies[0]; e.copies[1]=d.copies[1];
                e.pedigree=int(d.kin.count());
            }
            for(int j=0;j<2;++j) if(e.parent[j]>=0) {
                assert(e.parent[j]<i && events[e.parent[j]].event.tick<e.event.tick);
                Desc& p=records[e.parent[j]];
                p.kin|=d.kin;
                p.copies[e.side[j]]+=d.copies[j];
            }
        }
    }
    void after(Arena& z,std::uint64_t tick) {
        Vote::after(z,tick);
        const int t=int(tick+1-57600);
        if(t<=until) frame(z,t);
        auto& x=witness_gate::request;
        if(x.op==witness_gate::trace) {
            if(t==3600 && z.live()) ancestry(z,true);
        } else if(t==x.target.tick && x.hit) {
            const auto* energy=field<std::int16_t>(z.w.row,kEnergyOffset);
            x.after_a=energy[z.by_id.at(x.target.a)];
            x.after_b=energy[z.by_id.at(x.target.b)];
            const int fee=x.drop() ? 0 : 15;
            assert(x.committed==!x.drop() && x.after_a==x.target.energy_a-fee &&
                   x.after_b==x.target.energy_b-fee);
        }
    }
    void emit(Arena& z) {
        const auto& c=witness_gate::request;
        if(c.op==witness_gate::trace) {
            if(z.live()) ancestry(z,false);
            while(!events.empty() && events.back().event.tick>until) events.pop_back();
            std::sort(events.begin(),events.end(),[](auto& a,auto& b){return a.event.uid<b.event.uid;});
        }
        std::cout<<"WITNESS,"<<frames.size()<<','<<events.size()<<','<<int(c.hit)<<','
                 <<int(c.committed)<<','<<c.next_id<<','<<c.after_a<<','<<c.after_b<<'\n';
        for(const auto& r:frames)
            std::cout<<"F,"<<r.tick<<','<<r.living<<','<<r.energy<<','<<r.births<<','<<r.deaths<<','<<r.rich<<'\n';
        for(const auto& r:events){
            const auto& e=r.event;
            std::cout<<"B,"<<e.tick<<','<<e.uid<<','<<e.a<<','<<e.b<<','<<e.site<<','
                     <<e.energy_a<<','<<e.energy_b<<','<<r.copies[0]+r.copies[1]<<','
                     <<r.copies[0]<<','<<r.copies[1]<<','<<r.pedigree<<','
                     <<r.copies3600<<','<<r.pedigree3600<<'\n';
        }
        std::cout<<"DONE"<<std::endl;
    }
};
}
