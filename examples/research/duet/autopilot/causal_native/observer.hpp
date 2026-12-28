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

struct Frame { int tick,living,energy,births,deaths,rich; };
struct Fate { int uid,death{},causes{},first{},mate{},child{},count{}; };
struct Match { int tick,mate,child; };
struct Local { int tick,uid,action,energy,site,alive,intake,sensor,fee,mate,offspring; };
struct CausalWatch : Vote {
    std::vector<Frame> frames;
    std::vector<Local> local;
    std::vector<int> cohort;
    std::vector<unsigned char> packed;
    Match matched[kCapacity]{};
    Fate family[3]{};
    int prior{},born{},start,stop;
    CausalWatch(const LongWatch& w,int mode):Vote(w,mode) {
        auto& e=causal_gate::request.target;
        start=e.tick;
        stop=start+causal_gate::horizon;
        family[0].uid=e.a;
        family[1].uid=e.b;
        family[2].uid=e.uid;
        frames.reserve(stop+1);
    }
    void frame(Arena& z,int t) {
        const auto* energy=field<std::int16_t>(z.w.row,kEnergyOffset);
        int n=z.live(),total=0,rich=0;
        for(int j=0;j<kCapacity;++j) if(z.w.alive(j)){
            total+=energy[j];
            rich+=energy[j]>=60;
            if(t==start-1) {
                int id=int(z.w.ids()[j]);
                if(id!=family[0].uid && id!=family[1].uid) cohort.push_back(id);
            }
        }
        if(t==start-1) std::sort(cohort.begin(),cohort.end());
        frames.push_back({t,n,total,born,t ? prior+born-n : 0,rich});
        prior=n;
        born=0;
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Vote::birth(z,j,e,key);
        const int t=int(z.w.header()[kNextAbsoluteTick]-57600);
        if(t<=stop) ++born;
        if(t<start) return;
        auto& x=causal_gate::request;
        const int id=int(e.agent_id),a=int(e.parent_a_id),b=int(e.parent_b_id);
        if(t==start && x.hit && !x.drop() && id==x.target.uid) {
            assert(a==x.target.a && b==x.target.b && z.w.positions()[j]==x.target.site);
            x.committed=true;
        }
        if(t<=stop) {
            matched[z.by_id.at(a)]={t,b,id};
            matched[z.by_id.at(b)]={t,a,id};
        }
        if(t>start && x.hit) for(int k=0;k<2+int(x.committed);++k) {
            auto& f=family[k];
            if(f.uid!=a && f.uid!=b) continue;
            if(!f.count) { f.first=t; f.mate=f.uid==a ? b : a; f.child=id; }
            ++f.count;
        }
    }
    // Slot reuse can occur on the very tick of death. Read the original UID's
    // death record before consulting the post-tick occupancy.
    Local row(Arena& z,int t,int uid) {
        const int j=z.by_id.at(uid);
        const auto& d=causal_gate::request.deaths[j];
        if(d.uid==uid && d.t==t)
            return {t,uid,gate::action[j],d.energy,d.site,0,gate::amount[j],-1,gate::fee[j],0,0};
        if(!z.w.alive(j) || z.w.ids()[j]!=unsigned(uid)) return {};
        const auto* energy=field<std::int16_t>(z.w.row,kEnergyOffset);
        const auto& pair=matched[j];
        const bool newborn=t==start && uid==family[2].uid;
        return {t,uid,newborn ? -1 : gate::action[j],energy[j],z.w.positions()[j],1,
                newborn ? 0 : gate::amount[j],newborn ? -1 : z.record[j].back(1),
                newborn ? 0 : gate::fee[j],pair.tick==t ? pair.mate : 0,pair.tick==t ? pair.child : 0};
    }
    void put(unsigned value,int bytes) {
        for(int i=0;i<bytes;++i) { packed.push_back(value & 255); value>>=8; }
    }
    void after(Arena& z,std::uint64_t tick) {
        Vote::after(z,tick);
        const int t=int(tick+1-57600);
        if(t<=stop) frame(z,t);
        auto& x=causal_gate::request;
        if(t<start || !x.hit) return;
        if(t==start) {
            const auto* energy=field<std::int16_t>(z.w.row,kEnergyOffset);
            const int a=z.by_id.at(x.target.a),b=z.by_id.at(x.target.b);
            x.after_a=energy[a]; x.after_b=energy[b];
            x.sensor_a=z.record[a].back(1); x.sensor_b=z.record[b].back(1);
            assert(x.committed==!x.drop() && x.after_a==x.target.energy_a-x.charge(true)
                   && x.after_b==x.target.energy_b-x.charge(false));
        }
        for(int k=0;k<2+int(x.committed);++k) {
            Fate& f=family[k];
            if(f.death) continue;
            auto r=row(z,t,f.uid);
            assert(r.uid==f.uid);
            if(!r.alive) {
                f.death=t;
                f.causes=x.deaths[z.by_id.at(f.uid)].causes;
            }
            if(t<=stop) local.push_back(r);
        }
        if(t<=stop) for(int uid:cohort) {
            auto r=row(z,t,uid);
            put(r.uid ? r.action+1+8*r.alive : 0,1);
            put(r.energy,2); put(r.site,2); put(r.mate,4); put(r.offspring,4);
        }
    }
    void emit() {
        const auto& c=causal_gate::request;
        std::cout<<"CAUSAL,"<<frames.size()<<','<<local.size()<<','<<int(c.hit)<<','
                 <<int(c.committed)<<','<<c.next_id<<','<<c.after_a<<','<<c.after_b
                 <<','<<c.charge(true)<<','<<c.charge(false)<<','<<30*c.committed-c.charge(true)-c.charge(false)
                 <<','<<c.sensor_a<<','<<c.sensor_b<<','<<c.forced<<','<<c.changed<<'\n';
        for(const auto& r:frames)
            std::cout<<"F,"<<r.tick<<','<<r.living<<','<<r.energy<<','<<r.births<<','<<r.deaths<<','<<r.rich<<'\n';
        for(const auto& f:family)
            std::cout<<"G,"<<f.uid<<','<<f.death<<','<<f.causes<<','<<f.first<<','<<f.mate<<','<<f.child<<','<<f.count<<'\n';
        for(const auto& r:local)
            std::cout<<"L,"<<r.tick<<','<<r.uid<<','<<r.action<<','<<r.energy<<','<<r.site<<','<<r.alive
                     <<','<<r.intake<<','<<r.sensor<<','<<r.fee<<','<<r.mate<<','<<r.offspring<<'\n';
        std::cout<<"UID";
        for(int uid:cohort) std::cout<<','<<uid;
        std::cout<<"\nHEX,";
        constexpr char hex[]="0123456789abcdef";
        std::string wire;
        wire.reserve(2*packed.size());
        for(auto b:packed){wire.push_back(hex[b>>4]); wire.push_back(hex[b&15]);}
        std::cout<<wire<<"\nDONE"<<std::endl;
    }
};
}
