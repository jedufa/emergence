// Re-score intact births with alternative, unmutated combinations of
// the two parents' memory strands, always in the newborn's native context.
#define PROSPECTIVE_TEST
#include "panel.cpp"

namespace {
enum Kind { founder, nonpositive, point, resize_only_suffices, parental,
            assembled_edited, assembled_exact, assembled_unique, count };
struct Group {
    long births{},living{};
    ReadingCounts audit{};
};

struct Origin {
    int step{},child{},pa{},pb{},a{},b{},parent_a{},parent_b{},draw[4]{};
    void emit() const {
        for (int x:{step,child,pa,pb,a,b,parent_a,parent_b}) std::cout << ',' << x;
        for (int x:draw) std::cout << ',' << x;
    }
};

// These circuits can only be read by the decision observer. The slots
// are overwritten on the next qualifying birth, never used for scoring
// a different occupant.
struct Options {
    Origin birth;
    Circuit circuits[6];  // four possible draws, followed by both parents
};

struct Example {
    int tick{},site{},balance{},harvest{};
    Origin birth;
    int gain[6]{},loss[6]{};
    void emit() const {
        for (int v:{tick,site,balance,harvest}) std::cout << ',' << v;
        birth.emit();
        for (int v:gain) std::cout << ',' << v;
        for (int v:loss) std::cout << ',' << v;
    }
};

struct Assembly : Watch {
    std::vector<Options> options=std::vector<Options>(kCapacity);
    Example witness{};
    int no_parents{},no_other_draw{},both{};
    Kind kind[kCapacity]{};
    Group groups[count]{};
    Origin example{};
    Assembly():Watch(intact) {}

    Kind inspect_child(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        const auto& g=z.genes[j];
        const int actual=battery(z,j,key,z.net[j]);
        if (actual<=0) return nonpositive;
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        const int a=bits&1u,b=(bits>>1)&1u;
        const int p=z.by_id.at(e.parent_a_id),q=z.by_id.at(e.parent_b_id);
        assert(z.w.ids()[p]==e.parent_a_id && z.w.ids()[q]==e.parent_b_id);
        const auto& x=z.genes[p];
        const auto& y=z.genes[q];
        const int u=battery(z,j,key,z.net[p]),v=battery(z,j,key,z.net[q]);
        Pair trial;
        Circuit counter;
        int draws[4],positive=0;
        for (int m:{0,1}) for (int n:{0,1}) {
            trial.copy[0]=x.copy[m];
            trial.copy[1]=y.copy[n];
            counter.express(trial,false);
            draws[2*m+n]=battery(z,j,key,counter);
            positive+=draws[2*m+n]>0;
        }
        trial.copy[0]=x.copy[a];
        trial.copy[1]=y.copy[b];
        const bool same=trial.copy[0].bases==g.copy[0].bases &&
                        trial.copy[1].bases==g.copy[1].bases;
        const int chosen=draws[2*a+b];
        if (same) assert(actual==chosen);
        if (chosen<=0) {
            // The new width law appends only empty rows. Reproduce the
            // widths on the initial copies, suppressing all point edits.
            for (int k:{0,1}) trial.copy[k].edit(g.copy[k].size);
            counter.express(trial,false);
            return battery(z,j,key,counter)>0 ? resize_only_suffices : point;
        }
        if (u>0 || v>0) return parental;
        if (!same) return assembled_edited;
        if (positive>1) return assembled_exact;
        auto& pending=options[j];
        auto& born=pending.birth;
        born.step=e.absolute_tick+1;
        born.child=e.agent_id;
        born.pa=e.parent_a_id;
        born.pb=e.parent_b_id;
        born.a=a;
        born.b=b;
        born.parent_a=u;
        born.parent_b=v;
        pending.circuits[4].express(x,false);
        pending.circuits[5].express(y,false);
        for (int m:{0,1}) for (int n:{0,1}) {
            trial.copy[0]=x.copy[m];
            trial.copy[1]=y.copy[n];
            pending.circuits[2*m+n].express(trial,false);
            born.draw[2*m+n]=draws[2*m+n];
        }
        if (!example.child) {
            assert(battery(z,j,key,pending.circuits[4],true)==u);
            assert(battery(z,j,key,pending.circuits[5],true)==v);
            assert(battery(z,j,key,z.net[j],true)==chosen);
            for (int i=0;i<4;++i)
                assert(battery(z,j,key,pending.circuits[i],true)==born.draw[i]);
            example=born;
        }
        return assembled_unique;
    }

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Watch::birth(z,j,e,key);
        kind[j]=inspect_child(z,j,e,key);
        ++groups[kind[j]].births;
    }

    void after(Arena& z,std::uint64_t t) {
        Watch::after(z,t);
        const auto next=t+1;
        if (next<50400 || next>=horizon || next%19!=7 || !z.live()) return;
        // A sample may fall exactly at a window boundary. Keep each
        // upcoming decision with the window containing it.
        if (next<=rise ? next%2400==0 : (next-rise)%3600==0) return;
        upcoming(z);
    }

    void substitutions(Arena& z,int j,const std::uint8_t* row,uint2 key) {
        const auto& pending=options[j];
        const auto& born=pending.birth;
        const int chosen=2*born.a+born.b;
        const auto& h=z.record[j];
        assert(unsigned(born.child)==z.w.ids()[j] && h.age>=2);
        Example obs;
        obs.birth=born;
        obs.tick=z.w.header()[kNextAbsoluteTick]+1;
        obs.site=z.w.positions()[j];
        obs.balance=h.back(1);
        obs.harvest=h.amounts[(h.age-1)%2];
        assert(h.back(2)+obs.harvest-1==obs.balance && abs(obs.harvest)>1);
        assert(obs.site==h.sites[(h.age-1)%2] && obs.tick==born.step+h.age+1);
        bool parent=false,other=false;
        for (int i=0;i<6;++i) {
            const auto& c=pending.circuits[i];
            auto choose=[&](int sign) {
                int val[128],score[kActions];
                const int before=obs.balance+1-sign*std::abs(obs.harvest);
                h.replay(c,limit,val,128,2,before);
                if (i==chosen && h.back(2)==before)
                    assert(std::equal(z.net[j].h.begin(),z.net[j].h.end(),val));
                c.scores(val,z.env.gain,score);
                return controller_action(row,j,memory::mask,key,0,score);
            };
            obs.gain[i]=choose(1);
            obs.loss[i]=choose(-1);
            const bool switched=obs.gain[i]==5 && obs.loss[i]!=5;
            if (i==chosen) assert(switched);
            else if (i<4) other|=switched;
            else parent|=switched;
        }
        no_parents+=!parent;
        no_other_draw+=!other;
        if (!parent && !other) {
            ++both;
            if (!witness.tick) witness=obs;
        }
    }

    void upcoming(Arena& z) {
        alignas(64) std::uint8_t row[kStateBytes];
        std::memcpy(row,z.w.row,kStateBytes);
        ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
        const auto tick=z.w.header()[kNextAbsoluteTick];
        const auto key=rng_tick_key(z.w.header(),tick);
        for (int i=0;i<kSites;++i) (void)update_site(row,i,tick,key,memory::mask,nullptr,false);
        // Only kind, delay, direction and bound are used by inspect.
        const Habitat energy_test(0,energy,1,1023,60);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& c=z.net[j];
            int adj[kActions];
            c.scores(c.h.data(),z.env.gain,adj);
            auto& counters=groups[kind[j]].audit;
            const auto prior=counters.favors;
            inspect(z,energy_test,j,row,key,adj,counters);
            if (kind[j]==assembled_unique && counters.favors>prior)
                substitutions(z,j,row,key);
        }
    }

    void before(Arena& z,int part) {
        no_parents=no_other_draw=both=0;
        for (auto& h:groups) h={};
        if (part>=22 && z.live() && z.w.header()[kNextAbsoluteTick]%19==7) upcoming(z);
    }

    void totals(Arena& z,const ReadingCounts& q,int part) {
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) ++groups[kind[j]].living;
        long births=0,living=0,probes=0,favors=0,avoids=0,different=0;
        example.emit();
        std::cout << ',' << no_parents << ',' << no_other_draw << ',' << both;
        witness.emit();
        for (const auto& v:groups) {
            const auto& h=v.audit;
            for (long x:{v.births,v.living,h.probes,h.favors,h.avoids,h.different})
                std::cout << ',' << x;
            births+=v.births;
            living+=v.living;
            probes+=h.probes;
            favors+=h.favors;
            avoids+=h.avoids;
            different+=h.different;
        }
        assert(births==q.births && living==q.active);
        if (part>=22) {
            assert(probes==q.probes && favors==q.favors && avoids==q.avoids && different==q.different);
        } else assert(!probes);
    }
};
}

#ifndef ASSEMBLY_TEST
int main() {
    unsigned seed;
    if (!(std::cin>>seed)) return 2;
    auto z=create(seed,forager,true,true,rule);
    const Habitat env(seed,energy,1,1023,60);
    Assembly tracker;
    Test test;
    test.inspect=true;
    for (int part=1;part<=28;++part) {
        const auto start=z->w.header()[kNextAbsoluteTick];
        tracker.before(*z,part);
        const auto q=play(*z,env,part<=24 ? 2400 : 3600,part<=24 ? 144 : 384,true,test,tracker);
        assert(start+q.ticks==z->w.header()[kNextAbsoluteTick]);
        std::cout << seed << ",intact," << part << ',' << start;
        tracker.emit(*z);
        tracker.totals(*z,q,part);
        q.emit();
    }
    return std::cout.flush() ? 0 : 1;
}
#endif
