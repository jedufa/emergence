// A short life with no direct offspring. Compare whole histories after
// changing the birth edit, the actual actions, or both.
#define PROSPECTIVE_TEST
#include "panel.cpp"
#include <map>
#include <set>

namespace {
constexpr unsigned origin=3670150464u;
constexpr int carrier=98034,birth=32433,turn=32437;
constexpr int until=birth+512;
enum RescueMode { natural, blocked, replay_all, replay_one, reverse_one };
constexpr const char* names[]={"intact","first","replay_all","replay_one","reverse_one"};

struct Person {
    int id,slot,site,before,action,amount,end_site,end_energy,end_health;
    void emit() const {
        for (int x:{id,slot,site,before,action,amount,end_site,end_energy,end_health})
            std::cout << ',' << x;
    }
};
struct Frame {
    int living{};
    std::map<int,Person> agents;
    std::vector<std::array<int,5>> births;
    std::vector<int> deaths;
    std::array<std::array<int,kSites>,5> field_data{};
    void snapshot(Arena& z,World& w,const int* actions,const int* intake) {
        living=w.header()[kActiveCount];
        for (int j=0;j<kCapacity;++j) {
            if (z.w.alive(j)) {
                const int id=z.w.ids()[j];
                const bool remains=w.alive(j) && w.ids()[j]==unsigned(id);
                const Person data{id,j,z.w.positions()[j],field<std::int16_t>(z.w.row,kEnergyOffset)[j],
                    actions[j],intake[j],remains ? w.positions()[j] : -1,
                    remains ? field<std::int16_t>(w.row,kEnergyOffset)[j] : 0,
                    remains ? field<std::int16_t>(w.row,kHealthOffset)[j] : 0};
                agents.emplace(id,data);
                if (!remains) deaths.push_back(id);
            }
            const auto& e=w.events[kCapacity+j];
            if (e.event_kind==2) births.push_back({int(e.agent_id),int(e.parent_a_id),int(e.parent_b_id),
                                                  j,int(w.positions()[j])});
        }
        const int fields[]={kResourceOffset,kWasteOffset,kEedImpactOffset,kScentOffset,kOccupancyOffset};
        for (int m=0;m<5;++m) {
            const auto* raw=field<std::uint16_t>(w.row,fields[m]);
            for (int j=0;j<kSites;++j)
                field_data[m][j]=m==4 ? (raw[j]==kEmpty ? 0 : int(w.ids()[raw[j]])) : int(raw[j]);
        }
    }
};

// Ignore unused slots in the additional genome, which can retain stale
// bases after a death. Compare every native byte plus all living memory
// genes, silent lengths, working vectors and the recent input history.
struct Snapshot {
    std::vector<std::uint8_t> row;
    std::vector<int> extra;
    void capture(Arena& z) {
        row.assign(z.w.row,z.w.row+kStateBytes);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& g=z.genes[j];
            extra.push_back(j);
            for (const auto& strand:g.copy) {
                extra.push_back(strand.size);
                extra.insert(extra.end(),strand.bases.begin(),strand.bases.end());
            }
            for (const auto& sizes:g.silent) for (int v:sizes) extra.push_back(v);
            for (int v:z.net[j].h) extra.push_back(v);
            const auto& h=z.record[j];
            extra.push_back(h.age);
            for (int lag=1;lag<=std::min(h.age,6);++lag) extra.push_back(h.back(lag));
            for (int k=0;k<std::min(h.age,2);++k) {
                extra.push_back(h.sites[k]);
                extra.push_back(h.amounts[k]);
            }
        }
    }
    bool operator==(const Snapshot&) const = default;
};

struct Path {
    RescueMode mode;
    const Path* donor;
    std::map<int,Frame> frames;
    std::map<int,Snapshot> focus;
    std::map<int,int> tape;
    std::vector<Snapshot> windows;
    std::unique_ptr<State> shadow=std::make_unique<State>(origin,Env{1,1,1,96});
    Habitat env{origin,energy,1,1023,60};
    int fee[kCapacity]{}; // score callback does not charge any additional energy
    int seen{},children{},forced{},changed{},slot=-1;
    bool pending=false;
    explicit Path(RescueMode selected,const Path* other=nullptr):mode(selected),donor(other) {}

    void birth_event(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        children+=e.parent_a_id==carrier || e.parent_b_id==carrier;
        if (e.agent_id!=carrier) return;
        assert(!seen++ && e.absolute_tick+1==unsigned(::birth));
        slot=j;
        auto& g=z.genes[j];
        const int side=counter_rng32(key,0x71cf02u,carrier,0,0)&1u;
        const auto& old=z.genes[z.by_id.at(e.parent_a_id)].copy[side];
        assert(old.size && old.read(0)==0 && g.copy[0].read(0)==1);
        const int score=battery(z,j,key,z.net[j],true);
        assert(score==6);
        if (mode==blocked || mode==replay_all || mode==replay_one) {
            g.copy[0].bases.at(0)=0;
            z.net[j].express(g,false);
            assert(battery(z,j,key,z.net[j],true)==0);
        }
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) { birth_event(z,j,e,key); }

    // The existing optional score callback runs just before the reference
    // kernel. It applies no debit here. The selected steps do not overlap
    // the one-in-19 inspection schedule. The native kernel on the shadow
    // exposes actual actions, including those taken by agents that die.
    void charge(Arena& z,uint2 key,int* scores) {
        const int t=int(z.w.header()[kNextAbsoluteTick])+1;
        if (t<::birth) return;
        const bool present=slot>=0 && z.w.alive(slot) && z.w.ids()[slot]==carrier;
        if (t>(mode<=blocked ? until : turn+2) && !present) return;
        auto& w=shadow->w;
        std::memcpy(w.row,z.w.row,kStateBytes);
        shadow->reset();
        std::uint8_t poison[kSites]{};
        int actions[kCapacity]{},intake[kCapacity]{};
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto site=w.positions()[j];
            poison[site]=env.spoiled(site,t-1,t<=rise ? 144 : 384);
            if (w.ids()[j]!=carrier || !donor || (mode!=replay_all && t!=turn)) continue;
            assert((t-1)%19!=7 && donor->tape.count(t));
            alignas(64) std::uint8_t copy[kStateBytes];
            std::memcpy(copy,z.w.row,kStateBytes);
            for (int s=0;s<kSites;++s) (void)update_site(copy,s,t-1,key,memory::mask,nullptr,false);
            auto* values=scores+j*kActions;
            const int from=controller_action(copy,j,memory::mask,key,0,values);
            const int to=donor->tape.at(t);
            std::fill_n(values,kActions,0);
            values[to]=1000000;
            assert(controller_action(copy,j,memory::mask,key,0,values)==to);
            ++forced;
            changed+=from!=to;
        }
        advance_reference_kernel(w.row,kStateBytes,w.scratch,sizeof(w.scratch),
            w.events,kEventRowsPerTick,&w.count,1,memory::mask,60,nullptr,
            poison,actions,scores,intake);
        levels::split_fee(*shadow,actions);
        pending=true;
        if (mode<=blocked) frames[t].snapshot(z,w,actions,intake);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j) && z.w.ids()[j]==carrier) {
            tape[t]=actions[j];
            std::cout << "carrier," << names[mode] << ',' << t << ',' << z.w.positions()[j] << ','
                      << field<std::int16_t>(z.w.row,kEnergyOffset)[j] << ',' << actions[j] << ','
                      << intake[j] << ',' << (w.alive(j) && w.ids()[j]==carrier ?
                             int(field<std::int16_t>(w.row,kEnergyOffset)[j]) : 0) << '\n';
        }
    }

    void after(Arena& z,std::uint64_t t) {
        if (pending) assert(!std::memcmp(shadow->w.row,z.w.row,kStateBytes));
        pending=false;
        if (t+1>=unsigned(::birth) && t+1<=unsigned(turn+1)) focus[int(t+1)].capture(z);
    }

    void follow(const Arena& prefix) {
        auto z=std::make_unique<Arena>(prefix);
        Test test;
        test.inspect=true;
        for (int i=14;i<=28;++i) {
            const auto q=play(*z,env,i<=24 ? 2400 : 3600,i<=24 ? 144 : 384,true,test,*this);
            std::cout << "window," << names[mode] << ',' << i;
            q.emit();
            windows.emplace_back().capture(*z);
        }
        assert(seen==1 && !pending);
        std::cout << "summary," << names[mode] << ',' << tape.size() << ',' << children << ','
                  << forced << ',' << changed << ',' << z->w.header()[kNextAbsoluteTick] << ','
                  << z->live() << '\n';
    }
};

void compare(const Path& a,const Path& b) {
    std::set<std::string> seen;
    const char* fields[]={"food","waste","impact","scent","occupant"};
    for (int t=birth;t<=until;++t) {
        const auto& x=a.frames.at(t);
        const auto& y=b.frames.at(t);
        auto first=[&](const std::string& k){ return seen.insert(k).second; };
        if (x.living!=y.living && first("population"))
            std::cout << "population," << t << ',' << x.living << ',' << y.living << '\n';
        for (int k=0;k<5;++k) if (!seen.count(fields[k])) for (int s=0;s<kSites;++s) {
            if (x.field_data[k][s]==y.field_data[k][s]) continue;
            std::cout << "site," << fields[k] << ',' << t << ',' << s << ','
                      << x.field_data[k][s] << ',' << y.field_data[k][s] << '\n';
            first(fields[k]);
            break;
        }
        if (x.births!=y.births && first("birth")) {
            for (const auto* f:{&x,&y}) {
                std::cout << "birth," << t << ',' << int(f==&y);
                for (const auto& e:f->births) for (int v:e) std::cout << ',' << v;
                std::cout << '\n';
            }
        }
        if (x.deaths!=y.deaths && first("death")) {
            for (const auto* f:{&x,&y}) {
                std::cout << "death," << t << ',' << int(f==&y);
                for (int v:f->deaths) std::cout << ',' << v;
                std::cout << '\n';
            }
        }
        for (const auto& [id,p]:x.agents) {
            // A later reassigned newborn ID may represent different
            // parentage. Restrict the witness to people already present
            // in both worlds immediately before the action diverged.
            if (id==carrier || !y.agents.count(id) ||
                !a.frames.at(turn).agents.count(id) || !b.frames.at(turn).agents.count(id)) continue;
            const auto& q=y.agents.at(id);
            auto show=[&](const char* reason) {
                if (!first(reason)) return;
                std::cout << "other," << reason << ',' << t;
                p.emit();
                q.emit();
                std::cout << '\n';
            };
            if (p.end_site!=q.end_site || p.end_energy!=q.end_energy ||
                p.end_health!=q.end_health) show("state");
            if (p.site==q.site) {
                if (p.action!=q.action) show("choice");
                if (p.amount!=q.amount) show("intake");
            }
        }
    }
}

void difference(const Path& a,const Path& b) {
    int same=0,all=0;
    for (const auto& [t,x]:a.focus) {
        same+=x.row==b.focus.at(t).row;
        all+=x==b.focus.at(t);
    }
    int matches=0;
    for (size_t i=0;i<a.windows.size();++i) matches+=a.windows[i]==b.windows.at(i);
    std::cout << "paired," << names[a.mode] << ',' << names[b.mode] << ','
              << same << ',' << all << ',' << matches << '\n';
}

} // namespace
int main() {
    auto z=create(origin,forager,true,true,rule);
    Test test;
    test.inspect=true;
    const Habitat env(origin,energy,1,1023,60);
    for (int i=1;i<=13;++i) {
        const auto q=run(*z,env,2400,144,true,test);
        std::cout << "window,common," << i;
        q.emit();
    }
    Path a(natural),b(blocked);
    a.follow(*z);
    b.follow(*z);
    assert(a.tape.size()==5 && b.tape.size()==4 && a.tape.at(turn)!=b.tape.at(turn));
    assert(!a.children && !b.children);
    compare(a,b);
    difference(a,b);
    for (RescueMode mode:{replay_all,replay_one,reverse_one}) {
        Path c(mode,mode==reverse_one ? &b : &a);
        c.follow(*z);
        if (mode==replay_all) assert(a.tape==c.tape);
        difference(a,c);
        difference(b,c);
    }
    return std::cout.flush() ? 0 : 1;
}
