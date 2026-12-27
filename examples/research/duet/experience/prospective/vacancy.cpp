// Only the temporary serial build calls this function. At all other
// times the reference allocator sees precisely its usual scan order.
static int layout;
static int available_slot(int j, unsigned long long tick) {
    if (tick+1!=32437) return j;
    if ((layout==2 && j==253) || (layout==3 && j==496)) return -1;
    if (layout==4 && (j==253 || j==496)) return 749-j;
    return j;
}

#define main childless_study_main
#include "childless.cpp"
#undef main
#include <fstream>
#include <sstream>

namespace {
constexpr const char* branches[]={"intact","first","reserve253","reserve496","swap"};
using Life=std::array<int,6>; // completed step, kind, id, both parents, site
using Arrival=std::array<int,6>; // completed step, id, both parents, slot, site

struct Branch : Path {
    int arm;
    std::vector<Life> events;
    std::map<std::string,Arrival> arrivals;
    std::vector<std::string> counts;
    explicit Branch(int i) : Path(i ? blocked : natural), arm(i) {}

    void after(Arena& z,std::uint64_t t) {
        Path::after(z,t);
        const int time=int(t+1);
        if (time<turn) return;
        const auto start=events.size();
        for (int k=0;k<kEventRowsPerTick;++k) {
            const auto& e=z.w.events[k];
            if (!e.event_kind) continue;
            assert(e.absolute_tick==t && e.status==1);
            const int id=e.agent_id,a=e.parent_a_id,b=e.parent_b_id;
            if (time>turn) events.push_back({time,e.event_kind,id,a,b,e.site_index});
            if (e.event_kind!=2) continue;
            const int j=k-kCapacity;
            assert(j>=0 && z.w.ids()[j]==e.agent_id && z.w.positions()[j]==e.site_index);
            const Arrival r{time,id,a,b,j,e.site_index};
            auto record=[&](const std::string& reason) {
                auto [it,new_entry]=arrivals.emplace(reason,r);
                if (!new_entry && r<it->second) it->second=r;
            };
            if (id==98040 || id==98041) record(std::to_string(id));
            if (time>turn) {
                record("next");
                if (a==97001 && b==97548) record("parents");
                if (j==253 || j==496) record("reuse"+std::to_string(j));
            }
        }
        // Compare lifecycle histories by identity, independent of array order.
        std::sort(events.begin()+start,events.end());
        if (time>turn) assert(int(events.size()-start)==z.w.count);
    }

    void simulate(const Arena& prefix) {
        layout=arm;
        auto z=std::make_unique<Arena>(prefix);
        Test test;
        test.inspect=true;
        for (int i=14;i<=28;++i) {
            // The childless observer rechecks the kernel on a private row.
            // No donor is set. Suppress its copy of the carrier diagnostics.
            std::ostringstream stream;
            auto* standard=std::cout.rdbuf(stream.rdbuf());
            const auto q=play(*z,env,i<=24 ? 2400 : 3600,i<=24 ? 144 : 384,true,test,*this);
            stream.str("");
            q.emit();
            std::cout.rdbuf(standard);
            counts.push_back(stream.str());
            std::cout<<"window,"<<branches[arm]<<','<<i<<counts.back();
            windows.emplace_back().capture(*z);
        }
        assert(seen==1 && !children && !forced && !changed && !pending && !donor);
        assert(tape.size()==(arm ? 4 : 5) && tape.at(turn)==(arm ? 5 : 3));
        const auto& x=frames.at(turn);
        const bool extra=arm==1 || arm==4;
        const int slot40=(arm==1 || arm==3) ? 253 : 496;
        const int slot41=extra ? (arm==1 ? 496 : 253) : -1;
        assert(x.deaths==(arm ? std::vector<int>{98034,96747} : std::vector<int>{96747}));
        assert(x.births.size()==1+unsigned(extra));
        assert((arrivals.at("98040")==Arrival{turn,98040,96839,97676,slot40,208}));
        if (extra) assert((arrivals.at("98041")==Arrival{turn,98041,97001,97548,slot41,697}));
        else assert(arrivals.at("98041")[0]>turn);
        const auto& parent=x.agents.at(97001);
        const auto& later=frames.at(turn+1).agents.at(97001);
        assert(parent.before==68 && parent.end_energy==68-extra*15 && later.before==parent.end_energy);
        std::cout<<"branch,"<<branches[arm]<<','<<z->w.header()[kNextAbsoluteTick]<<','<<z->live()
                 <<','<<slot40<<','<<slot41<<','<<x.living<<','<<x.field_data[0][858]
                 <<','<<x.field_data[1][858]<<','<<parent.end_energy<<','<<x.agents.at(97548).end_energy
                 <<','<<later.action<<','<<later.amount<<','<<later.end_energy<<','<<events.size()<<'\n';
        for (std::string reason:{"98040","98041","next","parents","reuse253","reuse496"}) {
            std::cout<<"arrival,"<<branches[arm]<<','<<reason;
            for (int value:arrivals[reason]) std::cout<<','<<value;
            std::cout<<'\n';
        }
    }

    void save(const std::string& directory) const {
        std::ofstream out(directory+"/"+branches[arm]+".bin",std::ios::binary);
        auto save_one=[&](const Snapshot& s) {
            assert(s.row.size()==kStateBytes);
            out.write(reinterpret_cast<const char*>(s.row.data()),kStateBytes);
            const std::uint32_t count=s.extra.size();
            out.write(reinterpret_cast<const char*>(&count),sizeof(count));
            out.write(reinterpret_cast<const char*>(s.extra.data()),count*sizeof(int));
        };
        assert(focus.size()==6 && windows.size()==15);
        for (int step=::birth;step<=turn+1;++step) save_one(focus.at(step));
        for (const auto& w:windows) save_one(w);
        out.close();
        assert(out);
    }
};

void check_turn(const Branch& prevented,const Branch& other) {
    for (int t=birth;t<turn;++t) assert(prevented.focus.at(t)==other.focus.at(t));
    const auto& base=prevented.frames.at(turn);
    const auto& alt=other.frames.at(turn);
    assert(base.agents.size()==alt.agents.size() && base.deaths==alt.deaths);
    const bool withheld=other.arm==2 || other.arm==3;
    for (const auto& [id,p]:base.agents) {
        const auto& q=alt.agents.at(id);
        assert(p.slot==q.slot && p.site==q.site && p.before==q.before &&
               p.action==q.action && p.amount==q.amount && p.end_site==q.end_site &&
               p.end_health==q.end_health);
        const bool parents=id==97001 || id==97548;
        assert(p.end_energy+(withheld && parents ? 15 : 0)==q.end_energy);
    }
    for (int k=0;k<5;++k) for (int s=0;s<kSites;++s) {
        if (withheld && k==4 && s==697)
            assert(base.field_data[k][s]==98041 && !alt.field_data[k][s]);
        else assert(base.field_data[k][s]==alt.field_data[k][s]);
    }
}

// Added after seeing the first discordant choice in pair.csv. Look at
// the same person, then find the first lifecycle event in this path only,
// ignoring the carrier's own differently timed death and array slots.
void detail(const Branch& a,const Branch& b) {
    constexpr int time=32455, observed=97980;
    const auto& p=a.frames.at(time).agents.at(observed);
    const auto& prev=a.frames.at(time-1).field_data;
    std::cout<<"detail,"<<branches[a.arm]<<','<<time;
    p.emit();
    for (int k=0;k<4;++k) std::cout<<','<<prev[k][p.site];
    Life first_only{};
    for (const auto& event:a.events) {
        if (event[0]>until) break;
        if (event[2]!=carrier && !std::binary_search(b.events.begin(),b.events.end(),event)) {
            first_only=event;
            break;
        }
    }
    for (int v:first_only) std::cout<<','<<v;
    std::cout<<'\n';
}

void contrast(const Branch& left,const Branch& right) {
    // Restrict the action comparison to people already present in both
    // paths at the turn. Newborn IDs need not belong to the same parents.
    int choice=0,id=0,one=-1,two=-1;
    for (int t=turn+1;t<=until && !choice;++t) {
        const auto& other=right.frames.at(t).agents;
        for (const auto& [uid,agent]:left.frames.at(t).agents) {
            if (!left.frames.at(turn).agents.count(uid) || !right.frames.at(turn).agents.count(uid)
                    || !other.count(uid) || agent.action==other.at(uid).action) continue;
            choice=t;
            id=uid;
            one=agent.action;
            two=other.at(uid).action;
            break;
        }
    }
    int different=0;
    auto [a,b]=std::mismatch(left.events.begin(),left.events.end(),right.events.begin(),right.events.end());
    if (a!=left.events.end()) different=(*a)[0];
    if (b!=right.events.end() && (!different || (*b)[0]<different)) different=(*b)[0];
    int equal_rows=0,equal_states=0;
    for (int k=0;k<15;++k) {
        equal_rows+=left.counts.at(k)==right.counts.at(k);
        equal_states+=left.windows.at(k)==right.windows.at(k);
    }
    std::cout<<"pair,"<<branches[left.arm]<<','<<branches[right.arm]<<','<<choice<<','<<id
             <<','<<one<<','<<two<<','<<different<<','<<equal_rows<<','<<equal_states<<'\n';
    if (left.arm==0 && right.arm==2) {
        detail(left,right);
        detail(right,left);
    }
}
}

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    auto z=create(origin,forager,true,true,rule);
    Test test;
    test.inspect=true;
    const Habitat env(origin,energy,1,1023,60);
    for (int i=1;i<=13;++i) {
        const auto q=run(*z,env,2400,144,true,test);
        std::cout<<"window,common,"<<i;
        q.emit();
    }
    std::vector<std::unique_ptr<Branch>> paths;
#ifdef VACANCY_PATCH
    // A short, separate check of the detail rows against a replay ending
    // before the next scheduled census. All choices remain autonomous.
    if (std::string(argv[1])=="--detail") {
        Branch a(0),b(2);
        for (auto* p:{&a,&b}) {
            layout=p->arm;
            auto w=std::make_unique<Arena>(*z);
            play(*w,env,until-31200,144,true,test,*p);
        }
        detail(a,b);
        detail(b,a);
        return std::cout.flush() ? 0 : 1;
    }
    constexpr int n=5;
#else
    constexpr int n=2;
#endif
    for (int i=0;i<n;++i) {
        auto& current=*paths.emplace_back(std::make_unique<Branch>(i));
        current.simulate(*z);
        if (i<2) current.save(argv[1]);
        else check_turn(*paths[1],current);
        for (int j=0;j<i;++j) contrast(*paths[j],current);
    }
    return std::cout.flush() ? 0 : 1;
}
