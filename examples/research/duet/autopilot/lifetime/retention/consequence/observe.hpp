// Included inside Pedigree in a disposable historical observer.
// Build one control per tick, then change one score vector at a time.
// No copy ever updates a real history or supplies a later tick.
using Physical = decltype(Arena::w);
struct Result {
    int actions[kCapacity]{}, intake[kCapacity]{}, ready[kCapacity]{};
    int points[kCapacity][7]{};
    Physical world;
    explicit Result(const Physical& w):world(w) {}
};
struct Newborn {
    std::uint64_t id{};
    unsigned seen{};
};
Newborn occupants[kCapacity];
long born{}, acted{}, decisions{}, final_actions{}, short_reconstructions{}, copies{}, steps{};
std::unique_ptr<Result> sham;
std::ofstream logbook;

void newborn(int j,std::uint64_t uid) {
    if (!frozen) return;
    occupants[j]={uid,0};
    ++born;
}

void tick_copy(Arena& z,Result& r,int* score,std::uint8_t* poison,int minimum) {
    const auto stats=gate::stats;
    auto& w=r.world;
    std::fill_n(captures,kCapacity,0);
    advance_reference_kernel(w.row,kStateBytes,w.scratch,sizeof(w.scratch),
        w.events,kEventRowsPerTick,&w.count,1,memory::mask & ~kMutation,
        minimum,nullptr,poison,r.actions,score,r.intake);
    assert(w.header()[kStatus]==0);
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        assert(captures[j]==7 && gate::action[j]==r.actions[j]);
        r.ready[j]=gate::ready[j];
        std::copy_n(totals[j],7,r.points[j]);
    }
    // The historical kernel initially charges 30 to each parent. The
    // normal family settlement returns 15 before any private observation.
    struct Account { Physical& w; decltype(Arena::by_id)& by_id; };
    Account account{w,z.by_id};
    levels::split_fee(account,r.actions);
    gate::stats=stats;
}

static int top(const int* points) {
    return int(std::max_element(points,points+7)-points);
}

static int margin(const int* points,int win) {
    int runner=points[win ? 0 : 1];
    for (int k=0;k<7;++k) if (k!=win) runner=std::max(runner,points[k]);
    assert(points[win]>=runner);
    return points[win]-runner;
}

void report(Result& result,int j,std::uint64_t uid,int births) {
    auto& w=result.world;
    const bool alive=w.alive(j) && w.ids()[j]==uid;
    int parent=0, events=0;
    for (int k=0;k<kCapacity;++k) {
        const auto& e=w.events[kCapacity+k];
        if (e.event_kind==2) {
            ++events;
            parent+=e.parent_a_id==uid || e.parent_b_id==uid;
        }
    }
    const int act=result.actions[j], energy=result.ready[j];
    assert(parent<=1 && (!parent || (alive && act==0 && energy>=60)));
    assert(int(w.header()[kBirthCount])-births==events);
    const int balance=alive ? field<std::int16_t>(w.row,kEnergyOffset)[j] : -32768;
    if (alive) assert(balance==energy-15*parent);
    else assert(w.events[j].event_kind==1 && w.events[j].agent_id==uid);
    logbook<<' '<<act<<' '<<margin(result.points[j],act)<<' '<<result.intake[j]
           <<' '<<energy<<' '<<alive<<' '<<parent<<' '<<balance<<' '<<events;
}

void forks(Arena& z,int* score,std::uint8_t* poison,int minimum) {
    if (!frozen) return;
    assert(!collect_scores && !sham && !(memory::mask&kRandomTies) && minimum==60);
    assert(z.env.gain==96 && gate::duration==2400);
    collect_scores=true;
    sham=std::make_unique<Result>(z.w);
    tick_copy(z,*sham,score,poison,minimum);
    ++steps;
    for (int j=0;j<kCapacity;++j) {
        if (!z.w.alive(j) || !occupants[j].id) continue;
        auto& current=occupants[j];
        const auto uid=current.id;
        assert(uid==z.w.ids()[j]);
        const auto& record=z.record[j];
        ++decisions;
        acted+=!record.age;
        final_actions+=!sham->world.alive(j) || sham->world.ids()[j]!=uid;
        const auto& net=z.net[j];
        const int* factual=sham->points[j];
        const int first=top(factual);
        assert(first==sham->actions[j] && net.size()<=128);
        int states[2][128]{}, p=0;
        // A recurrent circuit can remember more than its physical width.
        for (int k=std::min(6,record.age);k>0;--k) {
            net.apply(states[p],states[1-p],record.back(k),limit);
            p=1-p;
        }
        if (record.age<=6) {
            assert(std::equal(net.h.begin(),net.h.end(),states[p]));
            ++short_reconstructions;
        }
        int private_scores[7], recent[7], variants[3][7], wins[3];
        net.scores(net.h.data(),z.env.gain,private_scores);
        net.scores(states[p],z.env.gain,recent);
        for (int k=0;k<7;++k) {
            variants[2][k]=factual[k]-private_scores[k];
            variants[0][k]=variants[2][k]+recent[k];
            variants[1][k]=factual[k];
        }
        if (net.size()>=5)
            variants[1][0]-=growth::sgn(net.h[4])*z.env.gain*net.units[4].out[0];
        for (int m=0;m<3;++m) wins[m]=top(variants[m]);
        for (int m=0;m<3;++m) {
            if ((current.seen&(1u<<m)) || wins[m]==first) continue;
            current.seen|=1u<<m;
            auto alt=std::make_unique<Result>(z.w);
            int adjusted[kCapacity*kActions];
            std::copy_n(score,kCapacity*kActions,adjusted);
            for (int k=0;k<7;++k) adjusted[7*j+k]+=variants[m][k]-factual[k];
            tick_copy(z,*alt,adjusted,poison,minimum);
            for (int k=0;k<kCapacity;++k) if (z.w.alive(k)) {
                assert((sham->actions[k]!=alt->actions[k])==(j==k));
                const auto* expected=k==j ? variants[m] : sham->points[k];
                assert(std::equal(expected,expected+7,alt->points[k]));
            }
            assert(alt->actions[j]==wins[m]);
            logbook<<uid<<' '<<z.w.header()[kNextAbsoluteTick]+1<<' '<<record.age+1
                   <<' '<<net.size()<<' '<<m<<' '<<wins[0]<<' '<<wins[1]<<' '<<wins[2];
            report(*sham,j,uid,z.w.header()[kBirthCount]);
            report(*alt,j,uid,z.w.header()[kBirthCount]);
            logbook<<'\n';
            ++copies;
        }
    }
    std::fill_n(captures,kCapacity,0);
}

void confirm(Arena& z) {
    if (!frozen) return;
    assert(collect_scores && sham);
    auto& w=sham->world;
    assert(!std::memcmp(w.row,z.w.row,kStateBytes) && w.count==z.w.count);
    for (int j=0;j<kCapacity;++j) if (captures[j]) {
        assert(captures[j]==7 && gate::action[j]==sham->actions[j]);
        assert(gate::amount[j]==sham->intake[j] && gate::ready[j]==sham->ready[j]);
        assert(std::equal(totals[j],totals[j]+7,sham->points[j]));
    }
    collect_scores=false;
    sham.reset();
}

void finish() {
    assert(!sham && !collect_scores && acted<=born);
    logbook<<"T "<<born<<' '<<acted<<' '<<decisions<<' '<<final_actions<<' '
           <<short_reconstructions<<' '<<copies<<' '<<steps<<'\n';
    logbook.close();
    assert(logbook);
}
