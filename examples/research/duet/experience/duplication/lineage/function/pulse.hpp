// Challenge-time cuts in the direct vote only, with ordinary inheritance
// and observation history on every branch, including intervals under a cut.
namespace pulse {
struct Window { int begin,end; };
constexpr Window windows[]={{0,0},{0,14400},{0,1},{0,16},{0,64},{0,256},{0,512},
                            {256,14400},{2048,14400},{7200,14400}};
constexpr int boundaries[]={1,16,64,128,256,384,512,768,1024,1536,2048,4096,7200,8192,14400};
constexpr int count=int(sizeof(windows)/sizeof(windows[0]));
struct Flows {
    long births{},new_targets{},deaths{},dead_targets{},target_parents{};
    long pair[3]{},emitted[3]{};
};
struct Pulse : functional::Probe {
    explicit Pulse(const Spare& parent,const Habitat& field,int a)
        :functional::Probe(parent,field,functional::erase_direct),op(a),cut(windows[a]) {}
    const int op;
    const Window cut;
    std::uint64_t initial[kCapacity]{},occupants[kCapacity]{};
    bool was_target[kCapacity]{};
    long begin{},alive=512,expressed=137,changed_at_start{},blocked_ticks{};
    long last_below_half{},last_below_nine_tenths{},last_below_all{};
    Flows interval{};

    void start(Arena& z) {
        initialize(z);
        for (int j=0;j<kCapacity;++j) {
            assert(z.w.alive(j));
            initial[j]=z.w.ids()[j];
        }
    }
    void charge(Arena& z,uint2 key,int* scores) {
        const int time=int(z.w.header()[kNextAbsoluteTick]-functional::fork_tick);
        const bool block=time>=cut.begin && time<cut.end;
        blocked_ticks+=block;
        for (int j=0;j<kCapacity;++j) {
            occupants[j]=z.w.alive(j) ? z.w.ids()[j] : 0;
            was_target[j]=occupants[j] && target[j];
            if (block && was_target[j]) rescore(z,j,scores+j*kActions);
        }
        Watch::charge(z,key,scores);
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        int n=0;
        for (auto uid:{e.parent_a_id,e.parent_b_id}) {
            const int p=z.by_id.at(uid);
            assert(occupants[p]==uid && p!=j);
            n+=was_target[p];
        }
        functional::Probe::birth(z,j,e,key);
        ++interval.births;
        interval.new_targets+=target[j];
        interval.target_parents+=n;
        ++interval.pair[n];
        interval.emitted[n]+=target[j];
    }
    void after(Arena& z,std::uint64_t tick) {
        functional::Probe::after(z,tick);
        const int time=int(tick-functional::fork_tick+1);
        long current=0,t=0,original=0,original_targets=0;
        for (int j=0;j<kCapacity;++j) {
            const auto id=z.w.alive(j) ? z.w.ids()[j] : 0;
            if (occupants[j] && occupants[j]!=id) {
                ++interval.deaths;
                interval.dead_targets+=was_target[j];
            }
            if (!id) continue;
            ++current;
            t+=target[j];
            if (initial[j]==id) { ++original; original_targets+=target[j]; }
        }
        const auto& f=interval;
        assert(current==alive+f.births-f.deaths && t==expressed+f.new_targets-f.dead_targets);
        if (2*t<current) last_below_half=time;
        if (10*t<9*current) last_below_nine_tenths=time;
        if (t<current) last_below_all=time;
        if (current && !std::binary_search(std::begin(boundaries),std::end(boundaries),time)) return;
        std::cout<<"flows,"<<env.seed<<','<<op;
        for (long x:{begin,long(time),alive,expressed,current,t,original,original_targets,
                     f.births,f.new_targets,f.deaths,f.dead_targets,f.target_parents,
                     f.pair[0],f.pair[1],f.pair[2],f.emitted[0],f.emitted[1],f.emitted[2],
                     changed_scores-changed_at_start})
            std::cout<<','<<x;
        std::cout<<'\n';
        alive=current;
        expressed=t;
        interval={};
        begin=time;
        changed_at_start=changed_scores;
    }
};
void challenge(const Arena& source,const Spare& parent,const Habitat& env,
               const std::string& base,int op) {
    auto z=std::make_unique<Arena>(source);
    auto w=std::make_unique<Pulse>(parent,env,op);
    w->start(*z);
    const auto mutation=z->w.header()[kMutationCount];
    const auto c=play(*z,env,functional::horizon,functional::risk,false,Test{},*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    assert(c.active==w->alive && c.ticks==w->begin);
    const auto permanent=[&](long last){return c.active && last<c.ticks ? last+1 : 0L;};
    std::cout<<"result,"<<env.seed<<','<<op;
    for (long x:{c.active,c.ticks,c.decisions,c.births,w->q.paid,c.altered,
                 w->blocked_ticks,w->changed_scores,w->expressed,
                 permanent(w->last_below_half),permanent(w->last_below_nine_tenths),
                 permanent(w->last_below_all)}) std::cout<<','<<x;
    std::cout<<'\n';
    std::cout.flush();
    snapshot(*z,base+"."+std::to_string(env.seed)+"."+std::to_string(op));
}
} // namespace pulse
