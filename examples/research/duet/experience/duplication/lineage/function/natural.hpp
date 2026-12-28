// Follow all 1,024 physical strands without modifying choices or inheritance.
namespace natural {
constexpr int count=1;
constexpr int checkpoints[]={64,256,512,1024,4096,functional::horizon};
constexpr int moments=int(sizeof(checkpoints)/sizeof(checkpoints[0]));
struct Record {
    int direct{},copies[moments]{};
};
struct Follow : Spare {
    explicit Follow(const Spare& parent,const Arena& source)
        :Spare(parent),entry(source) {
        pool=false;
        frozen=true;
        q={};
        for (int j=0;j<kCapacity;++j) {
            assert(entry.w.alive(j));
            for (int a:{0,1}) label[j][a]=2*j+a;
        }
    }
    const Arena& entry;
    int label[kCapacity][2]{};
    Record fate[2*kCapacity]{};
    int checkpoint{};
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Spare::birth(z,j,e,key);
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        for (int a:{0,1}) {
            const auto uid=a ? e.parent_b_id : e.parent_a_id;
            const auto p=z.by_id.at(uid);
            const int which=(bits>>a)&1u;
            assert(p!=j && z.w.ids()[p]==uid);
            const int tag=label[j][a]=label[p][which];
            const auto& g=entry.genes[tag/2].copy[tag%2];
            const auto& received=z.genes[j].copy[a];
            assert(g.size==received.size && g.bases==received.bases);
            if (field<std::uint64_t>(entry.w.row,kAgentIdOffset)[p]==uid) {
                assert(tag==2*p+which);
                ++fate[tag].direct;
            }
        }
    }
    void after(Arena& z,std::uint64_t tick) {
        const auto time=tick-functional::fork_tick+1;
        if (time!=unsigned(checkpoints[checkpoint])) return;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            for (int id:label[j]) ++fate[id].copies[checkpoint];
            if (time==functional::horizon) {
                auto g=z.genes[j];
                assert((functional::polynomial(g)==functional::Polynomial{-1,2,-1}));
                for (int a:{0,1}) if (family[j].side[a][31]) g.copy[a].bases[31]=0;
                assert((functional::polynomial(g)==functional::Polynomial{-1,1,-1}));
            }
        }
        ++checkpoint;
    }
};
void challenge(const Arena& source,const Spare& parent,const Habitat& env,
               const std::string& base,int op) {
    auto z=std::make_unique<Arena>(source);
    auto w=std::make_unique<Follow>(parent,source);
    const auto mutation=z->w.header()[kMutationCount];
    const auto c=play(*z,env,functional::horizon,functional::risk,false,Test{},*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    assert(op==0 && w->checkpoint==moments && c.ticks==functional::horizon);
    std::cout<<"intact,"<<env.seed<<','<<c.active<<','<<c.ticks<<','<<c.decisions
             <<','<<c.births<<','<<w->q.paid<<','<<c.altered<<'\n';
    for (int j=0;j<kCapacity;++j) for (int a:{0,1}) {
        const auto& v=w->fate[2*j+a];
        std::cout<<"strand,"<<env.seed<<','<<j<<','<<a<<','<<v.direct;
        for (int x:v.copies) std::cout<<','<<x;
        std::cout<<'\n';
    }
    std::cout.flush();
    snapshot(*z,base+"."+std::to_string(env.seed));
}
} // namespace natural
