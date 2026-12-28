// One introduced haplotype in an otherwise untouched population.
// Observer-only tags follow exactly the donated strand. Each control
// challenge simultaneously follows all twenty naturally present donors.
namespace individual {
constexpr int donors=20;
constexpr int checkpoints[]={64,256,512,1024,4096,functional::horizon};
constexpr int moments=int(sizeof(checkpoints)/sizeof(checkpoints[0]));
using functional::Polynomial;
constexpr Polynomial expression[]={{-1,2,-1},{-1,1,-1},{0,2,-1},{0,1,-1}};
struct Donor {
    std::uint64_t id;
    int slot,side,age,size,partner;
};
struct Fate {
    long first_action{},lifetime{},parent_events{},direct_pass{};
    long transfers{},births{},shapes[5]{};
    long lost{},peak{1},copy_ticks{},early_copy_ticks{},counts[moments]{};
};
struct Lost {};
struct Follow : Spare {
    explicit Follow(const Spare& parent,int a,int index)
        :Spare(parent),op(a),focal(index) {
        pool=false;
        frozen=true;
        q={};
        std::fill_n(owner,kCapacity,-1);
        for (auto& pair:tag) pair[0]=pair[1]=-1;
    }
    const int op,focal;
    Donor donor[donors]{};
    Fate fate[donors]{};
    int tag[kCapacity][2]{},owner[kCapacity]{};
    long time{};
    bool included(int i) const { return !op || i==focal; }

    void start(Arena& z) {
        int n=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            auto& g=z.genes[j];
            if (g.size()<3 || g.get(31)!=-1 || g.get(22)!=-1 ||
                functional::polynomial(g)!=expression[0]) continue;
            for (int a:{0,1}) if (family[j].side[a][31]) {
                assert(n<donors && g.copy[1-a].size<3 &&
                       g.copy[a].read(31)==-1 && g.copy[a].read(22)==-1);
                const int i=n++;
                donor[i]={z.w.ids()[j],j,a,z.record[j].age,g.copy[a].size,g.copy[1-a].size};
                if (!included(i)) continue;
                tag[j][a]=i;
                owner[j]=i;
                if (op) {
                    const auto old=g;
                    for (int site:{31,22}) if (op&(site==31 ? 1 : 2)) {
                        ++g.copy[a].bases[site];
                        family[j].side[a].reset(site);
                    }
                    family[j].twin=-1;
                    auto& net=z.net[j];
                    net.express(g,false);
                    z.record[j].replay(net,limit,net.h.data(),128);
                    for (int b:{0,1}) {
                        assert(g.copy[b].size==old.copy[b].size);
                        for (int k=0;k<length(g.copy[b].size);++k) {
                            const bool changed=b==a &&
                                ((k==31 && (op&1)) || (k==22 && (op&2)));
                            assert(g.copy[b].read(k)==old.copy[b].read(k)+int(changed));
                        }
                    }
                }
                assert(functional::polynomial(g)==expression[op]);
            }
        }
        assert(n==donors && (op ? focal>=0 && focal<n : focal==-1));
    }

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Spare::birth(z,j,e,key);
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        for (int a:{0,1}) {
            const auto uid=a ? e.parent_b_id : e.parent_a_id;
            const auto p=z.by_id.at(uid);
            const int which=(bits>>a)&1u;
            assert(j!=p && z.w.ids()[p]==uid);
            const int i=tag[p][which];
            tag[j][a]=i;
            const int original=owner[p];
            if (original>=0 && donor[original].id==uid) {
                ++fate[original].parent_events;
                fate[original].direct_pass+=i==original;
            }
            if (i<0) continue;
            ++fate[i].transfers;
            const auto& strand=z.genes[j].copy[a];
            assert(strand.size==donor[i].size && strand.read(31)==((op&1) ? 0 : -1)
                   && strand.read(22)==((op&2) ? 0 : -1));
            if (a==1 && tag[j][0]==i) continue;
            ++fate[i].births;
            const auto x=functional::polynomial(z.genes[j]);
            int shape=0;
            while (shape<4 && x!=expression[shape]) ++shape;
            ++fate[i].shapes[shape];
        }
    }

    void after(Arena& z,std::uint64_t tick) {
        time=long(tick-functional::fork_tick+1);
        int copies[donors]{};
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j))
            for (int i:tag[j]) if (i>=0) ++copies[i];
        for (int i=0;i<donors;++i) if (included(i)) {
            const auto& d=donor[i];
            auto& v=fate[i];
            if (time==1) v.first_action=gate::action[d.slot];
            if (!v.lifetime && (!z.w.alive(d.slot) || z.w.ids()[d.slot]!=d.id))
                v.lifetime=time;
            if (v.lost) assert(!copies[i]);
            if (!copies[i] && !v.lost) v.lost=time;
            v.peak=std::max(v.peak,long(copies[i]));
            v.copy_ticks+=copies[i];
            if (time<=256) v.early_copy_ticks+=copies[i];
            for (int k=0;k<moments;++k) if (time==checkpoints[k]) v.counts[k]=copies[i];
        }
        if (op && fate[focal].lost) throw Lost{};
    }

    void emit(unsigned field,Arena& z) const {
        const int population=z.live();
        for (int i=0;i<donors;++i) if (included(i)) {
            const auto& d=donor[i];
            const auto& v=fate[i];
            assert(v.lifetime && v.lifetime<=time && (v.lost || time==functional::horizon));
            std::cout<<"individual,"<<field<<','<<op<<','<<i<<','<<d.id;
            for (long x:{long(d.slot),long(d.side),long(d.age),long(d.size),long(d.partner),
                         time,long(population),v.first_action,v.lifetime,v.parent_events,
                         v.direct_pass,v.transfers,v.births})
                std::cout<<','<<x;
            for (long x:v.shapes) std::cout<<','<<x;
            for (long x:{v.lost,v.peak,v.copy_ticks,v.early_copy_ticks}) std::cout<<','<<x;
            for (long x:v.counts) std::cout<<','<<x;
            int end[5]{};
            for (int j=0;j<kCapacity;++j) if (z.w.alive(j) && (tag[j][0]==i || tag[j][1]==i)) {
                const auto x=functional::polynomial(z.genes[j]);
                int shape=0;
                while (shape<4 && x!=expression[shape]) ++shape;
                ++end[shape];
            }
            for (int x:end) std::cout<<','<<x;
            std::cout<<'\n';
        }
    }
};

void challenge(const Arena& source,const Spare& parent,const Habitat& env,
               const std::string& base,int op,int focal) {
    auto z=std::make_unique<Arena>(source);
    auto w=std::make_unique<Follow>(parent,op,focal);
    w->start(*z);
    const auto path=base+"."+std::to_string(env.seed)+"."+std::to_string(op)+"."+std::to_string(focal);
    snapshot(*z,path+".entry");
    const auto mutation=z->w.header()[kMutationCount];
    const auto initial_births=z->w.header()[kBirthCount];
    try {
        const auto c=play(*z,env,functional::horizon,functional::risk,false,Test{},*w);
        assert(c.ticks==functional::horizon);
        if (!op) {
            std::cout<<"intact,"<<env.seed<<','<<c.active<<','<<c.ticks<<','<<c.decisions
                     <<','<<c.births<<','<<w->q.paid<<','<<c.altered<<'\n';
        }
    } catch (const Lost&) {
        assert(op && w->fate[focal].lost==w->time);
    }
    assert(z->w.header()[kMutationCount]==mutation &&
           !z->tally.point_changes && !z->tally.up_attempts && !z->tally.down_attempts &&
           z->w.header()[kBirthCount]-initial_births==std::uint64_t(w->audited_births));
    w->emit(env.seed,*z);
    std::cout.flush();
    snapshot(*z,path);
}
} // namespace individual
