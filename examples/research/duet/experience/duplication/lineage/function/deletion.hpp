// Challenge uses the unaltered score, sensor and inheritance paths.
// Only the forked genotype and its consistent hidden initialization differ.
namespace deletion {
constexpr int bits[]={1,2,4};
constexpr int sites[]={link(2,0),input(2),link(2,1)};
static_assert(sites[0]==31 && sites[1]==22 && sites[2]==33);
enum Operation { marked=8, selected_link, selected_sensor, selected_both,
                 marked_and_sensor, sham, operation_count };
enum Shape { other, second, earlier };
int shape(const Pair& g) {
    if (g.size()<3) return other;
    const auto p=functional::polynomial(g);
    if (p==functional::Polynomial{-1,2,-1}) return second;
    if (p==functional::Polynomial{0,1,-1}) return earlier;
    return other;
}
struct Census {
    long counts[3]{},polynomials[3]{};
    void collect(const Arena& z) {
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& g=z.genes[j];
            ++polynomials[shape(g)];
            for (int k=0;k<3;++k) for (const auto& strand:g.copy)
                counts[k]+=strand.read(sites[k])!=0;
        }
    }
    void emit() const {
        for (auto v:counts) std::cout<<','<<v;
        std::cout<<','<<polynomials[second]<<','<<polynomials[earlier];
    }
};

struct Edit : Spare {
    explicit Edit(const Spare& parent,int a):Spare(parent),op(a) {
        pool=false;
        frozen=true;
        q={};
    }
    const int op;
    long cleared[3]{},edited{},steps[7]{};
    void absent(const Pair& g) const {
        for (int k=0;k<3;++k) if (op<marked && (op&bits[k]))
            for (const auto& strand:g.copy) assert(!strand.read(sites[k]));
    }
    void edit(Arena& z) {
        long targets=0,all_marked=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            auto& g=z.genes[j];
            const Pair original=g;
            const auto d=family[j];
            Pair candidate=g;
            bool carries=false;
            for (int a:{0,1}) if (d.side[a][31]) {
                assert(g.copy[a].read(31)==-1);
                candidate.copy[a].bases[31]=0;
                ++all_marked;
                carries=true;
            }
            const bool target=carries && shape(g)==second &&
                functional::polynomial(candidate)==functional::Polynomial{-1,1,-1};
            if (target) {
                ++targets;
                int cost=0;
                for (int site:{22,31}) for (const auto& strand:g.copy) {
                    assert(strand.read(site)<=0);
                    cost+=abs(strand.read(site));
                }
                assert(cost>=2 && cost<=6);
                ++steps[cost];
            }
            bool modified=false;
            for (int a:{0,1}) for (int k=0;k<3;++k) {
                const int site=sites[k];
                auto& strand=g.copy[a];
                if (!strand.read(site)) continue;
                bool clear=op<marked && (op&bits[k]);
                if (op==marked || op==marked_and_sensor)
                    clear=site==31 && d.side[a][31];
                if (target && site==31 && (op==selected_link || op==selected_both)) clear=true;
                if (target && site==22 && (op==selected_sensor || op==selected_both ||
                                          op==marked_and_sensor)) clear=true;
                if (op==sham) clear=true;
                if (clear) {
                    strand.bases[site]=0;
                    family[j].side[a].reset(site);
                    modified=true;
                    ++cleared[k];
                }
            }
            if (modified) {
                ++edited;
                family[j].twin=-1;
                auto& net=z.net[j];
                const auto express=[&](){
                    net.express(g,false);
                    z.record[j].replay(net,limit,net.h.data(),128);
                };
                if (op==sham) {
                    const auto old=net.h;
                    express();
                    g=original;
                    family[j]=d;
                    express();
                    assert(net.h==old);
                } else express();
            }
            assert(original.size()==g.size());
            absent(g);
            if (target && (op==3 || op==selected_both || op==marked_and_sensor))
                assert(shape(g)==earlier);
        }
        assert(targets==137 && all_marked==308);
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Spare::birth(z,j,e,key);
        absent(z.genes[j]);
    }
};

void challenge(const Arena& source,const Spare& parent,const Habitat& env,
               const std::string& base,int op) {
    auto z=std::make_unique<Arena>(source);
    auto w=std::make_unique<Edit>(parent,op);
    w->edit(*z);
    Census start,end;
    start.collect(*z);
    const auto path=base+"."+std::to_string(env.seed)+"."+std::to_string(op);
    snapshot(*z,path+".entry");
    const auto mutation=z->w.header()[kMutationCount];
    const auto c=play(*z,env,functional::horizon,functional::risk,false,Test{},*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    end.collect(*z);
    std::cout<<"result,"<<env.seed<<','<<op;
    for (long x:{c.active,c.ticks,c.decisions,c.births,w->q.paid,c.altered,w->edited})
        std::cout<<','<<x;
    for (auto x:w->cleared) std::cout<<','<<x;
    for (int k=2;k<=6;++k) std::cout<<','<<w->steps[k];
    start.emit();
    end.emit();
    std::cout<<'\n';
    std::cout.flush();
    snapshot(*z,path);
}
} // namespace deletion
