// CPU only. Use the template adapter from origin_link/run.py.
// No scoring hook, pedigree annotations do not enter the controller.
#include "../../opening/long.cpp"

namespace {
struct Mark { int index,old,value,group; };
struct CopyTrace {
    std::vector<Mark> present;
    int original{};
    unsigned origin{};
    int transmissions{};
    int mask() const {
        int mask=0;
        for (auto v:present) mask|=v.group;
        return mask;
    }
};
struct Change { unsigned uid; int side,index,old,value,group; };

bool oriented_pair(const growth::Pair& p) {
    if (p.size()<3) return false;
    int impulse[3][3]{};
    for (int i=0;i<3;++i) {
        impulse[i][0]=sgn(p.get(input(i)));
        for (int j=0;j<i;++j)
            for (int t=1;t<=i;++t)
                impulse[i][t]+=p.edge(i,j,false)*impulse[j][t-1];
    }
    const int goal[3][3]={{},{1,-1,0},{0,-1,1}};
    for (int i:{1,2}) {
        int sign=sgn(p.get(motor(i,0))-p.get(motor(i,5)));
        for (int t=0;t<3;++t) if (impulse[i][t]*sign!=goal[i][t]) return false;
    }
    return true;
}

struct Follow : LongWatch {
    CopyTrace track[kCapacity][2]{};
    long newborns{},passed{},lost{},restored{};
    explicit Follow(const LongWatch& w):LongWatch(w) {}

    static void refresh(Arena& z,int j) {
        auto& net=z.net[j];
        net.express(z.genes[j],false);
        z.record[j].replay(net,limit,net.h.data(),128);
    }

    void inject(Arena& z,const std::vector<Change>& changes) {
        std::bitset<kCapacity> touched;
        for (auto c:changes) {
            int j=z.by_id.at(c.uid);
            assert(z.w.alive(j) && z.w.ids()[j]==c.uid);
            assert((c.side==0 || c.side==1) && c.value>=-3 && c.value<=3 && c.old!=c.value);
            auto& allele=z.genes[j].copy[c.side].bases.at(c.index);
            assert(allele==c.old);
            allele=Allele(c.value);
            auto& r=track[j][c.side];
            r.present.push_back({c.index,c.old,c.value,c.group});
            ++r.original;
            r.origin=2*c.uid+c.side;
            touched.set(j);
        }
        for (int j=0;j<kCapacity;++j) if (touched[j]) refresh(z,j);
    }

    void revert(Arena& z,int mask) {
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            bool changed=false;
            for (int s:{0,1}) {
                auto& marks=track[j][s].present;
                std::erase_if(marks,[&](Mark v) {
                    if (!(mask&v.group)) return false;
                    auto& b=z.genes[j].copy[s].bases.at(v.index);
                    assert(b==v.value);
                    b=Allele(v.old);
                    ++restored;
                    changed=true;
                    return true;
                });
            }
            if (changed) refresh(z,j);
        }
    }

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        LongWatch::birth(z,j,e,key);
        ++newborns;
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        for (int side:{0,1}) {
            const auto pid=side ? e.parent_b_id : e.parent_a_id;
            const int parent=z.by_id.at(pid),source=(bits>>side)&1u;
            assert(j!=parent && z.w.ids()[parent]==pid);
            auto& line=track[j][side];
            line=track[parent][source];
            if (line.present.empty()) continue;
            ++line.transmissions;
            auto& old=z.genes[parent].copy[source].bases;
            auto& child=z.genes[j].copy[side].bases;
            std::erase_if(line.present,[&](Mark v) {
                assert(old.at(v.index)==v.value);
                // Losing a deleted row counts even when the edited value was zero.
                if (v.index>=int(child.size()) || child[v.index]!=v.value) {
                    ++lost;
                    return true;
                }
                ++passed;
                return false;
            });
        }
    }

    void census(Arena& z,unsigned field,const std::string& mode,int part) {
        int any=0,linked=0,complete=0,pattern=0,both=0,through=0,sites=0;
        std::vector<unsigned> sources;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            bool marked=false,pair=false,all=false;
            for (int s:{0,1}) {
                const auto& line=track[j][s];
                for (auto mark:line.present) {
                    assert(z.genes[j].copy[s].bases.at(mark.index)==mark.value);
                    ++sites;
                }
                marked|=!line.present.empty();
                if ((line.mask()&3)==3) {
                    pair=true;
                    if (part>0) assert(line.transmissions>0);
                    through=std::max(through,line.transmissions);
                    all|=int(line.present.size())==line.original;
                    sources.push_back(line.origin);
                }
            }
            const bool expressed=oriented_pair(z.genes[j]);
            any+=marked;
            linked+=pair;
            complete+=all;
            pattern+=expressed;
            both+=pair && expressed;
        }
        std::sort(sources.begin(),sources.end());
        int distinct=int(std::unique(sources.begin(),sources.end())-sources.begin());
        std::cerr<<field<<','<<mode<<','<<part<<','<<z.live()<<','<<any<<','<<linked<<','
                 <<complete<<','<<pattern<<','<<both<<','<<through<<','<<distinct<<','<<sites
                 <<','<<newborns<<','<<passed<<','<<lost<<','<<restored<<'\n';
        newborns=passed=lost=restored=0;
    }
};
}

int main(int argc,char** argv) {
    unsigned seed;
    int count;
    if (argc!=3 || !(std::cin>>seed>>count)) return 2;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    gate::duration=2400;
    LongWatch source(argv[1],nullptr);
    source.pool=true;
    for (int i=1;i<=24;++i) window(seed,"pool128",*z,source,env,"source",i,nullptr);
    source.pool=false;
    assert(z->w.header()[kNextAbsoluteTick]==57600 && z->live());
    auto* out=std::fopen(argv[2],"wbx");
    if (!out) return 3;
    boundary(*z,out,out);
    if (std::fclose(out)) return 4;
    std::cout.flush();
    for (int t=0;t<count;++t) {
        unsigned key;
        std::string label;
        int n,restriction,undo;
        if (!(std::cin>>key>>label>>n>>restriction>>undo)) return 5;
        std::vector<Change> edits(n);
        for (auto& c:edits)
            if (!(std::cin>>c.uid>>c.side>>c.index>>c.old>>c.value>>c.group)) return 6;
        const Habitat field(key,interleaved,2,limit,60);
        auto copy=std::make_unique<Arena>(*z);
        auto w=std::make_unique<Follow>(source);
        w->inject(*copy,edits);
        assert(!std::memcmp(z->w.row,copy->w.row,kStateBytes));
        w->census(*copy,key,label,0);
        for (int i=1;i<=4;++i) {
            if (i==2 && undo) w->revert(*copy,undo);
            window(seed,"pool128",*copy,*w,field,restriction ? "third":"hard",i,nullptr);
            w->census(*copy,key,label,i);
        }
        std::cout.flush();
    }
    return std::cout ? 0 : 7;
}
