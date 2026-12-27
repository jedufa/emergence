// Integrated test of connection use by the 57,600 population and its offspring.
// Only the disposable build has a generic opening window (see run.py).
#include "../opening/long.cpp"

namespace {
constexpr unsigned selected=4130827752u;
struct Chain {
    int a{},b{},c{},n{};
    bool member(int j,int i) const {
        return (a==j && b==i) || (b==j && c==i);
    }
};
Chain choose(const Arena& z) {
    Chain best;
    for (int i=0;i<6;++i) for (int j=i+1;j<6;++j) for (int k=j+1;k<6;++k) {
        int n=0;
        for (int s=0;s<kCapacity;++s) if (z.w.alive(s)) {
            const auto& net=z.net[s];
            if (k>=net.size()) continue;
            auto edge=[&](int from,int to) {
                for (int r=net.units[to].begin;r<net.units[to].end;++r)
                    if (net.edges[r].from==from) return true;
                return false;
            };
            const auto& motor=net.units[k].out;
            n+=net.units[i].sense && edge(i,j) && edge(j,k) && motor[0]!=motor[5];
        }
        std::cerr<<i<<','<<j<<','<<k<<','<<n<<'\n';
        if (n>best.n) best={i,j,k,n};
    }
    assert(best.n>0);
    return best;
}

struct Intervention : LongWatch {
    Chain chosen{};
    std::string mode;
    int a{},b{},keep{2},affected{},removed{};
    Intervention(const LongWatch& w,Chain c,const std::string& m,int x,int y)
        : LongWatch(w),chosen(c),mode(m),a(x),b(y) {
        if (mode=="three") keep=3;
    }
    bool remove(int j,int i) const {
        if (mode=="cut") return a==j && b==i;
        if (mode=="pair") return !chosen.member(j,i);
        return mode=="none";
    }
    void apply(Arena& z,int s,bool newborn) {
        if (mode=="intact" || mode=="two" || mode=="three") return;
        auto& net=z.net[s];
        const auto old=net.h;
        int n=0;
        for (int i=0;i<net.size();++i) {
            auto& u=net.units[i];
            const int start=u.begin,stop=u.end;
            u.begin=n;
            for (int k=start;k<stop;++k) {
                const auto edge=net.edges[k];
                if (!remove(edge.from,i)) net.edges[n++]=edge;
            }
            u.end=n;
        }
        if (n<int(net.edges.size())) {
            ++affected;
            removed+=int(net.edges.size())-n;
        }
        net.edges.resize(n);
        z.record[s].replay(net,limit,net.h.data(),128);
        if (newborn || mode=="sham") assert(old==net.h);
        for (int i=0;i<net.size();++i) for (int j=0;j<i;++j) {
            int value=0;
            for (int k=net.units[i].begin;k<net.units[i].end;++k)
                if (net.edges[k].from==j) value=net.edges[k].weight;
            assert(value==(remove(j,i) ? 0 : z.genes[s].edge(i,j,false)));
        }
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        apply(z,j,true);
        LongWatch::birth(z,j,e,key);
    }
};

void future(const Arena& source,const LongWatch& w,Chain chosen,unsigned field_seed,
            const std::string& mode,int x=-1,int y=-1) {
    auto z=std::make_unique<Arena>(source);
    Intervention b(w,chosen,mode,x,y);
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) b.apply(*z,j,false);
    const int changed=b.affected,removed=b.removed;
    const Habitat env(field_seed,interleaved,2,limit,60);
    for (int part=1;part<=4;++part) {
        std::cout<<field_seed<<','<<mode<<','<<x<<','<<y<<','<<changed<<','<<removed<<',';
        window(selected,"pool128",*z,b,env,mode=="two" || mode=="three" ? "short":"hard",part,nullptr);
    }
    std::cout.flush();
}
}

int main(int argc,char** argv) {
    int offset,stop;
    if (argc!=2 || !(std::cin>>offset>>stop) || offset<0 || offset>=stop || stop>25) return 2;
    auto z=create(selected,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,selected,true);
    const Habitat env(selected,interleaved,2,limit,60);
    gate::duration=2400;
    LongWatch source(argv[1],nullptr);
    source.pool=true;
    for (int part=1;part<=24;++part) {
        std::cout<<selected<<",source,-1,-1,0,0,";
        window(selected,"pool128",*z,source,env,"source",part,nullptr);
    }
    source.pool=false;
    const auto chosen=choose(*z);
    for (int index=offset;index<stop;++index) {
        const unsigned field_seed=index ? 4230000001u+11939u*unsigned(index-1) : selected;
        future(*z,source,chosen,field_seed,"intact");
        future(*z,source,chosen,field_seed,"cut",chosen.a,chosen.b);
        future(*z,source,chosen,field_seed,"cut",chosen.b,chosen.c);
        for (auto op:{"pair","none","two","three"}) future(*z,source,chosen,field_seed,op);
        if (index==0) {
            future(*z,source,chosen,field_seed,"sham");
            for (int a=0;a<6;++a) for (int b=a+1;b<6;++b)
                if (!chosen.member(a,b)) future(*z,source,chosen,field_seed,"cut",a,b);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
