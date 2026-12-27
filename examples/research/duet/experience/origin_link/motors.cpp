// Classify a unit by its signed impulse coefficients. Score with the real,
// clipped recurrence, never the coefficients used to classify it.
#include "../opening/long.cpp"

namespace {
struct Hybrid : LongWatch {
    int selected;
    unsigned char labels[kCapacity][6]{};
    explicit Hybrid(const LongWatch& w,int mask):LongWatch(w),selected(mask) {}

    int classify(const Arena& z,int j) {
        const auto& net=z.net[j];
        assert(net.size()<=6);
        int coeff[6][6]{},flags=0;
        for (int i=0;i<net.size();++i) {
            const auto& u=net.units[i];
            coeff[i][0]=u.sense;
            for (int k=u.begin;k<u.end;++k) {
                const auto link=net.edges[k];
                assert(link.from<i && std::abs(link.weight)==1);
                for (int lag=1;lag<6;++lag)
                    coeff[i][lag]+=link.weight*coeff[link.from][lag-1];
            }
            const int v=sgn(u.out[0]-u.out[5]);
            auto match=[&](int a,int b,int c){
                return v*coeff[i][0]==a && v*coeff[i][1]==b && v*coeff[i][2]==c &&
                       !coeff[i][3] && !coeff[i][4] && !coeff[i][5];
            };
            const int label=match(0,-1,1) ? 1 : match(1,-2,1) ? 2 : match(-1,0,1) ? 4 : 8;
            labels[j][i]=label;
            flags|=label;
        }
        return flags;
    }

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        LongWatch::birth(z,j,e,key);
        classify(z,j);
    }

    void combine(const Arena& z,int j,int* dest,ReadingCounts& stats) const {
        const auto& h=z.record[j];
        const auto& net=z.net[j];
        if (!selected || h.age<3 || net.size()<3) return;
        bool used=false;
        for (int i=0;i<net.size();++i) used|=(selected&labels[j][i])!=0;
        if (!used) return;
        int other[128],score[kActions];
        h.replay(net,limit,other,128,3,h.back(2));
        for (int i=0;i<net.size();++i)
            if (!(selected&labels[j][i])) other[i]=net.h[i];
        net.scores(other,z.env.gain,score);
        stats.altered+=!std::equal(score,score+kActions,dest);
        std::copy_n(score,kActions,dest);
    }
};
}

int main(int argc,char** argv) {
    unsigned seed;
    if (argc!=2 || !(std::cin>>seed)) return 2;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    gate::duration=2400;
    LongWatch source(argv[1],nullptr);
    source.pool=true;
    for (int part=1;part<=24;++part) {
        std::cout<<seed<<",-1,0,0,0,0,";
        window(seed,"pool128",*z,source,env,"source",part,nullptr);
    }
    source.pool=false;
    for (auto f:{seed,4280000031u,4280012060u}) for (int mask:{0,1,2,4,6,7,8,15}) {
        auto copy=std::make_unique<Arena>(*z);
        Hybrid w(source,mask);
        int counts[4]{};
        for (int j=0;j<kCapacity;++j) if (copy->w.alive(j)) {
            const int keys=w.classify(*copy,j);
            for (int k=0;k<4;++k) counts[k]+=bool(keys&(1<<k));
        }
        const Habitat field(f,interleaved,2,limit,60);
        for (int part=1;part<=4;++part) {
            std::cout<<f<<','<<mask<<',';
            for (int v:counts) std::cout<<v<<',';
            window(seed,"pool128",*copy,w,field,mask ? "third":"hard",part,nullptr);
        }
        std::cout.flush();
    }
    return 0;
}
