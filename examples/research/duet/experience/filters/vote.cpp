// Build using the observer hook from origin_link/motors.py in a disposable tree.
#include "../opening/long.cpp"

namespace {
enum Mode { intact_vote=0, neutral_vote=1, reverse_vote=2 };
enum Label { gap=1, rise=2, fall=4 };

struct Vote : LongWatch {
    int mode;
    unsigned char labels[kCapacity][6]{};
    bool joint[kCapacity]{};
    mutable long exposed{}, targets{}, residual{};

    Vote(const LongWatch& w,int m): LongWatch(w),mode(m) {}

    int classify(const Arena& z,int j) {
        const auto& net=z.net[j];
        assert(net.size()<=6);
        int coeff[6][6]{},flags=0;
        for (int i=0;i<net.size();++i) {
            const auto& u=net.units[i];
            coeff[i][0]=u.sense;
            for (int k=u.begin;k<u.end;++k) {
                const auto edge=net.edges[k];
                assert(edge.from<i && std::abs(edge.weight)==1);
                for (int lag=1;lag<6;++lag)
                    coeff[i][lag]+=edge.weight*coeff[edge.from][lag-1];
            }
            const int v=sgn(u.out[0]-u.out[5]);
            auto match=[&](int a,int b,int c) {
                return v*coeff[i][0]==a && v*coeff[i][1]==b && v*coeff[i][2]==c &&
                       !coeff[i][3] && !coeff[i][4] && !coeff[i][5];
            };
            labels[j][i]=match(-1,0,1) ? gap : match(1,-1,0) ? rise : match(-1,1,0) ? fall : 0;
            flags|=labels[j][i];
        }
        joint[j]=(flags&gap) && (flags&(rise|fall));
        return flags;
    }

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        LongWatch::birth(z,j,e,key);
        classify(z,j);
    }

    void combine(const Arena& z,int j,int* dest,ReadingCounts& stats) const {
        const auto& h=z.record[j];
        if (!joint[j] || h.age<3) return;
        ++exposed;
        const auto& net=z.net[j];
        int values[6]{},delta[kActions]{},scores[kActions];
        if (mode==neutral_vote) h.replay(net,limit,values,128,1,h.back(2));
        for (int i=0;i<net.size();++i) {
            const int factual=net.h[i];
            if (labels[j][i]&(rise|fall)) {
                ++targets;
                if (mode==neutral_vote) residual+=values[i]!=0;
                else values[i]=mode==reverse_vote ? -factual : factual;
                for (int k=0;k<kActions;++k)
                    delta[k]+=(sgn(values[i])-sgn(factual))*z.env.gain*net.units[i].out[k];
            } else values[i]=factual;
        }
        net.scores(values,z.env.gain,scores);
        for (int k=0;k<kActions;++k) assert(dest[k]+delta[k]==scores[k]);
        const bool changed=!std::equal(scores,scores+kActions,dest);
        assert(mode!=intact_vote || !changed);
        stats.altered+=changed;
        std::copy_n(scores,kActions,dest);
    }
};
}

int main(int argc,char** argv) {
    unsigned seed;
    if (argc!=3 || !(std::cin>>seed)) return 2;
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
    assert(z->w.header()[kNextAbsoluteTick]==57600 && z->live());
    auto* out=std::fopen(argv[2],"wbx");
    if (!out) return 3;
    boundary(*z,out,out);
    if (std::fclose(out)) return 4;
    for (int i=-1;i<8;++i) {
        const unsigned f=i<0 ? seed : 4060000011u+10193u*unsigned(i);
        const Habitat field(f,interleaved,2,limit,60);
        for (auto mode:{intact_vote,neutral_vote,reverse_vote}) {
            auto copy=std::make_unique<Arena>(*z);
            Vote w(source,mode);
            int carriers=0,with_rise=0,with_fall=0,together=0;
            for (int j=0;j<kCapacity;++j) if (copy->w.alive(j)) {
                const int flags=w.classify(*copy,j);
                if (flags&gap) {
                    ++carriers;
                    with_rise+=bool(flags&rise);
                    with_fall+=bool(flags&fall);
                    together+=w.joint[j];
                }
            }
            for (int part=1;part<=4;++part) {
                w.exposed=w.targets=w.residual=0;
                std::cout<<f<<','<<mode<<','<<carriers<<','<<with_rise<<','<<with_fall<<','<<together<<',';
                window(seed,"pool128",*copy,w,field,mode==intact_vote ? "hard":"third",part,nullptr);
            }
        }
        std::cout.flush();
    }
    return std::cout.flush() ? 0 : 1;
}
