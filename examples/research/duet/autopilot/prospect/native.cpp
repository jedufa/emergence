// CPU laboratory. Reuse the unmodified v0.1 world, action probes, and measurements.
// The outer loop accepts new founders, including early extinction. No saved start state.
#include "vote_body.hpp"
#include <array>
namespace prospect {
// Identify an oriented impulse by recursively following delayed input edges.
// Count an individual once per class and once in their union, irrespective of clipping.
using Taps=std::array<int,6>;
template<class N>
void walk(const N& net, int unit,int lag,int weight,Taps& values) {
    assert(lag>=0 && lag<6);
    auto& u=net.units[unit];
    values[lag]+=weight*u.sense;
    for(int k=u.begin;k<u.end;++k){
        auto e=net.edges[k];
        assert(e.from<unit && std::abs(e.weight)==1);
        walk(net,e.from,lag+1,weight*e.weight,values);
    }
}
void census(const Arena& z) {
    int n=0,prior=0,curve=0,gap=0,total=0,rise=0,fall=0,both=0;
    int prior_only=0, gap_only=0, mixed=0;
    for(int j=0;j<kCapacity;++j) if(z.w.alive(j)){
        auto& net=z.net[j];
        int p=0,c=0,g=0,r=0,f=0;
        for(int i=0;i<net.size();++i){
            auto& out=net.units[i].out;
            Taps t{};
            walk(net,i,0,sgn(out[0]-out[5]),t);
            p|=t==Taps{0,-1,1};
            c|=t==Taps{1,-2,1};
            g|=t==Taps{-1,0,1};
            r|=t==Taps{1,-1,0};
            f|=t==Taps{-1,1,0};
        }
        ++n; prior+=p; curve+=c; gap+=g;
        total+=bool(p||c||g); rise+=g&&r; fall+=g&&f; both+=g&&r&&f;
        prior_only+=p&&!g&&!c; gap_only+=g&&!p&&!c; mixed+=p+c+g>1;
    }
    std::cout<<"CENSUS";
    for(auto v:{n,prior,curve,gap,total,rise,fall,both,prior_only,gap_only,mixed})
        std::cout<<','<<v;
    std::cout<<'\n';
}
}
int main(int argc,char** argv){
    unsigned seed;
    if(argc!=3 || !(std::cin>>seed)) return 2;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    gate::duration=2400;
    LongWatch source(argv[1],nullptr);
    source.pool=true;
    for(int part=1;part<=24;++part){
        std::cout<<seed<<",-1,0,0,0,0,";
        window(seed,"pool128",*z,source,env,"source",part,nullptr);
    }
    source.pool=false;
    prospect::census(*z);
    if(!z->live()){
        std::cout<<"EXTINCT"<<std::endl;
        return 0;
    }
    assert(z->w.header()[kNextAbsoluteTick]==57600u);
    auto* out=std::fopen(argv[2],"wbx");
    if(!out) return 3;
    boundary(*z,out,out);
    if(std::fclose(out)) return 4;
    std::cout<<"READY"<<std::endl;
    unsigned f;
    int request;
    while(std::cin>>f>>request){
        if(request<0||request>8) return 7;
        restrict_third=(request==8);
        const Habitat field(f,interleaved,2,limit,60);
        const int mode=request==6||request==7 ? request-2:request;
        auto copy=std::make_unique<Arena>(*z);
        Vote w(source,mode);
        w.expire=(request==6||request==7);
        int carriers=0,with_rise=0,with_fall=0,together=0;
        for(int j=0;j<kCapacity;++j) if(copy->w.alive(j)){
            int flags=w.classify(*copy,j);
            if(flags&gap){
                ++carriers;
                with_rise+=bool(flags&rise);
                with_fall+=bool(flags&fall);
                together+=w.joint[j];
            }
        }
        for(int part=1;part<=4;++part){
            w.exposed=w.targets=w.residual=0;
            std::cout<<f<<','<<request<<','<<carriers<<','<<with_rise<<','<<with_fall<<','<<together<<',';
            window(seed,"pool128",*copy,w,field,mode==intact_vote?"hard":"third",part,nullptr);
        }
        std::cout.flush();
    }
    return std::cout.flush()?0:1;
}
