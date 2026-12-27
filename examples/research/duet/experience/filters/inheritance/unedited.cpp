// No introduced change. The inherited world is regenerated in each worker.
#include "exception.cpp"

int main(int argc,char** argv) {
    unsigned seed;
    if (argc!=4 || !(std::cin>>seed)) return 2;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    gate::duration=2400;
    LongWatch source(argv[1],nullptr);
    source.pool=true;
    for (int i=1;i<=24;++i) window(seed,"pool128",*z,source,env,"source",i,nullptr);
    source.pool=false;
    snapshot(*z,argv[2]);
    unsigned key;
    while (std::cin>>key) {
        const Habitat field(key,interleaved,2,limit,60);
        for (int m=0;m<4;++m) {
            auto copy=std::make_unique<Arena>(*z);
            auto w=std::make_unique<Recovery>(source);
            w->freeze=m>=2;
            for (int j=1;j<=4;++j)
                window(seed,"pool128",*copy,*w,field,(m&1) ? "third":"hard",j,nullptr);
            if (copy->live()) snapshot(*copy,std::string(argv[3])+"/"+std::to_string(key)+"."+std::to_string(m));
        }
        std::cout.flush();
    }
    return std::cout ? 0 : 1;
}
