#include <sstream>
// Restore every surviving introduced site, then test inherited variation.
#include "lineage.cpp"

namespace {
struct Recovery : Follow {
    using Follow::Follow;
    bool freeze{};
};

void snapshot(const Arena& z,const std::string& path) {
    auto* out=std::fopen(path.c_str(),"wbx");
    if (!out) std::abort();
    std::ostringstream offsets;
    auto* old=std::cerr.rdbuf(offsets.rdbuf());
    boundary(z,out,out);
    std::cerr.rdbuf(old);
    if (std::fclose(out)) std::abort();
}
}

int main(int argc,char** argv) {
    unsigned seed;
    int n;
    if (argc!=4 || !(std::cin>>seed>>n)) return 2;
    std::vector<Change> edits(n);
    for (auto& c:edits)
        if (!(std::cin>>c.uid>>c.side>>c.index>>c.old>>c.value>>c.group)) return 3;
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
        std::string base=std::string(argv[3])+"/"+std::to_string(key);
        auto copy=std::make_unique<Arena>(*z);
        auto w=std::make_unique<Recovery>(source);
        w->inject(*copy,edits);
        window(seed,"pool128",*copy,*w,field,"hard",1,nullptr);
        snapshot(*copy,base+".before");
        w->revert(*copy,3);
        snapshot(*copy,base+".after");
        w->census(*copy,key,"clean",1);
        for (int i=-1;i<(key==4060030590u ? 12 : 0);++i) {
            unsigned next=i<0 ? key : 4218000013u+10289u*i;
            const Habitat food(next,interleaved,2,limit,60);
            for (int mode=0;mode<(i<0 ? 3 : 4);++mode) {
                auto branch=std::make_unique<Arena>(*copy);
                auto obs=std::make_unique<Recovery>(*w);
                obs->freeze=mode>=2;
                std::string label=std::to_string(next)+"."+std::to_string(mode);
                for (int j=2;j<=4;++j) {
                    window(seed,"pool128",*branch,*obs,food,(mode&1) ? "third":"hard",j,nullptr);
                    obs->census(*branch,key,label,j);
                    snapshot(*branch,base+"."+label+"."+std::to_string(j));
                }
            }
        }
        std::cout.flush();
    }
    return std::cout ? 0 : 4;
}
