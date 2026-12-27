// One evolved population, paired site-risk futures, alternative history lengths.
// This is conditional on a selected donor. No new evolutionary origins.
#include "../launch/start.hpp"
using namespace launch;
using std::string;

namespace {
void measure(Arena& w,unsigned weather,const string& name,int k,int i,Test test) {
    const auto start=w.w.header()[kNextAbsoluteTick];
    const auto q=run(w,Habitat(weather,energy,1,1023,60),3600,384,true,test);
    assert(start+q.ticks==w.w.header()[kNextAbsoluteTick]);
    assert(!q.active || start+q.ticks==unsigned(57600+3600*i));
    std::cout << weather << ',' << name << ',' << k << ',' << i << ',' << start;
    q.emit();
}
}

int main() {
    unsigned seed;
    if (!(std::cin>>seed)) return 2;
    auto z=create(seed,random_weights,false,false);
    Test intact;
    intact.inspect=true;
    for (int i=1;i<=24;++i) {
        const auto start=z->w.header()[kNextAbsoluteTick];
        const auto q=run(*z,Habitat(seed,energy,1,1023,60),2400,144,true,intact);
        std::cout << seed << ",source,6," << i << ',' << start;
        q.emit();
    }
    unsigned weather;
    while (std::cin>>weather) {
        for (int k=1;k<=6;++k) {
            for (int pad:{1,0}) {
                if (!pad && k!=2 && k!=3) continue;
                auto host=std::make_unique<Arena>(*z);
                Test test;
                test.keep=k;
                test.pad=bool(pad);
                if (k==6) test=intact;
                for (int i=1;i<=4;++i)
                    measure(*host,weather,pad ? "repeat" : "zero",k,i,test);
            }
        }
        std::cout.flush();
    }
}
