#include "environment.hpp"
namespace {
void episode(unsigned seed,bool enabled,bool solo) {
    Birth trace(enabled);
    Irregular habitat(seed);
    auto z=founders(seed,trace);
    auto measure=[&](Arena& w,Birth& a,Irregular& env,const string& name,int part) {
        const bool source=name=="source";
        Test test;
        if (name=="short" || name=="zero") {
            test.keep=2;
            test.pad=name=="short";
        } else if (name=="third" || name=="fourth") {
            test.replace=name=="third" ? 3 : 4;
            test.from=test.replace-1;
        } else test.inspect=true;
        std::cout << seed << ',' << (enabled ? "clock" : "masked") << ',' << name << ',' << part;
        record(w,a,env,source,part,test);
    };
    for (int i=1;i<=24;++i) measure(*z,trace,habitat,"source",i);
    if (!solo) for (string phase:{"short","zero","third","fourth"}) {
        if (enabled && phase!="short") continue;
        auto other=std::make_unique<Arena>(*z);
        auto h=trace;
        auto env=habitat;
        for (int i=1;i<=4;++i) measure(*other,h,env,phase,i);
    }
    for (int i=1;i<=4;++i) measure(*z,trace,habitat,"hard",i);
}
}

int main() {
    unsigned seed;
    string name;
    int solo;
    if (!(std::cin>>seed>>name>>solo) || (solo!=0 && solo!=1) ||
        (name!="masked" && name!="clock")) return 2;
    episode(seed,name=="clock",solo);
    return std::cout.flush() ? 0 : 1;
}
