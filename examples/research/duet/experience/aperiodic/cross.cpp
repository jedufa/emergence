// Carry two exposure histories into each of two identical exogenous futures.
#include "garden.hpp"
#include "matched.hpp"

namespace {
void episode(unsigned seed,const string& initial,const string& future,std::ostream* assay) {
    Birth trace(false);
    Irregular habitat(seed,initial=="one" ? Timing::one : Timing::two);
    auto z=founders(seed,trace);
    Test t;
    t.inspect=true;
    auto measure=[&](Arena& w,Birth& a,Irregular& env,const string& name,int part) {
        std::cout << seed << ',' << initial << ',' << name << ',' << part;
        record(w,a,env,name=="source",part,t,matched);
    };
    for (int i=1;i<=24;++i) measure(*z,trace,habitat,"source",i);
    if (assay) garden(*z,seed,initial,*assay);
    auto challenge=[&](Arena& w,Birth& a,const string& name) {
        Irregular env(seed,name=="one" ? Timing::one : Timing::two,true);
        for (int i=1;i<=4;++i) measure(w,a,env,name,i);
    };
    if (future=="both") {
        auto other=std::make_unique<Arena>(*z);
        auto h=trace;
        challenge(*other,h,"one");
    }
    challenge(*z,trace,future=="one" ? "one" : "two");
}
}

int main(int argc,char** argv) {
    unsigned seed;
    string initial,future;
    if (!(std::cin>>seed>>initial>>future) || (initial!="one" && initial!="two") ||
        (future!="one" && future!="two" && future!="both")) return 2;
    if (argc==2) {
        std::ofstream out(argv[1]);
        if (!out) return 2;
        episode(seed,initial,future,&out);
        if (!out.flush()) return 1;
    } else if (argc==1) episode(seed,initial,future,nullptr);
    else return 2;
    return std::cout.flush() ? 0 : 1;
}
