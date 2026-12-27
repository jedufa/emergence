#pragma once
#include "price.hpp"

namespace {
namespace upkeep {
template<class Account, class FieldType>
void record_window(unsigned seed,const std::string& name,Arena& w,Account& b,
                   const FieldType& env,const std::string& phase,int part) {
    b.q={};
    const auto start=w.w.header()[kNextAbsoluteTick];
    bool mild=phase=="source";
    Test test;
    if (phase=="short" || phase=="zero") {
        test.keep=2;
        test.pad=phase=="short";
    } else if (phase=="third") {
        test.replace=3;
        test.from=2;
    } else test.inspect=true;
    const auto c=play(w,env,mild ? 2400 : 3600,mild ? 144 : 384,true,test,b);
    for (int j=0;j<kCapacity;++j) if (w.w.alive(j)) {
        b.q.zero_width+=w.net[j].size()==0;
        b.q.at_cap+=w.net[j].size()==6;
    }
    assert(c.checks==b.q.audited && start+c.ticks==w.w.header()[kNextAbsoluteTick]);
    std::cout << seed << ',' << name << ',' << phase << ',' << part << ',' << start
              << ',' << b.first_unit << ',' << b.first_deep;
    b.q.emit();
    c.emit();
}
}
}
