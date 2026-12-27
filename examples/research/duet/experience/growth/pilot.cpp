// Untuned exploration. Do not mix these keys with prospective cohorts.
#include "field.hpp"
using namespace growth;
int main() {
    unsigned seed;
    int model,delay,bound,risk,high,min,cut,structure,start,cap,add,sub,mu,stages;
    while (std::cin>>seed>>model>>delay>>bound>>risk>>high>>min>>cut>>structure
                   >>start>>cap>>add>>sub>>mu>>stages) {
        Rule rule{start,cap,add,sub,mu,bool(structure&1),bool(structure&2)};
        auto z=std::make_unique<Arena>(seed,rule,min,cut);
        Habitat h(seed,Field(model),delay,bound,min);
        auto log=[&](std::string s,ReadingCounts o) {
            std::cout << seed << ',' << model << ',' << delay << ',' << bound << ',' << risk
                      << ',' << high << ',' << min << ',' << cut << ',' << structure << ','
                      << start << ',' << cap << ',' << add << ',' << sub << ',' << mu << ','
                      << stages << ',' << s;
            o.emit();
        };
        for (int i=1;i<=stages;++i) {
            log(std::to_string(i),run(*z,h,2400,risk));
            if (i%6) continue;
            const int need=(model==1 ? delay : delay+1);
            for (int k=0;k<2;++k) {
                auto host=std::make_unique<Arena>(*z);
                Test test;
                if (!k && model==1) test.inspect=true;
                if (k) test.keep=need-1;
                log((k ? "cut" : "test")+std::to_string(i),run(*host,h,3600,high,true,test));
            }
        }
        std::cout.flush();
    }
    return 0;
}
