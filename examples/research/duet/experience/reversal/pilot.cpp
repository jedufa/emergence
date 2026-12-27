#include "weather.hpp"

int main() {
    unsigned seed;
    int k,steps,epochs,cut;
    std::string pattern;
    if (!(std::cin>>seed>>k>>steps>>epochs>>cut>>pattern) || k<1 || k>16 || steps<=0 ||
        steps%32 || epochs<=0 || cut<0 || cut>1 || pattern.empty() || pattern.find_first_not_of("AB")!=std::string::npos) return 2;
    auto z=std::make_unique<State>(seed,Env{1,1,1,96});
    at_thirty(*z,true);
    Run r(ranked);
    for (int i=0;i<epochs;++i) {
        char c=pattern[i%pattern.size()];
        r.play(*z,Season{seed,c=='A'},steps,k,8,60,cut ? disconnect : normal,true);
        std::cout << seed << ',' << k << ',' << steps << ',' << cut << ',' << pattern
                  << ',' << i+1 << ',' << c;
        r.q.emit(*z,true);
    }
}
