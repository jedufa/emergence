// A ledger for table search. The only table input after choosing is net gain.
#include <array>
#include <iostream>
#include <string>
#include <vector>

int main() {
    std::vector<std::string> series;
    std::string line;
    while(std::getline(std::cin,line)) {
        if(line.empty() || line.find_first_not_of("01245")!=std::string::npos) return 1;
        series.push_back(line);
    }
    if(series.size()!=32) return 2;
    struct Step { int next, delta; };
    for(int a=0;a<64;++a) {
        for(int t=0;t<4096;++t) {
            std::array<std::array<Step,6>,2> rules{};
            for(int state:{0,1}) for(int value=0;value<6;++value) {
                int i=3*state+value/2;
                int take=(a>>i)&1;
                int delta=-1-take+(value%2?6:-6)*take;
                rules[state][value]={(t>>(2*i+(delta>0)))&1,delta};
            }
            int net=0;
            for(const auto& row:series) {
                int state=0;
                for(char x:row) {
                    const auto choice=rules[state][x-'0'];
                    state=choice.next;
                    net+=choice.delta;
                }
            }
            std::cout<<net<<'\n';
        }
    }
}
