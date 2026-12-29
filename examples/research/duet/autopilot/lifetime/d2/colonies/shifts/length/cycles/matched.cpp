#include <cassert>
#include <iostream>
#include <string>
#include <vector>
struct Offer {int cue,good,first;};
using Tape=std::vector<Offer>;
struct Stats {
    int correct=0,net=0,survived=0,seen=0,initial=0,acted=0;
};
Stats run(const std::vector<Tape>& schedule,const std::string& code,int mask,bool hold) {
    Stats out;
    for (auto& tape:schedule) {
        int state=0,energy=64,returns=0;
        bool blank=false;
        for (auto event:tape) {
            int k=event.cue+1;
            int take=((code[state]-'0')>>k)&1;
            int net=take?(event.good?6:-10):-1;
            energy+=net;
            out.net+=net;
            if(event.first) {
                ++out.seen;
                out.correct+=take==event.good;
                if(!returns++) {
                    out.initial+=take==event.good;
                    ++out.acted;
                }
            }
            if (energy<=0) break;
            if (!(hold && blank && !event.cue))
                state=(code[8+state*6+2*k+(net>0)]-'0')&mask;
            blank=!event.cue;
        }
        out.survived+=energy>0;
    }
    return out;
}
int main() {
    std::vector<std::vector<Tape>> schedules(6,std::vector<Tape>(64));
    for(auto& set:schedules) for(auto& tape:set) {
        int n;
        if (!(std::cin>>n)) return 1;
        tape.resize(n);
        for (auto& e:tape) if (!(std::cin>>e.cue>>e.good>>e.first)) return 1;
    }
    std::string code;
    int mask;
    while (std::cin>>mask>>code) {
        assert((mask==3||mask==7) && code.size()==56);
        for(int p=0;p<8;p++) {
            auto result=run(schedules[p<6?p:3],code,p==7?(mask^4):mask,p==6);
            std::cout<<result.correct<<' '<<result.net<<' '<<result.survived<<' '
                     <<result.seen<<' '<<result.initial<<' '<<result.acted<<'\n';
        }
    }
    return std::cout.flush() && std::cin.eof()?0:2;
}
