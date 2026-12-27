// Unit fixtures only. Neither circuit nor any value here enters a simulated world.
#include "../../../growth/field.hpp"

int main() {
    // Make each of the six ages individually visible. Alternate signs so
    // replacements can be detected even after the motor sign function.
    growth::Pair pair;
    pair.reset(6);
    auto& dna=pair.copy[0].bases;
    dna[growth::input(0)]=1;
    for (int i=0;i<6;++i) {
        if (i) dna[growth::link(i,i-1)]=1;
        dna[growth::motor(i,i)]=1;
    }
    growth::Circuit net;
    net.express(pair,false);
    growth::Trace trace;
    for (int t=1;t<=260;++t) {
        const auto value=[](int step) { return step*(step%2 ? 11 : -11); };
        const int x=value(t);
        trace.push(x);
        net.step(x,growth::limit);
        const auto saved=net.h;
        for (int mode:{0,2,3,4}) {
            int state[6], scores[7];
            const int replacement=mode>=3 && t>=mode ? trace.back(mode-1) : 0;
            trace.replay(net,growth::limit,state,mode==2 ? 2 : 128,
                         mode>=3 ? mode : 0,replacement,mode==2);
            net.scores(state,1,scores);
            for (int age=1;age<=6;++age) {
                int source=age;
                if (mode==2) source=std::min(age,2);
                if (mode>=3 && age==mode) --source;
                const int raw=t<age ? 0 : value(t+1-source);
                assert(state[age-1]==std::clamp(raw,-growth::limit,growth::limit));
                assert(scores[age-1]==(raw>0)-(raw<0));
                if (!mode) assert(state[age-1]==saved[age-1]);
            }
            assert(scores[6]==0 && net.h==saved && trace.back(1)==x && trace.age==t);
        }
    }

    // Ordinary positive balances. A fourth-minus-third circuit must go
    // silent on fourth replaced, while third replaced can reverse it.
    pair.reset(4);
    auto& alleles=pair.copy[0].bases;
    alleles[growth::input(0)]=1;
    for (int i=1;i<4;++i) alleles[growth::link(i,i-1)]=1;
    alleles[growth::link(3,1)]=-1;
    alleles[growth::motor(3,5)]=1;
    net.express(pair,false);
    growth::Trace balances;
    for (int x:{50,20,80,30}) {
        balances.push(x);
        net.step(x,growth::limit);
    }
    for (int age:{0,3,4}) {
        int state[4],scores[7];
        balances.replay(net,growth::limit,state,128,age,age ? balances.back(age-1) : 0);
        net.scores(state,1,scores);
        assert(state[3]==(age==3 ? -30 : age==4 ? 0 : 30));
        assert(scores[5]==(age==3 ? -1 : age==4 ? 0 : 1));
        assert(net.h[3]==30 && balances.back(4)==50);
    }
    std::cout<<"Age substitutions matched direct expectations, including clipping and ring wrap.\n";
}
