// Exhaust all (K + K*K)^K deterministic local policies. Each of four
// private registers consumes its own physical tape in chronological order.
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>

using Tape=std::array<std::array<int,20>,128>;
struct Step { int state, delta; };

int main() {
    Tape tape{};
    for(auto& row:tape) for(int& good:row)
        if(!(std::cin>>good) || good<0 || good>1) return 1;
    int extra;
    if(std::cin>>extra) return 2;
    for(int k=1;k<=5;++k) {
        const int base=k+k*k;
        int n=1;
        for(int i=0;i<k;++i) n*=base;
        int best=std::numeric_limits<int>::min(),winner=-1,ties=0;
        std::int64_t sum=0;
        for(int code=0;code<n;++code) {
            Step table[5][2]{};
            int cursor=code;
            for(int state=0;state<k;++state) {
                int d=cursor%base;
                cursor/=base;
                if(d<k) table[state][0]=table[state][1]={d,-1};
                else {
                    table[state][0]={(d-k)/k,-8};
                    table[state][1]={(d-k)%k,4};
                }
            }
            int net=0;
            for(int group=0;group<128;group+=8) {
                int states[8]{};
                for(int visit=0;visit<20;++visit) for(int j=0;j<8;++j) {
                    auto step=table[states[j]][tape[group+j][visit]];
                    states[j]=step.state;
                    net+=step.delta;
                }
            }
            sum+=net;
            if(net>best) { winner=code; best=net; ties=0; }
            ties+=net==best;
        }
        std::cout<<k<<' '<<n<<' '<<best<<' '<<winner<<' '<<ties<<' '<<sum<<std::endl;
    }
}
