// Skip a charged string of rests algebraically. Update only at a paid sample.
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>

struct Best {
    int code=-1, net=std::numeric_limits<int>::min(), ties=0, size=0;
    std::int64_t sum=0;
    void add(int i,int energy) {
        ++size;
        sum+=energy;
        if(energy>net) { code=i; net=energy; ties=0; }
        ties+=energy==net;
    }
};

int main() {
    constexpr int wait[12]={0,1,2,3,4,5,6,7,8,12,16,96};
    int input[96][96]{};
    for(auto& row:input) for(int& x:row)
        if(!(std::cin>>x) || x<0 || x>1) return 1;
    int extra;
    if(std::cin>>extra) return 2;
    std::array<Best,3> results{};
    for(int rule=0;rule<24*24*24*24;++rule) {
        int pause[4], after[4], q=rule;
        for(int i=0;i<4;++i) {
            pause[i]=1+wait[q%12];
            after[i]=(q/12)%2;
            q/=24;
        }
        bool last=after[0]==after[2] && after[1]==after[3];
        bool single=last && !after[0] && !after[1] && pause[0]==pause[2] && pause[1]==pause[3];
        for(int initial=0;initial<12;++initial) {
            int net=-96*96;
            for(const auto& row:input) {
                int bit=0;
                for(int t=wait[initial]; t<96;) {
                    int gain=row[t];
                    net+=gain?5:-7;
                    const int index=2*bit+gain;
                    bit=after[index];
                    t+=pause[index];
                }
            }
            const int code=12*rule+initial;
            results[0].add(code,net);
            if(last) results[1].add(code,net);
            if(single) results[2].add(code,net);
        }
    }
    for(const auto& item:results)
        std::cout<<item.code<<' '<<item.net<<' '<<item.ties<<' '<<item.size<<' '<<item.sum<<'\n';
}
