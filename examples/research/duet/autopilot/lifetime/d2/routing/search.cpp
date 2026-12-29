// Canonical local specifications for a table with partial feedback.
// Outcome is used only in the ledger and to derive the net-gain bit.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

struct Policy {
    int a=0, t=0;
    int multiplicity=1;
    explicit Policy(int value) {
        for(int i=0;i<8;++i) {
            const int d=value%6;
            value/=6;
            if(d<2) multiplicity*=2;
            else a|=1<<i;
            t|=(d<2?d:d-2)<<(2*i);
        }
    }
};

struct Step { int state, delta; };
using Table = std::array<std::array<Step,8>,4>;
using Input = std::array<std::array<int,80>,32>;

Table compile(int route,const Policy& p) {
    Table table{};
    for(int bits=0;bits<4;++bits) for(int x=0;x<8;++x) {
        const int symbol=x>>1, slot=(route>>symbol)&1;
        const int i=4*((bits>>slot)&1)+symbol;
        const bool eat=(p.a>>i)&1;
        const int delta=eat?((x&1)?4:-8):-1;
        const int after=(p.t>>(2*i+(delta>0)))&1;
        table[bits][x]={(bits&~(1<<slot)) | (after<<slot),delta};
    }
    return table;
}

int returns(const Table& table,const Input& input) {
    // Interleave four independent histories to avoid one long dependency.
    int total=0;
    for(int n=0;n<32;n+=4) {
        int state[4]{};
        for(int k=0;k<80;++k) for(int r=0;r<4;++r) {
            auto step=table[state[r]][input[n+r][k]];
            state[r]=step.state;
            total+=step.delta;
        }
    }
    return total;
}

int main(int argc,char** argv) {
    if(argc!=3) return 1;
    int first=std::stoi(argv[1]),last=std::stoi(argv[2]);
    if(first<0 || last>8 || first>=last) return 2;
    Input input{};
    for(auto& row:input) for(auto& x:row)
        if(!(std::cin>>x) || x<0 || x>7) return 3;
    int extra;
    if(std::cin>>extra) return 4;
    for(int route=first;route<last;++route) {
        int best=std::numeric_limits<int>::min(), local=0, raw=0, a=0,t=0,count=0;
        std::int64_t sum=0;
        for(int code=0;code<1679616;++code) {
            const Policy p(code);
            const int net=returns(compile(route,p),input);
            sum+=net;
            count+=p.multiplicity;
            if(net>best) {
                best=net;
                local=raw=0;
            }
            if(net==best) {
                if(!local || std::tie(p.a,p.t)<std::tie(a,t)) { a=p.a; t=p.t; }
                ++local;
                raw+=p.multiplicity;
            }
        }
        if(count!=16777216) return 5;
        std::cout<<route<<' '<<best<<' '<<a<<' '<<t<<' '<<local<<' '<<raw<<' '<<sum<<std::endl;
    }
}
