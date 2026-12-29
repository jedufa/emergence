// Inject the two source expressions, testing every reachable address and destination value.
#include <array>
#include <cassert>
#include <iostream>
int main() {
    struct {int sign;} x;
    int count=0;
    for (int u=0;u<8;++u) for (int row:{0,1,3,7,6,4})
    for (int cue:{-1,0,1}) for (int sign:{-1,1}) for (int enabled:{0,1})
    for (int j=8;j<56;++j) for (int value=0;value<8;++value) {
        std::array<int,56> z{};
        z[u]=row; z[j]=value;
        x.sign=sign;
        int k=1+cue;
        auto a=[&](){
            /*NORMAL*/
            return std::array<int,3>{grab,net,dst};
        };
        auto b=[&](){
            /*SPLIT*/
            return std::array<int,3>{grab,net,dst};
        };
        assert(a()==b());
        ++count;
    }
    std::cout<<count<<'\n';
}
