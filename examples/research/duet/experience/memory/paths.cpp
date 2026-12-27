#include "cell.hpp"

int main() {
    using namespace memory;
    static_assert(n==2);
    Config net{1023,32,0,1,1,2,0,1,1};
    int flagged=0;
    for (int code=0;code<729;++code) {
        Genes g{};
        int r=code;
        for (int k:{0,1,rec,rec+1,rec+2,rec+3}) {
            g.copy[0][k]=r%3-1;
            r/=3;
        }
        const auto d=differences(net,g);
        for (int i=0;i<2;++i) {
            // Independent functional check on a basis of all four variables.
            auto value=[&](int a,int b,int x,int y) {
                Hidden h{a,b};
                return net.next(g,net.next(g,h,32+x),32+y)[i];
            };
            const int c=value(0,0,0,1);
            const bool exact=c && !value(1,0,0,0) && !value(0,1,0,0) && value(0,0,1,0)==-c;
            assert(exact==d[i]);
            flagged+=exact;
            if (exact) assert(value(-3,6,9,16)==7*c);
        }
    }
    assert(flagged>0 && flagged<729);
}
