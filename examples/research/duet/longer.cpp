// Development screen. No changes to the three-unit controller or kernel.
#include "model.hpp"

int main() {
    using namespace duet;
    unsigned seed;
    int a, b, mu, design, gain;
    while (std::cin >> seed >> a >> b >> mu >> design >> gain) {
        auto s = std::make_unique<State>(seed,Env{3,a,b,gain});
        auto run = [&](State& x, Trial q, const char* label) {
            x.reset();
            x.advance(q);
            std::cout << seed << ',' << n << ',' << a << ',' << b << ',' << mu << ','
                      << design << ',' << gain;
            x.emit(label);
            std::cout << '\n';
        };
        bool simultaneous = design == 1;
        bool b_first = design == 2;
        bool long_first = design == 3;
        run(*s,{4800,b_first ? 0 : simultaneous ? 128 : 256,
                b_first ? 256 : simultaneous ? 128 : 0,mu,1},"warm");
        run(*s,{3600,b_first ? 0 : simultaneous ? 224 : 448,
                b_first ? 448 : simultaneous ? 224 : 0,mu,1},"first");
        run(*s,{5400,simultaneous ? 320 : b_first ? 224 : long_first ? 704 : 384,
                simultaneous ? 320 : b_first ? 384 : 224,mu,1},"add");
        run(*s,{5400,long_first ? 832 : 512,416,mu,1},"middle");
        run(*s,{3600,704,640,mu,1},"rise");
        run(*s,{2400,1024,1024,mu,1},"hard");
        auto fresh = transplant(*s,seed+10000000,entire);
        for (int i = 0; i < 3; ++i) {
            auto g = std::make_unique<State>(*fresh);
            run(*g,{1800,1024,1024,0,1,i==1,i==2,false,true},i==0?"intact":i==1?"noise_a":"noise_b");
        }
    }
    return std::cout.flush() ? 0 : 1;
}
