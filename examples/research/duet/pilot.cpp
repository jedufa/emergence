#include "model.hpp"

int main() {
    using namespace duet;
    unsigned seed;
    int a, b, lag, gain, mu, design, clearance;
    while (std::cin >> seed >> a >> b >> lag >> gain >> mu >> design >> clearance) {
        auto s = std::make_unique<State>(seed,Env{lag,a,b,gain});
        auto run = [&](State& x, Trial q, const char* label) {
            x.reset();
            x.advance(q);
            std::cout << seed << ',' << n << ',' << a << ',' << b << ',' << lag << ','
                      << gain << ',' << mu << ',' << design << ',' << clearance;
            x.emit(label);
            std::cout << '\n';
        };
        if (design >= 4) {
            // Gate each hazard probabilistically. Both signs remain visible throughout.
            bool paired = design == 4;
            int base = design == 6 ? 320 : 256;
            run(*s,{3600,paired?128:base,paired?128:0,mu,1},"warm");
            run(*s,{2400,paired?288:640,paired?288:0,mu,1},"first");
            run(*s,{3000,paired?448:576,paired?448:288,mu,clearance},"add");
            run(*s,{3000,704,576,mu,clearance},"rise");
            run(*s,{2400,1024,1024,mu,clearance},"hard");
        } else {
        bool together = design == 1;
        run(*s,{3600,256,together ? 256 : 0,mu,1},"warm");
        run(*s,{1800,together ? 512 : 1024,together ? 512 : 0,mu,1},"first");
        int tilt = design == 2 ? 512 : design == 3 ? 768 : 1024;
        run(*s,{2400,tilt,384,mu,clearance},"add");
        run(*s,{2400,design==2 ? 768 : 1024,768,mu,clearance},"rise");
        run(*s,{1800,1024,1024,mu,clearance},"hard");
        }
        if (design >= 4) {
            auto net = transplant(*s,seed+10000000);
            run(*net,{1500,1024,1024,0,1,false,false,false,true},"circuit");
        }
        auto fresh = transplant(*s,seed+10000000,design>=4?entire:circuit);
        for (int i = 0; i < 3; ++i) {
            auto g = std::make_unique<State>(*fresh);
            run(*g,{1500,1024,1024,0,1,i==1,i==2,false,true},i==0?"intact":i==1?"noise_a":"noise_b");
        }
    }
    return std::cout.flush() ? 0 : 1;
}
