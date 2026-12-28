// Development only. Replay populated intervals of the first archived case.
// Serial gaps always start at a verified boundary. A shuffled cooperative
// block advances each tested K window, including the 16-bit clock crossing.
#define main archived_fixture_main
#include "../replay.cpp"
#undef main

int main() try {
    constexpr Case c{3957669562u,1,0,0,3957669562u,57600,14400};
    auto* row=states;
    auto& study=studies[0];
    alignas(64) static std::uint8_t expected[row_bytes];
    static Overlay reference;
    make_row(c,expected);
    reference.item=c;
    blockIdx.x=0;
    developing=true;
    int clock=0,number=0,checked=0;
    std::mt19937 rng(30101749);
    auto check=[&]() {
        auto compare=[&](const void* got,const void* want,std::size_t n,const char* label) {
            const auto* a=static_cast<const std::uint8_t*>(got);
            const auto* b=static_cast<const std::uint8_t*>(want);
            for (std::size_t i=0;i<n;++i) if (a[i]!=b[i])
                throw std::runtime_error(std::string(label)+" byte "+std::to_string(i)+
                    " at clock "+std::to_string(clock)+" got "+std::to_string(a[i])+
                    " expected "+std::to_string(b[i]));
        };
        compare(row,expected,row_bytes,"native");
        compare(&study,&reference,offsetof(Overlay,spoiled),"study");
        if (!field<std::uint64_t>(expected,kHeaderOffset)[kActiveCount])
            throw std::runtime_error("expected a populated world");
    };
    auto window=[&](int from,int end) {
        if (from<clock || end<=from) throw std::runtime_error("bad window");
        if (from>clock) {
            serial_steps(expected,&reference,sizeof(reference),from-clock,developing);
            clock=from;
            std::memcpy(row,expected,row_bytes);
            study=reference;
        }
        constexpr int lengths[]={63,64,1,47,31,64,17,53};
        while (clock<end) {
            steps=min(lengths[number++%8],end-clock);
            execute(launch,&rng);
            serial_steps(expected,&reference,sizeof(reference),steps,developing);
            clock+=steps;
            checked+=steps;
            check();
        }
    };
    window(2103,2616);
    window(12288,12801);
    window(57215,57600);
    execute(branch,&rng);
    for (int i=0;i<kThreads;++i) reference.digest[i]=duet::digest_lane(expected,reference,i);
    for (int i=0;i<kCapacity;++i) duet::branch(expected,reference,i);
    check();
    developing=false;
    window(57600,57729);
    window(65275,65799);
    window(71615,72000);
    if (clock!=72000 || checked!=2449) throw std::runtime_error("window count");
    std::cerr<<checked<<" cooperative ticks, "<<number<<" launches, 1 fork\n";
    report(c,row,&study,sizeof(study));
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
