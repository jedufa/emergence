// Exercise the actual optimized path with cooperative host threads. An
// optional serial lead-in reaches populated memory without emulating the
// preceding 14 million lane-ticks. No CUDA runtime or device involved.
#include "protocol.hpp"
#define EIEL_W32_DUET
#include "../../../w32_host_lanes.hpp"
#undef EIEL_W32_DUET

void serial_steps(std::uint8_t*,void*,std::size_t,int,bool);

namespace {
using duet::Overlay;
constexpr int width=9;
static_assert(kThreads==lanes && kWarpSize==warp_size);
alignas(64) std::uint8_t states[width*row_bytes];
Overlay studies[width];
std::int32_t counts[width];
int steps;
bool developing;
void launch() {
    constexpr auto mask=kFullCapabilityMask|kBalancedTransfer|kSymmetricJungle;
    advance_optimized_kernel(
        states,row_bytes,nullptr,0,counts,nullptr,0,0,nullptr,
        nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
        nullptr,0,nullptr,0,nullptr,0,nullptr,0,nullptr,0,steps,
        developing?mask:mask&~kMutation,studies);
    fibers[threadIdx.x].wait=Wait::done;
}
void branch() {
    fork_worlds(states,studies);
    fibers[threadIdx.x].wait=Wait::done;
}

void compare(Case c,int index,int k,unsigned order,int lead) {
    alignas(64) std::uint8_t expected[row_bytes];
    Overlay reference{};
    make_row(c,expected);
    reference.item=c;
    if (lead) serial_steps(expected,&reference,sizeof(reference),lead,true);
    auto* row=states+index*row_bytes;
    auto& study=studies[index];
    std::memcpy(row,expected,row_bytes);
    study=reference;
    std::mt19937 rng(order);
    blockIdx.x=index;
    auto verify=[&](const void* got,const void* want,std::size_t n,const char* label,int tick) {
        auto* a=static_cast<const std::uint8_t*>(got);
        auto* b=static_cast<const std::uint8_t*>(want);
        for (std::size_t i=0;i<n;++i) if (a[i]!=b[i])
            throw std::runtime_error(std::string(label)+" byte "+std::to_string(i)+
                " lane "+std::to_string(index)+" K "+std::to_string(k)+
                " tick "+std::to_string(tick)+" got "+std::to_string(a[i])+
                " expected "+std::to_string(b[i]));
    };
    for (int phase=0;phase<2;++phase) {
        developing=!phase;
        if (phase) {
            execute(branch,order?&rng:nullptr);
            for (int i=0;i<kThreads;++i) reference.digest[i]=duet::digest_lane(expected,reference,i);
            for (int i=0;i<kCapacity;++i) duet::branch(expected,reference,i);
        }
        for (int t=phase ? 0 : lead, end=phase ? c.ticks : c.prefix;t<end;t+=steps) {
            steps=min(k,end-t);
            execute(launch,order?&rng:nullptr);
            serial_steps(expected,&reference,sizeof(reference),steps,developing);
            const int tick=(phase?c.prefix:0)+t+steps;
            verify(row,expected,row_bytes,"native",tick);
            // The serial kernel fills the spoilage scratch on all occupied
            // sites. The optimized one only fills sites of actual gathers.
            verify(&study,&reference,offsetof(Overlay,spoiled),"study",tick);
        }
    }
    report(c,row,&study,sizeof(study));
}
}
int main(int argc,char** argv) try {
    if (argc!=2) throw std::invalid_argument("specify test index 0..8");
    const int i=std::stoi(argv[1]);
    if (i<0 || i>=width) throw std::invalid_argument("invalid test");
    const unsigned k[]={1,8,64,32,8,32,1,16,64};
    const unsigned prefix[]={31,129,67,2417,57600,57600,57600,57600,57600};
    const unsigned seed=i==2?3950000034u:3957669562u;
    const unsigned action=i>=4 ? i-4 : 0;
    const unsigned mode=i>=4 ? 1 : i%3;
    const unsigned law=i>=4 ? i-4 : 0;
    const unsigned span=i==2?853:69;
    const int lead=i>=3 ? prefix[i]-65 : 0;
    compare({seed,mode,law,action,4019913137u,prefix[i],span},i,k[i],i?991+i:0,lead);
    return 0;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
