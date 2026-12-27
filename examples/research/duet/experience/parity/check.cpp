// Compile twice as a participant and once as the two-thread comparator.
#include <array>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <iostream>
#include <span>

using Bytes = std::span<const std::byte>;
using Frame = std::array<Bytes,13>;
void compare_step(int lane, const Frame& frame);

#ifdef DIRECT
#include "eligibility.cpp"

namespace {
template<class T> Bytes bytes(const T& x) {
    return std::as_bytes(std::span(&x,1));
}
struct Stats {
    long ticks{},decisions{},births{},deaths{},reuse{},at_threshold{},max_age{};
    int lo=32767,hi=0;
};
Stats stats;

namespace experience {
void sample(Rig& r,State& z,int* old_site,int* actions,int* intake) {
    auto& w=z.w;
    const auto* energy=field<std::int16_t>(w.row,kEnergyOffset);
    const auto* age=field<std::uint16_t>(w.row,kAgeOffset);
    const auto* born=field<std::uint64_t>(w.row,kAbsoluteBirthTickOffset);
    const auto tick=w.header()[kNextAbsoluteTick]-1;
    // Pack members individually to exclude any padding in Agent.
    std::array<std::array<std::int8_t,2*loci+n+3>,kCapacity> agents;
    bool paid[kCapacity]{};
    ++stats.ticks;
    int event_count=0;
    for (int j=0;j<kCapacity;++j) {
        const auto& a=z.agents[j];
        auto& dst=agents[j];
        auto out=dst.begin();
        for (const auto& c:a.g.copy) out=std::copy(c.begin(),c.end(),out);
        for (int h:a.h) {
            assert(h>=-1 && h<=1);
            *out++=std::int8_t(h);
        }
        *out++=a.born;
        *out++=a.bred;
        *out++=old_site[j]<0 ? -1 : actions[j];
        assert(out==dst.end());
        stats.decisions+=old_site[j]>=0;
        const auto& death=w.events[j];
        const auto& birth=w.events[kCapacity+j];
        if (death.event_kind) {
            assert(death.event_kind==1 && death.absolute_tick==tick && old_site[j]>=0);
            ++stats.deaths;
            ++event_count;
        }
        if (!birth.event_kind) continue;
        ++event_count;
        ++stats.births;
        stats.reuse+=death.event_kind!=0;
        assert(birth.event_kind==2 && birth.absolute_tick==tick && birth.agent_id==w.ids()[j]);
        assert(death.agent_id!=birth.agent_id && age[j]==0 && born[j]==tick && energy[j]==30);
        assert(a.h==Hidden{} && !r.prev[j] && !r.lag[j] && a.born && !a.bred);
        for (auto id:{birth.parent_a_id,birth.parent_b_id}) {
            const int p=z.by_id.at(id);
            assert(!paid[p] && w.alive(p) && w.ids()[p]==id && actions[p]==0);
            paid[p]=true;
            const int balance=energy[p]+15;
            assert(balance>=31 && balance<=32767);
            stats.lo=std::min(stats.lo,balance);
            stats.hi=std::max(stats.hi,balance);
            stats.at_threshold+=balance==31;
            stats.max_age=std::max(stats.max_age,long(age[p]));
        }
    }
    assert(w.count==event_count);
    compare_step(DIRECT,{bytes(w.row),bytes(w.events),bytes(w.count),bytes(z.m),
                         std::as_bytes(std::span(z.by_id)),bytes(agents),bytes(r.m),
                         bytes(r.prev),bytes(r.lag),bytes(r.audit),bytes(r.before),
                         bytes(r.sampled),std::as_bytes(std::span(intake,kCapacity))});
}
}  // namespace experience
}  // namespace

#if DIRECT
void direct(unsigned seed,unsigned host,int cutoff) {
#else
void adjusted(unsigned seed,unsigned host,int cutoff) {
#endif
    Study s{};
    s.seed=seed; s.host=host; s.mu=8; s.length=8; s.rule=4;
    s.cutoff=cutoff; s.minimum=31; s.policy_cost={30,true,15};
    s.run();
    compare_step(DIRECT,{});
    if (!DIRECT)
        std::cerr << seed << ',' << host << ',' << cutoff << ',' << stats.ticks << ','
                  << stats.decisions << ',' << stats.births << ',' << stats.deaths << ','
                  << stats.reuse << ',' << stats.lo << ',' << stats.hi << ','
                  << stats.at_threshold << ',' << stats.max_age << '\n';
}
#else
#include <barrier>
#include <thread>
void adjusted(unsigned,unsigned,int);
void direct(unsigned,unsigned,int);
void compare_step(int lane,const Frame& frame) {
    static Frame pair[2];
    static long step=0;
    static std::barrier barrier(2,[]() noexcept {
        ++step;
        for (std::size_t k=0;k<pair[0].size();++k) {
            auto a=pair[0][k], b=pair[1][k];
            if (a.size()!=b.size() || (a.size() && std::memcmp(a.data(),b.data(),a.size()))) {
                std::cerr << "Diverged at step " << step << " field " << k << '\n';
                std::abort();
            }
        }
    });
    pair[lane]=frame;
    barrier.arrive_and_wait();
}
int main() {
    unsigned seed,host;
    int cutoff;
    if (!(std::cin>>seed>>host>>cutoff)) return 2;
    std::thread other(direct,seed,host,cutoff);
    adjusted(seed,host,cutoff);
    other.join();
    return 0;
}
#endif
