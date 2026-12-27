// Independent observer for the selected unbroken path. No imported state.
#include "../empty/trace.hpp"
#include <cstdio>
using namespace launch;

namespace {
template<class T> void put(std::FILE* out,const T* data,std::size_t n=1) {
    if (n && std::fwrite(data,sizeof(T),n,out)!=n) std::abort();
}
struct Recorder : TraceBirth {
    std::FILE* events;
    explicit Recorder(std::FILE* e) :TraceBirth(2), events(e) {}
    void after(Arena& z,std::uint64_t tick) {
        int n=0;
        for (const auto& event:z.w.events) if (event.event_kind) {
            assert(event.absolute_tick==tick && event.status==1 && !event.reserved);
            put(events,&event);
            ++n;
        }
        assert(z.w.count==n);
    }
};
static_assert(sizeof(int)==4 && sizeof(LifecycleEventRow)==48);
void boundary(const Arena& z,std::FILE* state,std::FILE* events) {
    put(state,z.w.row,kStateBytes);
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        const auto& g=z.genes[j];
        const auto& net=z.net[j];
        for (const auto& strand:g.copy) {
            put(state,&strand.size);
            put(state,strand.bases.data(),strand.bases.size());
        }
        for (const auto& pair:g.silent) put(state,pair,2);
        put(state,net.h.data(),net.h.size());
        const auto& h=z.record[j];
        put(state,&h.age);
        for (int i=1;i<=std::min(h.age,6);++i) {
            int value=h.back(i);
            put(state,&value);
        }
        for (int i=1;i<=std::min(h.age,2);++i) {
            put(state,&h.sites[(h.age-i)%2]);
            put(state,&h.amounts[(h.age-i)%2]);
        }
    }
    std::cerr << std::ftell(state) << ' ' << std::ftell(events) << '\n';
}
}

int main(int argc,char** argv) {
    unsigned seed;
    int multiplier;
    if (argc!=3 || !(std::cin>>seed>>multiplier) || (multiplier!=1 && multiplier!=32)) return 2;
    auto* out=std::fopen(argv[1],"wbx");
    auto* events=std::fopen(argv[2],"wbx");
    if (!out || !events) return 3;
    auto z=create(seed,bare,false,false,Rule{0,6,24,24,8,false,false,0});
    const Habitat env(seed,energy,1,1023,60);
    Recorder a(events);
    put(out,env.ordinary.stamp,kSites);
    boundary(*z,out,events);
    for (int i=1;i<=28;++i) {
        Test t;
        // The second build directly sets native features[0] to 1 in a
        // disposable source copy. Leave the score adjustment off there.
        t.constant=multiplier;
        t.inspect=true;
        const auto start=z->w.header()[kNextAbsoluteTick];
        const bool source=i<=24;
        auto q=play(*z,env,source ? 2400 : 3600,source ? 144 : 384,true,t,a);
        assert(a.born==long(z->w.header()[kBirthCount]));
        long empty=0,loci=0;
        for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
            const auto& g=z->genes[j];
            empty+=g.size()==0;
            for (const auto& s:g.copy) loci+=s.bases.size();
        }
        std::cout << seed << ",1," << (source ? "source" : "hard") << ',' << (source ? i : i-24)
                  << ',' << start << ',' << a.first_unit << ',' << a.first_path << ',' << a.first_needed
                  << ',' << a.born << ',' << a.empty_births << ',' << empty << ',' << loci
                  << ',' << a.first_tick << ',' << a.first_parent_birth << ',' << a.longest;
        q.emit();
        boundary(*z,out,events);
    }
    if (std::fclose(out) || std::fclose(events)) return 4;
    return std::cout.flush() ? 0 : 1;
}
