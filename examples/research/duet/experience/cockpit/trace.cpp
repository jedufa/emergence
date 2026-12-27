// Observe the screen from founding, without changing its action or birth code.
#define main opening_screen_main
#include "../opening/world.cpp"
#undef main
#include <bit>
#include <limits>

namespace {
static_assert(std::endian::native==std::endian::little);
using Word=std::uint16_t;

struct LiveTrace : Watch {
    std::ofstream out;
    explicit LiveTrace(const std::string& path,const std::string& frames):
        Watch(path),out(frames,std::ios::binary) { assert(out); }
    static Word w(std::uint64_t n) {
        assert(n<=std::numeric_limits<Word>::max());
        return Word(n);
    }
    void frame(Arena& z,unsigned step) {
        auto& world=z.w;
        const auto* energy=field<std::int16_t>(world.row,kEnergyOffset);
        const auto* age=field<std::uint16_t>(world.row,kAgeOffset);
        const auto* traits=field<std::int16_t>(world.row,kExpressedTraitOffset);
        Word a[4+512*4+512*3+512*2]{};
        int n=4;
        a[0]=w(step);
        a[1]=w(z.live());
        for (int j=0;j<kCapacity;++j) if (world.alive(j)) {
            const int action=age[j] ? gate::action[j] : 7;
            const int change=age[j] ? gate::amount[j] : 0;
            const int bill=age[j] ? fee[j] : 0;
            const int sex=traits[expressed_trait_index(0,j)]<0;
            const int width=z.net[j].size();
            assert(change>=-7 && change<=7 && (bill==0 || bill==1) && width<=6);
            a[n++]=w(world.ids()[j]);
            a[n++]=w(world.positions()[j]);
            a[n++]=w(energy[j]);
            a[n++]=w(action | (sex<<3) | (width<<4) | (bill<<7) | ((change+7)<<8));
        }
        assert(n==4+4*z.live());
        if (step) {
            for (const auto& event:world.events) if (event.event_kind==2) {
                ++a[2];
                a[n++]=w(event.agent_id);
                a[n++]=w(event.parent_a_id);
                a[n++]=w(event.parent_b_id);
            }
            for (const auto& event:world.events) if (event.event_kind==1) {
                ++a[3];
                a[n++]=w(event.agent_id);
                a[n++]=w(event.site_index);
            }
            assert(a[2]+a[3]==world.count);
        }
        bytes(out,a,n);
        assert(out);
    }
    void after(Arena& z,std::uint64_t tick) {
        Watch::after(z,tick);
        frame(z,tick+1);
    }
};
}

int main(int argc,char** argv) {
    unsigned seed;
    if (argc!=3 || !(std::cin>>seed>>gate::duration) || (gate::duration && gate::duration!=2400))
        return 2;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    LiveTrace w(argv[1],argv[2]);
    w.frame(*z,0);
    for (int i=1;i<=2;++i) {
        auto& m=gate::stats;
        w.q={};
        const auto start=z->w.header()[kNextAbsoluteTick];
        Test test;
        test.inspect=true;
        const auto c=play(*z,env,2400,144,true,test,w);
        for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
            w.q.zero_width+=z->net[j].size()==0;
            w.q.at_cap+=z->net[j].size()==6;
        }
        m.emit();
        std::cout<<gate::duration<<','<<w.first<<','<<w.grand<<','<<w.two<<','
                 <<seed<<",independent,source,"<<i<<','<<start<<','<<w.first_unit<<','<<w.first_deep;
        w.q.emit();
        c.emit();
        m.resting=m.mixed=m.gathering=m.forage_plus=m.forage_minus=m.forage_zero=0;
        m.parent_fees=m.checked=m.gather_parents=0;
    }
    w.out.close();
    return w.out && std::cout.flush() ? 0 : 1;
}
