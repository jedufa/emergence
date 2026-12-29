// Static CPU assessment of several exact-multiset challenges.
#define D4_CONTRAST_ONLY
#include "comparator.cpp"

namespace {
constexpr int horizon=8192, cycle=2048, entry_tick=blocks*span;

struct ScheduleCopy : Layout {
    int offsets[horizon]{};
    int repeats{}, changed{};
    template<std::size_t N>
    void reorder(int (&a)[N],unsigned stream) {
        // Keep the first presentation fixed. Fisher-Yates on the rest.
        for (unsigned i=N-1;i>1;--i) {
            unsigned word,n=0;
            do {
                word=counter_rng32({d4::current.field,1u},stream,i,n++,0);
            } while (word<((0u-i)%i));
            std::swap(a[i],a[1+word%i]);
        }
    }

    ScheduleCopy(const Layout& src,int shift,int which):Layout(src) {
        if (shift) for (int j=0;j<kSites;++j) sites[j]=src.sites[j^16];
        int sequence[256],presentations[cycle];
        std::iota(sequence,sequence+256,0);
        for (int t=0;t<cycle;++t) presentations[t]=t/8;
        if (which==6) reorder(sequence,0xd4000011u);
        if (which==7) reorder(presentations,0xd4000012u);
        assert(which>=0 && which<8 && moving && rate==8 && !d4::current.period);
        int counts[256]{};
        for (int t=0;t<horizon;++t) {
            const int pos=which==7 ? presentations[t%cycle] : which==6 ? sequence[t%cycle/8] : (t>>which)%256;
            ++counts[pos];
            offsets[t]=(entry_tick/8+pos)%256;
            if (t && offsets[t]==offsets[t-1]) ++repeats;
        }
        for (auto v:counts) assert(v==32);
        // Each physical address has the same cyclic permutation of
        // offsets, starting at its own inverse index. Count changed
        // hazard signs by cyclic cross-correlation over 256 ranks.
        int signs[256]{},flips[256]{};
        for (int i=0;i<256;++i) {
            const int p=order[i];
            signs[i]=Environment::spoiled(64*(p/16)+2*(p%16),entry_tick,384);
        }
        for (int d=0;d<256;++d)
            for (int i=0;i<256;++i)
                flips[d]+=4*(signs[i]!=signs[(i+d)%256]);
        for (int t=1;t<horizon;++t)
            changed+=flips[(offsets[t]+256-offsets[t-1])%256];
        int bad=0;
        for (int j=0;j<kSites;++j) {
            bad+=spoiled(j,entry_tick,384);
            assert(spoiled(j,entry_tick,384)==src.spoiled(j^(shift ? 16 : 0),entry_tick,384));
        }
        assert(bad==hazards[1]);
    }

    bool spoiled(int site,std::uint64_t t,int pressure) const {
        assert(t>=entry_tick && t<entry_tick+horizon && pressure==384);
        const int j=sites[site],p=16*(j/64)+(j%32)/2;
        const int mapped=order[(inverse[p]+offsets[t-entry_tick])%256];
        const bool bad=Environment::spoiled(64*(mapped/16)+2*(mapped%16),t,pressure);
        return bad;
    }
};

void assess(const Arena& src,const Census& meter,const ScheduleCopy& env,
            int shift,int which,int code,const std::string& path) {
    auto z=std::make_unique<Arena>(src);
    auto w=std::make_unique<Contrast>(meter,code,true);
    const auto mutation=z->w.header()[kMutationCount];
    const auto c=play(*z,env,horizon,384,false,Test{},*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    keep_state(*z,path+std::to_string(shift)+"-"+std::to_string(which)+"-"+std::to_string(code));
    std::cout<<"trial "<<shift<<' '<<which<<' '<<code<<' '<<env.hazards[1]<<' '<<env.repeats
             <<' '<<env.changed<<' '<<c.ticks<<' '<<c.active<<' '<<c.decisions<<' '<<c.births
             <<' '<<c.risk<<' '<<c.gathers<<' '<<c.earned<<' '<<c.lost<<' '<<w->q.paid
             <<' '<<w->carriers<<' '<<w->altered<<' '<<w->m.low_stock-meter.m.low_stock<<'\n';
}
}

int main(int argc,char** argv) {
    if (argc!=4) return 2;
    const auto seed=unsigned(std::stoul(argv[2])),field_key=unsigned(std::stoul(argv[3]));
    const auto root=std::string(argv[1])+"/";
    d4::configure({field_key,true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto model=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*model,seed,true);
    auto meter=std::make_unique<Census>(root+"prefix");
    meter->pool=true;
    meter->mode=1;
    Layout env(seed,true,true);
    Test audit;
    audit.inspect=true;
    for (int i=1;i<=blocks;++i) {
        meter->q={};
        const auto c=play(*model,env,span,144,true,audit,*meter);
        meter->collect(c);
        assert(c.active && c.checks==meter->q.audited && meter->closed);
    }
    keep_state(*model,root+"entry");
    const auto original=gate::stats;
    for (int shift:{0,1}) {
        for (int i=0;i<8;i++) {
            ScheduleCopy copy(env,shift,i);
            if (i==3) for (int t=0;t<horizon;++t)
                assert(copy.offsets[t]==(entry_tick+t)/8%256);
            for (int code:{0,7,4}) {
                gate::stats=original;
                assess(*model,*meter,copy,shift,i,code,root);
            }
        }
        gate::stats=original;
        test_contrast(*model,*meter,env,shift,0,root,true,true);
    }
    return std::cout.flush() ? 0 : 1;
}
