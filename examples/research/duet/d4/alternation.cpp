// Challenge-only counterfactuals for rows with one negative self edge.
// No substitutions in the actual updates or in developmental evolution.
#include "layout.hpp"
#include "readout.hpp"

namespace {
constexpr int entry_tick=blocks*span;
enum Policy {
    intact, suppress, retain, from1, from2, from3, from4, from5, from6, from7,
    age_only, positive, last_difference, lag2, lag4, lag7, policies
};

struct Offset : Layout {
    Offset(const Layout& src,int offset):Layout(src) {
        assert(moving && rate==8 && !d4::current.period);
        for (int j=0;j<kSites;++j) sites[j]=src.sites[(j&~31)|((j+offset)%32)];
    }
    bool spoiled(int site,std::uint64_t t,int pressure) const {
        assert(t>=entry_tick && pressure==384);
        return Layout::spoiled(site,entry_tick+8*((t-entry_tick)/32),pressure);
    }
};

template<class T> bool alternating_row(const T& row) {
    return row.self==-1 && row.begin==row.end && (row.out[5]-row.out[0])*row.sense>0;
}

void count_carriers(const Arena& z) {
    int any=0,twice=0;
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        int n=0;
        for (const auto& u:z.net[j].units) n+=alternating_row(u);
        any+=n!=0;
        twice+=n>=2;
    }
    std::cout<<' '<<any<<' '<<twice;
}

int bound(int x) { return std::clamp(x,-limit,limit); }

// Orient the row toward positive energy input. The symmetric clip
// commutes with sign inversion, so its physical state is sense*x.
template<class T>
int replacement(const T& h,int row,int sense,int policy,int x) {
    if (!h.age) return 0;
    const int latest=h.back(1);
    assert(x==bound(latest-sense*h.pre(1)[row]));
    if (policy==suppress) return 0;
    if (policy==age_only) return 30*(h.age%2);
    if (policy==positive) return 1;
    if (policy==last_difference) return bound(latest-(h.age>=2 ? h.back(2) : 0));
    if (policy>=from1 && policy<=from7) {
        int y=0;
        for (int i=std::min(h.age,policy-from1+1);i>0;--i) y=bound(h.back(i)-y);
        return y;
    }
    if (policy>=lag2) {
        const int change=policy==lag2 ? 2 : policy==lag4 ? 4 : 7;
        if (h.age<change) return x;
        int y=sense*h.pre(change)[row];
        for (int i=change;i>0;--i) y=bound(h.back(i==change ? i-1 : i)-y);
        return y;
    }
    return x;
}

struct AlternatingProbe : Rescore {
    long exposed{},enough{},counts{};
    AlternatingProbe(const Census& src,int c):Rescore(src,c) {}
    void charge(Arena& z,uint2 key,int* scores) {
        for (int j=0;j<kCapacity;++j) {
            different[j]=false;
            if (!z.w.alive(j)) continue;
            const auto& net=z.net[j];
            const auto& h=z.record[j];
            identity[j]=z.w.ids()[j];
            bite[j]=h.age ? h.amounts[(h.age-1)%2] : 0;
            int values[6]{},check[6]{};
            int n=0;
            for (int k=0;k<net.size();++k) {
                const auto& u=net.units[k];
                if (!alternating_row(u)) {
                    values[k]=code==retain ? 0 : net.h[k];
                    continue;
                }
                if (!n && code==lag7 && h.age>=7)
                    h.replay(net,limit,check,128,7,h.back(6));
                ++n;
                const int v=replacement(h,k,u.sense,code,u.sense*net.h[k]);
                values[k]=u.sense*v;
                if (code==lag7 && h.age>=7) assert(values[k]==check[k]);
            }
            exposed+=n>0;
            counts+=n;
            enough+=n>0 && h.age>=7;
            int* dest=scores+j*kActions;
            std::copy_n(dest,kActions,reference[j]);
            net.scores(values,z.env.gain,dest);
            different[j]=!std::equal(dest,dest+kActions,reference[j]);
            altered+=different[j];
            assert(code!=intact || !different[j]);
        }
        Census::charge(z,key,scores);
    }
};

void test(const Arena& src,const Census& meter,const Offset& env,int offset,
          int code,const std::string& path) {
    auto z=std::make_unique<Arena>(src);
    auto w=std::make_unique<AlternatingProbe>(meter,code);
    const auto mutation=z->w.header()[kMutationCount];
    const auto c=play(*z,env,challenge,384,false,Test{},*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    keep_state(*z,path+std::to_string(offset)+"-"+std::to_string(code));
    std::cout<<offset<<' '<<code<<' '<<c.ticks<<' '<<c.active<<' '<<c.decisions<<' '<<c.births<<' '<<c.risk
             <<' '<<c.gathers<<' '<<c.earned<<' '<<c.lost<<' '<<w->q.paid<<' '<<w->altered
             <<' '<<w->first<<' '<<w->before<<' '<<w->after_action<<' '<<w->amount
             <<' '<<w->exposed<<' '<<w->counts<<' '<<w->enough;
    count_carriers(*z);
    std::cout<<std::endl;
}
}
int main(int argc,char** argv) {
    if (argc!=6) return 2;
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
    std::cout<<"entry";
    count_carriers(*model);
    std::cout<<std::endl;
    const int lo=std::stoi(argv[4]),hi=std::stoi(argv[5]);
    assert(0<=lo && lo<hi && hi<=32);
    for (int offset=lo;offset<hi;++offset) {
        Offset copy(env,offset);
        for (int code=0;code<policies;++code) {
            gate::stats=original;
            test(*model,*meter,copy,offset,code,root);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
