// Read-only contrasts on an intact challenge. No scoring or billing hooks.
#include "observe.hpp"
#include "layout.hpp"

namespace {
struct Signs {
    long meals{}, eligible{}, empty{}, silent{}, changed{}, different{};
    long gain{}, loss{}, gain_other{}, loss_other{}, omitted_gain{}, omitted_loss{};
    long move_gain{}, move_loss{}, levels{}, level_gain{}, level_loss{};
    bool shown[4]{};
};

struct ContrastProbe : Census {
    Signs rows[2][2]{};
    ReadingCounts check[2]{};
    long decisions[2]{};
    int first[kCapacity]{}, shift;
    Habitat lag;
    ContrastProbe(const Census& src,unsigned seed,int s):Census(src),shift(s),lag(seed,interleaved,1,limit,60) {
        pool=false;
        frozen=true;
        q={};
        std::fill_n(first,kCapacity,-1);
    }

    void evaluate(const Arena& z,int j,const std::uint8_t* row,uint2 key,int action,int phase) {
        ++decisions[phase];
        const auto& h=z.record[j];
        const auto& net=z.net[j];
        if (!h.age) return;
        const int ix=(h.age-1)%2, meal=h.amounts[ix], k=std::abs(meal);
        if (!k) return;
        auto& m=rows[phase][meal>0];
        ++m.meals;
        int original[kActions];
        net.scores(net.h.data(),z.env.gain,original);
        auto& ref=check[phase];
        const auto before=ref.probes;
        // Test delay one in a shadow only. The world's hazard rule is unchanged.
        inspect(z,lag,j,row,key,original,ref);
        const int c=1+h.fees[ix], e=h.back(1);
        assert(e==field<std::int16_t>(row,kEnergyOffset)[j]);
        assert(h.sites[ix]==field<std::uint16_t>(row,kPositionOffset)[j]);
        const bool ok=h.age>=2 && h.back(2)+meal-c==e && k>c && e+c-k>0 && e+c+k<=limit;
        assert(ref.probes==before+ok);
        if (!ok) return;
        ++m.eligible;
        m.empty+=!net.size();
        bool known=false;
        if (net.size()>=2) {
            const auto& a=net.units[0];
            const auto& b=net.units[1];
            known=!a.self && !b.self && b.sense && a.sense*z.genes[j].edge(1,0,false)==-b.sense
                  && (b.out[5]-b.out[0])*b.sense>0;
        }
        using Scores=std::array<int,kActions>;
        auto choose=[&](int energy,int sign,Scores& out) {
            int middle[6]{},val[6]{};
            net.apply(h.pre(2),middle,energy+c-sign*k,limit);
            net.apply(middle,val,energy,limit);
            if (energy==e && sign*k==meal)
                assert(std::equal(net.h.begin(),net.h.end(),val));
            net.scores(val,z.env.gain,out.data());
            return controller_action(row,j,memory::mask,key,0,out.data());
        };
        Scores up,none,down,tmp;
        const int g=choose(e,1,up),o=choose(e,0,none),l=choose(e,-1,down);
        assert((meal>0 ? g : l)==action);
        int a[6]{},b[6]{},zero[6]{},fresh[6]{};
        h.replay(net,limit,a,1,2,e+c-k);
        h.replay(net,limit,b,1,2,e+c+k);
        net.apply(zero,fresh,e,limit);
        assert(std::equal(a,a+net.size(),fresh) && std::equal(b,b+net.size(),fresh));
        assert(net.size() || (up==none && none==down && g==o && o==l));
        const bool forward=g==5 && l!=5, reverse=l==5 && g!=5;
        m.silent+=up==none && down==none;
        m.changed+=up!=down;
        m.different+=g!=l;
        m.gain+=forward; m.loss+=reverse;
        m.gain_other+=forward && !known;
        m.loss_other+=reverse && !known;
        m.omitted_gain+=g!=o;
        m.omitted_loss+=l!=o;
        auto moving=[](int x){return x>=1 && x<=4;};
        m.move_gain+=moving(g) && !moving(l);
        m.move_loss+=moving(l) && !moving(g);
        if (e+c-k>16 && e+c+k<=limit-16) {
            ++m.levels;
            if (forward || reverse) {
                bool stable=true;
                for (int d:{-16,16}) {
                    const bool positive=choose(e+d,1,tmp)==5;
                    const bool negative=choose(e+d,-1,tmp)==5;
                    stable &= positive==forward && negative==reverse;
                }
                m.level_gain+=stable && forward;
                m.level_loss+=stable && reverse;
            }
        }
        // First example of each direction, other change or tied decision.
        const int bin=forward ? 0 : reverse ? 1 : g!=l ? 2 : 3;
        if (!m.shown[bin]) {
            m.shown[bin]=true;
            std::cout<<"spot "<<shift<<' '<<phase<<' '<<field<std::uint64_t>(row,kHeaderOffset)[kNextAbsoluteTick]
                     <<' '<<j<<' '<<field<std::uint64_t>(row,kAgentIdOffset)[j]<<' '<<h.age
                     <<' '<<net.size()<<' '<<e<<' '<<c<<' '<<meal<<' '<<action<<' '<<known
                     <<' '<<g<<' '<<o<<' '<<l;
            for (int k=0;k<length(net.size());++k) std::cout<<' '<<z.genes[j].get(k);
            for (int k=0;k<net.size();++k) std::cout<<' '<<h.pre(2)[k];
            for (int v:score_capture) std::cout<<' '<<v;
            for (const auto& score:{up,none,down}) for (int v:score) std::cout<<' '<<v;
            std::cout<<'\n';
        }
    }

    void entry(const Arena& z) {
        alignas(64) std::uint8_t row[kStateBytes];
        std::memcpy(row,z.w.row,kStateBytes);
        const auto t=field<std::uint64_t>(row,kHeaderOffset)[kNextAbsoluteTick];
        assert(t==blocks*span && t%19!=7);
        const auto key=rng_tick_key(field<std::uint64_t>(row,kHeaderOffset),t);
        ecology::diffuse(field<std::uint16_t>(row,kWasteOffset),4);
        for (int i=0;i<kSites;++i) (void)update_site(row,i,t,key,memory::mask,nullptr,false);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            int add[kActions];
            z.net[j].scores(z.net[j].h.data(),z.env.gain,add);
            first[j]=controller_action(row,j,memory::mask,key,0,add);
            evaluate(z,j,row,key,first[j],0);
        }
    }
    void value(const Arena& z,int j,const std::uint8_t* row,uint2 key,int action,bool bad) {
        Census::value(z,j,row,key,action,bad);
        evaluate(z,j,row,key,action,1);
    }
    void after(Arena& z,std::uint64_t tick) {
        if (tick==blocks*span) for (int j=0;j<kCapacity;++j)
            if (first[j]>=0) assert(first[j]==gate::action[j]);
        Census::after(z,tick);
    }
    void emit() const {
        for (int p:{0,1}) {
            const auto& a=rows[p][0];
            const auto& b=rows[p][1];
            assert(check[p].probes==a.eligible+b.eligible && check[p].different==a.different+b.different
                   && check[p].favors==a.gain+b.gain && check[p].avoids==a.loss+b.loss);
            for (int good:{0,1}) {
                const auto& m=rows[p][good];
                std::cout<<"counts "<<shift<<' '<<p<<' '<<good<<' '<<decisions[p];
                for (long x:{m.meals,m.eligible,m.empty,m.silent,m.changed,m.different,m.gain,m.loss,
                             m.gain_other,m.loss_other,m.omitted_gain,m.omitted_loss,m.move_gain,
                             m.move_loss,m.levels,m.level_gain,m.level_loss}) std::cout<<' '<<x;
                std::cout<<'\n';
            }
        }
    }
};
}

int main(int argc,char** argv) {
    if (argc!=4) return 2;
    const auto seed=unsigned(std::stoul(argv[2]));
    const auto path=std::string(argv[1])+"/";
    d4::configure({unsigned(std::stoul(argv[3])),true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto model=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*model,seed,true);
    auto meter=std::make_unique<Census>(path+"prefix");
    meter->pool=true;
    meter->mode=1;
    Layout original(seed,true,true);
    Test audit;
    audit.inspect=true;
    for (int i=0;i<blocks;++i) {
        meter->q={};
        const auto c=play(*model,original,span,144,true,audit,*meter);
        meter->collect(c);
        assert(c.active && c.checks==meter->q.audited && meter->closed);
    }
    keep_state(*model,path+"entry");
    const auto stats=gate::stats;
    for (int shift:{0,1}) {
        gate::stats=stats;
        auto env=original;
        if (shift) for (int j=0;j<kSites;++j) env.sites[j]=original.sites[j^16];
        auto z=std::make_unique<Arena>(*model);
        auto w=std::make_unique<ContrastProbe>(*meter,seed,shift);
        w->entry(*z);
        const auto mutation=z->w.header()[kMutationCount];
        const auto c=play(*z,env,challenge,384,false,audit,*w);
        assert(c.checks==w->q.audited && c.checks==w->decisions[1] && c.births==w->audited_births
               && z->w.header()[kMutationCount]==mutation);
        keep_state(*z,path+std::to_string(shift));
        std::cout<<"end "<<shift<<' '<<c.ticks<<' '<<c.active<<' '<<c.decisions<<' '<<c.births<<' '
                 <<w->q.paid<<'\n';
        w->emit();
    }
    return std::cout.flush() ? 0 : 1;
}
