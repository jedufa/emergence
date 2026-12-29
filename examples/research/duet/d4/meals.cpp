// Fixed-state probes only. Never modify any score passed to the world.
#include "observe.hpp"
#define main structure_reference
#include "structure.cpp"
#undef main

namespace {
struct MealCounts {
    long observations{}, scored{}, different{}, gather_more{}, gather_less{};
    long gather_rest{}, gather_rest_good{}, gather_rest_bad{}, benefit{}, cost{};
};
struct MealProbe : Census {
    MealCounts marks[2][2]{};
    explicit MealProbe(const Census& src):Census(src) { pool=false; frozen=true; q={}; }

    void value(const Arena& z,int j,const std::uint8_t* row,uint2 key,int action,bool bad) {
        Census::value(z,j,row,key,action,bad);
        const auto& h=z.record[j];
        const auto& net=z.net[j];
        if (!h.age) return;
        const int signed_food=h.amounts[(h.age-1)%2];
        if (!signed_food) return;
        const auto tick=field<std::uint64_t>(row,kHeaderOffset)[kNextAbsoluteTick];
        const int site=field<std::uint16_t>(row,kPositionOffset)[j];
        assert(site==h.sites[(h.age-1)%2] && h.back(1)==field<std::int16_t>(row,kEnergyOffset)[j]);
        auto& m=marks[signed_food>0][tick%8==0];
        ++m.observations;
        if (!net.size()) return;
        int other[6]{}, actual[kActions], alt[kActions];
        net.scores(net.h.data(),z.env.gain,actual);
        net.apply(h.pre(1),other,std::clamp(h.back(1)-signed_food,1,32767),limit);
        net.scores(other,z.env.gain,alt);
        if (std::equal(actual,actual+kActions,alt)) return;
        ++m.scored;
        const int counter=controller_action(row,j,memory::mask,key,0,alt);
        if (action==counter) return;
        ++m.different;
        m.gather_more+=action==5;
        m.gather_less+=counter==5;
        if (!((action==5 && !counter) || (!action && counter==5))) return;
        ++m.gather_rest;
        if (action==5) {
            m.gather_rest_bad+=bad;
            m.gather_rest_good+=!bad;
        }
        const int stock=field<std::uint16_t>(row,kResourceOffset)[site];
        const auto* trait=field<std::int16_t>(row,kExpressedTraitOffset);
        const int bite=std::min(stock,4+(std::abs(int(trait[expressed_trait_index(2,j)]))&3));
        const int delta=(action==5 ? 1 : -1)*((bad ? -bite : bite)-1);
        m.benefit+=std::max(0,delta);
        m.cost+=std::max(0,-delta);
    }
};

void inspect_meals(const Arena& src,const Census& meter,const Layout& environment,
                   int shift,const std::string& path) {
    auto z=std::make_unique<Arena>(src);
    auto w=std::make_unique<MealProbe>(meter);
    auto env=environment;
    if (shift) for (int j=0;j<kSites;++j) env.sites[j]=environment.sites[j^16];
    Test test;
    test.inspect=true;
    const auto mutation=z->w.header()[kMutationCount];
    const auto c=play(*z,env,challenge,384,false,test,*w);
    assert(c.checks==w->q.audited && c.births==w->audited_births && z->w.header()[kMutationCount]==mutation);
    keep_state(*z,path+std::to_string(shift));
    for (int positive:{0,1}) for (int boundary:{0,1}) {
        const auto& m=w->marks[positive][boundary];
        std::cout<<shift<<' '<<positive<<' '<<boundary<<' '<<c.ticks<<' '<<c.active<<' '<<c.checks
                 <<' '<<m.observations<<' '<<m.scored<<' '<<m.different<<' '<<m.gather_more
                 <<' '<<m.gather_less<<' '<<m.gather_rest<<' '<<m.gather_rest_good
                 <<' '<<m.gather_rest_bad<<' '<<m.benefit<<' '<<m.cost<<'\n';
    }
}
}

int main(int argc,char** argv) {
    if (argc!=5) return 2;
    const auto seed=unsigned(std::stoul(argv[2])),field_key=unsigned(std::stoul(argv[3]));
    const int arm=std::stoi(argv[4]);
    assert(arm==3);
    const auto path=std::string(argv[1])+"/";
    d4::configure({field_key,true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto model=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*model,seed,true);
    auto meter=std::make_unique<Census>(path+"prefix");
    meter->pool=true;
    meter->mode=1;
    Layout env(seed,arm&1,arm&2);
    Test audit;
    audit.inspect=true;
    for (int i=1;i<=blocks;++i) {
        meter->q={};
        const auto c=play(*model,env,span,144,true,audit,*meter);
        meter->collect(c);
        assert(c.active && c.checks==meter->q.audited && meter->closed);
    }
    keep_state(*model,path+"entry");
    const auto original=gate::stats;
    for (int shift:{0,1}) {
        gate::stats=original;
        inspect_meals(*model,*meter,env,shift,path);
    }
    return std::cout.flush() ? 0 : 1;
}
