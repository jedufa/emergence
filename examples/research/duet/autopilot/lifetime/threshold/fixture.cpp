// Build inside the living observer's temporary CPU source tree only.
#include "../ecology/probe.cpp"

namespace {
namespace threshold {
constexpr unsigned key=1728100371;
enum Mode { five, gather_middle, rest_middle, one, two, irrelevant, unchanged, clear, copy_state };

// Install once per branch. No target, clock, ambient state or action feedback
// writes an allele during the episode.
void prepare(Arena& z,Mode mode) {
    auto* row=z.w.row;
    auto* policy=field<std::int8_t>(row,kPolicyAllelesOffset);
    for (int h:{0,1}) for (int l=0;l<kPolicyLoci;++l) {
        const int action=l%kActions, feature=l/kActions;
        int v=0;
        if (feature==0 && action) v=action==5 && mode!=rest_middle ? 1 : -1;
        if (feature==8 && action==5) v=10;
        policy[policy_allele_index(h,l,0)]=std::int8_t(v);
    }
    express_genome(row,0);
    auto& genes=z.genes[0];
    genes.reset(6);
    auto& b=genes.copy[0].bases;
    b[growth::input(0)]=1;
    for (int i=1;i<5;++i) b[growth::link(i,i-1)]=1;
    b[growth::input(5)]=1;
    b[growth::link(5,mode==one ? 0 : mode==two ? 1 : 4)]=-1;
    if (mode!=gather_middle && mode!=rest_middle) b[growth::motor(5,5)]=1;
    z.net[0].express(genes,false);
    assert(z.w.ids()[0]==1 && z.record[0].age==0 && z.env.gain==96);
}

void run(const Arena& source,const RosterSample& parent,Mode mode,int initial,
         int first,int second,const std::vector<int>& cue,const std::vector<int>& noise) {
    auto z=std::make_unique<Arena>(source);
    auto meter=observer(parent);
    prepare(*z,mode);
    Offer env(key);
    std::cout<<"branch "<<initial<<' '<<int(mode)<<'\n';
    for (int t=0;t<int(cue.size()) && z->live();++t) {
        if ((t==first || t==first+second) && (mode==clear || mode==copy_state)) {
            auto h=z->net[0].h;
            if (mode==clear) std::fill(h.begin(),h.end(),0);
            z->net[0].h=h;
        }
        const int sign=mode==irrelevant ? noise[t] :
            (mode!=unchanged && t>=first && t<first+second ? -initial : initial);
        decision(*z,*meter,env,0,cue[t],cue[t]>0 || (cue[t]==0 && sign>0));
    }
}
}
}

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    diagonal::enabled=true;
    gate::duration=0;
    auto z=create(threshold::key,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,threshold::key,true);
    isolate(*z,0);
    auto* row=z->w.row;
    field<std::int16_t>(row,kEnergyOffset)[0]=128;
    field<std::int16_t>(row,kHealthOffset)[0]=96;
    auto meter=std::make_unique<RosterSample>(argv[1]);
    meter->seed=threshold::key;
    meter->prefix.close();
    meter->closed=true;
    std::cout<<"body "<<z->w.positions()[0]<<' '<<4+(trait(z->w,0,2)&3)<<' '
             <<384+(trait(z->w,0,6)&127)<<' '<<1+(trait(z->w,0,1)&1)<<'\n';
    int first,second;
    if (!(std::cin>>target_stock>>first>>second)) return 2;
    assert((target_stock==0 || target_stock==32) && first>=24 && second>=24);
    std::vector<int> cue(first+second+24),noise(cue.size());
    for (int i=0;i<int(cue.size());++i) {
        if (!(std::cin>>cue[i]>>noise[i])) return 2;
        assert(std::abs(cue[i])<=1 && std::abs(noise[i])==1);
    }
    for (int initial:{1,-1}) for (int i=threshold::five;i<=threshold::copy_state;++i)
        threshold::run(*z,*meter,threshold::Mode(i),initial,first,second,cue,noise);
    return std::cout.flush() ? 0 : 1;
}
