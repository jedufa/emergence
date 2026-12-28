// Only for a disposable copy of the isolated native calibration fixture.
#include "../ecology/probe.cpp"

namespace {
namespace transfer {
constexpr unsigned key=1728100371;
enum Intervention { intact, sham, exchange, silent };

int read(int lo,int hi) {
    int x;
    if (!(std::cin>>x) || x<lo || x>hi) std::abort();
    return x;
}

void setup(Arena& z) {
    auto* row=z.w.row;
    field<std::int16_t>(row,kEnergyOffset)[0]=read(1,1023);
    field<std::int16_t>(row,kHealthOffset)[0]=96;
    auto* policy=field<std::int8_t>(row,kPolicyAllelesOffset);
    for (int action=0;action<kActions;++action) for (int k=0;k<kFeatures;++k) {
        const int allele=read(-127,127);
        for (int h:{0,1}) policy[policy_allele_index(h,k*kActions+action,0)]=std::int8_t(allele);
    }
    express_genome(row,0);
    auto& genes=z.genes[0];
    for (auto& side:genes.copy) {
        side.reset(read(0,6));
        for (auto& allele:side.bases) allele=std::int8_t(read(-3,3));
    }
    z.net[0].express(genes,false);
    for (auto& h:z.net[0].h) h=read(-1023,1023);
    assert(z.w.ids()[0]==1 && z.record[0].age==0 && z.env.gain==96);
}

void probe(const Arena& src,const Arena& peer,const RosterSample& parent,
           int stock,int cue,Intervention mode) {
    auto fork=std::make_unique<Arena>(src);
    auto meter=observer(parent);
    auto& net=fork->net[0];
    if (mode==sham) net.h=src.net[0].h;
    if (mode==exchange) net.h=peer.net[0].h;
    if (mode==silent) for (auto& u:net.units) u.out.fill(0);
    target_stock=stock;
    Offer env(key);
    decision(*fork,*meter,env,0,cue,true);
}
}
}

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    diagonal::enabled=true;
    gate::duration=0;
    auto z=create(transfer::key,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,transfer::key,true);
    isolate(*z,0);
    transfer::setup(*z);
    const int stock=transfer::read(-1,64),cue=transfer::read(-16,127);
    auto meter=std::make_unique<RosterSample>(argv[1]);
    meter->seed=transfer::key;
    meter->prefix.close();
    meter->closed=true;
    assert(z->w.positions()[0]==0 && (trait(z->w,0,2)&3)==3 &&
           (trait(z->w,0,6)&127)==25 && (trait(z->w,0,1)&1)==0);
    std::unique_ptr<Arena> copies[2];
    for (int i:{0,1}) {
        auto& current=copies[i];
        current=std::make_unique<Arena>(*z);
        auto w=observer(*meter);
        target_stock=0;
        Offer env(transfer::key);
        std::cout<<"train "<<i<<'\n';
        for (int t=0;t<2 && current->live();++t) decision(*current,*w,env,0,-16,t==i);
    }
    if (copies[0]->live() && copies[1]->live()) for (int i:{0,1}) {
        std::cout<<"query "<<i<<'\n';
        for (int level:{8,16,32,64,0})
            transfer::probe(*copies[i],*copies[1-i],*meter,level,0,transfer::intact);
        if (stock>=0) for (int mode=transfer::intact;mode<=transfer::silent;++mode)
            transfer::probe(*copies[i],*copies[1-i],*meter,stock,cue,transfer::Intervention(mode));
    }
    return std::cout.flush() ? 0 : 1;
}
