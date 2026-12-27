#include "shadow.hpp"
int main() {
    using namespace selection;
    for (int period:{1,8}) {
        auto z=std::make_unique<Observed>(1050000013,Env{1,1,1,96});
        auto original=std::make_unique<State>(*z);
        const WorldRisk env(1050000013,period);
        Run a(cfg),b(cfg);
        for (int phase=0;phase<3;++phase) {
            a.play(*z,env,800,224,8,31);
            b.play(*original,env,800,224,8,31);
            assert(!std::memcmp(z->w.row,original->w.row,kStateBytes));
            assert(z->by_id==original->by_id && z->m.mutations==original->m.mutations);
            assert(a.q.earned==b.q.earned && a.q.lost==b.q.lost);
            assert(z->m.breeders==original->m.breeders && z->m.mutations>0);
            int changed=0;
            for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
                const auto& u=z->agents[j];
                const auto& v=original->agents[j];
                assert(u.h==v.h && u.bred==v.bred && u.born==v.born);
                for (int h:{0,1}) {
                    assert(u.g.copy[h]==v.g.copy[h]);
                    changed+=z->silent[j][0].copy[h]!=z->silent[j][1].copy[h];
                }
            }
            assert(changed>0);
        }
    }
    Genes gene{};
    gene.copy[0][0]=gene.copy[0][1]=1;
    gene.copy[0][rec+1]=-2;
    gene.copy[0][out+5*n]=2;
    Census c;
    c.add(gene);
    assert(c.path==1 && c.motor==1 && c.gather==1 && !c.loop);
    gene.copy[0][rec+2]=1;
    c.add(gene);
    assert(c.path==1 && c.loop==1);
}
