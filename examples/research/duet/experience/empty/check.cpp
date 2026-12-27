// Empty copy boundaries, no hidden sensor, no state inherited into a newborn.
#include "../launch/start.hpp"
using namespace launch;

int main() {
    Rule grow{0,6,1024,0,1024,false,false,0};
    Rule shrink{0,6,0,1024,1024,false,false,0};
    Rule ordinary;
    for (unsigned v=0;v<1024;++v) {
        assert(move_size(0,grow,v)==1 && move_size(0,shrink,v)==0);
        assert(move_size(1,shrink,v)==0 && move_size(1,ordinary,v)>=1);
    }
    Strand s;
    s.reset(0);
    uint2 key{35,91};
    assert(!s.mutate(key,17,0,1024));
    s.edit(1);
    assert(s.bases.size()==10 && s.read(0)==0);
    assert(s.mutate(key,17,0,1024)==10);
    s.edit(0);
    assert(s.bases.empty() && s.read(0)==0);
    s.edit(1);
    assert(std::all_of(s.bases.begin(),s.bases.end(),[](int b){return b==0;}));

    auto z=create(1050000013,forager,true,true,grow);
    auto& w=z->w;
    for (int j=0;j<kInitialPopulation;++j) {
        auto& net=z->net[j];
        assert(net.size()==0 && net.edges.empty() && !net.depth() && !z->genes[j].size());
        int out[kActions],val[128]{};
        for (int e:{1,257,64,1000}) {
            z->record[j].push(e);
            net.step(e,limit);
            assert(net.h.empty());
            z->record[j].replay(net,limit,val,1,1,123,true);
            net.scores(val,z->env.gain,out);
            for (int v:out) assert(!v);
            assert(controller_action(w.row,j,memory::mask,key)==controller_action(w.row,j,memory::mask,key,0,out));
        }
        z->record[j].age=0;
    }
    auto q=run(*z,Habitat(1050000013,energy,1,limit,60),32,144);
    assert(q.births && q.changes.additions==2*q.births);
    assert(q.largest>=1 && q.changes.deletions==0);

    // Nonempty donor paired with an empty copy, deletion and re-addition.
    Pair pair;
    pair.reset(0);
    pair.copy[0].edit(1);
    pair.copy[0].bases[input(0)]=1;
    pair.copy[0].bases[motor(0,5)]=2;
    Circuit c;
    c.express(pair,false);
    c.step(13,limit);
    int score[kActions];
    c.scores(c.h.data(),96,score);
    assert(c.depth()==1 && score[5]==192);
    pair.copy[0].edit(0);
    c.express(pair,false);
    c.scores(c.h.data(),96,score);
    assert(!c.depth() && !score[5] && c.h.empty());
}
