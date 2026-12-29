// Detached evaluation of an inherited table. Target and feedback never enter choice.
#include <cstdint>
#include <iostream>
#include <fstream>
#include <vector>
#include <cassert>
struct Event {int task, rep, orientation, tick, phase, cue, target, good, decoy;};
using Word=std::uint64_t;
struct Score {
    int middle[3]={},edges=0,net=0,survived=0,seen=0,took=0,harmful=0;
    void print() {
        for (int n:middle) std::cout<<' '<<n;
        for (int n:{edges,net,survived,seen,took,harmful}) std::cout<<' '<<n;
    }
};
Score life(const std::vector<Event>& panel,Word genome,int mask,int control) {
    Score out;
    int energy=0,state=0;
    for (const Event& e:panel) {
        if (e.tick==0) {
            state=0;energy=64;++out.survived;
        }
        if (energy<=0) continue;
        int j=3*state+1+e.cue;
        int gather=(genome>>j)&1;
        int actual=gather?(e.good?6:-10):-1;
        if (gather==e.target) {
            if (e.cue==0) ++out.middle[e.phase];
            else ++out.edges;
        }
        ++out.seen;
        out.took+=gather;out.harmful+=gather && !e.good;
        energy+=actual;out.net+=actual;
        if (energy<=0) {--out.survived;continue;}
        bool rise=control==1 ? (gather && e.decoy) : (actual>0);
        state=control==2 ? 0 : (genome>>(12+4*j+2*rise))&mask;
    }
    return out;
}
int main(int argc,char** argv) {
    if (argc!=2) return 1;
    std::ifstream in(argv[1]);
    Event e;
    std::vector<Event> panels[2];
    while (in>>e.task>>e.rep>>e.orientation>>e.tick>>e.phase>>e.cue>>e.target>>e.good>>e.decoy)
        panels[e.task-1].push_back(e);
    if (!in.eof()) return 2;
    Word genome;
    int mask;
    while (std::cin>>genome>>mask) {
        assert(mask==3 || mask==1);
        for (int task=0;task<2;task++) {
            std::cout<<genome<<' '<<mask<<' '<<task+1;
            for (int mode:{0,1,2}) life(panels[task],genome,mask,mode).print();
            std::cout<<'\n';
        }
    }
    return std::cout.flush() && std::cin.eof()?0:3;
}
