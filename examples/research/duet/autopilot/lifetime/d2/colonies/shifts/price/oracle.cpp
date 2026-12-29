// Best single uncharged two-state table on the complete panel, ranked after testing.
#include <array>
#include <cassert>
#include <iostream>
#include <string>
#include <vector>

struct Event {int delta,next;};
struct Row {int mask,transitions; Event event[6];};

int main() {
    std::vector<Row> rows;
    for (int mask:{0,1,3,4,6,7}) {
        int visible=21; // no-rise for each of the three cues
        if (mask&1) visible|=2;
        if (mask&4) visible|=32;
        for (int code=0;code<64;++code) if (!(code&~visible)) {
            Row r{mask,code,{}};
            for (int x=0;x<6;++x) {
                int cue=x/2,take=(mask>>cue)&1;
                int change=-1-take+take*((x&1)?8:-8);
                r.event[x]={change,(code>>(cue*2+(change>0)))&1};
            }
            rows.push_back(r);
        }
    }
    assert(rows.size()==104);
    std::string s;
    std::vector<std::string> worlds;
    while (std::cin>>s) {
        for (auto& x:s) {
            assert(x>='0' && x<='5' && x!='3');
            x-='0';
        }
        worlds.push_back(s);
    }
    assert(!worlds.empty());
    int best=-1000000000,ties=0,positive=0;
    std::array<int,4> winner{};
    for (auto& a:rows) for (auto& b:rows) {
        const Row table[]={a,b};
        int total=0;
        for (auto& world:worlds) {
            int state=0,energy=64;
            for (unsigned char x:world) {
                auto e=table[state].event[x];
                energy+=e.delta;
                if (energy<=0) break;
                state=e.next;
            }
            total+=energy-64;
        }
        positive+=total>0;
        if (total>best) {
            best=total;
            winner={a.mask,a.transitions,b.mask,b.transitions};
            ties=1;
        } else if (total==best) ++ties;
    }
    std::cout<<rows.size()*rows.size()<<' '<<positive<<' '<<best<<' '<<ties;
    for (int x:winner) std::cout<<' '<<x;
    std::cout<<'\n';
}
