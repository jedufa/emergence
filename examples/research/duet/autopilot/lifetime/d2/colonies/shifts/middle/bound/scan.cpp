// Exhaustive two-state threshold comparison. No result-based stopping.
#include <array>
#include <cassert>
#include <iostream>
#include <vector>

struct Event { int phase, column, target, good; };
using Lives=std::array<std::vector<Event>,128>;

struct Row {
    int mask, destinations;
    int action[3], next[3][2];
};

std::vector<Row> enumerate() {
    std::vector<Row> rows;
    for (int mask:{0,1,3,7,6,4}) {
        for (int bits=0;bits<64;++bits) {
            Row row{mask,bits,{},{}};
            bool canonical=true;
            for (int j=0;j<3;++j) {
                row.action[j]=mask>>j&1;
                for (int rise=0;rise<2;++rise)
                    row.next[j][rise]=bits>>(2*j+rise)&1;
                // The rise destination on a rest is never read. Keep zero only.
                if (!row.action[j] && row.next[j][1]) canonical=false;
            }
            if (canonical) rows.push_back(row);
        }
    }
    assert(rows.size()==168);
    return rows;
}

void score(const Lives& lives,const Row* table) {
    int net=0,survived=0,ticks=0,meals=0,bad=0,extreme=0;
    int middle[3]={},hit[3]={};
    for (const auto& life:lives) {
        int energy=64,state=0;
        for (const auto& event:life) {
            int j=event.column;
            const auto& row=table[state];
            int gather=row.action[j];
            ++ticks;
            meals+=gather;
            bad+=gather && !event.good;
            if (j==1) {
                ++middle[event.phase];
                hit[event.phase]+=gather==event.target;
            } else {
                extreme+=gather==event.target;
            }
            int old=energy;
            energy-=1+gather;
            if (gather) energy+=event.good ? 8:-8;
            if (energy<=0) break;
            state=row.next[j][energy>old];
        }
        survived+=energy>0;
        net+=energy-64;
    }
    for (int value:{net,survived,ticks,meals,bad,extreme}) std::cout<<' '<<value;
    for (int value:middle) std::cout<<' '<<value;
    for (int value:hit) std::cout<<' '<<value;
}

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    std::array<Lives,2> tasks;
    int task,rep,positive,tick,phase,cue,target,good,decoy;
    while (std::cin>>task) {
        if (!(std::cin>>rep>>positive>>tick>>phase>>cue>>target>>good>>decoy)) return 1;
        if (task<1 || task>2 || rep<0 || rep>=64 || positive<0 || positive>1) return 2;
        auto& v=tasks[task-1][2*rep+positive];
        if (tick!=int(v.size()) || phase<0 || phase>2 || cue< -1 || cue>1) return 3;
        if (target<0 || target>1 || good<0 || good>1 || decoy<0 || decoy>1) return 4;
        v.push_back({phase,cue+1,target,good});
    }
    if (!std::cin.eof()) return 5;
    for (const auto& lives:tasks) for (const auto& path:lives)
        if (path.empty() || path.size()>88) return 6;
    auto rows=enumerate();
    for (const auto& left:rows) for (const auto& right:rows) {
        Row table[]={left,right};
        std::cout<<left.mask<<' '<<left.destinations<<' '<<right.mask<<' '<<right.destinations;
        for (const auto& lives:tasks) score(lives,table);
        std::cout<<'\n';
    }
    return std::cout.flush()?0:7;
}
