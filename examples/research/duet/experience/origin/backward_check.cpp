// Synthetic graph fixture only. It never advances an experimental world.
#define main replay_cli
#include "backward.cpp"
#undef main

int main() {
    auto z=std::make_unique<State>(1050000013u,Env{1,1,1,96});
    Graph graph;
    // The first comparison is at node 1. Node 2 inherits an altered
    // chromosome while retaining expression. Node 3 loses expression.
    // Its children take either its other copy (4) or the first strand (5).
    auto add=[&](int parent,int copy,int type,bool changed) {
        Edge e{};
        e.tick=int(graph.nodes.size());
        e.id=1000+e.tick;
        e.type=type;
        e.parent[0]=parent;
        e.copy[0]=copy;
        e.changed[0]=changed;
        graph.nodes.push_back(e);
    };
    add(0,0,2,true);
    add(1,0,2,true);
    add(1,1,0,false);
    add(3,1,2,false);
    add(3,0,2,false);
    graph.first[1]=graph.first[2]=1;
    graph.slots[0]=2;
    graph.slots[1]=4;
    graph.slots[2]=5;
    graph.slots[3]=3;
    for (int j:{0,1,2}) {
        auto& copy=z->agents[j].g.copy[0];
        copy[0]=copy[1]=copy[3]=copy[19]=1;
        copy[6]=-1;
    }
    graph.report(1050000013u,1060000019u,"fixture",*z);
}
