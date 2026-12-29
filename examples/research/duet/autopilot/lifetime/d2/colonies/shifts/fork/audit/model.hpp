#pragma once
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

// Independent colony accounting. No simulator headers or generated sources.
using Number=std::uint64_t;
using Engine=std::mt19937_64;
constexpr int size_world=256;
constexpr int legal_masks[]={0,1,3,7,6,4};

int pick(Engine& source,int n,Number value) {
    const Number cutoff=(std::numeric_limits<Number>::max()%n+1)%n;
    while (value<cutoff) value=source();
    return int(value%n);
}
int pick(Engine& source,int n) { return pick(source,n,source()); }
int sign_draw(Engine& source) { return pick(source,2)?1:-1; }
int mutation(Engine& source) { return pick(source,4)?-1:pick(source,60); }

struct Item {
    Number g;
    int food,rule,state=0,energy=64,blank=0;
};
using World=std::array<Item,size_world>;
int mask(Number g,int s) { return (g>>(3*s))%8; }
bool valid(Number g) {
    for (int s=0;s<4;s++) if (mask(g,s)==2 || mask(g,s)==5) return false;
    return g<(Number(1)<<60);
}
Number inherit(Number g,int locus) {
    if (locus<0) return g;
    const auto candidate=g^(Number(1)<<locus);
    return valid(candidate)?candidate:g;
}
bool takes(const Item& x,int cue) { return mask(x.g,x.state)&(1<<(1+cue)); }
int later(Number g,int s,int cue,bool rise) {
    Number block=g>>(12+12*s);
    return (block>>(4*(cue+1)+2*int(rise)))%4;
}
int apply(Item& x,int cue) {
    bool act=takes(x,cue);
    int delta=-1;
    if (act) delta+=(cue==x.food?7:-9);
    x.energy+=delta;
    if (x.energy>0) x.state=later(x.g,x.state,cue,delta>0);
    return delta;
}

// Find a bijection from raw states to (mode, preference) by solving all edges.
int label_map(Number g) {
    int pos=0;
    for (int s=0;s<4;s++) {
        if (mask(g,s)!=1 && mask(g,s)!=4) return -1;
        pos+=mask(g,s)==4;
    }
    if (pos!=2) return -1;
    std::array<int,4> permutation={0,1,2,3};
    do {
        int packed=0;
        bool pass=true;
        for (int s=0;s<4 && pass;s++) {
            int v=permutation[s];
            int cue=v%2?1:-1;
            packed+=v<<(2*s);
            pass=mask(g,s)==(cue==1?4:1)
                 && permutation[later(g,s,0,false)]==(v>=2?v^1:v)
                 && permutation[later(g,s,cue,false)]==3-v
                 && later(g,s,cue,true)==s && later(g,s,-cue,false)==s;
        }
        if (pass) return packed;
    } while (std::next_permutation(permutation.begin(),permutation.end()));
    return -1;
}
int label(int key,int s) {
    assert(key>=0);
    return (key>>(2*s))%4;
}
