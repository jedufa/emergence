#pragma once

// Keep the original laws, initialization, RNG, census serialization and types.
#define main archived_driver
#include "sim.cpp"
#undef main

constexpr int horizon = 128;
inline int transition(Word g, int j, bool rose) {
    return (g >> (12 + 4*j + 2*rose)) & 3;
}

inline bool exact(Word g) {
    // All four labels must be present. The low bit denotes the preferred
    // sign and the high bit predicts reversal across a blank.
    int rows[4], label[4], seen=0;
    for (int i=0; i<4; ++i) {
        rows[i] = (g >> (3*i)) & 7;
        if (rows[i]!=1 && rows[i]!=4) return false;
    }
    for (int i=0; i<4; ++i) {
        int blank = transition(g,3*i+1,false);
        label[i] = (rows[i]==4) + 2*(rows[i]!=rows[blank]);
        seen |= 1<<label[i];
    }
    if (seen!=15) return false;
    for (int i=0; i<4; ++i) {
        int cue = rows[i]==4 ? 1 : -1;
        int j = 3*i+1;
        if (transition(g,j+cue,true)!=i || transition(g,j-cue,false)!=i ||
            label[transition(g,j+cue,false)]!=(label[i]^3) ||
            label[transition(g,j,false)]!=(label[i]^(label[i]>>1))) return false;
    }
    return true;
}
