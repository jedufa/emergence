// Tape draws are generated once, before reading any genomes.
#include "common.hpp"
#include <fstream>
#include <iostream>
#include <vector>

struct Event {
    int cue, roll;
};
using Tape = std::vector<Event>;

Tape make(int i) {
    Stream rng(852314000000ULL+i);
    Tape tape;
    for (int j=0; j<256; ++j) {
        tape.push_back({rng.sign(), -1});
        if (j != 255 && !rng.next(5)) tape.push_back({0,rng.next(16)});
    }
    return tape;
}

void evaluate(const Tape& tape, int i, int q, Genome g) {
    int gains=0, deaths=0, hits=0, assigned=0, correct=0;
    for (int initial : {-1,1}) for (int mode : {0,1}) {
        int state=0, energy=64, sign=initial;
        bool returning=false;
        for (auto event : tape) {
            if (!event.cue) {
                ++assigned;
                mode ^= event.roll < q;
                if (mode) sign *= -1;
            }
            if (energy <= 0) continue;
            Step step = choose(g,state,event.cue,sign);
            if (event.cue && step.take == (event.cue == sign)) {
                ++correct;
                hits += returning;
            }
            returning = !event.cue;
            energy += step.gain;
            state = step.next;
        }
        gains += energy-64;
        deaths += energy<=0;
    }
    std::cout << g << ' ' << q << ' ' << i << ' ' << gains << ' ' << deaths
              << ' ' << hits << ' ' << assigned << ' ' << correct << '\n';
}

int main() {
    std::array<Tape,128> tapes;
    std::ofstream out("tapes.txt");
    for (int i=0; i<128; ++i) {
        tapes[i] = make(i);
        for (auto event : tapes[i])
            out << event.cue << ' ' << event.roll << ' ';
        out << '\n';
    }
    Genome g;
    while (std::cin >> g) {
        if (g>>60 || !allowed(g)) return 1;
        for (int q : {0,1,8}) for (int i=0; i<128; ++i)
            evaluate(tapes[i],i,q,g);
    }
    return !(out.flush() && std::cout.flush() && std::cin.eof());
}
