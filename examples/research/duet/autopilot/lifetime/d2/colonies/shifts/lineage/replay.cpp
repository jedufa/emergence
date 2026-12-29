// Independent instrumented replay for one archived slow, active pool.
#include "common.hpp"
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <vector>

constexpr int size = 256, pool = 6000001;
struct Record {
    Genome g;
    int parent, born, sign, mode;
    int end = 65537, children = 0;
    char status = 'L'; // Present at the terminal census. End is exclusive.
};
struct Occupant {
    int id, sign, mode, state = 0, energy = 64;
    bool blank = false;
};
struct Colony {
    std::array<Occupant, size> slots{};
    std::vector<Record> lives{{0,0,0,0,0}}; // ID zero reserved for "no parent".
    Stream init{98255150000ULL+pool}, offer{41891380000ULL+pool};
    Stream space{55172900000ULL+pool}, mutate{59571130000ULL+pool};
    Stream signs{81385000000ULL+pool}, modes{74199000000ULL+pool};
    int died=0, displaced=0, actions=0, gaps=0, flips=0, edited=0;
    int upper=0, losses=0, harvests=0;

    Occupant birth(Genome g, int parent, int tick) {
        int id = int(lives.size());
        int sign = signs.sign();
        int mode = signs.next(2);
        lives.push_back({g,parent,tick,sign,mode});
        return {id,sign,mode};
    }

    Colony() {
        constexpr int options[]{0,1,3,7,6,4};
        for (auto& x : slots) {
            int a = options[init.next(6)];
            int b = options[init.next(6)];
            int code = init.next(4096);
            Genome g = a + 8*b + 64*a + 512*b;
            for (int i=0; i<12; ++i) {
                Genome bit = (code >> i) & 1;
                g |= bit << (12+2*i);
                g |= bit << (36+2*i);
            }
            x = birth(g, 0, 0);
        }
    }

    void remove(int id, int t, char cause) {
        assert(id && lives[id].status == 'L');
        lives[id].status = cause;
        lives[id].end = t;
    }

    void advance(int t, const std::set<int>& watch, std::ostream& log) {
        std::vector<int> vacant;
        std::vector<Occupant> queue;
        for (int j=0; j<size; ++j) {
            Occupant& x = slots[j];
            if (!x.id) {
                vacant.push_back(j);
                continue;
            }
            Genome g = lives[x.id].g;
            ++actions;
            upper += x.state >= 2;
            int cue = 0;
            if (x.blank) {
                ++gaps;
                if (modes.next(16)==0) {
                    x.mode ^= 1;
                    ++flips;
                }
                if (x.mode) x.sign *= -1;
                x.blank = false;
            } else {
                cue = offer.sign();
                x.blank = offer.next(5)==0;
            }
            Step step = choose(g,x.state,cue,x.sign);
            harvests += step.take;
            losses += step.gain == -10;
            const int pre = x.state;
            int child = 0;
            x.energy += step.gain;
            if (x.energy > 0) x.state = step.next;
            if (x.energy >= 128) {
                x.energy -= 64;
                ++lives[x.id].children;
                if (mutate.next(4)==0) {
                    Genome candidate = g ^ (Genome(1) << mutate.next(60));
                    if (allowed(candidate)) {
                        g = candidate;
                        ++edited;
                    }
                }
                queue.push_back(birth(g,x.id,t));
                child = queue.back().id;
            }
            if (!watch.empty() && watch.count(x.id)) {
                log << x.id << ' ' << t << ' ' << j << ' ' << cue << ' ' << x.sign
                    << ' ' << x.mode << ' ' << pre << ' ' << step.take << ' '
                    << step.gain << ' ' << x.state << ' ' << x.energy << ' ' << child << '\n';
            }
            if (x.energy <= 0) {
                ++died;
                remove(x.id,t,'D');
                x.id = 0;
                vacant.push_back(j);
            }
        }
        // All parents have acted. Children can displace earlier siblings
        // in this queue, including other newborns which never got a turn.
        for (auto x : queue) {
            int dest;
            if (vacant.empty()) {
                dest = space.next(size);
                remove(slots[dest].id,t,'X');
                ++displaced;
            } else {
                int i = space.next(int(vacant.size()));
                dest = vacant[i];
                vacant[i] = vacant.back();
                vacant.pop_back();
            }
            slots[dest] = x;
        }
    }

    void census(int cut, std::ostream& draws) {
        std::map<Genome,int> hist;
        std::vector<int> resident;
        for (const auto& x : slots) if (x.id) {
            resident.push_back(x.id);
            ++hist[lives[x.id].g];
        }
        Stream rank(93991300000ULL+pool+10000000ULL*cut);
        int n = int(resident.size());
        assert(n>0 && int(lives.size())-1-died-displaced==n);
        int pos = rank.next(n);
        int id = resident[pos];
        draws << cut << ' ' << id << '\n';
        std::cout << pool << " 1 1 " << cut << ' ' << cut << ' ' << n << ' '
                  << lives.size()-1-size << ' ' << died << ' ' << displaced << ' '
                  << actions << ' ' << gaps << ' ' << flips << ' ' << edited << ' '
                  << upper << ' ' << losses << ' ' << harvests << ' ' << pos << ' '
                  << std::hex << lives[id].g;
        for (auto [g,count] : hist)
            std::cout << ' ' << std::hex << g << ',' << std::dec << count;
        std::cout << '\n';
    }
};

int main(int argc, char** argv) {
    Colony colony;
    std::set<int> watch;
    for (int i=1; i<argc; ++i) watch.insert(std::stoi(argv[i]));
    std::ofstream logs("observed.txt"), draws("draws.txt");
    int tick=0;
    for (int cut : {4096,16384,65536}) {
        while (tick < cut) colony.advance(++tick,watch,logs);
        colony.census(cut,draws);
    }
    if (watch.empty()) {
        std::ofstream out("lives.txt");
        for (std::size_t id=1; id<colony.lives.size(); ++id) {
            auto& x = colony.lives[id];
            out << id << ' ' << x.g << ' ' << x.parent << ' ' << x.born << ' '
                << x.end << ' ' << x.status << ' ' << x.children << ' '
                << x.sign << ' ' << x.mode << '\n';
        }
        if (!out.flush()) return 1;
    }
    return !(logs.flush() && draws.flush() && std::cout.flush());
}
