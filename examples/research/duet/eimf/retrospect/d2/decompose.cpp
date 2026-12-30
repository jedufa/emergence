// Causal decomposition of the four-row D2 tracker across 9 single-mechanism
// arms, preserving exact archived physics, RNG streams, update order, and
// undo-control bit-exactness. Reuses pinned sim.cpp, source.hpp, and trial.cpp.
//
// Input (argv[1] = "pilot" | "fresh", argv[2] = donor, argv[3] = target,
//        argv[4] = "normal" | "held", optional argv[5] = repeats (default 16)):
//
// Output:
//   - 12 census lines (6 from uninstrumented simulate, 6 from history())
//   - F <donor> <target> <gain_id> ... (or F <donor> <target> 0 if no gain)
//   - A <arm_names...> (9 words for this gain: intact, parent, silent,
//     never_flip, always_flip, freeze_v, freeze_p, no_harm_update, taster)
//   - T <arm_idx> <obs_steps> <refusals> <gathers> <gains> <harms> <blanks>
//     <edge_v_harm> <edge_p_harm> <edge_p_blank> <first_diff_step>
//     <first_diff_delta> <net_energy_intact_minus_arm>
//   - Y <age_tick> <rep> <9 * 6 ints: (f512 c512 r512 f4096 c4096 r4096)> <undo_live>
//
// For pilot mode, donor is in [6000256, 6000511], target = donor - 256.
// For fresh mode, donor = 19075024 + i, target = 19074000 + i (disjoint from
// historical 6000000..6000511, 7000000..7001023, and prior fresh 18074000..18076047).
// No diagnostic signal ever affects the birth, mutation, or death process.

#include "source.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>

// Instrument trial.cpp for optional fixed-inheritance (hold_family) mode
// while preserving identical RNG draws in every arm.
static bool hold_family = false;

#define main historical_trials
#include "trial.cpp"
#undef main

namespace {

constexpr int kArms = 9;
constexpr int kFullFollow = 4096;

struct Labels {
    std::array<int, 4> p{};
    std::array<int, 4> v{};
    std::array<int, 4> inv{}; // inv[p + 2*v] -> raw row
};

Labels decode_labels(Word g) {
    Labels L;
    int seen = 0;
    for (int r = 0; r < 4; ++r) {
        int act = (g >> (3 * r)) & 7;
        assert(act == 1 || act == 4);
        L.p[r] = (act == 4);
        int blank_dest = transition(g, 3 * r + 1, false);
        int blank_act = (g >> (3 * blank_dest)) & 7;
        L.v[r] = (act != blank_act);
        int idx = L.p[r] + 2 * L.v[r];
        assert(!(seen & (1 << idx)));
        seen |= (1 << idx);
        L.inv[idx] = r;
    }
    assert(seen == 15);
    return L;
}

// Re-encode a 4-row D2 word from the tracker's raw-row labeling while
// preserving unreachable rose=1 bits from the original word.
// mode:
//   0 = intact (check round-trip == g)
//   3 = never_flip (on blank: p' = p; keeps harm p^1, v^1)
//   4 = always_flip (on blank: p' = p^1; keeps harm p^1, v^1)
//   5 = freeze_v (on harm: p' = p^1, v' = v; keeps blank p^v)
//   6 = freeze_p (on harm: p' = p, v' = v^1; keeps blank p^v)
//   7 = no_harm_update (on harm: p' = p, v' = v; keeps blank p^v)
Word encode_variant(Word orig, const Labels& L, int mode) {
    Word w = 0;
    for (int r = 0; r < 4; ++r) {
        int p = L.p[r], v = L.v[r];
        w |= Word(p ? 4 : 1) << (3 * r);
        for (int si = 0; si < 3; ++si) {
            for (int rose = 0; rose < 2; ++rose) {
                int j = 3 * r + si;
                int dest = -1;
                if (si == 1) {
                    if (rose == 1) {
                        dest = (orig >> (12 + 4 * j + 2)) & 3;
                    } else {
                        int np = (mode == 3) ? p : (mode == 4) ? (p ^ 1) : (p ^ v);
                        dest = L.inv[np + 2 * v];
                    }
                } else {
                    int offer_p = (si == 2);
                    int eat = (offer_p == p);
                    if (!eat && rose == 1) {
                        dest = (orig >> (12 + 4 * j + 2)) & 3;
                    } else if (eat && rose == 0) {
                        int np = p, nv = v;
                        if (mode == 0 || mode == 3 || mode == 4) { np = p ^ 1; nv = v ^ 1; }
                        else if (mode == 5) { np = p ^ 1; nv = v; }
                        else if (mode == 6) { np = p; nv = v ^ 1; }
                        else if (mode == 7) { np = p; nv = v; }
                        dest = L.inv[np + 2 * nv];
                    } else {
                        dest = L.inv[p + 2 * v];
                    }
                }
                w |= Word(dest) << (12 + 4 * j + 2 * rose);
            }
        }
    }
    return w;
}

// Construct a matched 2-row taster starting with the tracker's initial p0.
// Row 0 = prefer p0, Row 1 = prefer 1-p0, Row 2 = taste-both (entered on blank).
// Action patterns: A-only=1, B-only=4, A-and-B=5 (bit 0=A, bit 1=blank=0, bit 2=B).
Word encode_taster(int p0) {
    // r0 -> prefer p0 (1 if p0==0 else 4)
    // r1 -> prefer 1-p0 (4 if p0==0 else 1)
    // r2 -> gather both A and B (legal pattern 7 = 0b111; pattern 5 is illegal in valid())
    // r3 -> unused (0), mirror r0
    int act[4] = {p0 ? 4 : 1, p0 ? 1 : 4, 7, 0};
    Word w = 0;
    for (int r = 0; r < 4; ++r) {
        w |= Word(act[r]) << (3 * r);
        for (int si = 0; si < 3; ++si) {
            for (int rose = 0; rose < 2; ++rose) {
                int j = 3 * r + si;
                int dest = 0;
                if (r == 3) {
                    dest = 0;
                } else if (si == 1) {
                    dest = 2;
                } else {
                    int offer_p = (si == 2);
                    int eat = (r == 2) || (r == 0 && offer_p == p0) || (r == 1 && offer_p != p0);
                    if (eat) {
                        int pref_after = rose ? offer_p : (offer_p ^ 1);
                        dest = (pref_after == p0) ? 0 : 1;
                    } else {
                        dest = r;
                    }
                }
                w |= Word(dest) << (12 + 4 * j + 2 * rose);
            }
        }
    }
    assert(valid(w));
    return w;
}

// Detached single-individual encounter-tape replay using the recipient's
// matched food/regime stream starting from the introduced newborn state.
// Records the exact causal chain without feeding back into any living world.
void trace_tape(const Gain& g, const std::array<Word, kArms>& arms, int arm_idx,
                int host_seed, int tape_idx) {
    Streams s = Streams::fresh(host_seed, tape_idx);
    // Generate a 512-step encounter tape with the exact D2 food/regime dynamics.
    struct Step { int cue; int sign; };
    std::array<Step, follow> tape{};
    int sign = g.baby.sign;
    int rule = g.baby.rule;
    bool gap = false;
    for (int t = 0; t < follow; ++t) {
        int cue = 0;
        if (gap) {
            gap = false;
            int change = s.regimes(16) < 1;
            rule ^= change;
            if (rule) sign = -sign;
        } else {
            cue = 2 * s.food(2) - 1;
            gap = s.food(5) == 0;
        }
        tape[t] = {cue, sign};
    }

    auto run_copy = [&](Word w, int& total_net, int& gathers, int& gains, int& harms,
                        int& blanks, int& refusals, int& edge_v_harm, int& edge_p_harm,
                        int& edge_p_blank, std::array<int, follow>& actions,
                        std::array<int, follow>& nets) {
        int state = 0;
        int energy = g.baby.energy;
        total_net = gathers = gains = harms = blanks = refusals = 0;
        edge_v_harm = edge_p_harm = edge_p_blank = 0;
        int alive = 1;
        int steps = 0;
        for (int t = 0; t < follow; ++t) {
            if (!alive) { actions[t] = -1; nets[t] = 0; continue; }
            ++steps;
            int cue = tape[t].cue;
            int bit = 3 * state + 1 + cue;
            int gather = (w >> bit) & 1;
            int net = -1 - gather + gather * (tape[t].sign == cue ? 8 : -8);
            actions[t] = gather;
            nets[t] = net;
            total_net += net;
            energy += net;
            if (cue == 0) {
                ++blanks;
            } else if (gather) {
                ++gathers;
                if (net > 0) ++gains;
                else ++harms;
            } else {
                ++refusals;
            }
            if (energy <= 0) { alive = 0; continue; }
            int next_state = transition(w, bit, net > 0);
            if (arm_idx == 0) {
                Labels L = decode_labels(arms[0]);
                if (cue == 0 && L.v[state]) ++edge_p_blank;
                if (cue != 0 && gather && net <= 0) {
                    ++edge_v_harm;
                    ++edge_p_harm;
                }
            } else if (arm_idx >= 3 && arm_idx <= 7) {
                Labels L = decode_labels(arms[0]);
                if (cue == 0 && L.v[state]) ++edge_p_blank;
                if (cue != 0 && gather && net <= 0) {
                    if (arm_idx != 5 && arm_idx != 7) ++edge_v_harm;
                    if (arm_idx != 6 && arm_idx != 7) ++edge_p_harm;
                }
            }
            state = next_state;
        }
        return steps;
    };

    std::array<int, follow> a0{}, n0{}, ai{}, ni{};
    int t0, g0, gn0, h0, b0, r0, ev0, ep0, eb0;
    int ti, gi, gni, hi, bi, ri, evi, epi, ebi;
    run_copy(arms[0], t0, g0, gn0, h0, b0, r0, ev0, ep0, eb0, a0, n0);
    int steps = run_copy(arms[arm_idx], ti, gi, gni, hi, bi, ri, evi, epi, ebi, ai, ni);
    int first_diff = -1;
    int first_delta = 0;
    for (int t = 0; t < follow; ++t) {
        if (a0[t] != ai[t] && a0[t] >= 0 && ai[t] >= 0) {
            first_diff = t + 1;
            first_delta = n0[t] - ni[t];
            break;
        }
    }
    std::cout << "T " << arm_idx << ' ' << steps << ' ' << ri << ' ' << gi << ' '
              << gni << ' ' << hi << ' ' << bi << ' ' << evi << ' ' << epi << ' '
              << ebi << ' ' << first_diff << ' ' << first_delta << ' ' << (t0 - ti) << '\n';
}

void measure_arm(Pool p, Streams s, const Gain& g, Word word, bool held) {
    hold_family = held;
    introduce(p, g.actual.slot, g, word);
    run(p, s, follow, true);
    auto short_term = p.measure();
    std::cout << short_term;
    if (short_term.family) run(p, s, kFullFollow - follow, true);
    std::cout << p.measure();
    hold_family = false;
}

void run_pair(int donor, int target, bool held, int reps) {
    simulate(donor, 1, 1);
    simulate(target, 1, 1);
    Gain g;
    Stages backgrounds;
    auto last = history(donor, &g, nullptr);
    history(target, nullptr, &backgrounds);
    std::cout << "F " << donor << ' ' << target << ' ' << g.id;
    if (!g.id) { std::cout << '\n'; return; }
    Word neutral = silent(g.original);
    std::cout << ' ' << g.parent << ' ' << g.born << ' ' << g.original << ' '
              << g.baby.g << ' ' << neutral << ' ' << g.baby.sign << ' ' << g.baby.rule
              << ' ' << g.actual.slot << ' ' << g.actual.options << ' ' << g.actual.retained()
              << ' ' << g.other.slot << ' ' << g.other.retained()
              << ' ' << g.end << ' ' << g.reason << ' ' << g.overwritten_by
              << g.after << last << '\n';

    Labels L = decode_labels(g.baby.g);
    Word roundtrip = encode_variant(g.baby.g, L, 0);
    assert(roundtrip == g.baby.g);
    int p0 = L.p[0];
    std::array<Word, kArms> arms = {
        g.baby.g,
        g.original,
        neutral,
        encode_variant(g.baby.g, L, 3),
        encode_variant(g.baby.g, L, 4),
        encode_variant(g.baby.g, L, 5),
        encode_variant(g.baby.g, L, 6),
        encode_variant(g.baby.g, L, 7),
        encode_taster(p0),
    };
    std::cout << "A";
    for (Word w : arms) std::cout << ' ' << w;
    std::cout << '\n';

    if (!backgrounds[0].live || !backgrounds[2].live) return;

    // Detached single-individual causal-chain trace on tape 0 for all 9 arms.
    for (int k = 0; k < kArms; ++k) {
        trace_tape(g, arms, k, donor, 0);
    }

    for (int age : {0, 2}) {
        const auto& p = backgrounds[age];
        for (int r = 0; r < reps; ++r) {
            Streams tape = Streams::fresh(donor, r);
            std::cout << "Y " << p.tick << ' ' << r;
            for (int k = 0; k < kArms; ++k) {
                measure_arm(p, tape, g, arms[k], held);
            }
            hold_family = false;
            std::cout << ' ' << control(p, tape, g.actual.slot, g) << '\n';
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5 || argc > 6) return 1;
    std::string mode = argv[1];
    int donor = std::stoi(argv[2]);
    int target = std::stoi(argv[3]);
    std::string inh = argv[4];
    int reps = (argc == 6) ? std::stoi(argv[5]) : 16;
    if (reps < 1 || reps > 32) return 1;
    if (mode != "pilot" && mode != "fresh") return 1;
    if (inh != "normal" && inh != "held") return 1;
    if (mode == "pilot") {
        if (donor < 6000256 || donor >= 6000512 || target != donor - 256) return 1;
    } else {
        if (donor < 19075024 || donor >= 19076048 || target != donor - 1024) return 1;
    }
    std::ios::sync_with_stdio(false);
    run_pair(donor, target, inh == "held", reps);
    return !std::cout.flush();
}
