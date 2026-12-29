// Include only in a disposable build of the D5 CPU recurrence route.
// Pass the ordinary newborn after the usual frozen donation checks.
// Neither a parent nor a native world buffer is writable through this API.
#pragma once
#ifdef NDEBUG
#error "Pairing checks require assertions"
#endif
namespace pairing {
using namespace draw;
enum class Arm { ordinary, sham, intact };

inline unsigned selector(uint2 key, std::uint64_t uid) {
    return counter_rng32(key, 0x71d4feu, uid, 0, 0) & 1u;
}

inline bool eligible(std::uint64_t completed, int a, int b, int child) {
    return completed > 57600 && completed <= 64800 && a == b && a == child;
}

// A true return denotes installation, even if the sequences did not change.
inline bool install(Arm arm, std::uint64_t completed, unsigned pick,
                    const Pair& a, const Descent& marks_a,
                    const Pair& b, const Descent& marks_b,
                    Pair& child, Descent& marks, Circuit& net) {
    assert(pick <= 1 && (arm == Arm::ordinary || arm == Arm::sham || arm == Arm::intact));
    assert(&child != &a && &child != &b && &marks != &marks_a && &marks != &marks_b);
    assert(diagonal::enabled && marks.twin == -1 && child.size() == net.size());
    assert(std::all_of(net.h.begin(), net.h.end(), [](int x) { return x == 0; }));
    if (arm == Arm::ordinary || !eligible(completed, a.size(), b.size(), child.size())) return false;

    const int width = child.size();
    // Take value copies even for sham. Copying Pair also preserves both
    // strands' silent counters. The parental duplication check is not inherited.
    const Pair source = arm == Arm::sham ? child : (pick ? b : a);
    const Descent tags = arm == Arm::sham ? marks : (pick ? marks_b : marks_a);
    child = source;
    for (int i : {0, 1}) marks.side[i] = tags.side[i];
    net.express(child, false);
    assert(net.size() == width && marks.twin == -1);
    return true;
}
}
