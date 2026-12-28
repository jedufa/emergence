// Fresh observation of the registered world. Leave eligibility, ranking,
// snapshot reconstruction and the entire action screen to the reviewer.
#include "../../../experience/duplication/recurrence/experiment.cpp"

namespace {
constexpr int census_tick = 57596;

struct Review : Loop {
    using Loop::Loop;
    int seen = 0, live = 0;

    void value(const Arena& z, int j, const std::uint8_t* sites, uint2 key,
               int action, bool bad) {
        const auto* header = field<std::uint64_t>(z.w.row, kHeaderOffset);
        if (header[kNextAbsoluteTick] == census_tick) {
            live = header[kActiveCount];
            ++seen;
            const auto uid = field<std::uint64_t>(z.w.row, kAgentIdOffset)[j];
            const auto born = field<std::uint64_t>(z.w.row, kAbsoluteBirthTickOffset)[j];
            const auto age = field<std::uint16_t>(z.w.row, kAgeOffset)[j];
            const auto site = field<std::uint16_t>(z.w.row, kPositionOffset)[j];
            const auto& history = z.record[j];
            assert(uid > 256 && age == history.age && age + born + 1 == census_tick);
            std::cout << uid << ' ' << j << ' ' << born << ' ' << age << ' ' << site
                      << ' ' << action << ' ' << z.env.gain;
            // Directly recompute the basal scores on the native site shadow.
            assert(!(memory::mask & kRandomTies));
            controller_action(sites, j, memory::mask, key);
            for (int v : score_capture) std::cout << ' ' << v;
            for (const auto& strand : z.genes[j].copy) {
                std::cout << ',';
                for (auto v : strand.bases) std::cout << ' ' << int(v);
            }
            std::cout << ',';
            for (int v : z.net[j].h) std::cout << ' ' << v;
            std::cout << ',';
            for (int lag = std::min<int>(128, age); lag; --lag)
                std::cout << ' ' << history.back(lag);
            std::cout << '\n';
        }
        Loop::value(z, j, sites, key, action, bad);
    }
};
}

int main(int argc, char** argv) {
    unsigned seed;
    if (argc != 2 || !(std::cin >> seed)) return 2;
    diagonal::enabled = true;
    gate::duration = 2400;
    auto world = create(seed, bare, true, false, Rule{0,6,24,24,8,false,false,0});
    initialize(*world, seed, true);
    const Habitat env(seed, interleaved, 2, limit, 60);
    auto review = std::make_unique<Review>(argv[1]);
    review->pool = true;
    review->mode = 1;
    Test test;
    test.inspect = true;
    long decisions = 0, paid = 0;
    for (int k = 0; k < 24; ++k) {
        review->q = {};
        const auto batch = play(*world, env, 2400, 144, true, test, *review);
        assert(batch.checks == review->q.audited && review->closed);
        decisions += batch.decisions;
        paid += review->q.paid;
    }
    const auto* header = world->w.header();
    assert(review->seen == review->live);
    assert((header[kNextAbsoluteTick] > census_tick) == (review->seen > 0));
    std::cout << seed << ' ' << header[kNextAbsoluteTick] << ' ' << decisions << ' '
              << header[kBirthCount] << ' ' << header[kActiveCount] << ' ' << paid << '\n';
    keep_state(*world, std::string(argv[1]) + ".end");
    return std::cout.flush() ? 0 : 1;
}
