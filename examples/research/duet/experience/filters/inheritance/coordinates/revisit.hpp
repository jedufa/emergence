// Exploratory short replay, capturing the two sides of each first difference.
struct Point {
    std::string arm;
    int clock, slot;
    unsigned uid;
    std::vector<std::uint8_t> reference;
};
std::vector<Point> requests;
unsigned field_now;
std::string mode_now;

void inspect_choice(Arena& z, uint2 key, int* scores) {
    for (auto& p : requests) {
        const auto step = z.w.header()[kNextAbsoluteTick]+1;
        if (p.clock != int(step)) continue;
        const bool baseline = mode_now == p.arm.substr(0, p.arm.find('_')) + "_IR";
        if (!baseline && mode_now != p.arm) continue;
        int j = p.slot;
        assert(z.w.alive(j) && z.w.ids()[j] == p.uid);
        if (baseline) p.reference.assign(z.w.row, z.w.row + kStateBytes);
        else assert(p.reference.size() == kStateBytes &&
                    std::equal(p.reference.begin(), p.reference.end(), z.w.row));
        alignas(64) std::uint8_t row[kStateBytes];
        std::memcpy(row, z.w.row, kStateBytes);
        for (int site = 0; site < kSites; ++site)
            (void)update_site(row, site, step-1, key, memory::mask, nullptr, false);
        auto* motor = scores + j*kActions;
        const int chosen = controller_action(row, j, memory::mask, key, 0, motor);
        const auto& h = z.record[j];
        std::cerr << "witness," << field_now << ',' << p.arm << ',' << mode_now << ','
                  << step << ',' << j << ',' << p.uid << ',' << chosen << ',' << h.age;
        for (int lag = 1; lag <= std::min(h.age, 6); ++lag)
            std::cerr << (lag == 1 ? ',' : ' ') << h.back(lag);
        if (!h.age) std::cerr << ',';
        for (const auto& strand : z.genes[j].copy) {
            std::cerr << ',' << strand.size;
            for (auto x : strand.bases) std::cerr << ' ' << int(x);
        }
        for (int k = 0; k < kActions; ++k)
            std::cerr << (k == 0 ? ',' : ' ') << motor[k];
        std::cerr << '\n';
    }
}
