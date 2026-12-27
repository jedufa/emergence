// Included inside the W32 kernel for the standalone study only. No global
// mutable state. Events, genes, weather, and held-out cues have separate RNG domains.
__device__ __forceinline__ std::uint64_t test_tick(const Case& c) {
    return c.prefix + c.ticks * 3 / 4;
}

// Non-cryptographic fingerprint for matching branches and CPU/GPU replay.
// Hash all bytes as words. The type sizes, alignment and byte order are fixed.
__device__ std::uint64_t week_digest(const void* ptr, int bytes, std::uint64_t h = 14695981039346656037ull) {
    const auto* words = reinterpret_cast<const std::uint64_t*>(ptr);
    for (int j = 0; j < bytes / 8; ++j)
        h = (h ^ words[j]) * 1099511628211ull;
    return h;
}

__device__ void week_boundary(Overlay* s, std::uint8_t* row, std::uint64_t tick) {
    const auto* header = field<std::uint64_t>(row, kHeaderOffset);
    const auto digest = week_digest(row, row_bytes);
    if (tick != unsigned(s->item.prefix)) {
        s->train_alive = unsigned(header[kActiveCount]);
        // Exclude the arm identifier, include weather, metrics, cell state and ancestry.
        s->fork_hash = week_digest(s->onset, sizeof(Overlay) - 64, digest);
        return;
    }
    s->prefix_hash = digest;
    s->start_alive = unsigned(header[kActiveCount]);
    s->baseline_births = header[kBirthCount];
    const int arm = s->item.arm;
    if (arm < 5 || (arm > 7 && arm < 14)) return;
    const auto* alive = field<std::uint32_t>(row, kAliveWordsOffset);
    const uint2 key = rng_tick_key(header, tick);
    int left = s->start_alive;
    int needed = (left + 15) / 16;
    for (int j = 0; j < kCapacity; ++j) if (is_alive(alive, j)) {
        auto& m = s->agent[j];
        if (arm >= 14) {
            // Sum across two copies gives unit input and retention, zero output.
            m.genes[0][0] = m.genes[0][1] = 1;
        } else {
            const unsigned r = counter_rng32(key, 0x71ce01u, j, 0, 0);
            if (int(__umulhi(r, unsigned(left))) < needed) {
                m.marker = 1;
                ++s->copies0;
                --needed;
            }
            --left;
        }
    }
}

// Local, asynchronous warnings. Perishable access never destroys standing
// stocks. A missed window still closes. The next warning has an independent sign.
__device__ void week_site(Overlay* s, std::uint8_t* row, int site, uint2 key, std::uint64_t tick) {
    if (tick < unsigned(s->item.prefix)) return;
    const bool first = tick == unsigned(s->item.prefix);
    if (first || tick >= s->due[site] + unsigned(s->item.duration)) {
        const auto draw = counter_rng4x32(key, 0x71ce02u, site, 0, 0);
        s->onset[site] = unsigned(tick);
        s->due[site] = unsigned(tick) + 2 + (draw.x & 3u);
        s->truth[site] = draw.y & 1u;  // 1 means spoiled
        s->noise[site] = draw.z & 1u;
    }
    const bool risk = tick >= s->due[site];
    s->spoiled[site] = risk ? s->truth[site] : 0;
}

__device__ __forceinline__ int gene(const Cell& m, int i) {
    return int(m.genes[0][i]) + int(m.genes[1][i]);
}

__device__ __forceinline__ int renew_hidden(int h, const Cell& m) {
    return clamp_int(gene(m, 1) * h, -8, 8);
}

__device__ __forceinline__ bool allow_read(const Cell& m, int hidden) {
    return gene(m, 2) * hidden + gene(m, 3) > 0;
}

__device__ int week_offset(Overlay* s, std::uint8_t* row, int j, uint2 key, std::uint64_t tick) {
    const auto c = s->item;
    if (tick < unsigned(c.prefix)) return 0;
    auto& m = s->agent[j];
    auto& z = s->counts[j];
    ++z.decisions;
    const auto site = field<std::uint16_t>(row, kPositionOffset)[j];
    auto& energy = field<std::int16_t>(row, kEnergyOffset)[j];
    if (c.fee && (tick - c.prefix + 1) % c.fee == 0) --energy;
    const bool test = tick >= test_tick(c);
    // All information reaches the agent only at announcement. Switching the
    // input in test never edits a sign already encoded during training.
    if (s->onset[site] == tick) {
        const bool noisy = c.arm == 3 || c.arm == 7 || c.arm == 12 || (c.arm == 11 && test);
        const int sign = (noisy ? s->noise[site] : s->truth[site]) ? -1 : 1;
        m.announcement = unsigned(tick);
        m.site = site;
        m.hidden = c.arm < 8 ? sign : (c.arm == 13 ? 0 : gene(m, 0) * sign);
    } else if (c.arm >= 8) {
        m.hidden = renew_hidden(m.hidden, m);
    }
    if (tick < s->due[site]) {
        // Codes above 1000 precommit a common hard final environment.
        const int gap = c.gap > 1000 ? (test ? 850 : c.gap - 1000) : c.gap;
        const auto closed = gap && __umulhi(counter_rng32(key, 0x71ce03u, site, 0, 0),
                                             1000u) < unsigned(gap);
        return closed ? -1000000 : 0;
    }
    ++z.opportunities;
    const bool seen = m.site == site && m.announcement == s->onset[site];
    bool permit = false;
    if (c.arm == 1) permit = true;
    if (c.arm == 4) permit = energy <= 12;
    if (seen && (c.arm == 2 || c.arm == 3 ||
                 ((c.arm == 6 || c.arm == 7) && m.marker))) {
        ++z.reads;
        permit = m.hidden > 0;
    }
    if (c.arm >= 8 && seen) {
        ++z.reads;
        int h = m.hidden;
        if (test && (c.arm == 9 || c.arm == 15)) h = 0;
        if (test && c.arm == 10) h = -h;
        permit = allow_read(m, h);
    }
    // A warning can only lift a veto. The ordinary policy still has to gather.
    z.skips += !permit;
    return permit ? 0 : -1000000;
}

__device__ void week_action(Overlay* s, std::uint8_t* row, int j, int action, std::uint64_t tick) {
    if (action != 5 || tick < unsigned(s->item.prefix)) return;
    const auto site = field<std::uint16_t>(row, kPositionOffset)[j];
    if (tick >= s->due[site]) {
        ++s->counts[j].attempts;
        s->counts[j].bad += s->spoiled[site];
    }
}

__device__ void week_birth(Overlay* s, std::uint8_t* row, int a, int b, int child,
                           uint2 key, std::uint64_t tick) {
    if (tick < unsigned(s->item.prefix)) return;
    const bool test = tick >= test_tick(s->item);
    // Each slot can be in at most one mutual pair per tick. No newborn can
    // be a parent that tick. Parent and child writers are therefore disjoint.
    for (int k = 0; k < 2; ++k) {
        const int j = k ? b : a;
        auto& p = s->agent[j];
        if (p.cohort && !p.reproduced) {
            ++s->counts[j].breeders;
            s->counts[j].test_breeders += p.cohort == 2;
            p.reproduced = 1;
        }
    }
    auto& z = s->counts[child];
    ++z.births;
    z.test_births += test;
    auto& m = s->agent[child];
    m = Cell{};
    m.site = -1;
    m.cohort = test ? 2 : 1;
    const int arm = s->item.arm;
    if (arm < 5) return;
    const auto uid = field<std::uint64_t>(row, kAgentIdOffset)[child];
    const auto pick = counter_rng32(key, 0x71ce04u, uid, 0, 0);
    for (int h = 0; h < 2; ++h) {
        const auto& p = s->agent[h ? b : a];
        const int copy = (pick >> h) & 1u;
        if (arm < 8) {
            m.marker |= ((p.marker >> copy) & 1u) << h;
        } else {
            const auto v = counter_rng4x32(key, 0x71ce05u, uid, h, 0);
            const unsigned draws[] = {v.x, v.y, v.z, v.w};
            for (int i = 0; i < 4; ++i) {
                int value = p.genes[copy][i];
                if (!test && (draws[i] & 15u) == 0) {
                    const int next = clamp_int(value + ((draws[i] & 16u) ? 1 : -1), -4, 4);
                    z.mutations += next != value;
                    value = next;
                }
                m.genes[h][i] = value;
            }
        }
    }
}
