"""D5 PROSPECTIVE.md power audit, endpoint gate, and bounded native 3-arm rehearsal.

Preserves PROSPECTIVE.md and pairing/pilot/operation.hpp untouched. Runs only on
1-2 tiny rehearsal seeds in a temporary directory and never launches 512 origins.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import resource
import subprocess
import tempfile
import time

from tools.assist import power as assist_power
from .pilot import run as pilot_run

HERE = Path(__file__).resolve().parent
PROSPECTIVE_PATH = HERE / "PROSPECTIVE.md"
EXPECTED_PROSPECTIVE_SHA256 = "db3e8e0ebabe116e5c3b0dfdf929175b7f61b3864e6d340c6bc07a9383b59da0"
ASSIGNED_ORIGINS = 512
MIN_INFORMATIVE_RATE = 0.05
MIN_INFORMATIVE_ORIGINS = math.ceil(ASSIGNED_ORIGINS * MIN_INFORMATIVE_RATE)  # 26
PRACTICAL_TARGET_SHARE = 0.60
NON_TIE_RATES = (0.02, 0.05, 0.10, 0.15, 0.20)
DEFAULT_REHEARSAL_SEEDS = (2937091394,)
EXECUTION_METADATA_SEED_KEYS = ("wall_seconds", "cpu_seconds_parent_note")


def _canonical_sha256(obj: dict) -> str:
    raw = json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("ascii")
    return sha256(raw).hexdigest()


def extract_scientific_payload(report: dict) -> dict:
    """Extract strictly deterministic scientific fields from a rehearsal report.

    Excludes compile/run timings, RSS, binary size, and digest envelopes so
    scientific_sha256 is byte-identical across repeated runs.
    """
    per_seed = [
        {k: v for k, v in row.items() if k not in EXECUTION_METADATA_SEED_KEYS}
        for row in report["per_seed_results"]
    ]
    extrap = report["extrapolation_only_512_origins"]
    return {
        "protocol": report["protocol"],
        "execution_authority": report["execution_authority"],
        "launched_512_origins": report["launched_512_origins"],
        "prospective_sha256": report["prospective_sha256"],
        "operation_hpp_sha256": report["operation_hpp_sha256"],
        "per_seed_results": per_seed,
        "extrapolation_only_512_origins": {
            "status": extrap["status"],
            "estimated_uncompressed_checkpoint_bytes": extrap["estimated_uncompressed_checkpoint_bytes"],
        },
        "power_audit": report["power_audit"],
    }


def compute_scientific_sha256(report: dict) -> str:
    """Compute canonical SHA-256 over the scientific subset of a rehearsal report."""
    return _canonical_sha256(extract_scientific_payload(report))

REHEARSAL_CPP = r'''
#include "../../../../experience/duplication/recurrence/experiment.cpp"
#include "operation.hpp"
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <sstream>

namespace {
using namespace pairing;

struct PairSnap {
    int size[2]{};
    std::array<Allele, length(6)> bases[2]{};
    int silent[states][2]{};
};

PairSnap capture_pair(const Pair& p) {
    PairSnap s;
    for (int i : {0, 1}) {
        s.size[i] = p.copy[i].size;
        const int n = std::min(int(length(6)), int(p.copy[i].bases.size()));
        for (int k = 0; k < n; ++k) s.bases[i][k] = p.copy[i].bases[k];
        for (int q = 0; q < states; ++q) s.silent[q][i] = p.silent[q][i];
    }
    return s;
}

bool same_pair_snap(const PairSnap& a, const PairSnap& b) {
    for (int i : {0, 1}) {
        if (a.size[i] != b.size[i]) return false;
        if (a.bases[i] != b.bases[i]) return false;
        for (int q = 0; q < states; ++q) if (a.silent[q][i] != b.silent[q][i]) return false;
    }
    return true;
}

bool same_pair_obj(const Pair& a, const Pair& b) {
    return same_pair_snap(capture_pair(a), capture_pair(b));
}

bool same_marks(const Descent& a, const Descent& b) {
    return a.twin == b.twin && a.side[0] == b.side[0] && a.side[1] == b.side[1];
}

template<class T>
void write_pod(std::FILE* out, const T& value) {
    if (std::fwrite(&value, sizeof(T), 1, out) != 1) { std::fprintf(stderr, "write_pod failed\n"); std::abort(); }
}

template<class T>
void read_pod(std::FILE* in, T& value) {
    if (std::fread(&value, sizeof(T), 1, in) != 1) { std::fprintf(stderr, "read_pod failed\n"); std::abort(); }
}

void write_bytes(std::FILE* out, const void* ptr, std::size_t n) {
    if (n && std::fwrite(ptr, 1, n, out) != n) { std::fprintf(stderr, "write_bytes failed n=%zu\n", n); std::abort(); }
}

void read_bytes(std::FILE* in, void* ptr, std::size_t n) {
    if (n && std::fread(ptr, 1, n, in) != n) { std::fprintf(stderr, "read_bytes failed n=%zu\n", n); std::abort(); }
}

struct RehearsalObs : Loop {
    Arm arm = Arm::ordinary;
    bool active_rehearsal = false;
    bool window_open_check = false;
    long eligible_births = 0;
    long installed_ops = 0;
    long changed_pairs = 0;
    long post_window_overrides = 0;
    long slot_reuses = 0;
    long selector_zero = 0;
    long selector_one = 0;
    long ordinary_records = 0;
    long final_records = 0;
    long donor_matches_verified = 0;
    long first_eligible_tick = 0;
    long first_changed_tick = 0;
    long total_fees = 0;
    std::uint64_t prior_ids[kCapacity]{};
    bool prior_alive[kCapacity]{};
    std::map<std::uint64_t, PairSnap> expected_pair;
    std::map<std::uint64_t, PairSnap> ordinary_donation;
    std::map<std::uint64_t, PairSnap> final_donation;

    explicit RehearsalObs(const std::string& path) : Loop(path) {}
    RehearsalObs(const RehearsalObs&) = default;

    void seed_live_pairs(Arena& z) {
        expected_pair.clear();
        for (int j = 0; j < kCapacity; ++j) {
            prior_alive[j] = z.w.alive(j);
            prior_ids[j] = z.w.alive(j) ? z.w.ids()[j] : 0;
            if (z.w.alive(j)) expected_pair[z.w.ids()[j]] = capture_pair(z.genes[j]);
        }
    }

    void charge(Arena& z, uint2 key, int* scores) {
        for (int j = 0; j < kCapacity; ++j) {
            prior_alive[j] = z.w.alive(j);
            prior_ids[j] = z.w.alive(j) ? z.w.ids()[j] : 0;
        }
        Loop::charge(z, key, scores);
        if (active_rehearsal) {
            for (int j = 0; j < kCapacity; ++j) if (z.w.alive(j)) total_fees += fee[j];
        }
    }

    void birth(Arena& z, int j, const LifecycleEventRow& e, uint2 key) {
        if (!active_rehearsal) {
            Loop::birth(z, j, e, key);
            return;
        }
        // Snapshot parents & policy bytes before Loop::birth to verify untouched traits & parents.
        const int pa = z.by_id.at(e.parent_a_id);
        const int pb = z.by_id.at(e.parent_b_id);
        const PairSnap snap_pa = capture_pair(z.genes[pa]);
        const PairSnap snap_pb = capture_pair(z.genes[pb]);
        const Descent marks_pa = family[pa];
        const Descent marks_pb = family[pb];
        // Verify later donors match their actual inherited pair.
        assert(expected_pair.count(e.parent_a_id) && expected_pair.count(e.parent_b_id));
        assert(same_pair_snap(snap_pa, expected_pair.at(e.parent_a_id)));
        assert(same_pair_snap(snap_pb, expected_pair.at(e.parent_b_id)));
        donor_matches_verified += 2;

        // Track slot reuse when a dead/old slot is occupied by a newborn UID.
        if (prior_ids[j] != 0 && prior_ids[j] != e.agent_id) ++slot_reuses;

        // Run ordinary frozen birth verification first.
        Loop::birth(z, j, e, key);

        // Preserve ordinary donation separately before any pairing::install call.
        const PairSnap ord_snap = capture_pair(z.genes[j]);
        ordinary_donation[e.agent_id] = ord_snap;
        ++ordinary_records;

        // Save linked policy alleles of newborn slot before edit.
        std::array<std::int8_t, 2 * kPolicyLoci> policy_before{};
        auto* policy = field<std::int8_t>(z.w.row, kPolicyAllelesOffset);
        for (int h = 0; h < 2; ++h)
            for (int l = 0; l < kPolicyLoci; ++l)
                policy_before[h * kPolicyLoci + l] = policy[policy_allele_index(h, l, j)];

        const std::uint64_t completed = z.w.header()[kNextAbsoluteTick];
        const bool is_elig = pairing::eligible(completed, z.genes[pa].size(), z.genes[pb].size(), z.genes[j].size());
        unsigned pick = 0;
        if (is_elig) {
            ++eligible_births;
            if (!first_eligible_tick) first_eligible_tick = long(completed);
            pick = selector(key, e.agent_id);
            if (pick) ++selector_one; else ++selector_zero;
        }
        // Clear parental twin flag on newborn (clean newborn history invariant).
        assert(family[j].twin == -1);
        assert(z.record[j].age == 0);
        assert(std::all_of(z.net[j].h.begin(), z.net[j].h.end(), [](int x) { return x == 0; }));

        const bool edited = install(arm, completed, pick,
                                    z.genes[pa], family[pa],
                                    z.genes[pb], family[pb],
                                    z.genes[j], family[j], z.net[j]);
        if (completed > 64800 && edited) ++post_window_overrides;
        if (edited) {
            ++installed_ops;
            assert(completed > 57600 && completed <= 64800);
            assert(is_elig);
            if (!same_pair_obj(z.genes[j], (arm == Arm::sham ? z.genes[j] : (pick ? z.genes[pb] : z.genes[pa])))) {
                std::fprintf(stderr, "pair mismatch after install\n");
                std::abort();
            }
            if (!same_pair_snap(capture_pair(z.genes[j]), ord_snap)) {
                ++changed_pairs;
                if (!first_changed_tick) first_changed_tick = long(completed);
            }
        }
        // Parents and linked policy alleles must remain completely unchanged.
        assert(same_pair_snap(capture_pair(z.genes[pa]), snap_pa));
        assert(same_pair_snap(capture_pair(z.genes[pb]), snap_pb));
        assert(same_marks(family[pa], marks_pa));
        assert(same_marks(family[pb], marks_pb));
        for (int h = 0; h < 2; ++h)
            for (int l = 0; l < kPolicyLoci; ++l)
                assert(policy_before[h * kPolicyLoci + l] == policy[policy_allele_index(h, l, j)]);
        assert(family[j].twin == -1);
        assert(z.record[j].age == 0);
        assert(std::all_of(z.net[j].h.begin(), z.net[j].h.end(), [](int x) { return x == 0; }));

        const PairSnap fin_snap = capture_pair(z.genes[j]);
        final_donation[e.agent_id] = fin_snap;
        expected_pair[e.agent_id] = fin_snap;
        ++final_records;
    }
};

void save_checkpoint(const std::string& path, const Arena& z, const RehearsalObs& obs) {
    std::FILE* out = std::fopen(path.c_str(), "wb");
    assert(out);
    write_bytes(out, z.w.row, kStateBytes);
    write_pod(out, z.w.count);
    write_bytes(out, z.w.events, sizeof(z.w.events));
    write_bytes(out, z.w.scratch, sizeof(z.w.scratch));
    write_pod(out, z.m);
    write_pod(out, z.tally);
    write_pod(out, z.rule);
    const std::size_t by_id_n = z.by_id.size();
    write_pod(out, by_id_n);
    write_bytes(out, z.by_id.data(), by_id_n * sizeof(int));
    for (int j = 0; j < kCapacity; ++j) {
        write_pod(out, z.agents[j]);
        for (int i : {0, 1}) {
            write_pod(out, z.genes[j].copy[i].size);
            const int b_n = int(z.genes[j].copy[i].bases.size());
            write_pod(out, b_n);
            write_bytes(out, z.genes[j].copy[i].bases.data(), std::size_t(b_n) * sizeof(Allele));
        }
        write_bytes(out, z.genes[j].silent, sizeof(z.genes[j].silent));
        const int u_n = int(z.net[j].units.size());
        const int e_n = int(z.net[j].edges.size());
        const int h_n = int(z.net[j].h.size());
        write_pod(out, u_n);
        write_bytes(out, z.net[j].units.data(), std::size_t(u_n) * sizeof(Unit));
        write_pod(out, e_n);
        write_bytes(out, z.net[j].edges.data(), std::size_t(e_n) * sizeof(Edge));
        write_pod(out, h_n);
        write_bytes(out, z.net[j].h.data(), std::size_t(h_n) * sizeof(int));
        write_pod(out, z.record[j]);
        std::array<unsigned char, length(6)> m0{}, m1{};
        for (int k = 0; k < length(6); ++k) {
            m0[k] = static_cast<unsigned char>(obs.family[j].side[0].test(k));
            m1[k] = static_cast<unsigned char>(obs.family[j].side[1].test(k));
        }
        write_bytes(out, m0.data(), m0.size());
        write_bytes(out, m1.data(), m1.size());
        write_pod(out, obs.family[j].twin);
    }
    const int rc = std::fclose(out);
    assert(rc == 0);
}

void load_checkpoint(const std::string& path, Arena& z, RehearsalObs& obs) {
    std::FILE* in = std::fopen(path.c_str(), "rb");
    assert(in);
    read_bytes(in, z.w.row, kStateBytes);
    read_pod(in, z.w.count);
    read_bytes(in, z.w.events, sizeof(z.w.events));
    read_bytes(in, z.w.scratch, sizeof(z.w.scratch));
    read_pod(in, z.m);
    read_pod(in, z.tally);
    read_pod(in, z.rule);
    std::size_t by_id_n = 0;
    read_pod(in, by_id_n);
    z.by_id.resize(by_id_n);
    read_bytes(in, z.by_id.data(), by_id_n * sizeof(int));
    for (int j = 0; j < kCapacity; ++j) {
        read_pod(in, z.agents[j]);
        for (int i : {0, 1}) {
            read_pod(in, z.genes[j].copy[i].size);
            int b_n = 0;
            read_pod(in, b_n);
            z.genes[j].copy[i].bases.resize(std::size_t(b_n));
            read_bytes(in, z.genes[j].copy[i].bases.data(), std::size_t(b_n) * sizeof(Allele));
        }
        read_bytes(in, z.genes[j].silent, sizeof(z.genes[j].silent));
        int u_n = 0, e_n = 0, h_n = 0;
        read_pod(in, u_n);
        z.net[j].units.resize(std::size_t(u_n));
        read_bytes(in, z.net[j].units.data(), std::size_t(u_n) * sizeof(Unit));
        read_pod(in, e_n);
        z.net[j].edges.resize(std::size_t(e_n));
        read_bytes(in, z.net[j].edges.data(), std::size_t(e_n) * sizeof(Edge));
        read_pod(in, h_n);
        z.net[j].h.resize(std::size_t(h_n));
        read_bytes(in, z.net[j].h.data(), std::size_t(h_n) * sizeof(int));
        read_pod(in, z.record[j]);
        std::array<unsigned char, length(6)> m0{}, m1{};
        read_bytes(in, m0.data(), m0.size());
        read_bytes(in, m1.data(), m1.size());
        read_pod(in, obs.family[j].twin);
        obs.family[j].side[0].reset();
        obs.family[j].side[1].reset();
        for (int k = 0; k < length(6); ++k) {
            if (m0[k]) obs.family[j].side[0].set(k);
            if (m1[k]) obs.family[j].side[1].set(k);
        }
    }
    const int rc = std::fclose(in);
    assert(rc == 0);
}

std::vector<unsigned char> slurp(const std::string& path) {
    std::FILE* in = std::fopen(path.c_str(), "rb");
    assert(in);
    std::fseek(in, 0, SEEK_END);
    const long sz = std::ftell(in);
    std::fseek(in, 0, SEEK_SET);
    std::vector<unsigned char> buf;
    if (sz > 0) {
        buf.resize(static_cast<std::size_t>(sz));
        read_bytes(in, buf.data(), buf.size());
    }
    std::fclose(in);
    return buf;
}

bool arenas_bitwise_equal(Arena& a, const RehearsalObs& oa, Arena& b, const RehearsalObs& ob) {
    if (std::memcmp(a.w.row, b.w.row, kStateBytes) != 0) return false;
    if (a.w.count != b.w.count) return false;
    if (std::memcmp(a.w.events, b.w.events, sizeof(a.w.events)) != 0) return false;
    if (a.by_id != b.by_id) return false;
    for (int j = 0; j < kCapacity; ++j) if (a.w.alive(j)) {
        if (!same_pair_obj(a.genes[j], b.genes[j])) return false;
        if (a.net[j].h != b.net[j].h) return false;
        if (a.record[j].age != b.record[j].age) return false;
        if (!same_marks(oa.family[j], ob.family[j])) return false;
    }
    return true;
}

Strand parse_strand(const std::string& token) {
    int width = 0;
    while (width <= 6 && length(width) < int(token.size()) - 1) ++width;
    assert(width <= 6 && length(width) == int(token.size()) - 1);
    Strand s;
    s.reset(width);
    for (int i = 0; i < length(width); ++i) s.bases[i] = Allele(token[i + 1] - '3');
    return s;
}

void run_synthetic_controls() {
    Pair a, b, c_diff, c_same;
    a.copy[0] = parse_strand("s4333333433"); a.copy[1] = parse_strand("s");
    b.copy[0] = parse_strand("s"); b.copy[1] = parse_strand("s4333333433");
    c_diff.copy[0] = a.copy[0]; c_diff.copy[1] = b.copy[1];
    c_same.copy[0] = a.copy[0]; c_same.copy[1] = a.copy[1];
    Descent ma, mb, mc;
    ma.twin = 0; mb.twin = 0; mc.twin = -1;
    ma.side[0].set(0); mb.side[1].set(0);
    Circuit net;
    net.express(c_diff, false);
    assert(install(Arm::intact, 57600, 0, a, ma, b, mb, c_diff, mc, net) == false);
    assert(install(Arm::intact, 64801, 0, a, ma, b, mb, c_diff, mc, net) == false);
    assert(install(Arm::intact, 57601, 0, a, ma, b, mb, c_diff, mc, net) == true);
    assert(same_pair_obj(c_diff, a) && mc.twin == -1);
    net.express(c_same, false);
    assert(install(Arm::intact, 64800, 0, a, ma, a, ma, c_same, mc, net) == true);
    assert(same_pair_obj(c_same, a) && mc.twin == -1);
}
} // namespace

int main(int argc, char** argv) {
    unsigned seed = 0;
    int post_restore_ticks = 7200;
    if (argc != 2 || !(std::cin >> seed >> post_restore_ticks)) return 2;
    const std::string base = argv[1];
    diagonal::enabled = true;
    gate::duration = 2400;
    run_synthetic_controls();

    auto z = create(seed, bare, true, false, Rule{0, 6, 24, 24, 8, false, false, 0});
    initialize(*z, seed, true);
    const Habitat env(seed, interleaved, 2, limit, 60);
    auto obs = std::make_unique<RehearsalObs>(base + ".prefix");
    obs->pool = true;
    obs->mode = 1;
    Test test;
    test.inspect = true;
    for (int i = 1; i <= 24; ++i) {
        obs->q = {};
        const auto c = play(*z, env, 2400, 144, true, test, *obs);
        assert(c.checks == obs->q.audited && obs->closed);
    }
    const int entrants = z->live();
    const std::string entry_path = base + ".entry.bin";
    save_checkpoint(entry_path, *z, *obs);
    const auto entry_bytes = slurp(entry_path).size();

    auto make_arm = [&](Arm arm_kind) {
        auto az = std::make_unique<Arena>(*z);
        auto ao = std::make_unique<RehearsalObs>(*obs);
        ao->arm = arm_kind;
        ao->pool = false;
        ao->frozen = true;
        ao->active_rehearsal = true;
        ao->q = {};
        ao->seed_live_pairs(*az);
        return std::make_pair(std::move(az), std::move(ao));
    };

    auto [z_ord, o_ord] = make_arm(Arm::ordinary);
    auto [z_shm, o_shm] = make_arm(Arm::sham);
    auto [z_int, o_int] = make_arm(Arm::intact);

    bool sham_exact_all_ticks = true;
    long active_window_ticks = 0;
    for (int t = 0; t < 7200; ++t) {
        play(*z_ord, env, 1, 384, false, Test{}, *o_ord);
        play(*z_shm, env, 1, 384, false, Test{}, *o_shm);
        play(*z_int, env, 1, 384, false, Test{}, *o_int);
        ++active_window_ticks;
        if (!arenas_bitwise_equal(*z_ord, *o_ord, *z_shm, *o_shm)) sham_exact_all_ticks = false;
        if (o_ord->total_fees != o_shm->total_fees) sham_exact_all_ticks = false;
    }

    const std::string ckpt_path = base + ".intact_64800.bin";
    save_checkpoint(ckpt_path, *z_int, *o_int);
    const auto ckpt_bytes = slurp(ckpt_path).size();

    auto z_res = create(seed, bare, true, false, Rule{0, 6, 24, 24, 8, false, false, 0});
    auto o_res = std::make_unique<RehearsalObs>(*o_int);
    load_checkpoint(ckpt_path, *z_res, *o_res);
    o_res->seed_live_pairs(*z_res);
    // Verify expected_pair preserves actual post-edit inherited pairs from intact arm.
    o_res->expected_pair = o_int->expected_pair;

    long restored_ticks = 0;
    for (int t = 0; t < post_restore_ticks; ++t) {
        play(*z_ord, env, 1, 384, false, Test{}, *o_ord);
        play(*z_shm, env, 1, 384, false, Test{}, *o_shm);
        play(*z_int, env, 1, 384, false, Test{}, *o_int);
        play(*z_res, env, 1, 384, false, Test{}, *o_res);
        ++restored_ticks;
        if (!arenas_bitwise_equal(*z_ord, *o_ord, *z_shm, *o_shm)) sham_exact_all_ticks = false;
        if (o_ord->total_fees != o_shm->total_fees) sham_exact_all_ticks = false;
    }

    const std::string fin_int = base + ".intact_end.bin";
    const std::string fin_res = base + ".restored_end.bin";
    save_checkpoint(fin_int, *z_int, *o_int);
    save_checkpoint(fin_res, *z_res, *o_res);
    const auto b_int = slurp(fin_int);
    const auto b_res = slurp(fin_res);
    const bool restore_byte_identical = (b_int == b_res);
    const bool zero_post_overrides =
        (o_ord->post_window_overrides == 0 && o_shm->post_window_overrides == 0 &&
         o_int->post_window_overrides == 0 && o_res->post_window_overrides == 0);

    std::cout << "{"
              << "\"seed\":" << seed
              << ",\"entrants_57600\":" << entrants
              << ",\"active_window_ticks\":" << active_window_ticks
              << ",\"post_restore_ticks\":" << restored_ticks
              << ",\"live_end_ordinary\":" << z_ord->live()
              << ",\"live_end_sham\":" << z_shm->live()
              << ",\"live_end_intact\":" << z_int->live()
              << ",\"sham_exact_all_ticks\":" << (sham_exact_all_ticks ? "true" : "false")
              << ",\"restore_byte_identical\":" << (restore_byte_identical ? "true" : "false")
              << ",\"zero_post_window_overrides\":" << (zero_post_overrides ? "true" : "false")
              << ",\"ordinary_eligible\":" << o_ord->eligible_births
              << ",\"sham_installed\":" << o_shm->installed_ops
              << ",\"intact_eligible\":" << o_int->eligible_births
              << ",\"intact_installed\":" << o_int->installed_ops
              << ",\"intact_changed_pairs\":" << o_int->changed_pairs
              << ",\"selector_zero\":" << o_int->selector_zero
              << ",\"selector_one\":" << o_int->selector_one
              << ",\"slot_reuses\":" << o_int->slot_reuses
              << ",\"donor_matches_verified\":" << o_int->donor_matches_verified
              << ",\"ordinary_records\":" << o_int->ordinary_records
              << ",\"final_records\":" << o_int->final_records
              << ",\"first_eligible_tick\":" << o_int->first_eligible_tick
              << ",\"first_changed_tick\":" << o_int->first_changed_tick
              << ",\"total_fees_ordinary\":" << o_ord->total_fees
              << ",\"total_fees_sham\":" << o_shm->total_fees
              << ",\"total_fees_intact\":" << o_int->total_fees
              << ",\"entry_snapshot_bytes\":" << entry_bytes
              << ",\"mid_snapshot_bytes\":" << ckpt_bytes
              << ",\"end_snapshot_bytes\":" << b_int.size()
              << "}\n";
    return (sham_exact_all_ticks && restore_byte_identical && zero_post_overrides) ? 0 : 3;
}
'''


def verify_prospective_pin() -> str:
    actual = sha256(PROSPECTIVE_PATH.read_bytes()).hexdigest()
    if actual != EXPECTED_PROSPECTIVE_SHA256:
        raise ValueError(f"PROSPECTIVE.md digest drift: {actual} != {EXPECTED_PROSPECTIVE_SHA256}")
    return actual


def _binom_cdf_lower(n: int, k: int, p: float) -> float:
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    return assist_power.lower(n, k, p, 1.0 - p)


def _binom_tail_upper(n: int, k: int, p: float) -> float:
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    return 1.0 - _binom_cdf_lower(n, k - 1, p)


def exact_sign_test_pvalue(wins: int, total: int, null_p: float = 0.50) -> float:
    """Two-sided exact binomial test p-value."""
    if total == 0:
        return 1.0
    if not (0 <= wins <= total):
        raise ValueError("wins must lie in [0, total]")
    lower_tail = _binom_cdf_lower(total, wins, null_p)
    upper_tail = _binom_tail_upper(total, wins, null_p)
    return min(1.0, 2.0 * min(lower_tail, upper_tail))


def clopper_pearson_ci(wins: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact central (1 - alpha) Clopper-Pearson binomial confidence interval."""
    if total <= 0:
        return (0.0, 1.0)
    if not (0 <= wins <= total):
        raise ValueError("wins must lie in [0, total]")
    if wins == 0:
        low = 0.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _binom_tail_upper(total, wins, mid) < alpha / 2.0:
                lo = mid
            else:
                hi = mid
        low = lo
    if wins == total:
        high = 1.0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if _binom_cdf_lower(total, wins, mid) < alpha / 2.0:
                hi = mid
            else:
                lo = mid
        high = hi
    return (low, high)


def power_against_null(
    assigned: int,
    non_tie_rate: float,
    true_share: float,
    *,
    null_share: float = 0.60,
    alpha: float = 0.05,
) -> dict:
    """Exact one-sided alpha/2 (matching two-sided 95% CI lower bound > null_share) power."""
    terms = list(assist_power.exposure(assigned, non_tie_rate))
    norm = math.fsum(w for _d, w in terms)
    crit_cache: dict[int, float] = {}

    def cond_power(d: int) -> float:
        if d in crit_cache:
            return crit_cache[d]
        if d == 0:
            crit_cache[d] = 0.0
            return 0.0
        # Smallest w such that P(Bin(d, null_share) >= w) < alpha / 2.
        lo, hi = 0, d + 1
        while lo < hi:
            mid = (lo + hi) // 2
            if _binom_tail_upper(d, mid, null_share) < alpha / 2.0:
                hi = mid
            else:
                lo = mid + 1
        val = _binom_tail_upper(d, lo, true_share) if lo <= d else 0.0
        crit_cache[d] = val
        return val

    marginal = math.fsum(w * cond_power(d) for d, w in terms) / norm
    return {
        "assigned": assigned,
        "non_tie_rate": non_tie_rate,
        "expected_non_ties": round(assigned * non_tie_rate, 3),
        "null_share": null_share,
        "true_share": true_share,
        "unconditional_power": marginal,
    }


def required_informative_for_ci_above_60(true_share: float, *, target_power: float = 0.90) -> int:
    """Smallest informative-origin count d attaining target power for LCB_95 > 0.60."""
    if not (PRACTICAL_TARGET_SHARE < true_share < 1.0):
        raise ValueError("true_share must lie in (0.60, 1.0)")
    for d in range(1, 10000):
        lo, hi = 0, d + 1
        while lo < hi:
            mid = (lo + hi) // 2
            if _binom_tail_upper(d, mid, PRACTICAL_TARGET_SHARE) < 0.025:
                hi = mid
            else:
                lo = mid + 1
        if lo <= d and _binom_tail_upper(d, lo, true_share) >= target_power:
            return d
    raise RuntimeError("required informative origins exceeded search cap")


def exact_binomial_power_audit(
    *,
    assigned: int = ASSIGNED_ORIGINS,
    rates: tuple[float, ...] = NON_TIE_RATES,
) -> dict:
    """Compare exact power at 75% vs 50% and at the 60% practical target."""
    vs_50_at_75 = {}
    vs_50_at_60 = {}
    lcb_gt_60 = {}
    for rate in rates:
        key = f"{rate:.2f}"
        r75 = assist_power.sensitivity([assigned], rate, 0.75, family=1, predicted_positive=True)
        r60 = assist_power.sensitivity([assigned], rate, 0.60, family=1, predicted_positive=True)
        vs_50_at_75[key] = r75["grid"][0]["unconditional_power"]
        vs_50_at_60[key] = r60["grid"][0]["unconditional_power"]
    for true_share in (0.65, 0.70, 0.75):
        lcb_gt_60[f"{true_share:.2f}"] = {
            f"{rate:.2f}": power_against_null(assigned, rate, true_share, null_share=0.60)["unconditional_power"]
            for rate in rates
        }
    req_d = {
        f"{p:.2f}": required_informative_for_ci_above_60(p)
        for p in (0.65, 0.70, 0.75)
    }
    return {
        "assigned": assigned,
        "alpha_two_sided": 0.05,
        "sign_test_vs_50_at_75_pct": vs_50_at_75,
        "sign_test_vs_50_at_60_pct": vs_50_at_60,
        "ci_lower_bound_above_60_power": lcb_gt_60,
        "required_informative_origins_for_90pct_power_lcb_gt_60": req_d,
        "published_75_establishes_60_power": False,
        "note": (
            "PROSPECTIVE.md published examples (~94.6% at 10% informative, ~24.9% at 2% informative) "
            "evaluate H1=75% vs H0=50% only. They do NOT establish power for the 60% practical target "
            "against H0=50% or for keeping the exact 95% CI lower bound above 60%."
        ),
    }


def evaluate_endpoint(
    *,
    completed_origins: int,
    informative_origins: int,
    ordinary_wins: int,
    intact_wins: int,
    missing_origins: int = 0,
    assigned_origins: int = ASSIGNED_ORIGINS,
) -> dict:
    """Enforce >=26/512 strictly as an endpoint criterion (never early stopping)."""
    if assigned_origins != ASSIGNED_ORIGINS:
        raise ValueError("D5 PROSPECTIVE.md fixes assigned_origins at 512")
    if completed_origins < 0 or missing_origins < 0 or completed_origins + missing_origins > assigned_origins:
        raise ValueError("invalid origin counts")
    if ordinary_wins < 0 or intact_wins < 0 or ordinary_wins + intact_wins != informative_origins:
        raise ValueError("wins must sum to informative_origins")
    if informative_origins > completed_origins:
        raise ValueError("informative_origins cannot exceed completed_origins")

    base = {
        "assigned_origins": assigned_origins,
        "completed_origins": completed_origins,
        "missing_origins": missing_origins,
        "informative_origins": informative_origins,
        "minimum_informative_origins": MIN_INFORMATIVE_ORIGINS,
        "minimum_informative_rate": MIN_INFORMATIVE_RATE,
        "early_stopping_permitted": False,
    }
    if completed_origins + missing_origins < assigned_origins:
        return {
            **base,
            "status": "ENDPOINT_ONLY_INCOMPLETE",
            "verdict": "WITHHELD_INCOMPLETE",
            "reason": "Interim look forbidden; >=26/512 is strictly an endpoint criterion.",
        }
    if missing_origins > 0:
        denom = informative_origins + missing_origins
        return {
            **base,
            "status": "ENDPOINT_MISSING_ROWS",
            "verdict": "WITHHELD_INCOMPLETE",
            "conditional_win_fraction_bounds": [ordinary_wins / denom, (ordinary_wins + missing_origins) / denom],
            "reason": "Missing observations withhold the verdict; extreme bounds reported.",
        }

    informative_rate = informative_origins / assigned_origins
    win_fraction = ordinary_wins / informative_origins if informative_origins else None
    ci = clopper_pearson_ci(ordinary_wins, informative_origins) if informative_origins else (0.0, 1.0)
    pval = exact_sign_test_pvalue(ordinary_wins, informative_origins)
    meets_floor = informative_origins >= MIN_INFORMATIVE_ORIGINS
    meets_practical = meets_floor and win_fraction is not None and win_fraction >= PRACTICAL_TARGET_SHARE
    return {
        **base,
        "status": "ENDPOINT_EVALUATED",
        "informative_rate": informative_rate,
        "ordinary_win_fraction": win_fraction,
        "clopper_pearson_95_ci": [ci[0], ci[1]],
        "exact_sign_test_pvalue": pval,
        "meets_informative_floor_26_of_512": meets_floor,
        "meets_practical_target_60pct": meets_practical,
        "verdict": (
            "UNRESOLVED_INSUFFICIENT_CONTRASTS"
            if not meets_floor
            else ("MEETS_PRACTICAL_TARGET" if meets_practical else "BELOW_PRACTICAL_TARGET")
        ),
    }


def _rehearsal_customize(cu, header, directory, alternate):
    pilot_run.d5.stress.customize(cu, header, directory, alternate)
    target = (
        directory.parent.parent
        / "autopilot"
        / "lifetime"
        / "pairing"
        / "pilot"
        / "_rehearsal_check.cpp"
    )
    target.write_text(REHEARSAL_CPP, encoding="utf-8")


def run_native_rehearsal(
    *,
    seeds: tuple[int, ...] = DEFAULT_REHEARSAL_SEEDS,
    post_restore_ticks: int = 7200,
) -> dict:
    """Compile and execute the bounded native 3-arm living D5 rehearsal."""
    if not (1 <= len(seeds) <= 2):
        raise ValueError("rehearsal benchmark is strictly bounded to 1-2 seeds")
    if not (1 <= post_restore_ticks <= 7200):
        raise ValueError("post_restore_ticks must lie in [1, 7200]")

    prospective_sha = verify_prospective_pin()
    wall_start = time.monotonic()
    cpu_start = time.process_time()
    results = []
    per_seed_timings = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        virtual_source = HERE / "pilot" / "_rehearsal_check.cpp"
        t_comp0 = time.monotonic()
        exe = pilot_run.opening.build(tmp_path, "main", virtual_source, customize=_rehearsal_customize)
        compile_seconds = time.monotonic() - t_comp0
        binary_bytes = exe.stat().st_size

        for seed in seeds:
            t_run0 = time.monotonic()
            c_run0 = time.process_time()
            base = tmp_path / f"seed_{seed}"
            proc = subprocess.run(
                [str(exe), str(base)],
                input=f"{seed} {post_restore_ticks}\n",
                text=True,
                capture_output=True,
                timeout=180,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"native rehearsal failed rc={proc.returncode}: {proc.stderr}")
            run_wall = time.monotonic() - t_run0
            run_cpu = time.process_time() - c_run0
            metrics = json.loads(proc.stdout.strip().splitlines()[-1])
            results.append(metrics)
            per_seed_timings.append(
                {
                    "seed": seed,
                    "wall_seconds": round(run_wall, 4),
                    "cpu_seconds_parent_note": round(run_cpu, 4),
                }
            )

        child_usage = resource.getrusage(resource.RUSAGE_CHILDREN)

    total_wall = time.monotonic() - wall_start
    total_cpu = time.process_time() - cpu_start
    per_seed_wall = sum(t["wall_seconds"] for t in per_seed_timings) / len(per_seed_timings)
    per_seed_storage = max(
        r["entry_snapshot_bytes"] + r["mid_snapshot_bytes"] + r["end_snapshot_bytes"]
        for r in results
    )
    execution_metadata = {
        "compile_seconds": round(compile_seconds, 4),
        "binary_bytes": binary_bytes,
        "total_wall_seconds": round(total_wall, 4),
        "parent_cpu_seconds": round(total_cpu, 4),
        "child_cpu_user_seconds": round(child_usage.ru_utime, 4),
        "child_cpu_sys_seconds": round(child_usage.ru_stime, 4),
        "child_max_rss_bytes": child_usage.ru_maxrss * 1024,
        "per_seed_timings": per_seed_timings,
        "extrapolation_timing_only_512_origins": {
            "status": "extrapolation_only_not_launched",
            "estimated_serial_wall_seconds": round(per_seed_wall * 512, 1),
            "estimated_serial_cpu_seconds": round((child_usage.ru_utime + child_usage.ru_stime) / len(results) * 512, 1),
        },
    }
    report = {
        "protocol": "duet.pairing.rehearsal_benchmark.v1",
        "execution_authority": False,
        "launched_512_origins": False,
        "prospective_sha256": prospective_sha,
        "operation_hpp_sha256": sha256((HERE / "pilot/operation.hpp").read_bytes()).hexdigest(),
        "per_seed_results": results,
        "extrapolation_only_512_origins": {
            "status": "extrapolation_only_not_launched",
            "estimated_uncompressed_checkpoint_bytes": per_seed_storage * 512,
        },
        "power_audit": exact_binomial_power_audit(),
        "execution_metadata": execution_metadata,
    }
    report["scientific_sha256"] = compute_scientific_sha256(report)
    report["execution_metadata_sha256"] = _canonical_sha256(execution_metadata)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, action="append", help="Rehearsal seed (1-2 max).")
    parser.add_argument("--post-restore-ticks", type=int, default=7200)
    args = parser.parse_args()
    seeds = tuple(args.seed) if args.seed else DEFAULT_REHEARSAL_SEEDS
    report = run_native_rehearsal(seeds=seeds, post_restore_ticks=args.post_restore_ticks)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
