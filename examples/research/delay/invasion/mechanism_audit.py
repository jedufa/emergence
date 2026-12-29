"""Opt-in CPU diagnostic & reciprocal-invasion audit for W32 delay/invasion.

Wraps the existing unmodified ``examples/research/delay/stream.hpp`` engine in a
temporary C++20 harness (leaving ``competition.cpp``, ``run.py``, ``score.py``,
and ``RESULTS.md`` completely untouched). Separates:

  frequency, establishment, individual lifetime offspring, population turnover,
  age at first reproduction, lifespan, intake, persistence, rescue, and density.

Also provides a read-only audit of breeding-child counts across Autopilot and
research ranking modules, explicitly refusing to substitute another universal
scalar fitness metric.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
DELAY_DIR = HERE.parent
REPO_ROOT = HERE.parents[3]
SCHEMA = "w32.invasion.mechanism-audit.v1"

# Fresh origin seeds strictly disjoint from competition.cpp dev (800000001)
# and historical 80-origin panel (800100011 + 2017 * i, i=0..79).
FRESH_SEEDS = tuple(805000017 + 2029 * i for i in range(16))

HEADER = (
    "experiment seed strength decay mapping birth_cap min_energy "
    "resident invader zygosity dose tick elapsed alive "
    "invader_copies resident_copies invader_carriers invader_homo invader_het "
    "marked_founders direct_credits births breeders deaths "
    "deaths_energy deaths_health deaths_age deaths_reused_non_age "
    "completed_n mean_lifespan mean_offspring "
    "breeder_n mean_age_first_repro "
    "invader_completed_n invader_mean_lifespan invader_mean_offspring "
    "invader_breeder_n invader_mean_age_first_repro "
    "resident_completed_n resident_mean_lifespan resident_mean_offspring "
    "resident_breeder_n resident_mean_age_first_repro "
    "decisions rests gathers moves attacks good bad earned lost "
    "ticks_at_cap sum_alive"
).split()

# C++20 harness compiled in a temp directory so existing repository files stay untouched.
_CPP_HARNESS = r"""
#include <array>
#include <cassert>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "STREAM_HPP_PATH"

namespace {
using namespace stream;
static_assert(units == 2 && loci == 20 && kInitialPopulation == 256);

constexpr Copy kFirst  = {-1,0,0,0,-3,-1, 0,0, 0,1, 0,-1, 2,-1, 0,1, 0,1, 0,0};
constexpr Copy kSecond = {0,-1,-1,2,0,0, 1,0, -1,0, 0,0, 0,-1, 1,0, -2,1, 0,0};

Copy negate_copy(Copy c) {
    for (auto& v : c) v = std::int8_t(-v);
    return c;
}

Copy allele_by_name(const std::string& name) {
    Copy c{};
    if (name == "blank") return c;
    if (name == "tag") { c[0] = 1; return c; }
    if (name == "recent") { c[0] = 1; c[inputs + 5 * units] = 1; return c; }
    if (name == "minimal" || name == "cut" || name == "noise") return shift().copy[0];
    if (name == "neg_minimal") return negate_copy(shift().copy[0]);
    if (name == "first") return kFirst;
    if (name == "neg_first") return negate_copy(kFirst);
    if (name == "second") return kSecond;
    if (name == "neg_second") return negate_copy(kSecond);
    std::cerr << "unknown allele: " << name << '\n';
    std::abort();
}

Mode mode_by_name(const std::string& name) {
    if (name == "cut") return cut;
    if (name == "noise") return scramble;
    return evolve;
}

struct TrialSpec {
    std::string experiment;
    unsigned seed;
    int strength;
    int decay;
    int mapping;
    int birth_cap;
    int min_energy;
    std::string resident;
    std::string invader;
    std::string zygosity; // "hom" or "het"
    int dose;
    int horizon;
};

struct AgentLife {
    bool born_in_trial = false;
    bool has_invader_at_birth = false;
    bool is_pure_resident_at_birth = false;
    int birth_tick = 0;
    int first_repro_tick = -1;
    long offspring = 0;
};

void run_trial(const TrialSpec& spec) {
    State s(spec.seed);
    s.freeze_native = true;
    s.decay = spec.decay;
    s.begin();
    auto& w = s.w;

    const Copy r_allele = allele_by_name(spec.resident);
    const Copy i_allele = allele_by_name(spec.invader);
    const Mode run_mode = mode_by_name(spec.invader);

    // Seed resident allele in all founders (2 copies each)
    for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
        s.agents[j].g.copy[0] = r_allele;
        s.agents[j].g.copy[1] = r_allele;
    }

    // Deterministic founder ranking matching competition.cpp
    std::vector<std::pair<std::uint32_t, int>> order;
    const auto key0 = rng_tick_key(w.header(), 0);
    for (int j = 0; j < kCapacity; ++j) if (w.alive(j))
        order.emplace_back(counter_rng32(key0, 0x71cf08u, w.ids()[j], 0, 0), j);
    std::sort(order.begin(), order.end());
    const auto next_founder_id = w.header()[kNextAgentId];
    assert(order.size() == kInitialPopulation && next_founder_id == kInitialPopulation + 1);

    std::vector<bool> marked(next_founder_id, false);
    if (spec.zygosity == "hom") {
        assert(spec.dose % 2 == 0 || spec.dose == 1);
        for (int i = 0; i < spec.dose; ++i) {
            const int j = order[i / 2].second;
            marked.at(w.ids()[j]) = true;
            s.agents[j].g.copy[i % 2] = i_allele;
        }
    } else if (spec.zygosity == "het") {
        assert(spec.dose <= kInitialPopulation);
        for (int i = 0; i < spec.dose; ++i) {
            const int j = order[i].second;
            marked.at(w.ids()[j]) = true;
            s.agents[j].g.copy[0] = i_allele;
        }
    } else {
        std::abort();
    }

    // Track individual lifecycles by unique agent ID
    std::vector<AgentLife> life(next_founder_id + 1);
    for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
        const auto uid = w.ids()[j];
        int ik = (s.agents[j].g.copy[0] == i_allele) + (s.agents[j].g.copy[1] == i_allele);
        life.at(uid).born_in_trial = false;
        life.at(uid).has_invader_at_birth = ik > 0;
        life.at(uid).is_pure_resident_at_birth = ik == 0;
    }

    long direct_credits = 0;
    long deaths = 0, deaths_energy = 0, deaths_health = 0, deaths_age = 0, deaths_reused = 0;
    long completed_n = 0, sum_lifespan = 0, sum_offspring = 0;
    long breeder_n = 0, sum_age_first_repro = 0;
    long inv_comp_n = 0, inv_sum_life = 0, inv_sum_off = 0;
    long inv_breed_n = 0, inv_sum_afr = 0;
    long res_comp_n = 0, res_sum_life = 0, res_sum_off = 0;
    long res_breed_n = 0, res_sum_afr = 0;
    long rests = 0, gathers = 0, moves = 0, attacks = 0;
    long ticks_at_cap = 0, sum_alive = 0;

    int t = 0;
    const Settings cfg{2, spec.strength, 96, 0, spec.mapping, 0};

    // Custom single-tick step mirroring stream.hpp::advance verbatim, adding
    // optional birth_cap/min_energy crowding controls and per-agent accounting.
    while (t < spec.horizon && s.live()) {
        const int live_now = s.live();
        sum_alive += live_now;
        if (live_now >= spec.birth_cap) ++ticks_at_cap;

        const auto tick = w.header()[kNextAbsoluteTick];
        const uint2 key = rng_tick_key(w.header(), tick);
        if (s.decay && tick % s.decay == 0) {
            auto* waste = field<std::uint16_t>(w.row, kWasteOffset);
            for (int site = 0; site < kSites; ++site)
                waste[site] -= waste[site] != 0;
        }
        const uint2 current = rng_tick_key(w.header(), tick + 12 + cfg.cue_shift);
        const uint2 past = rng_tick_key(w.header(), tick + 12 - cfg.lag);
        int score[kCapacity * kActions], intake[kCapacity], actions[kCapacity];
        std::uint8_t spoiled[kSites]{};
        s.m.decisions += live_now;
        for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
            const int site = w.positions()[j];
            const uint4 prior = counter_rng4x32(past, 0x71cf01u, site, 0, 0);
            const int sign = (prior.x & 1u) ? 1 : -1;
            spoiled[site] = sign * cfg.mapping < 0 && int(prior.z & 1023u) < cfg.strength;
            const uint4 draw = counter_rng4x32(current, 0x71cf01u, site, 0, 0);
            const auto raw = (run_mode == scramble) ? draw.y : draw.x;
            int cue = (raw & 1u) ? 1 : -1;
            auto& a = s.agents[j];
            for (int k = 0; k < kActions; ++k)
                score[j * kActions + k] = cfg.gain * adjust(a.g, a.h, k);
            a.h = update(a.g, a.h, cue, run_mode != cut);
        }

        // Snapshot pre-step alive status, age, and lifespan before any slot reuse
        std::array<std::uint64_t, kCapacity> pre_uid{};
        std::array<bool, kCapacity> pre_alive{};
        std::array<int, kCapacity> pre_age{};
        std::array<int, kCapacity> pre_lifespan{};
        const auto* pre_ages = field<std::uint16_t>(w.row, kAgeOffset);
        const auto* pre_traits = field<std::int16_t>(w.row, kExpressedTraitOffset);
        for (int j = 0; j < kCapacity; ++j) {
            pre_alive[j] = w.alive(j);
            pre_uid[j] = pre_alive[j] ? w.ids()[j] : 0;
            pre_age[j] = pre_ages[j];
            pre_lifespan[j] = 384 + (std::abs(int(pre_traits[expressed_trait_index(6, j)])) & 127);
        }

        std::uint64_t step_laws = s.freeze_native ? (laws & ~kMutation) : laws;
        if (live_now >= spec.birth_cap) step_laws &= ~kBirth;

        advance_reference_kernel(w.row, kStateBytes, w.scratch, sizeof(w.scratch),
            w.events, kEventRowsPerTick, &w.count, 1,
            step_laws, spec.min_energy, nullptr, spoiled,
            actions, score, intake);
        assert(w.header()[kStatus] == 0 && w.header()[kNextAbsoluteTick] == tick + 1);

        const auto* energies = field<std::int16_t>(w.row, kEnergyOffset);
        const auto* healths = field<std::int16_t>(w.row, kHealthOffset);
        const auto* ages = field<std::uint16_t>(w.row, kAgeOffset);
        const auto* traits = field<std::int16_t>(w.row, kExpressedTraitOffset);

        for (int j = 0; j < kCapacity; ++j) if (pre_alive[j]) {
            const int act = actions[j];
            if (act == 0) ++rests;
            else if (act >= 1 && act <= 4) ++moves;
            else if (act == 5) ++gathers;
            else if (act == 6) ++attacks;
            if (intake[j] > 0) { s.m.earned += intake[j]; ++s.m.good; }
            if (intake[j] < 0) { s.m.lost -= intake[j]; ++s.m.bad; }
        }

        // Handle death events first (rows 0..kCapacity-1)
        for (int j = 0; j < kCapacity; ++j) {
            const auto& e = w.events[j];
            if (e.event_kind != 1) continue;
            ++deaths;
            const int sl = int(e.event_id);
            if (!w.alive(sl)) {
                const int en = energies[sl];
                const int he = healths[sl];
                const int ag = ages[sl];
                const int lf = 384 + (std::abs(int(traits[expressed_trait_index(6, sl)])) & 127);
                if (en <= 0) ++deaths_energy;
                else if (he <= 0) ++deaths_health;
                else if (ag > lf) ++deaths_age;
                else ++deaths_reused;
            } else if (pre_age[sl] + 1 > pre_lifespan[sl]) {
                ++deaths_age;
            } else {
                ++deaths_reused;
            }

            if (e.agent_id < life.size()) {
                const auto& rec = life[e.agent_id];
                if (rec.born_in_trial) {
                    const long lived = long(tick) - long(rec.birth_tick) + 1;
                    ++completed_n;
                    sum_lifespan += lived;
                    sum_offspring += rec.offspring;
                    if (rec.has_invader_at_birth) {
                        ++inv_comp_n; inv_sum_life += lived; inv_sum_off += rec.offspring;
                    } else if (rec.is_pure_resident_at_birth) {
                        ++res_comp_n; res_sum_life += lived; res_sum_off += rec.offspring;
                    }
                }
            }
        }

        s.by_id.resize(w.header()[kNextAgentId]);
        if (life.size() < w.header()[kNextAgentId] + 1)
            life.resize(w.header()[kNextAgentId] + 1);

        // Handle birth events (rows kCapacity..2*kCapacity-1)
        for (int j = 0; j < kCapacity; ++j) {
            const auto& e = w.events[kCapacity + j];
            if (e.event_kind != 2) continue;
            for (auto pid : {e.parent_a_id, e.parent_b_id}) {
                if (pid < next_founder_id && marked.at(pid)) ++direct_credits;
                auto& pr = life.at(pid);
                if (pr.born_in_trial && pr.first_repro_tick < 0) {
                    pr.first_repro_tick = int(tick) - pr.birth_tick + 1;
                    ++breeder_n;
                    sum_age_first_repro += pr.first_repro_tick;
                    if (pr.has_invader_at_birth) {
                        ++inv_breed_n; inv_sum_afr += pr.first_repro_tick;
                    } else if (pr.is_pure_resident_at_birth) {
                        ++res_breed_n; res_sum_afr += pr.first_repro_tick;
                    }
                }
                ++pr.offspring;
            }
            s.child(j, e, key, cfg.mutation);
            int ik = (s.agents[j].g.copy[0] == i_allele) + (s.agents[j].g.copy[1] == i_allele);
            auto& cr = life.at(e.agent_id);
            cr.born_in_trial = true;
            cr.birth_tick = int(tick) + 1;
            cr.has_invader_at_birth = ik > 0;
            cr.is_pure_resident_at_birth = ik == 0;
        }
        ++t;
    }

    long inv_copies = 0, res_copies = 0, inv_carriers = 0, inv_homo = 0, inv_het = 0, founders = 0;
    for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
        const auto& g = s.agents[j].g;
        int ik = (g.copy[0] == i_allele) + (g.copy[1] == i_allele);
        int rk = (g.copy[0] == r_allele) + (g.copy[1] == r_allele);
        if (spec.resident != spec.invader) assert(ik + rk == 2);
        else { rk = 2; ik = 0; }
        inv_copies += ik;
        res_copies += rk;
        if (ik > 0) ++inv_carriers;
        if (ik == 2) ++inv_homo;
        if (ik == 1) ++inv_het;
        if (w.ids()[j] < next_founder_id && ik > 0) ++founders;
    }
    assert(!s.m.mutations && !w.header()[kMutationCount]);

    const double mean_life = completed_n ? double(sum_lifespan) / double(completed_n) : 0.0;
    const double mean_off = completed_n ? double(sum_offspring) / double(completed_n) : 0.0;
    const double mean_afr = breeder_n ? double(sum_age_first_repro) / double(breeder_n) : 0.0;
    const double inv_ml = inv_comp_n ? double(inv_sum_life) / double(inv_comp_n) : 0.0;
    const double inv_mo = inv_comp_n ? double(inv_sum_off) / double(inv_comp_n) : 0.0;
    const double inv_mafr = inv_breed_n ? double(inv_sum_afr) / double(inv_breed_n) : 0.0;
    const double res_ml = res_comp_n ? double(res_sum_life) / double(res_comp_n) : 0.0;
    const double res_mo = res_comp_n ? double(res_sum_off) / double(res_comp_n) : 0.0;
    const double res_mafr = res_breed_n ? double(res_sum_afr) / double(res_breed_n) : 0.0;

    std::cout << std::fixed << std::setprecision(4)
              << spec.experiment << ',' << spec.seed << ',' << spec.strength << ',' << spec.decay
              << ',' << spec.mapping << ',' << spec.birth_cap << ',' << spec.min_energy
              << ',' << spec.resident << ',' << spec.invader << ',' << spec.zygosity
              << ',' << spec.dose << ',' << spec.horizon << ',' << t << ',' << s.live()
              << ',' << inv_copies << ',' << res_copies << ',' << inv_carriers
              << ',' << inv_homo << ',' << inv_het << ',' << founders << ',' << direct_credits
              << ',' << s.m.births << ',' << s.m.breeders << ',' << deaths
              << ',' << deaths_energy << ',' << deaths_health << ',' << deaths_age << ',' << deaths_reused
              << ',' << completed_n << ',' << mean_life << ',' << mean_off
              << ',' << breeder_n << ',' << mean_afr
              << ',' << inv_comp_n << ',' << inv_ml << ',' << inv_mo << ',' << inv_breed_n << ',' << inv_mafr
              << ',' << res_comp_n << ',' << res_ml << ',' << res_mo << ',' << res_breed_n << ',' << res_mafr
              << ',' << s.m.decisions << ',' << rests << ',' << gathers << ',' << moves << ',' << attacks
              << ',' << s.m.good << ',' << s.m.bad << ',' << s.m.earned << ',' << s.m.lost
              << ',' << ticks_at_cap << ',' << sum_alive << '\n';
}
} // namespace

int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        TrialSpec spec;
        if (!(iss >> spec.experiment >> spec.seed >> spec.strength >> spec.decay
                  >> spec.mapping >> spec.birth_cap >> spec.min_energy
                  >> spec.resident >> spec.invader >> spec.zygosity
                  >> spec.dose >> spec.horizon)) return 2;
        run_trial(spec);
    }
    return std::cout.flush() ? 0 : 1;
}
"""


def build_harness(exe: Path) -> Path:
    """Compile temporary C++20 audit harness against unmodified stream.hpp."""
    if not shutil.which("g++"):
        raise RuntimeError("g++ compiler required for W32 mechanism audit")
    stream_hpp = (DELAY_DIR / "stream.hpp").resolve()
    src_path = exe.with_suffix(".cpp")
    src_path.write_text(_CPP_HARNESS.replace("STREAM_HPP_PATH", str(stream_hpp)), encoding="utf-8")
    subprocess.run(
        ["g++", "-std=c++20", "-O3", "-fno-strict-aliasing", str(src_path), "-o", str(exe)],
        check=True,
    )
    return exe


def default_specs(seeds: tuple[int, ...] = FRESH_SEEDS, horizon: int = 1800) -> list[tuple[Any, ...]]:
    """Bounded experiment matrix covering all required controls and interventions."""
    specs: list[tuple[Any, ...]] = []
    for seed in seeds:
        # 1. Core anomaly decomposition + matched inert/active controls (viable resident, cap 512)
        for arm in ("tag", "cut", "noise", "recent", "minimal", "first", "second"):
            specs.append(("core_viable", seed, 256, 1, 1, 512, 30, "blank", arm, "hom", 32, horizon))
        # 2. Direct reciprocal donor competition (first/minimal vs second, both directions!)
        specs.append(("reciprocal", seed, 256, 1, 1, 512, 30, "first", "second", "hom", 32, horizon))
        specs.append(("reciprocal", seed, 256, 1, 1, 512, 30, "second", "first", "hom", 32, horizon))
        specs.append(("reciprocal", seed, 256, 1, 1, 512, 30, "minimal", "second", "hom", 32, horizon))
        specs.append(("reciprocal", seed, 256, 1, 1, 512, 30, "second", "minimal", "hom", 32, horizon))
        # 3. Reversed polarity (mapping = -1): adversarial +minimal and sign-symmetric -minimal
        specs.append(("polarity_rev", seed, 256, 1, -1, 512, 30, "blank", "tag", "hom", 32, horizon))
        specs.append(("polarity_rev", seed, 256, 1, -1, 512, 30, "blank", "minimal", "hom", 32, horizon))
        specs.append(("polarity_rev", seed, 256, 1, -1, 512, 30, "blank", "neg_minimal", "hom", 32, horizon))
        specs.append(("polarity_rev", seed, 256, 1, -1, 512, 30, "blank", "neg_second", "hom", 32, horizon))
        # 4. Matched dosage / zygosity (dose=32 as 16 homozygotes vs 32 heterozygotes)
        specs.append(("zygosity", seed, 256, 1, 1, 512, 30, "blank", "minimal", "het", 32, horizon))
        specs.append(("zygosity", seed, 256, 1, 1, 512, 30, "blank", "second", "het", 32, horizon))
        # 5. Separate capacity / crowding intervention (birth_cap=320 & min_energy=60)
        for arm in ("tag", "minimal"):
            specs.append(("capacity_320", seed, 256, 1, 1, 320, 30, "blank", arm, "hom", 32, horizon))
            specs.append(("crowding_me60", seed, 256, 1, 1, 512, 60, "blank", arm, "hom", 32, horizon))
        # 6. Hard rescue environment (strength=1024, ordinary waste clearance)
        for arm in ("tag", "minimal", "second"):
            specs.append(("rescue_hard", seed, 1024, 0, 1, 512, 30, "blank", arm, "hom", 32, horizon))
    return specs


def run_specs(specs: list[tuple[Any, ...]]) -> list[dict[str, Any]]:
    """Run specs single-threaded inside a temporary directory and parse structured rows."""
    stdin_text = "\n".join(" ".join(map(str, sp)) for sp in specs) + "\n"
    with tempfile.TemporaryDirectory() as tmp:
        exe = build_harness(Path(tmp) / "mechanism_audit")
        out = subprocess.check_output([str(exe)], input=stdin_text, text=True)
    rows: list[dict[str, Any]] = []
    for raw in csv.reader(out.splitlines()):
        if len(raw) != len(HEADER):
            raise ValueError(f"unexpected row width {len(raw)} != {len(HEADER)}")
        d: dict[str, Any] = {}
        for k, v in zip(HEADER, raw):
            if k in ("experiment", "resident", "invader", "zygosity"):
                d[k] = v
            elif "mean_" in k:
                d[k] = float(v)
            else:
                d[k] = int(v)
        # Derived separated metrics (never collapsed into one universal scalar)
        alive = d["alive"]
        elapsed = max(1, d["elapsed"])
        mean_alive = d["sum_alive"] / elapsed
        nonempty = d["good"] + d["bad"]
        d["frequency"] = (d["invader_copies"] / (2 * alive)) if alive > 0 else 0.0
        d["survived"] = int(alive > 0)
        d["retained"] = int(d["invader_copies"] > 0)
        d["majority"] = int(d["frequency"] > 0.5)
        d["fixed"] = int(alive > 0 and d["invader_copies"] == 2 * alive)
        d["parent_credits_per_founder"] = d["direct_credits"] / (
            d["dose"] if d["zygosity"] == "het" else (d["dose"] + 1) // 2
        )
        d["population_turnover"] = d["deaths"] / max(1.0, mean_alive)
        d["breeder_fraction"] = d["breeders"] / max(1, d["births"])
        d["net_intake"] = d["earned"] - d["lost"]
        d["net_intake_per_decision"] = d["net_intake"] / max(1, d["decisions"])
        d["spoiled_rate"] = d["bad"] / max(1, nonempty)
        d["rest_rate"] = d["rests"] / max(1, d["decisions"])
        d["gather_rate"] = d["gathers"] / max(1, d["decisions"])
        d["move_rate"] = d["moves"] / max(1, d["decisions"])
        d["mean_alive"] = mean_alive
        d["density"] = mean_alive / 1024.0
        d["ticks_at_cap_fraction"] = d["ticks_at_cap"] / elapsed
        rows.append(d)
    return rows


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate rows by (experiment, resident, invader, zygosity, dose, birth_cap, min_energy, mapping)."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (
            f"{r['experiment']}|res={r['resident']}|inv={r['invader']}"
            f"|{r['zygosity']}{r['dose']}|cap={r['birth_cap']}|me={r['min_energy']}"
            f"|map={r['mapping']}|s={r['strength']}"
        )
        grouped[key].append(r)

    metrics = (
        "frequency", "survived", "retained", "majority", "fixed",
        "alive", "mean_alive", "density", "ticks_at_cap_fraction",
        "births", "breeders", "breeder_fraction", "deaths",
        "deaths_energy", "deaths_health", "deaths_age", "deaths_reused_non_age",
        "population_turnover", "parent_credits_per_founder",
        "mean_lifespan", "mean_offspring", "mean_age_first_repro",
        "invader_mean_lifespan", "invader_mean_offspring", "invader_mean_age_first_repro",
        "resident_mean_lifespan", "resident_mean_offspring", "resident_mean_age_first_repro",
        "net_intake", "net_intake_per_decision", "spoiled_rate",
        "rest_rate", "gather_rate", "move_rate",
    )
    out: dict[str, dict[str, Any]] = {}
    for key, rs in sorted(grouped.items()):
        entry: dict[str, Any] = {"n": len(rs)}
        for m in metrics:
            entry[m] = float(np.mean([x[m] for x in rs]))
        out[key] = entry
    return out


def audit_autopilot_ranking(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Read-only audit of breeding-child usage in Autopilot and research ranking code.

    Preserves all historical rankings untouched and explicitly does NOT propose or
    substitute a replacement universal scalar fitness metric.
    """
    checks = [
        ("examples/research/duet/autopilot/coordinator/attention.py", "breeders", False,
         "Review-queue ranking uses pre-challenge flags/shares/response, not breeding children."),
        ("examples/research/duet/autopilot/prospect/policy.py", "breeders", False,
         "Adaptive field-wave ranking uses error/survival/boundary distance/seed, not breeding children."),
        ("examples/research/duet/autopilot/inquiry/policy.py", "breeders", False,
         "Birth-case ranking uses survival-flip stability/repeats/pedigree/seed/uid, not breeding children."),
        ("examples/research/duet/autopilot/why_check/screen.py", "breeders", False,
         "Birth nomination uses transmitted copies, tick population size, and hash, not breeding children."),
        ("examples/research/duet/autopilot/desk/discover.py", "breeders", False,
         "Casebook card ordering uses priority integer and id, not breeding children."),
        ("examples/research/duet/autopilot/finder/run.py", "breeders", True,
         "Includes window_mean/breeders as a candidate survival-prediction feature in 5-fold CV."),
        ("examples/research/duet/autopilot/lifetime/assay.py", "never a breeding or selection signal", True,
         "Explicitly prohibits using assessment scores as a breeding or selection signal."),
        ("examples/research/delay/RESULTS.md", "breeding children", True,
         "Uses distinct window-born breeding children as primary population-level outcome contrast."),
        ("examples/research/delay/portability/PLAN.md", "distinct breeding children", True,
         "Includes distinct breeding children among donor-level outcome predictors."),
        ("examples/research/week/analyze.py", "test_breeders", True,
         "Uses breeders/test_breeders alongside survival as primary comparison endpoints."),
        ("examples/research/duet/compare.py", "breeders", True,
         "Computes intact minus control breeding children across timing/cue/cut/reset contrasts."),
        ("examples/research/delay/invasion/RESULTS.md", "population count used to rank simulation outcomes", True,
         "Explicitly documents that minimal allele wins 80/80 in frequency while reducing breeding children by 507.5."),
    ]
    findings = []
    for rel, needle, expected, note in checks:
        path = repo_root / rel
        if not path.is_file():
            findings.append(dict(path=rel, exists=False, matched=False, expected=expected, note=note))
            continue
        text = path.read_text(encoding="utf-8")
        matched = needle in text
        findings.append(dict(path=rel, exists=True, matched=matched, expected=expected, needle=needle, note=note))
    return dict(
        schema="w32.autopilot-ranking-audit.v1",
        historical_rankings_modified=False,
        universal_scalar_fitness_substituted=False,
        recommendation=(
            "Do NOT replace breeding children with another universal scalar fitness metric. "
            "Report frequency, establishment, individual lifetime offspring, population turnover, "
            "age at first reproduction, lifespan, intake, persistence, rescue, and density separately."
        ),
        findings=findings,
    )


def run_audit(seeds: tuple[int, ...] = FRESH_SEEDS, horizon: int = 1800) -> dict[str, Any]:
    specs = default_specs(seeds=seeds, horizon=horizon)
    rows = run_specs(specs)
    summary = summarize_rows(rows)
    # Build paired minimal-vs-tag anomaly decomposition in core_viable
    core_by_seed = defaultdict(dict)
    for r in rows:
        if r["experiment"] == "core_viable":
            core_by_seed[r["seed"]][r["invader"]] = r
    deltas = {}
    for metric in (
        "frequency", "parent_credits_per_founder", "breeders", "births", "deaths",
        "deaths_energy", "deaths_health", "deaths_age", "deaths_reused_non_age",
        "mean_lifespan", "mean_offspring", "mean_age_first_repro",
        "rest_rate", "gather_rate", "move_rate", "spoiled_rate",
        "net_intake", "population_turnover", "mean_alive", "ticks_at_cap_fraction",
    ):
        vals = [core_by_seed[s]["minimal"][metric] - core_by_seed[s]["tag"][metric] for s in seeds]
        deltas[metric] = dict(
            mean=float(np.mean(vals)),
            wins=int(sum(v > 0 for v in vals)),
            ties=int(sum(v == 0 for v in vals)),
            losses=int(sum(v < 0 for v in vals)),
        )
    # Check exact first == minimal identity across core_viable
    first_eq_minimal = all(
        all(
            core_by_seed[s]["first"][k] == core_by_seed[s]["minimal"][k]
            for k in ("alive", "invader_copies", "births", "breeders", "deaths", "direct_credits", "good", "bad", "earned", "lost")
        )
        for s in seeds
    )
    payload = dict(
        schema=SCHEMA,
        execution_authority=False,
        seeds=list(seeds),
        horizon=horizon,
        total_trials=len(rows),
        first_equals_minimal_all_core=first_eq_minimal,
        minimal_vs_tag_core_deltas=deltas,
        summary=summary,
        autopilot_ranking_audit=audit_autopilot_ranking(),
    )
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    payload["sha256"] = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origins", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=1800)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()
    seeds = FRESH_SEEDS[: args.origins] if args.origins <= len(FRESH_SEEDS) else tuple(
        805000017 + 2029 * i for i in range(args.origins)
    )
    report = run_audit(seeds=seeds, horizon=args.horizon)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
