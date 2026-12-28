// Duet only. Include after full_evolution_v2.cu. The warp that committed
// the native child also owns all 90 loci of each inherited memory strand.
#pragma once

namespace {
namespace sprint_genes {
constexpr unsigned full = 0xffffffffu;
constexpr int loci = mem::length(mem::capacity);
static_assert(loci == 90 && kWarpSize == 32 && kActions == 7);

// Each lane writes one physical locus of a 32-byte tile. Recover its
// original draw address, including unused draws on one-unit strands.
__host__ __device__ constexpr int address(int site) {
    if (site >= 22) return site;
    if (site < 2) return 2 * site;
    if (site < 9) return 8 + 2 * (site - 2);
    if (site == 9) return 4;
    if (site < 12) return 1 + 2 * (site - 10);
    if (site < 19) return 9 + 2 * (site - 12);
    return site == 19 ? 6 : site == 20 ? 5 : 7;
}
static_assert([] {
    for (int i = 0; i < loci; ++i)
        if (address(mem::legacy(i)) != i) return false;
    return true;
}());

__device__ __forceinline__ unsigned proposal(unsigned v) {
    return (v & 1023u) >= 8 ? 0u : (v & 1024u) ? 1u : 255u;
}

__device__ __forceinline__ int mutate(
    mem::Strand& dst, const mem::Strand& src, mem::GeneticCounts& q,
    uint2 key, std::uint64_t uid, int side, unsigned draw, int lane
) {
    const int size = src.size;
    const int next = mem::move_size(size, draw);
    const int length = mem::length(size);
    const int stop = size == 1 ? mem::length(2) : length;
    unsigned packed = 0;
    if (4 * lane < stop) {
        const auto v = counter_rng4x32(key, 0x71cf03u, uid, side, lane);
        packed = proposal(v.x) | (proposal(v.y) << 8) |
                 (proposal(v.z) << 16) | (proposal(v.w) << 24);
    }

    unsigned changes = 0, inherited = 0, lost = 0;
    #pragma unroll
    for (int tile = 0; tile < 3; ++tile) {
        const int site = tile * 32 + lane;
        const int k = address(site);
        const unsigned word = __shfl_sync(full, packed, k / 4);
        const int delta = static_cast<std::int8_t>(word >> (8 * (k & 3)));
        const int old = site < loci ? src.bases[site] : 0;
        const int value = old + delta;
        const bool changed = site < length && delta && value >= -3 && value <= 3;
        const bool deleted = site < length && site >= mem::length(next);
        // Even a discarded locus contributes a successful point edit.
        if (site < loci) dst.bases[site] = deleted ? 0 : changed ? value : old;
        const unsigned edits = __ballot_sync(full, changed);
        const unsigned clears = __ballot_sync(full, deleted) | edits;
        if (!lane) {
            const auto marks = src.tags[tile];
            dst.tags[tile] = marks & ~clears;
            changes += __popc(edits);
            inherited += __popc(marks & ~clears);
            lost += __popc(marks & clears);
        }
    }
    if (!lane) {
        dst.size = next;
        dst.reserved = src.reserved;
        q.point_changes += changes;
        q.up_attempts += (draw & 1023u) < 24;
        q.down_attempts += (draw & 1023u) >= 24 && (draw & 1023u) < 48;
        q.additions += next > size;
        q.deletions += next < size;
        q.inherited += inherited;
        q.lost += lost;
    }
    return next;
}

// Swaps use the original common prefix. Tags follow transferred bases
// even for equal-valued loci. Only value changes count for mosaics.
__device__ __forceinline__ void transmit(
    mem::Strand& dst, const mem::Strand& src, const mem::Strand& other,
    mem::GeneticCounts& q, int law, unsigned switches, int lane
) {
    const int common = min(int(src.size), int(other.size));
    switches &= ((1u << common) - 1) & ~1u;
    unsigned changes = 0, rows = 0;
    #pragma unroll
    for (int tile = 0; tile < 3; ++tile) {
        const int site = tile * 32 + lane;
        const int row = (site >= mem::length(1)) + (site >= mem::length(2)) +
                        (site >= mem::length(3)) + (site >= mem::length(4)) +
                        (site >= mem::length(5));
        const int p = site - mem::length(row);
        const bool swap = site < loci && (switches & (1u << row)) &&
            (law != 4 || p == 1 || site == mem::length(row + 1) - 1 ||
             (p >= 10 && !(p & 1)));
        const int old = site < loci ? src.bases[site] : 0;
        const int alt = site < loci ? other.bases[site] : 0;
        const bool changed = swap && old != alt;
        if (site < loci) dst.bases[site] = swap ? alt : old;
        const auto transfers = __ballot_sync(full, swap);
        if (!lane)
            dst.tags[tile] = (src.tags[tile] & ~transfers) | (other.tags[tile] & transfers);
        changes += __popc(__ballot_sync(full, changed));
        if (changed) rows |= 1u << row;
        // Row zero cannot switch. Its bit records any remaining mismatch.
        if (!swap && site < mem::length(src.size) && old != alt) rows |= 1u;
    }
    for (int d = 16; d; d >>= 1) rows |= __shfl_down_sync(full, rows, d);
    if (!lane) {
        dst.size = src.size;
        dst.reserved = src.reserved;
        q.joint += common >= 3;
        q.packet_eligible += max(0, common - 1);
        q.switched += __popc(switches);
        q.changed += __popc(rows >> 1);
        q.loci += changes;
        q.copies += changes != 0;
        q.mosaics += changes && (src.size != other.size || (rows & 1u));
    }
}

__device__ __forceinline__ void express(mem::Net& net, const mem::Genes& g, int lane) {
    const int n = g.size();
    if (!lane) net.width = n;
    if (lane < 6) {
        net.h[lane] = 0;
        net.sense[lane] = lane < n ? mem::sign(g.get(mem::input(lane))) : 0;
    }
    if (lane < 15) {
        const int i = 1 + (lane >= 1) + (lane >= 3) + (lane >= 6) + (lane >= 10);
        const int j = lane - mem::Net::index(i, 0);
        net.edges[lane] = i < n ? mem::sign(g.get(mem::link(i, j))) : 0;
    }
    for (int k = lane; k < 6 * kActions; k += 32) {
        const int i = k / kActions, a = k % kActions;
        net.out[i][a] = i < n ? g.get(mem::motor(i, a)) : 0;
    }
}
}  // namespace sprint_genes

__device__ inline void sprint_born(duet::Overlay& s, std::uint8_t* row, int pa,
                                   int pb, int j, uint2 key, bool developing) {
    using namespace sprint_genes;
    const int lane = threadIdx.x & 31;
    auto& a = s.agent[j];
    auto& t = s.tally[j];
    auto& q = t.genetics;
    const auto uid = field<std::uint64_t>(row, kAgentIdOffset)[j];
    auto* energy = field<std::int16_t>(row, kEnergyOffset);
    if (!lane) {
        energy[pa] += 15;
        energy[pb] += 15;
        energy[j] = 30;
        a.age = 0;
        ++(developing ? t.dev_births : t.births);
    }
    if (lane < kActions)
        field<std::int32_t>(row, kExpressedPolicyOffset)[expressed_policy_index(lane, 3, j)]
            &= 0xff00ffffu;
    if (lane < 6) a.values[lane] = 0;
    if (lane < 2) a.sites[lane] = a.amounts[lane] = 0;

    // One Philox pass for strand selection (lane 0), growth (1,2) and
    // silent controls (3..6), or two sets of challenge row draws (1..10).
    const int law = s.item.law;
    uint4 v{};
    if (lane == 0 || (developing ? lane <= 6 : law && lane <= 10)) {
        const unsigned domain = lane == 0 ? 0x71cf02u :
            developing ? 0x71d101u + (lane - 1) / 2 : 0x71d56fu;
        const int side = lane == 0 ? 0 :
            developing ? (lane - 1) & 1 : (lane - 1) / 5;
        const int draw = lane == 0 || developing ? 0 :
            law == 3 ? 1 : 1 + (lane - 1) % 5;
        v = counter_rng4x32(key, domain, uid, side, draw);
    }
    const unsigned scalar = v.x ^ v.y ^ v.z ^ v.w;
    const auto bits = __shfl_sync(full, scalar, 0);
    const unsigned switches = __ballot_sync(full,
        !developing && law && lane && lane <= 10 && (scalar & 7u) < (law == 1 ? 1u : 4u));
    int donor = -1, src = -1, first = 0;
    #pragma unroll 1
    for (int side = 0; side < 2; ++side) {
        const auto& parent = s.agent[side ? pb : pa].genes;
        const int c = (bits >> side) & 1;
        const auto& old = parent.copy[c];
        auto& dst = a.genes.copy[side];
        if (developing) {
            const auto draw = __shfl_sync(full, v.x, side + 1);
            const auto pick = __shfl_sync(full, v.y, side + 1);
            const int next = mutate(dst, old, q, key, uid, side, draw, lane);
            if (old.size && next > old.size && (!side || next > first)) {
                donor = side;
                src = __umulhi(pick, unsigned(old.size));
            }
            if (!side) first = next;
        } else {
            transmit(dst, old, parent.copy[1 - c], q, law, switches >> (5 * side), lane);
        }
        const auto silent = __shfl_sync(full, scalar, 3 + side + 2 * (lane & 1));
        if (lane < 2) {
            const int x = parent.silent[lane][c];
            a.genes.silent[lane][side] = developing ? mem::move_size(x, silent) : x;
        }
    }
    __syncwarp(full);
    // Rare additions read the post-edit diploid circuit. Keep a single
    // writer for tags and counters while reusing the canonical placement.
    auto& g = a.genes;
    if (!lane && donor >= 0 && g.copy[donor].size > g.copy[1 - donor].size) {
        ++q.eligible;
        const int mode = s.item.mode;
        if (mode) {
            auto& out = g.copy[donor];
            const int n = out.size - 1;
            const auto before = q.placed;
            mem::place(out, mem::input(n), mem::sign(g.get(mem::input(src))),
                       mode, key, uid, donor, q);
            for (int k = 0; k < src; ++k)
                mem::place(out, mem::link(n, k), mem::sign(g.get(mem::link(src, k))),
                           mode, key, uid, donor, q);
            q.populated += q.placed > before;
        }
    }
    __syncwarp(full);
    express(a.net, g, lane);
    __syncwarp(full);
}
}  // namespace
