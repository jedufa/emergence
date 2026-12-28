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

// Each lane carries three diploid locus sums for positions lane+32*t.
// Bias each allele by 3. Values are in [0,6], so the packed byte sums
// never carry. A shorter strand contributes zero past its active end.
__device__ __forceinline__ unsigned add_locus(int value, int tile) {
    return unsigned(value + 3) << (8 * tile);
}

__device__ __forceinline__ int read_sum(unsigned sums, int site) {
    const auto word = __shfl_sync(full, sums, site & 31);
    return int((word >> (8 * (site >> 5))) & 255) - 6;
}

__device__ __forceinline__ unsigned proposals(uint4 v) {
    return proposal(v.x) | (proposal(v.y) << 8) |
           (proposal(v.z) << 16) | (proposal(v.w) << 24);
}

// Draws 0..8 of both strands share the selection/growth pass. These 36
// proposals cover every strand of size <=3. The second pass is optional
// and covers both sides up to the maximum width, 90 loci in total per side.
// Selection and all draw addresses are unchanged. Extra draws have no state.
__device__ __forceinline__ int mutate(
    mem::Strand& dst, const mem::Strand& src, mem::GeneticCounts& q,
    int side, unsigned draw, unsigned prefix, unsigned suffix, int lane, unsigned& sums
) {
    const int size = src.size;
    const int next = mem::move_size(size, draw);
    const int length = mem::length(size);
    const int kept = mem::length(next);
    unsigned changes = 0, inherited = 0, lost = 0;
#ifdef FINAL_ROLL
    #pragma unroll 1
#else
    #pragma unroll
#endif
    for (int tile = 0; tile < 3; ++tile) {
        const int site = tile * 32 + lane;
        const int k = address(site);
        unsigned lo = 0, hi = 0;
        // The middle tile straddles the two draw ranges. All lanes must
        // supply their registers, including the unused tail of the tile.
        if (tile != 2) lo = __shfl_sync(full, prefix, (7 + 9 * side + k / 4) & 31);
        if (tile != 0) hi = __shfl_sync(full, suffix, (16 * side + k / 4 - 9) & 31);
        const auto word = k < 36 ? lo : hi;
        const int delta = static_cast<std::int8_t>(word >> (8 * (k & 3)));
        const int old = site < loci ? src.bases[site] : 0;
        const int value = old + delta;
        const bool changed = site < length && delta && value >= -3 && value <= 3;
        const bool deleted = site < length && site >= kept;
        // Even a discarded locus contributes a successful point edit.
        const int base = deleted ? 0 : changed ? value : old;
        if (site < loci) dst.bases[site] = base;
        sums += add_locus(site < kept ? base : 0, tile);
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
    mem::GeneticCounts& q, int law, unsigned switches, int lane, unsigned& sums
) {
    const int common = min(int(src.size), int(other.size));
    switches &= ((1u << common) - 1) & ~1u;
    unsigned changes = 0, rows = 0;
#ifdef FINAL_ROLL
    #pragma unroll 1
#else
    #pragma unroll
#endif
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
        const int base = swap ? alt : old;
        if (site < loci) dst.bases[site] = base;
        sums += add_locus(site < mem::length(src.size) ? base : 0, tile);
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

// Only the new highest row can receive a duplicate. Its possible inputs
// are offsets 0,9,11,13,15. The offsets are unique modulo 32, so every
// recipient is already in its owning lane. Source indices refer to the
// post-edit diploid circuit. Additions never alter a source or a motor.
__device__ __forceinline__ void duplicate(
    mem::Strand& out, int side, int n, int src, int mode, uint2 key,
    std::uint64_t uid, mem::GeneticCounts& q, int lane, unsigned& sums
) {
    if (!lane) ++q.eligible;
    if (!mode) return;
    const int p = (lane - mem::input(n)) & 31;
    const bool link = (p & 1) && p >= 9 && p < 9 + 2 * src;
    const int source = link ? mem::link(src, (p - 9) / 2) : mem::input(src);
    const int site = mem::input(n) + p;
    const int sign = mem::sign(read_sum(sums, source));
    const bool place = (p == 0 || link) && sign;
    // The same locations may have been cleared by the inheritance store.
    __syncwarp(full);
    if (place) {
        const int value = mode == 2 ?
            ((counter_rng32(key, 0x71d376u, uid, side, site) & 1u) ? 1 : -1) : sign;
        out.bases[site] = value;
        sums += unsigned(value) << (8 * (site >> 5));
    }
    const auto placed = __ballot_sync(full, place);
    if (!lane) {
        q.placed += __popc(placed);
        q.populated += placed != 0;
    }
#ifdef FINAL_ROLL
    #pragma unroll 1
#else
    #pragma unroll
#endif
    for (int i = 0; i < 3; ++i) {
        const auto marks = __ballot_sync(full, place && (site >> 5) == i);
        if (!lane && marks) out.tags[i] |= marks;
    }
}

// Read the two strands' signed sum directly from warp registers. Assign
// each lane two adjacent-plane bytes so the two writes cover a contiguous
// 64-byte tail. Use object bytes for signed weights and the final width.
__device__ __forceinline__ void express(mem::Net& net, int n, unsigned sums, int lane) {
    static_assert(offsetof(mem::Net, sense) == 24 && offsetof(mem::Net, edges) == 30);
    static_assert(offsetof(mem::Net, out) == 45 && offsetof(mem::Net, width) == 87);
    auto* bytes = reinterpret_cast<unsigned char*>(&net) + offsetof(mem::Net, sense);
    if (lane < 6) net.h[lane] = 0;
    const int edge = lane - 6;
    const int i = 1 + (edge >= 1) + (edge >= 3) + (edge >= 6) + (edge >= 10);
    const int k = lane - 21;
    const int site = lane < 6 ? mem::input(lane) :
        lane < 21 ? mem::link(i, edge - mem::Net::index(i, 0)) :
        mem::motor(k / 7, k % 7);
    const auto first = read_sum(sums, site);
    const auto second = read_sum(sums, mem::motor((k + 32) / 7, (k + 32) % 7));
    bytes[lane] = lane < 21 ? mem::sign(first) : first;
    bytes[lane + 32] = lane == 31 ? n : second;
}
} // namespace sprint_genes

// Requires final/alleles.cuh and direct 15-unit parent debits by the caller.
// The UID is the same computed rank-based value used by allele_child.
__device__ __forceinline__ void sprint_born(
    duet::Overlay& s, std::uint8_t*, int pa, int pb, int j, uint2 key, bool developing,
    std::uint64_t uid
) {
    using namespace sprint_genes;
    const int lane = threadIdx.x & 31;
    auto& a = s.agent[j];
    auto& t = s.tally[j];
    auto& q = t.genetics;
    if (!lane) {
        a.age = 0;
        ++(developing ? t.dev_births : t.births);
    }
    if (lane < 6) a.values[lane] = 0;
    if (lane < 2) a.sites[lane] = a.amounts[lane] = 0;

    // Control addresses as in Sprint. Lanes 7..24 cover the first nine
    // four-locus mutation draws on *each* side on the same Philox pass.
    const int law = s.item.law;
    uint4 v{};
    if (developing ? lane <= 24 : lane == 0 || (law && lane <= 10)) {
        const bool point = developing && lane >= 7;
        const unsigned domain = lane == 0 ? 0x71cf02u : point ? 0x71cf03u :
            developing ? 0x71d101u + (lane - 1) / 2 : 0x71d56fu;
        const int side = lane == 0 ? 0 : point ? (lane - 7) / 9 :
            developing ? (lane - 1) & 1 : (lane - 1) / 5;
        const int draw = point ? (lane - 7) % 9 : lane == 0 || developing ? 0 :
            law == 3 ? 1 : 1 + (lane - 1) % 5;
        v = counter_rng4x32(key, domain, uid, side, draw);
    }
    const unsigned scalar = v.x ^ v.y ^ v.z ^ v.w;
    const auto bits = __shfl_sync(full, scalar, 0);
    const unsigned switches = __ballot_sync(full,
        !developing && law && lane && lane <= 10 && (scalar & 7u) < (law == 1 ? 1u : 4u));
    const int width_a = s.agent[pa].genes.copy[bits & 1].size;
    const int width_b = s.agent[pb].genes.copy[(bits >> 1) & 1].size;
    unsigned prefix = 0, suffix = 0;
    if (developing) {
        prefix = proposals(v);
        if (width_a > 3 || width_b > 3)
            suffix = proposals(counter_rng4x32(key, 0x71cf03u, uid, lane >> 4, 9 + (lane & 15)));
    }
    int donor = -1, src = -1, first = 0, second = 0;
    unsigned sums = 0;
    #pragma unroll 1
    for (int side = 0; side < 2; ++side) {
        const auto& parent = s.agent[side ? pb : pa].genes;
        const int c = (bits >> side) & 1;
        const auto& old = parent.copy[c];
        auto& dst = a.genes.copy[side];
        if (developing) {
            const auto draw = __shfl_sync(full, v.x, side + 1);
            const auto pick = __shfl_sync(full, v.y, side + 1);
            const int next = mutate(dst, old, q, side, draw, prefix, suffix, lane, sums);
            const int size = side ? width_b : width_a;
            if (size && next > size && (!side || next > first)) {
                donor = side;
                src = __umulhi(pick, unsigned(size));
            }
            if (!side) first = next;
            else second = next;
        } else {
            transmit(dst, old, parent.copy[1 - c], q, law, switches >> (5 * side), lane, sums);
        }
        const auto silent = __shfl_sync(full, scalar, 3 + side + 2 * (lane & 1));
        if (lane < 2) {
            const int x = parent.silent[lane][c];
            a.genes.silent[lane][side] = developing ? mem::move_size(x, silent) : x;
        }
    }
    const int n = developing ? max(first, second) : max(width_a, width_b);
    if (developing && donor >= 0 && (donor ? second > first : first > second))
        duplicate(a.genes.copy[donor], donor, n - 1, src, s.item.mode, key, uid, q, lane, sums);
    express(a.net, n, sums, lane);
    // The block synchronizes after all births, before any consumer.
}
} // namespace
