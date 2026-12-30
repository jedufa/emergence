#!/usr/bin/env python3
"""Claim 2 reproduction: Corrupted diploid trait genotype hashing.

Tests the live Python function tracked_genotype_state_id_v1 from
emergence_contracts/exact_natural_source_state.py AND compiles/runs the exact
C++ tracked_genotype_state_digest byte-projection logic from
emergence_evidence/native/compact_reducer_state_v1.cpp:705-749 against the
<224b32h native 288-byte genome layout.
"""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from emergence_contracts.exact_natural_source_state import (
    tracked_genotype_state_id_v1,
)

GENOME_STRUCT = struct.Struct("<224b32h")


def make_genome(h0: list[int], h1: list[int], policy: list[int] | None = None) -> bytes:
    assert len(h0) == 16 and len(h1) == 16
    pol = [0] * 224 if policy is None else policy
    return GENOME_STRUCT.pack(*pol, *h0, *h1)


def corrected_tracked_digest(genome_bytes: bytes, policy_loci: tuple[int, ...], trait_loci: tuple[int, ...]) -> str:
    """Reference digest reading <h int16 pairs at 224 + 2*locus and 224 + 2*(16+locus)."""
    policy = genome_bytes[:224]
    trait = genome_bytes[224:]
    encoded = bytearray(b"tg1\x00")
    encoded.extend(len(policy_loci).to_bytes(2, "little"))
    for locus in policy_loci:
        encoded.extend(locus.to_bytes(2, "little"))
        encoded.extend(int.from_bytes(policy[locus : locus + 1], "little", signed=True).to_bytes(2, "little", signed=True))
        encoded.extend(int.from_bytes(policy[112 + locus : 113 + locus], "little", signed=True).to_bytes(2, "little", signed=True))
    encoded.extend(len(trait_loci).to_bytes(2, "little"))
    for locus in trait_loci:
        encoded.extend(locus.to_bytes(2, "little"))
        h0_val = struct.unpack_from("<h", trait, locus * 2)[0]
        h1_val = struct.unpack_from("<h", trait, (16 + locus) * 2)[0]
        encoded.extend(h0_val.to_bytes(2, "little", signed=True))
        encoded.extend(h1_val.to_bytes(2, "little", signed=True))
    return "sha256:" + hashlib.sha256(bytes(encoded)).hexdigest()


def run_cpp_snippet_digest(genome_bytes: bytes, trait_loci: list[int]) -> bytes:
    """Compile and execute the exact C++ loop from compact_reducer_state_v1.cpp:718-748."""
    scratch = Path(tempfile.mkdtemp(prefix="audit-"))
    scratch.mkdir(parents=True, exist_ok=True)
    cpp_path = scratch / "v01_claim2_cpp.cpp"
    bin_path = scratch / "v01_claim2_cpp"
    cpp_path.write_text(
        r"""
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static constexpr std::size_t kGenomeBytes = 288U;
static constexpr std::size_t kPolicyValueCount = 224U;
static constexpr std::size_t kTraitLociPerHaplotype = 16U;

int main(int argc, char** argv) {
    std::array<std::uint8_t, kGenomeBytes> genome{};
    std::FILE* f = std::fopen(argv[1], "rb");
    if (!f || std::fread(genome.data(), 1, kGenomeBytes, f) != kGenomeBytes) return 2;
    std::fclose(f);
    std::vector<std::uint16_t> trait_loci;
    for (int i = 2; i < argc; ++i) trait_loci.push_back(static_cast<std::uint16_t>(std::atoi(argv[i])));
    std::array<std::uint8_t, 1024U> canonical{};
    std::size_t cursor = 0U;
    static constexpr std::array<std::uint8_t, 4U> kPrefix{{'t', 'g', '1', 0U}};
    const auto append_u16 = [&](const std::uint16_t value) noexcept {
        canonical[cursor++] = static_cast<std::uint8_t>(value & 0xffU);
        canonical[cursor++] = static_cast<std::uint8_t>(value >> 8U);
    };
    const auto append_i16 = [&](const std::int16_t value) noexcept {
        std::uint16_t bits = 0U;
        std::memcpy(&bits, &value, sizeof(bits));
        append_u16(bits);
    };
    for (const std::uint8_t value : kPrefix) canonical[cursor++] = value;
    append_u16(0U); // policy_loci empty
    append_u16(static_cast<std::uint16_t>(trait_loci.size()));
    for (const std::uint16_t locus : trait_loci) {
        append_u16(locus);
        append_i16(static_cast<std::int16_t>(genome[kPolicyValueCount + locus]));
        append_i16(static_cast<std::int16_t>(genome[kPolicyValueCount + kTraitLociPerHaplotype + locus]));
    }
    std::fwrite(canonical.data(), 1, cursor, stdout);
    return 0;
}
""",
        encoding="utf-8",
    )
    if not bin_path.exists():
        subprocess.run(["g++", "-std=c++20", "-O2", str(cpp_path), "-o", str(bin_path)], check=True)
    genome_path = scratch / "v01_claim2_genome.bin"
    genome_path.write_bytes(genome_bytes)
    proc = subprocess.run(
        [str(bin_path), str(genome_path), *[str(x) for x in trait_loci]],
        check=True,
        capture_output=True,
    )
    return proc.stdout


def main() -> None:
    all_loci = tuple(range(16))
    g_h1_zero = make_genome([10 + i for i in range(16)], [0] * 16)
    g_h1_wild = make_genome([10 + i for i in range(16)], [(-1000 * (i + 1) + 7) for i in range(16)])
    assert g_h1_zero[256:] != g_h1_wild[256:]
    id_h1_zero = tracked_genotype_state_id_v1(g_h1_zero, policy_loci=(), trait_loci=all_loci)
    id_h1_wild = tracked_genotype_state_id_v1(g_h1_wild, policy_loci=(), trait_loci=all_loci)
    cpp_h1_zero = "sha256:" + hashlib.sha256(run_cpp_snippet_digest(g_h1_zero, list(all_loci))).hexdigest()
    cpp_h1_wild = "sha256:" + hashlib.sha256(run_cpp_snippet_digest(g_h1_wild, list(all_loci))).hexdigest()

    # Check trait_locus = 0: hashes low byte of H0[0] and low byte of H0[8] (sign dropped!)
    g_base = make_genome([1] + [0] * 7 + [1] + [0] * 7, [1] + [0] * 15)
    g_neg255 = make_genome([-255] + [0] * 7 + [1] + [0] * 7, [1] + [0] * 15)  # -255 & 0xFF == 0x01
    g_pos257 = make_genome([257] + [0] * 7 + [1] + [0] * 7, [1] + [0] * 15)   # 257 & 0xFF == 0x01
    g_h0_l8_changed = make_genome([1] + [0] * 7 + [2] + [0] * 7, [1] + [0] * 15)
    g_het = make_genome([100] + [0] * 15, [200] + [0] * 15)
    g_hom = make_genome([100] + [0] * 15, [100] + [0] * 15)

    # Check trait_locus = 1: hashes high/sign byte of H0[0] and high/sign byte of H0[8]
    g_l1_changed_h0 = make_genome([1, 12345] + [0] * 14, [0] * 16)
    g_l1_changed_h1 = make_genome([1, 0] + [0] * 14, [0, -9999] + [0] * 14)
    g_l1_base = make_genome([1, 0] + [0] * 14, [0] * 16)
    g_l0_sign_flip = make_genome([-1, 0] + [0] * 14, [0] * 16)  # byte 225: 0x00 -> 0xFF
    g_l8_high_flip = make_genome([1] + [0] * 7 + [256] + [0] * 7, [0] * 16)  # byte 241: 0x00 -> 0x01

    cpp_payload_l0 = run_cpp_snippet_digest(g_neg255, [0])
    cpp_payload_l1 = run_cpp_snippet_digest(g_l0_sign_flip, [1])
    # Verify decoded u16 values inside the C++ preimage for trait_locus=0 and trait_locus=1:
    # tg1\0 (4) + policy_cnt (2) + trait_cnt (2) + locus (2) + val0 (2) + val1 (2)
    l0_decoded = struct.unpack("<4sHHHHH", cpp_payload_l0)
    l1_decoded = struct.unpack("<4sHHHHH", cpp_payload_l1)

    report = {
        "haplotype_1_all_16_loci_ignored": {
            "py_h1_zero": id_h1_zero,
            "py_h1_wild": id_h1_wild,
            "py_equal": id_h1_zero == id_h1_wild,
            "cpp_h1_zero": cpp_h1_zero,
            "cpp_h1_wild": cpp_h1_wild,
            "cpp_matches_py_exactly": (cpp_h1_zero == id_h1_zero) and (cpp_h1_wild == id_h1_wild),
            "reference_int16_equal": (
                corrected_tracked_digest(g_h1_zero, (), all_loci)
                == corrected_tracked_digest(g_h1_wild, (), all_loci)
            ),
        },
        "trait_locus_0_behavior": {
            "h0_l0_1_vs_neg255_equal": (
                tracked_genotype_state_id_v1(g_base, policy_loci=(), trait_loci=(0,))
                == tracked_genotype_state_id_v1(g_neg255, policy_loci=(), trait_loci=(0,))
            ),
            "h0_l0_1_vs_257_equal": (
                tracked_genotype_state_id_v1(g_base, policy_loci=(), trait_loci=(0,))
                == tracked_genotype_state_id_v1(g_pos257, policy_loci=(), trait_loci=(0,))
            ),
            "untracked_h0_l8_changes_locus_0_digest": (
                tracked_genotype_state_id_v1(g_base, policy_loci=(), trait_loci=(0,))
                != tracked_genotype_state_id_v1(g_h0_l8_changed, policy_loci=(), trait_loci=(0,))
            ),
            "cpp_preimage_decoded_for_neg255_and_1": {
                "locus": l0_decoded[3],
                "val_a_read_unsigned_low_byte": l0_decoded[4],
                "val_b_read_low_byte_of_h0_locus8": l0_decoded[5],
            },
            "het_100_200_collides_with_hom_100_100": (
                tracked_genotype_state_id_v1(g_het, policy_loci=(), trait_loci=(0,))
                == tracked_genotype_state_id_v1(g_hom, policy_loci=(), trait_loci=(0,))
            ),
            "reference_distinguishes_het_from_hom": (
                corrected_tracked_digest(g_het, (), (0,))
                != corrected_tracked_digest(g_hom, (), (0,))
            ),
        },
        "trait_locus_1_behavior": {
            "actual_h0_locus1_ignored": (
                tracked_genotype_state_id_v1(g_l1_base, policy_loci=(), trait_loci=(1,))
                == tracked_genotype_state_id_v1(g_l1_changed_h0, policy_loci=(), trait_loci=(1,))
            ),
            "actual_h1_locus1_ignored": (
                tracked_genotype_state_id_v1(g_l1_base, policy_loci=(), trait_loci=(1,))
                == tracked_genotype_state_id_v1(g_l1_changed_h1, policy_loci=(), trait_loci=(1,))
            ),
            "h0_locus0_sign_byte_changes_locus1_digest": (
                tracked_genotype_state_id_v1(g_l1_base, policy_loci=(), trait_loci=(1,))
                != tracked_genotype_state_id_v1(g_l0_sign_flip, policy_loci=(), trait_loci=(1,))
            ),
            "h0_locus8_high_byte_changes_locus1_digest": (
                tracked_genotype_state_id_v1(g_l1_base, policy_loci=(), trait_loci=(1,))
                != tracked_genotype_state_id_v1(g_l8_high_flip, policy_loci=(), trait_loci=(1,))
            ),
            "cpp_preimage_decoded_for_h0_l0_neg1": {
                "locus": l1_decoded[3],
                "val_a_read_unsigned_high_byte_of_h0_l0": l1_decoded[4],
                "val_b_read_unsigned_high_byte_of_h0_l8": l1_decoded[5],
            },
        },
        "real_native_histogram_vs_digest_in_same_file": {
            "compact_reducer_state_v1.cpp:2158-2161": "224U + (locus + allele * 16U) * 2U + read_i16_le",
            "compact_reducer_state_v1.cpp:743-746": "genome[kPolicyValueCount + locus] & genome[kPolicyValueCount + kTraitLociPerHaplotype + locus]",
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
