"""Host-side checks of Workhorse default and ablation laws and identities."""

from pathlib import Path
import shutil
import subprocess

import pytest

from engine.perf.cuda_full_evolution_v2.workhorse.scientific_control import (
    WorkhorseScientificControlError,
    validate_workhorse_control,
    workhorse_scientific_control_contract_v1,
    workhorse_scientific_control_contract_v2,
)


def test_control_treatments_are_distinct_and_version_bound() -> None:
    fields = dict(
        effective_next_absolute_tick=2500,
        mutation_rate=0.125,
        resource_multiplier=1 / 256,
    )
    legacy = workhorse_scientific_control_contract_v1(**fields)
    assert legacy["native_mapping"]["ordered_values"] == [8192, 256]
    identities = {legacy["control_contract_sha256"]}
    for mask in range(1, 8):
        control = workhorse_scientific_control_contract_v2(**fields, effects_mask=mask)
        assert validate_workhorse_control(control, captured=False) == control
        assert control["native_mapping"]["ordered_values"] == [8192, 256, mask]
        identities.add(control["control_contract_sha256"])
    assert len(identities) == 8
    for invalid in [True, 1.0, -1, 0, 8]:
        with pytest.raises(WorkhorseScientificControlError):
            workhorse_scientific_control_contract_v2(**fields, effects_mask=invalid)


@pytest.mark.parametrize("field", ["mutation_rate", "resource_multiplier"])
def test_science_control_bounds_preserve_explicit_zero(field: str) -> None:
    kwargs = dict(effective_next_absolute_tick=0, resource_multiplier=0, mutation_rate=0)
    for create in (workhorse_scientific_control_contract_v1, workhorse_scientific_control_contract_v2):
        fields = dict(kwargs, **({"effects_mask": 7} if create is workhorse_scientific_control_contract_v2 else {}))
        assert create(**fields)["native_mapping"]["ordered_values"][:2] == [0, 0]
        for invalid in [True, float("nan"), 1 << 4096, 1 / 131072, 1e-20]:
            with pytest.raises(WorkhorseScientificControlError):
                create(**{**fields, field: invalid})


def test_native_integer_effects_exhaustive(tmp_path: Path) -> None:
    """Every possible target and every fractional draw, without a GPU."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("a C++ compiler is needed for the native integer checks")
    include = (Path(__file__).resolve().parents[1]
               / "engine/perf/cuda_full_evolution_v2/workhorse/native")
    binary = tmp_path / "effects"
    subprocess.run(
        [compiler, "-std=c++17", "-I", str(include), "-x", "c++", "-", "-o", str(binary)],
        check=True, text=True, input=r"""
#include "science_effects_v2.cuh"
#include <cassert>
#include <initializer_list>
using namespace workhorse_effects_v2;
int main() {
    static_assert(kRngEpoch == 5);
    constexpr auto hi = UINT64_C(1) << 63;
    constexpr auto expected = tick_key(13, 31, 7);
    static_assert(expected == UINT64_C(0x6a1248bd185f6a98));
    static_assert(expected != tick_key(13 + hi, 31, 7));
    static_assert(expected != tick_key(13, 31 + hi, 7));
    static_assert(expected != tick_key(13, 31, 7 + hi));
    static_assert(expected != tick_key(31, 13, 7));
    static_assert(address(2, 3, 5) != address(2 + hi, 3, 5));
    static_assert(address(2, 3, 5) != address(2, 3 + hi, 5));
    static_assert(address(2, 3, 5) != address(2, 3, 5 + hi));
    static_assert(!fits_u64(UINT64_MAX, 1));
    static_assert(!fits_u64(UINT64_MAX - 1, 2));
    static_assert(fits_u64(UINT64_MAX - 1, 1));
    static_assert(fits_u64(UINT64_MAX, 0));
    static_assert(effective_mask(0) == (kDelayCharge | kPatchGrowth));
    for (unsigned flags = 1; flags <= kAll; ++flags)
        assert(effective_mask(flags) == flags);
    for (unsigned threshold : {0, 1, 31, 32, 8191, 8192, 8193, 65536}) {
        for (unsigned locus = 0; locus < 32; ++locus) {
            for (unsigned gate = 0; gate < 65536; ++gate) {
                unsigned draw = 0xffe00000u | (locus << 16) | gate;
                int expected = gate < threshold ? int(locus) : -1;
                assert(ordinary_locus(draw, threshold) == expected);
            }
        }
    }
    unsigned hits[32][2][8] = {};
    for (unsigned draw = 0; draw < 65536; ++draw) {
        const auto t = mutation_target(draw);
        assert(t.locus < 32 && t.copy < 2 && t.bit < 8);
        ++hits[t.locus][t.copy][t.bit];
    }
    for (auto& locus : hits)
        for (auto& copy : locus)
            for (auto count : copy) assert(count == 128);
    for (unsigned dose : {0, 1, 2, 3, 4, 8, 64, 4095}) {
        unsigned sum = 0;
        for (unsigned draw = 0; draw < 65536; ++draw)
            sum += delayed_charge(dose, draw);
        assert(sum == dose * 8192);
    }
    for (unsigned growth : {1, 2, 64}) {
        for (unsigned q16 : {0, 256, 32768, 52429, 65535, 65536, 1048576}) {
            unsigned sum = 0;
            for (unsigned draw = 0; draw < 65536; ++draw)
                sum += round_q16(growth * q16, draw);
            assert(sum == growth * q16);
        }
    }
}
""",
    )
    subprocess.run([str(binary)], check=True)


def test_evidence_requires_ordinary_delayed_damage_in_health() -> None:
    import struct

    from engine.perf.cuda_full_evolution_v2.workhorse.contract import (
        SUPPORTED_WORKHORSE_SHAPES_V2,
    )
    from engine.perf.cuda_full_evolution_v2.workhorse.layout import workhorse_layout_v2
    from engine.perf.cuda_full_evolution_v2.workhorse.semantic_evidence import (
        natural_delay_charge_matches_v2,
    )

    layout = workhorse_layout_v2(SUPPORTED_WORKHORSE_SHAPES_V2[0])
    before = bytearray(layout.state_bytes_per_world)
    before[layout.field("alive").offset] = 1
    before[layout.field("health").offset] = 201
    after = before.copy()
    after[layout.field("jungle").offset] = 64
    after[layout.field("health").offset] = 199
    after[layout.field("wdl_active").offset] = 3
    states = {"input_state": before, "state": after}
    assert not natural_delay_charge_matches_v2(states, layout)
    struct.pack_into("<Q", after, layout.field("header").offset + 21 * 8, 1)
    assert natural_delay_charge_matches_v2(states, layout)
    after[layout.field("health").offset] = 200
    assert not natural_delay_charge_matches_v2(states, layout)
    after[layout.field("health").offset] = 199
    after[layout.field("wdl_active").offset] = 64
    assert not natural_delay_charge_matches_v2(states, layout)
