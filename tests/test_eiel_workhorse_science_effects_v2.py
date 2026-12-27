"""Host-side checks of the opt-in Workhorse control laws and identities."""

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
        for (unsigned q16 : {0, 256, 32768, 65535, 65536, 1048576}) {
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
