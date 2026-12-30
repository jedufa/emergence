"""Small CPU probes for the default-off generation island."""

from dataclasses import replace
from pathlib import Path
import subprocess

from perf import cxxgen0_native_generation_island as gen0


def test_recycled_slot_starts_with_new_physiology():
    payload = gen0.sample_checkpoint_contract_payload()
    state = gen0._state_from_payload(payload["resident_state"])
    tape = gen0._transaction_tape_from_payload(payload["population_transaction_tape"])
    # The first transaction now overwrites a slot with nonzero physiology.
    tape.child_slot[0] = 1
    child = gen0.apply_population_transaction_tape(state, tape)
    assert child.energy[1] == child.health[1] == 1
    assert not child.hmem[1].any()
    assert state.energy[1] == 2 and state.health[1] == 4
    invalid = replace(state, slot_epoch=(1 << 63) - 1)
    assert not gen0.validate_population_transaction_tape(invalid, tape)["ok"]


def test_native_zero_memory_head_and_recycled_slot(tmp_path):
    native = Path(gen0.__file__).parent / "native"
    binary = tmp_path / "island"
    # Compile each kernel separately. The tiny packs below have one input and
    # one hidden unit. Candidate bias is one, the readout favours action 3.
    probe = r"""
#include <cassert>
#include <cmath>
#include "cxxgen0_population_transaction_kernel.cpp"
#ifdef MIXED
#include "cxxgen0_object_free_mixed_cache_kernel.cpp"
#else
#include "cxxgen0_object_free_gru_cache_kernel.cpp"
#endif
int main() {
    int32_t token=2, slot=0, old=1, zero=0, action=0, ct=0, cc=0, ca=0;
    int64_t mem=0;
    uint8_t use=1;
    float obs=0, temp=1, drive[4]={}, pack[28]={}, prev=99, u[7]={}, next=99, logits[7]={};
    pack[7]=1;
    pack[14+3]=1;
#ifdef MIXED
    int rc = cxxgen0_object_free_mixed_cache_execute_v1(
        &token,&use,&obs,&obs,&temp,drive,&obs,pack,pack,&slot,&mem,&prev,
        &old,&zero,&zero,u,u,1,1,1,1,7,1,1,1,
#else
    int rc = cxxgen0_object_free_gru_cache_execute_v1(
        &use,&token,&obs,&obs,&temp,drive,&obs,pack,&slot,&mem,&prev,
        &old,&zero,&zero,u,1,1,1,7,1,1,1,
#endif
        0,0,0,0,0,&action,&ct,&cc,&ca,&next,logits);
    assert(rc==0 && action==3 && next==0);
    assert(std::abs(logits[3]-std::tanh(1.f)*0.5f)<1e-6f);
    int64_t last=1, id=8, epoch=0, cursor=0;
    float energy=0, health=0;
    uint8_t alive=0;
    auto birth = [&](int64_t start) {
        return cxxgen0_apply_population_transactions_v1(
            &old,&last,&use,&prev,&prev,&prev,&old,1,1,start,0,&old,&slot,&slot,
            &token,&id,&last,1,&action,&mem,&alive,&energy,&health,&next,&cc,&epoch,&cursor);
    };
    assert(birth(5)==0 && energy==1 && health==1 && alive && next==0 && cc==0);
    assert(birth(INT64_MAX)!=0);
}
"""
    for flags in ([], ["-DMIXED"]):
        subprocess.run(["g++", "-std=c++17", *flags, "-I", str(native), "-x", "c++", "-",
                        "-o", str(binary)], input=probe, text=True, check=True)
        subprocess.run([str(binary)], cwd=tmp_path, check=True)
