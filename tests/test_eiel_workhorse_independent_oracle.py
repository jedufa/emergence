"""Cross-check full state and canonical lifecycle events, with no transition includes."""

import hashlib
import os
import struct

import pytest

from engine.perf.cuda_full_evolution_v2.workhorse.contract import SUPPORTED_WORKHORSE_SHAPES_V2
from engine.perf.cuda_full_evolution_v2.workhorse.native_loader import WORKHORSE_PREBUILT_ENV_V2
from tests.workhorse_independent_oracle import World, ordinary_mutation


def _configure(world, threshold=65536, mask=7):
    # Force ordinary high-energy parents, a middle death and immediate reuse.
    for slot in range(24):
        world.agents[slot].energy = 360
    world.agents[5].age = 9999
    world.set_controls(threshold, 52429, mask)


def test_reference_unforced_delay_and_first_birth_frontiers():
    world = World(SUPPORTED_WORKHORSE_SHAPES_V2[0], uid=801, seed=111)
    for _ in range(2):
        assert world.step() == []
        assert world.header[7] == world.header[21] == 0
    before = {agent.uid: agent.health for agent in world.live}
    assert world.step() == []
    after_jungle = sum(
        before[a.uid] - a.health - world.jungle[a.position] // 64 for a in world.live
    )
    assert after_jungle == world.header[21] == 112
    assert world.header[7] == 377
    events = world.step()
    assert len(events) == 5
    assert world.header[17] == 1
    assert all(struct.unpack_from("<Q", event)[0] == 3 for event in events)
    assert sum(a.birth_tick == 4 for a in world.live) == 5
    assert hashlib.sha256(world.state()).hexdigest() == (
        "816e243889b06d6dfbc00079baacbc3f5a9be381a6946152cfb2edc1f8eed5f8"
    )


def test_reference_slot_reuse_and_parent_child_energy():
    world = World(SUPPORTED_WORKHORSE_SHAPES_V2[0], uid=801, seed=111)
    _configure(world)
    energy = sum(a.energy for a in world.live)
    stores = sum(world.resource)
    renewal = sum(world.rng(0x45, i) % 65536 < 52429 for i in range(world.shape.sites))
    original = list(world.live)
    demands = sum(1 + a.expression[31] // 64 for a in original)
    events = world.step()
    dead, recycled = [struct.unpack("<5QIHBB", event) for event in events[:2]]
    assert dead[1:3] == ((1 << 48) | 5, 6)
    assert recycled[1:3] == ((2 << 48) | 5, 1025)
    assert world.agents[5].birth_tick == 1
    assert world.header[15:19] == [7, 1, 7, 448]
    assert len({a.uid for a in world.live}) == world.shape.initial_population + 6
    # The first tick has no delayed damage. Recover both sides of the energy
    # budget including fractional site renewal and the agent that died.
    assert stores + renewal - sum(world.resource) == demands
    debits = sum(1 + world.jungle[a.position] // 32 for a in original)
    assert energy + 6 * demands - debits == sum(a.energy for a in world.live) + original[5].energy
    assert hashlib.sha256(world.state()).hexdigest() == (
        "8f2a3cdc0b710436c5b487b2890abebaa7aa75e1e3cf2fa1f9713da4f5de865f"
    )


def test_zero_gate_and_mutation_laws_on_same_recombination():
    shape = SUPPORTED_WORKHORSE_SHAPES_V2[0]
    rows = []
    for threshold, mask in ((0, 0), (65536, 0), (65536, 7)):
        world = World(shape, uid=801, seed=111)
        _configure(world, threshold, mask)
        events = world.step()
        assert world.header[17] == (7 if threshold else 0)
        rows.append((events, [
            b"".join(a.chromosomes) for a in world.live if a.birth_tick == 1
        ]))
    assert rows[0][0] == rows[1][0] == rows[2][0]
    changed = set()
    for original, ordinary, broad in zip(*(row[1] for row in rows), strict=True):
        difference = [
            (i, a ^ b) for i, (a, b) in enumerate(zip(original, ordinary)) if a != b
        ]
        assert len(difference) == 1
        index, bit = difference[0]
        assert index < 32 and bit == 0x80
        difference = [
            (i, a ^ b) for i, (a, b) in enumerate(zip(original, broad)) if a != b
        ]
        assert len(difference) == 1
        index, bit = difference[0]
        assert bit.bit_count() == 1
        changed.add(index // 32)
    assert changed == {0, 1}


@pytest.mark.parametrize("controlled", [False, True])
def test_one_world_native_matches_independent_model(controlled):
    artifact = os.getenv(WORKHORSE_PREBUILT_ENV_V2)
    if not artifact:
        pytest.skip("requires a Workhorse revision 5 prebuilt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a physical CUDA device")
    from engine.perf.cuda_full_evolution_v2.workhorse import probe

    loaded = probe._load(artifact, torch)
    owner = probe._allocate_owner(torch, loaded, 1, 1)
    probe._initialize_owner(
        loaded, owner, world_uid_base=801, start_tick=0, rng_key=111, fixture=False
    )
    world = World(loaded.shape, uid=801, seed=111)
    assert probe._tensor_bytes(owner.state) == world.state()
    if controlled:
        _configure(world)
        probe._field(owner.state, loaded.layout, "energy", torch)[0, :24] = 360
        probe._field(owner.state, loaded.layout, "age", torch)[0, 5] = 9999
        controls = torch.tensor([[65536, 52429, 7]], dtype=torch.int64, device="cuda")
        loaded.module.apply_science_controls_v2(owner.state, owner.scratch, controls, 0)
        assert probe._tensor_bytes(owner.state) == world.state()
    try:
        probe._prepare_graph_if_needed(loaded, owner, 1, 0)
        for t in range(5):
            expected_events = world.step()
            loaded.module.advance(*owner, 1)
            events, counts, statuses, ticks = probe._drain_sparse_page_v3(
                owner, torch, start_tick=t, end_tick=t + 1
            )
            assert statuses == (0,) and ticks == (t + 1,)
            assert counts == (len(expected_events),) and events == [expected_events]
            assert probe._tensor_bytes(owner.state) == world.state()
    finally:
        probe._release_graph(loaded)


def test_native_ordinary_mutations_reach_all_loci_and_match_gate():
    """Common initial worlds with mutation off, at default, then at nearby thresholds."""
    artifact = os.getenv(WORKHORSE_PREBUILT_ENV_V2)
    if not artifact:
        pytest.skip("requires a Workhorse revision 5 prebuilt")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a physical CUDA device")
    from engine.perf.cuda_full_evolution_v2.workhorse import probe

    loaded = probe._load(artifact, torch)
    population = loaded.shape.initial_population
    worlds = (16384 + population - 1) // population

    def run(threshold):
        owner = probe._allocate_owner(torch, loaded, worlds, 1)
        probe._initialize_owner(
            loaded, owner, world_uid_base=801, start_tick=0, rng_key=111, fixture=False
        )
        probe._field(owner.state, loaded.layout, "energy", torch)[:, :population] = 360
        if threshold is not None:
            rows = torch.tensor([[threshold, 65536]] * worlds, device="cuda")
            loaded.module.apply_science_controls_v1(owner.state, owner.scratch, rows, 0)
        try:
            probe._prepare_graph_if_needed(loaded, owner, 1, 0)
            loaded.module.advance(*owner, 1)
            events, counts, statuses, ticks = probe._drain_sparse_page_v3(
                owner, torch, start_tick=0, end_tick=1
            )
            assert statuses == (0,) * worlds and ticks == (1,) * worlds
            assert sum(counts) > 1024
            results = {}
            chromosomes = [
                probe._field(owner.state, loaded.layout, name, torch).cpu().numpy()
                for name in ("genome_a", "genome_b")
            ]
            for index, births in enumerate(events):
                for event in births:
                    _, event_id, uid, *_ = struct.unpack("<5QIHBB", event)
                    assert event_id >> 48 == 2
                    left = 32 * (event_id & ((1 << 48) - 1))
                    results[index, uid] = b"".join(
                        bytes(genes[index, left:left + 32]) for genes in chromosomes
                    )
            assert len(results) == sum(counts)
            return events, results
        finally:
            probe._release_graph(loaded)

    events, baseline = run(0)
    for threshold in (None, 8191, 8192, 8193):
        observed_events, observed = run(threshold)
        assert observed_events == events
        histogram = [0] * 32
        for (index, child), genome in baseline.items():
            expected = bytearray(genome)
            locus = ordinary_mutation(801 + index, 111, 0, child, threshold or 8192)
            if locus is not None:
                histogram[locus] += 1
                expected[locus] ^= 128
            assert observed[index, child] == expected
        assert min(histogram) > 0
