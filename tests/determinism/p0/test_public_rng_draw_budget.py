"""Public engine draw accounting, independent of historical private receipts."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from agents.agent_policy import MLPPolicy
from agents.genome import Genome
from evolution import diploid_inheritance_v1 as diploid
from evolution import genome_upgrade_v2 as upgrade
from evolution import inheritance_registry_v1 as inheritance
from evolution import operators_c1 as c1
from evolution import reproduction
from evolution.operators_output_routing_v1 import OUTPUT_ROUTING_OPERATOR_DRAWS
from evolution.operators_routing_v1 import ROUTING_OPERATOR_DRAWS
from evolution.structural_development_v1 import DEVELOPMENT_OPERATOR_DRAWS_PER_ATTEMPT
from evolution.structural_sustainable_growth_v1 import GROWTH_MUTATION_DRAWS
from simulation import rng_manager as rng


ROOT = Path(__file__).resolve().parents[3]
VERSION = "public_engine_20261230_v1"
CONTRACT = ROOT / "governance" / "rng_budget_contract.json"
LOCK = ROOT / "governance" / "rng_budget_contract.lock.json"


def _specification():
    # The counts are tracked semantic draws, independent of implementation
    # details such as randrange rejection or NumPy bit-generator word caching.
    expected = {
        "core_tick.generation.shock_active": {"policy.py": 8},
        "env.update.spatial_droughts_step": {"policy.np": 0},
        "maintenance.tick.schedule": {"policy.np": 0},
        "maintenance.tick.apply_delayed": {"policy.np": 0},
        "metrics.phase_e.e1.compute": {"metrics.np": 0},
        "metrics.phase_e.e2.compute": {"metrics.np": 0},
        "spawn.population.init_drives.birth_noise": {"mutation.np": "ctx.birth_noise_draws"},
        "chemistry.tick.update": {"policy.np": "ctx.chemistry_draws"},
        "mutation.c1.schedule_mix": {"mutation.py": "ctx.schedule_draws"},
        "mutation.c2.recombination_lineage": {"mutation.py": "ctx.recomb_draws"},
        inheritance.INHERITANCE_LINKAGE_BUDGET_BOUNDARY: {"mutation.py": inheritance.LINKED_PROFILE_DRAW_COUNT},
        diploid.DIPLOID_RNG_BUDGET_BOUNDARY: {"mutation.py": "ctx.diploid_draws"},
        upgrade.GENOME_UPGRADE_V2_RNG_BUDGET_BOUNDARY: {"mutation.py": "ctx.genome_upgrade_draws"},
        "mutation.reproduction.crossover_policy": {"mutation.torch_cpu": "ctx.torch_numel"},
        "mutation.reproduction.policy_weight_mutation": {"mutation.torch_cpu": "ctx.torch_numel"},
        "mutation.reproduction.policy_weight_mutation_sparse": {"mutation.torch_cpu": "ctx.torch_draws"},
    }
    for operator in c1._CATALOG:
        expected[operator.budget_label] = {"mutation.py": operator.py_draws}
    supplementary = {
        "observation_binding": ROUTING_OPERATOR_DRAWS,
        "output_binding": OUTPUT_ROUTING_OPERATOR_DRAWS,
        "developmental_expression": DEVELOPMENT_OPERATOR_DRAWS_PER_ATTEMPT,
        "gated_scalar_recurrent": c1.GATED_RECURRENT_OPERATOR_DRAWS_PER_ATTEMPT,
        "sustainable_growth": GROWTH_MUTATION_DRAWS,
    }
    for name, count in supplementary.items():
        expected[f"mutation.c1.operator.{name}_mutation"] = {"mutation.py": count}
    return expected


def _engine_scopes():
    labels = set()
    named = {
        "INHERITANCE_LINKAGE_BUDGET_BOUNDARY": inheritance.INHERITANCE_LINKAGE_BUDGET_BOUNDARY,
        "DIPLOID_RNG_BUDGET_BOUNDARY": diploid.DIPLOID_RNG_BUDGET_BOUNDARY,
        "GENOME_UPGRADE_V2_RNG_BUDGET_BOUNDARY": upgrade.GENOME_UPGRADE_V2_RNG_BUDGET_BOUNDARY,
    }
    for path in (ROOT / "engine").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if ".budget_scope" not in text:
            continue
        tree = ast.parse(text, filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or getattr(node.func, "attr", None) != "budget_scope":
                continue
            arg = node.args[0]
            key = ast.unparse(arg)
            if isinstance(arg, ast.Constant):
                labels.add(arg.value)
            elif key in named:
                labels.add(named[key])
            elif key == "spec.budget_label" and path.name == "operators_c1.py":
                labels.update(spec.budget_label for spec in c1._CATALOG)
            elif (path.name, key) in {("operators_c1.py", "label"), ("reproduction.py", "budget_label")}:
                literals = {
                    assignment.value.value for assignment in ast.walk(tree)
                    if isinstance(assignment, ast.Assign)
                    and any(getattr(target, "id", None) == key for target in assignment.targets)
                    and isinstance(assignment.value, ast.Constant)
                }
                assert literals
                labels.update(literals)
            else:
                pytest.fail(f"Classify the boundary at {path.name} line {node.lineno}")
    return labels


def test_public_lock_and_all_declared_engine_scopes_are_bound():
    contract = json.loads(CONTRACT.read_bytes())
    lock = json.loads(LOCK.read_bytes())
    assert contract["schema_version"] == "rng_budget_contract_v1"
    assert contract["contract_version"] == lock["contract_version"] == VERSION
    assert lock["contract_sha256"] == hashlib.sha256(CONTRACT.read_bytes()).hexdigest()
    assert set(contract["boundaries"]) == _engine_scopes()
    assert {key: entry["expected_delta"] for key, entry in contract["boundaries"].items()} == _specification()


@pytest.fixture
def manager(monkeypatch):
    manager = rng.RNGManager(global_seed=1087)
    monkeypatch.setenv("EIEL_STRICT_DETERMINISM", "1")
    manager._load_budget_contract()
    assert manager._budget_contract_version == VERSION
    return manager


@pytest.mark.parametrize("layout", ["engine/simulation", "simulation"])
def test_wheel_and_source_load_their_own_locked_bytes(manager, monkeypatch, tmp_path, layout):
    data = tmp_path / "governance"
    data.mkdir()
    (data / CONTRACT.name).write_bytes(CONTRACT.read_bytes())
    (data / LOCK.name).write_bytes(LOCK.read_bytes())
    monkeypatch.setattr(rng, "__file__", str(tmp_path / layout / "rng_manager.py"))
    manager._load_budget_contract()
    (data / CONTRACT.name).write_bytes(CONTRACT.read_bytes() + b"\n")
    with pytest.raises(rng.DeterminismViolationError, match="CONTRACT_LOCK_MISMATCH"):
        manager._load_budget_contract()
    (data / LOCK.name).unlink()
    with pytest.raises(rng.DeterminismViolationError, match="CONTRACT_LOCK_MISSING"):
        manager._load_budget_contract()


@pytest.mark.parametrize("label", sorted(_specification()))
def test_each_boundary_accepts_exact_draws_and_rejects_one_extra(manager, label):
    (key, contract_value), = _specification()[label].items()
    count = contract_value if type(contract_value) is int else 16
    context = {} if type(contract_value) is int else {contract_value[4:]: count}
    expected = manager.expected_delta_for_boundary(label, ctx=context)
    assert expected == {key: count}

    def consume(n):
        stream, kind = key.split(".")
        if kind == "py":
            for _ in range(n):
                manager.py_rng(stream).random()
        elif kind == "np":
            manager.np_rng(stream).random(n)
        else:
            assert kind == "torch_cpu"
            manager.torch_rng(stream, "cpu").rand((n,))

    with manager.budget_scope(label, expected_delta=expected):
        consume(count)
    with pytest.raises(rng.DeterminismViolationError, match="DET_RNG_BUDGET_MISMATCH"):
        with manager.budget_scope(label, expected_delta=expected):
            consume(count + 1)


def test_wrong_stream_and_malformed_context_cannot_satisfy_a_public_budget(manager):
    label = "maintenance.tick.apply_delayed"
    with pytest.raises(rng.DeterminismViolationError, match="first_key=stress.py"):
        with manager.budget_scope(label, expected_delta=manager.expected_delta_for_boundary(label)):
            manager.py_rng("stress").random()
    with manager.budget_scope("manual.partial.check", expected_delta={"mutation.py": 0}):
        manager.py_rng("stress").random()
    with pytest.raises(rng.DeterminismViolationError, match="BUDGET_CONTEXT_MISSING"):
        with manager.budget_scope(label):
            pytest.fail("a public scope started without expected deltas")
    with pytest.raises(rng.DeterminismViolationError, match="BUDGET_BOUNDARY_UNKNOWN"):
        manager.expected_delta_for_boundary("unregistered")
    with pytest.raises(rng.DeterminismViolationError, match="BUDGET_CONTEXT_MISSING"):
        manager.expected_delta_for_boundary("chemistry.tick.update")
    for bad in (False, 1.5, -1, "2"):
        with pytest.raises(rng.DeterminismViolationError, match="BUDGET_CONTEXT_INVALID"):
            manager.expected_delta_for_boundary("chemistry.tick.update", ctx={"chemistry_draws": bad})


@pytest.mark.parametrize("mode,multiplier", [("dense", 1), ("sparse", 2)])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="actual CUDA draw test requires a CUDA device",
))])
def test_policy_mutation_debits_the_actual_device(manager, device, mode, multiplier):
    model = MLPPolicy(10, 16, 7).to(device)
    size = sum(p.numel() for p in model.parameters())
    cfg = SimpleNamespace(
        policy_weight_mutation_enable=True, policy_weight_mutation_mode=mode,
        policy_weight_mutation_std=0.1, policy_weight_mutation_rate=0.5,
    )
    before = manager.indices_snapshot()
    reproduction.mutate_policy_weights(model, rng_manager=manager, sim_cfg=cfg)
    after = manager.indices_snapshot()
    key = "mutation.torch_cpu" if device == "cpu" else f"mutation.torch_cuda.{device}"
    assert after[key] - before.get(key, 0) == size * multiplier


def test_budget_template_splits_mixed_devices_before_draws(manager):
    params = [
        SimpleNamespace(device=device, numel=lambda n=n: n)
        for device, n in [("cpu", 2), ("cuda:1", 3), ("cuda:1", 7), ("cuda:0", 11)]
    ]
    assert reproduction._policy_draw_budget(
        manager, "mutation.reproduction.policy_weight_mutation_sparse", params, sparse=True,
    ) == {"mutation.torch_cpu": 4, "mutation.torch_cuda.cuda:0": 22, "mutation.torch_cuda.cuda:1": 20}


@pytest.mark.parametrize("mutation_enabled", [False, True])
def test_actual_linked_birth_spends_both_declared_tapes(manager, mutation_enabled):
    parents = [Genome(
        hidden_size=64, exploration_bias=0.0, aggression_bias=0.0,
        reproduction_threshold=30.0, mutation_rate=0.1,
        action_temperature=1.0, use_gru=False, memory_dim=0, drive_inertia=0.8,
        drive_noise=0.01, drive_logit_gain=1.0, pred_lr=0.08,
    ) for _ in range(2)]
    for parent in parents:
        upgrade.attach_genome_upgrade_v2(parent, upgrade.GenomeUpgradeV2V1.neutral())
    cfg = SimpleNamespace(
        inheritance_profile=diploid.DIPLOID_INHERITANCE_PROFILE,
        genome_c1_enable=False, genome_c2_enable=False, resource_handling_representation_enable=False,
        diploid_mutation_enable=mutation_enabled, genome_upgrade_v2_enable=True,
        genome_upgrade_v2_mutation_rate_q10=20, genome_upgrade_v2_mutation_step_q10=64,
    )
    child = reproduction.crossover_genome(
        *parents, manager.mutation_py, rng_manager=manager, sim_cfg=cfg,
    )
    assert child._genome_upgrade_v2_inheritance_receipt_v1["total_semantic_draws"] == (
        upgrade.MEIOSIS_DRAW_COUNT + upgrade.MUTATION_SEMANTIC_DRAW_COUNT
    )
