from __future__ import annotations

from pathlib import Path

import yaml

from simulation.runner_pkg.runner_config import SimConfig


ROOT = Path(__file__).resolve().parents[3]
REGISTRIES = (
    ROOT / "_spec/registry/v1/phaseIV_crb_m1_memory_readiness_bridge.yaml",
    ROOT / "_spec/registry/v1/wdl_cog_m1_memory_selection_probe.yaml",
    ROOT / "_spec/registry/v1/wdl_cog_m1r_lineage_aware_confirmation.yaml",
)

FORBIDDEN_DEFAULTS = {
    "sim_cfg.disable_prediction_error_selection_pressure": "true",
    "sim_cfg.episode0_fitness_weight": "0.0",
    "sim_cfg.episode0_pred_err_fitness_weight": "0.0",
    "sim_cfg.episode0_thrashing_fitness_weight": "0.0",
    "sim_cfg.episode0_drive_jitter_fitness_weight": "0.0",
    "sim_cfg.episode0_selfharm_fitness_weight": "0.0",
    "sim_cfg.late_pred_cost_enable": "false",
    "sim_cfg.late_coherence_eff_enable": "false",
    "sim_cfg.adult_move_penalty_enable": "false",
    "sim_cfg.identity_drift_enable": "false",
}


def _default_knobs(registry: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    for pair in registry["cli_defaults"]:
        if pair[0] == "--knob":
            key, _, value = str(pair[1]).partition("=")
            out[key] = value
    return out


def test_runtime_defaults_do_not_enable_late_prediction_or_coherence_pressure() -> None:
    cfg = SimConfig()

    assert cfg.late_pred_cost_enable is False
    assert cfg.late_coherence_eff_enable is False


def test_memory_selection_and_delayed_hazard_registries_freeze_forbidden_pressure() -> None:
    for registry_path in REGISTRIES:
        registry = yaml.safe_load(registry_path.read_text(encoding="utf-8"))
        defaults = _default_knobs(registry)
        for key, expected in FORBIDDEN_DEFAULTS.items():
            assert defaults[key] == expected, f"{registry_path.name} {key}"


def test_memory_reset_arm_preserves_upkeep_and_is_paired_separately() -> None:
    from emergence_lab.registry import load_and_validate_registry
    from tools.bin import wdl_cog_m1_memory_selection_report as report

    registry = load_and_validate_registry(yaml.safe_load(REGISTRIES[1].read_text(encoding="utf-8")))
    arm = next(axis for axis in registry.axes if axis.name == "trait_arm")
    assert tuple(arm.values) == report.TRAIT_ARMS
    normal = arm.flags["memory_normal"]
    assert arm.flags["memory_reset"] == [
        item.replace("reset_memory_each_tick=false", "reset_memory_each_tick=true") for item in normal
    ]
    assert "sim_cfg.force_memory_disabled=false" in normal
    rows = [
        dict(trait="memory", condition=condition, world_context=report.WORLDS[0],
             init_arm=report.INITS[0], seed=report.SEEDS[0], final_metrics={"alive": alive})
        for condition, alive in (("normal", 10), ("reset", 9), ("ablated", 12))
    ]
    assert report._paired_deltas(rows, control="reset")[0]["delta_alive_mean"] == 1
    assert report._paired_deltas(rows)[0]["delta_alive_mean"] == -2


def test_reset_arm_requires_policy_resets_across_measured_generations(tmp_path) -> None:
    from tools.bin import wdl_cog_m1_memory_selection_report as report

    def audit(rows):
        (tmp_path / "metrics.csv").write_text(
            "memory_use_measurement_available_flag,memory_reset_count_total,"
            "memory_force_disabled_active_flag,memory_reset_each_tick_active_flag\n" + rows,
            encoding="utf-8",
        )
        record = report._run_record({"run_dir": str(tmp_path), "trait_arm": "memory_reset"})
        errors = report._integrity([record], {})["failures"]
        return record["memory_runtime"], [msg for msg in errors if "GRU" in msg]

    runtime, errors = audit("1,120,0,1\n1,6,0,1\n0,0,0,0\n")
    assert runtime == {"measured_generations": 2, "resets": 126, "mismatches": 0}
    assert not errors
    assert audit("1,120,0,1\n1,0,0,1\n")[1]  # Config flag alone is insufficient.
    assert audit("0,0,0,1\n")[1]
    assert audit("1,,0,1\n")[1]
    assert audit("1,10,1,1\n")[1]  # The reset-only arm must preserve upkeep.


def test_gru_reset_and_upkeep_in_live_cpu_generations(tmp_path) -> None:
    from env.env_config import EnvConfig
    from evolution.population_pkg.population_config import PopConfig
    from simulation.metrics_pkg.metrics_logger import MetricsLogger
    from simulation.runner import SimulationRunner
    from tools.bin import wdl_cog_m1_memory_selection_report as report

    for arm in report.TRAIT_ARMS:
        run_dir = str(tmp_path / arm)
        env = EnvConfig(width=12, height=12)
        env.patch_world_enable = env.patch_world_observation_enable = True
        env.wdl_delayed_hazard_enable = env.wdl_delayed_hazard_observation_enable = True
        cfg = SimConfig(
            seed=101, generations=2, steps_per_generation=8, device="cpu", bank_device="cpu",
            behavior_log_enable=True, policy_tick_stride=1, policy_deterministic_actions=True,
            phase_e_e1_enable=False, enable_cognitive_trait_registry=True,
            enable_cognitive_status_metrics=True, enable_cognitive_budget_ledger=True,
            force_memory_disabled=arm == "memory_ablated", reset_memory_each_tick=arm != "memory_normal",
            enable_experimental_memory_cost_charging=True, disable_prediction_error_selection_pressure=True,
        )
        sim = SimulationRunner(
            env_cfg=env, pop_cfg=PopConfig(population_size=32), sim_cfg=cfg,
            logger=MetricsLogger(run_dir), run_dir=run_dir, perf=False,
        )
        sim.run()
        record = report._run_record({"run_dir": run_dir, "trait_arm": arm})
        observed = record["memory_runtime"]
        assert observed["measured_generations"] == 2
        assert observed["mismatches"] == 0
        assert (observed["resets"] > 0) == (arm != "memory_normal")
        assert (record["final_metrics"]["memory_cost_charged_total"] > 0) == (arm != "memory_ablated")
        assert len((tmp_path / arm / "turnover.jsonl").read_text().splitlines()) == 2
