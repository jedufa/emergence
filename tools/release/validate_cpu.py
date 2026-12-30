"""Run the representative source-release CPU gate, with exclusions made explicit."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
# Kept intact in source, independently characterized in VALIDATION.md. The
# first pins serialized bytes from a different historical toolchain; the second
# is an old complete-tree architecture baseline, not this curated source scope.
HISTORICAL_SENTINELS = (
    "tests/modular_contracts/test_crca_checkpoint_occurrence_v1.py::test_occurrence_wrapper_preserves_exact_bytes_and_loader_semantics",
    "tests/modular_contracts/test_modular_import_guard_v1.py::test_live_e922_baseline_is_self_consistent_and_green",
)
# Counterexamples from the engine review run on ordinary CPU workers.
# Device-only tests in these modules retain their CUDA availability guards.
AUDIT_TARGETS = (
    "tests/determinism/p0/test_public_rng_draw_budget.py",
    "tests/harnesses/phase3_resume/verify/test_phase3_checkpoint_replay.py",
    "tests/test_eiel_report_only_closeout.py",
    "tests/regression/test_checkpoint_rng_integrity.py",
    "tests/test_recomb72_live_cell.py",
    "tests/evolvability/capacity/test_escap6_boundary_lifecycle.py",
    "tests/evolvability/patch_world/test_patch_world_schema_shell.py"
    "::test_patch_world_observation_enabled_rejects_old_observation_checkpoint",
    "tests/evolvability/patch_world/test_patch_world_schema_shell.py"
    "::test_patch_world_observation_enabled_checkpoint_resume_preserves_continuation",
    "tests/evolvability/phase_b/test_b1_modular_genome_canonicalization.py"
    "::test_b1_integration_legacy_checkpoint_genome_migrates_rng_neutral",
    "tests/evolvability/phase_b/test_b1_modular_genome_canonicalization.py"
    "::test_b1_non_strict_bundle_apply_malformed_schema_never_silently_defaults",
    "tests/regression/test_checkpoint_spatial_droughts.py",
    "tests/test_cpu_patch_execution_audit.py",
    "tests/test_gridworld_stepping_sparse_identity.py",
    "tests/test_runner_birth_audit.py",
    "tests/test_runner_policy_audit.py",
    "tests/test_runner_recovery_audit.py",
    "tests/test_structural_event_observations.py",
    "tests/test_eiel_exact_natural_source_state_v1.py",
    "tests/test_eiel_compact_science_lifecycle_accounting.py",
    "tests/test_eiel_science_run_report.py",
    "tests/test_eiel_w32_economy_oracle.py",
    "tests/test_eiel_w32_transition_rev2.py",
    "tests/test_eiel_w32_research_controls.py",
    "tests/test_eiel_w32_execution_history.py",
    "tests/test_eiel_w32_effective_execution_v1.py",
    "tests/test_eiel_workhorse_science_effects_v2.py",
    "tests/test_eiel_workhorse_independent_oracle.py",
    "tests/test_eiel_workhorse_control_restore.py",
    "tests/perf/test_eiel_recurrent_native_core_v1.py::test_stable_activation_matches_reference_to_one_float_step",
)
TARGETS = (
    *AUDIT_TARGETS,
    "examples/research/duet/autopilot/gateway/test_cpu_science.py",
    "examples/research/duet/autopilot/gateway/test_pipeline.py",
    "examples/research/duet/autopilot/gateway/test_forecast.py",
    "examples/research/duet/autopilot/gateway/test_pipeline_native.py",
    "examples/research/duet/autopilot/gateway/test_endurance_https.py",
    "examples/research/duet/autopilot/gateway/test_replication_policy.py",
    "tests/assist",
    "examples/research/duet/autopilot/gateway/test_researcher.py",
    "tests/modular_contracts", "tests/packaging", "tests/release", "tests/security",
    "tests/test_eiel_runtime_roots.py", "tests/test_eiel_evidence_root_portability.py",
    "tests/test_eiel_evidence_manager_v1.py", "tests/test_eiel_evidence_manager_determinism_v11.py",
    "tests/test_eiel_evidence_manager_codex_guards_v1_1.py",
    "tests/test_eiel_root_retirement_v1.py", "tests/test_eiel_campaign_analysis_v1.py",
)


def main() -> int:
    command = [sys.executable, "-m", "pytest", "-q", "-ra", "-o", "addopts=", *TARGETS]
    command += [f"--deselect={node}" for node in HISTORICAL_SENTINELS]
    print("Representative CPU gate; historical sentinel exclusions:", flush=True)
    for node in HISTORICAL_SENTINELS:
        print("  " + node, flush=True)
    env = dict(os.environ)
    env.pop("PYTEST_ADDOPTS", None)
    status = subprocess.call(command, cwd=ROOT, env=env)
    if status:
        return status
    # Exercise both planning gates and the D4 evidence suite through
    # Assist. Planning requires CPU PyTorch. No device workers are launched.
    return subprocess.call([sys.executable, "-BS", "-m", "tools.eiel", "assist",
                            "regress", "--suite", "admission", "--suite", "budget",
                            "--suite", "d4"], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
