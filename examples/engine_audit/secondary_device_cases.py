"""Public-source GPU checks for the engine audit verifier.

Requires an admitted CUDA device, compiler and the explicit secondary route
opt-ins. Optional receipt-bound C2/R11 probes are tracked in the repair note.
"""

SECONDARY = (
    "tests/determinism/p0/test_p0c_torch_rng_migration.py::test_p0c_torch_replay_snapshot_restore_cuda",
    "tests/perf/test_audit_secondary_cuda.py::test_pinned_slab_faults_drain_and_reuse",
    "tests/perf/test_audit_secondary_cuda.py::test_c4_identity_counts_and_scalar_bounds",
    "tests/perf/test_audit_secondary_cuda.py::test_hapb_nx64_and_nx1_bad_slots_are_local",
    "tests/perf/test_audit_secondary_cuda.py::test_scripted_observation_detects_bad_slot",
    "tests/tw_rngv2/test_launch_guard_v1.py::test_native_launch_validates_all_rows_and_records_on_current_stream",
    "tests/tw_rngv2/test_launch_guard_v1.py::test_native_mutation_rejects_mismatched_genes_or_rates",
    "tests/option_d/test_cuda_raw_v1.py::test_raw_vectors_and_long_continuation[625]",
    "tests/option_d/test_cuda_raw_v1.py::test_native_invalid_operation_counts_and_cursors_do_not_advance_rows",
    "tests/perf/test_recomb72_gpu_native.py::test_gpu_b1_founders_turnover_metrics_and_checkpoint",
    "tests/perf/test_recomb72_gpu_native.py::test_recomb72_rejects_bad_native_outputs_before_writing",
    "tests/test_eiel_tensor_world_c2_policy_parallel_r12_v1.py::test_standalone_policy_logits_and_overlapping_output",
    "tests/test_eiel_tensor_world_c4_resident_mutation_r4_v1.py::test_c4_r4_b1_cuda_exact_parity_and_gaussian_rollback",
    "tests/test_eiel_tensor_world_c4_resident_composed_r11_v1.py::test_r11_cuda_control_rejects_empty_or_incomplete_blocks",
    "tests/test_eiel_tensor_world_c4_resident_transport_r13_v1.py::test_r13_native_offset_views_copy_and_conditional_publication",
    "tests/test_cuda_architecture_b_compact_summary_boundary_v1.py::test_g2_b3_isolation_and_exact_launch_receipts",
    "tests/test_cuda_architecture_b_compact_summary_boundary_v1.py::test_malformed_sources_fail_closed_without_cross_cell_damage",
    "tests/test_eiel_cuda_architecture_b_compact_summary_reductions_v1.py::test_g0_g1_retention_prefix_counts_metrics_identity_and_free_slots",
    "tests/test_eiel_cuda_architecture_b_compact_summary_reductions_v1.py::test_malformed_resident_sources_fail_closed_per_cell",
    "tests/test_eiel_cuda_architecture_b_compact_summary_reductions_v1.py::test_resident_birth_evidence_distinguishes_opportunity_and_emitted_failures",
    "tests/test_eiel_cuda_architecture_b_compact_summary_reductions_v1.py::test_invalid_generation_and_tensor_shapes_fail_before_launch",
)
