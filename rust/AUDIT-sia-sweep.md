# Audit: Sia, sweep and fault-experiment tests

Rust equivalents: `src/placement/sia.rs` (unit), `src/sweep_args.rs` (parser),
`tests/runner.rs` (earlier ports), `tests/sweep_port.rs` (this audit).

| Python test | Rust |
|---|---|
| test_sia_placement::joint_matching_uses_job_specific_speedups | covered: sia.rs same name |
| capacity_compatibility_mixed_groups_and_empty_inputs | covered: sia.rs same name |
| solver_failure_and_invalid_incumbent_fall_back [5 params] | skipped: scipy `milp` mocks. The validity re-check is kept in code; non-positive utility fallback is tested (`nonpositive_utility_falls_back_to_first_fit`) |
| solver_limit_uses_feasible_incumbent | skipped: scipy mock / node limit |
| solver_exception_falls_back | skipped: scipy mock |
| configuration_and_legacy_default | skipped here: config loading belongs to the types/clusters area |
| heterogeneous_workload_keeps_arrivals_and_legacy_unchanged | skipped here: workloads (types/scenarios area) |
| end_to_end_sia_sweep_completes [centralized, gossip, periodic, sampling] | ported now: `sia_runs_complete_every_job_for_every_peer_design_and_are_deterministic` |
| peer_stale_view_rejection_and_no_overbooking | skipped here: cluster-level periodic test, outside my files |
| (new) valid, deterministic, faster GPU preferred | ported now: `prefers_the_faster_gpu_type_when_it_can`, `random_instances_are_valid_deterministic_and_optimal` |
| (new) brute-force differential, 400 random instances | ported now; 0 suboptimal instances |
| test_sweep::sweep_expansion_is_one_factor_at_a_time_and_design_specific | covered (tests/runner.rs) |
| dynamic_membership_is_swim_for_peers_and_the_registry_for_centralized | covered |
| dynamic_membership_runs_complete_without_job_heartbeats [all designs] | covered |
| sweep_parser_normalizes_names_and_integer_parameters | ported now: `sweep_args::tests` (parser moved from the bin into the lib) |
| setup_rejects_non_finite_numeric_settings, ..._cannot_run_every_workload_profile | covered; extra error cases ported |
| zero_staleness_is_a_valid_isolated_gossip_baseline | covered |
| simulation_metrics_are_deterministic_and_internally_consistent | covered |
| peer_design_matches_legacy_comparison_runner | skipped: legacy runner not in Rust |
| run_cases_preserves_case_order_and_summarizes_seed_means | covered (plus parallel == serial) |
| charts_are_valid_svg, write_outputs_creates_... | skipped: charts/HTML/write_outputs stay in Python. Rust writes rows.json/rows.csv only; no summary.csv or CI columns |
| beehive_has_one_distinct_placement_case | covered |
| node_sweep_* (2), sweep_parser_accepts_scaling_parameters | covered / ported now |
| runs_report_how_many_records_each_node_holds | covered |
| state_columns_reach_the_summaries_and_csv_fields | ported now: ROW_FIELDS parsed from experiments/sweep.py must equal Rust's; SUMMARY_METRICS must be Python summary columns |
| cell tests (8, incl. completes_every_job [4 designs x 2 memberships]) | covered |
| global_periodic_pushes_to_everyone_... | ported now |
| test_fault_experiment::every_job_is_completed_or_lost [5 scenarios] | ported now via `simulate` + scenario (`faults.py` analysis helpers stay in Python) |
| test_core_types first-fit | covered by first_fit.rs tests |
