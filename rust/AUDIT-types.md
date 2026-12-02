# Audit: types, scenarios, workloads (Python tests -> Rust)

Legend: covered = equivalent Rust test existed; ported = added now; skipped = not portable.

## tests/test_core_types.py

| Python test | Rust |
|---|---|
| test_gpu_group_and_node_spec_validation | ported: `types::tests::gpu_group_and_node_spec_validation` (`GpuGroup::new`, `NodeSpec::checked`/`validate`) |
| test_job_validation_and_immutability | ported (validation): `job_validation` (`Job::checked`/`validate`); skipped: mapping copy/immutability/FrozenInstanceError (Rust ownership) |
| test_jobs_and_messages_containing_jobs_are_hashable | ported (partly): `runtime_lookup_ignores_key_order`; skipped: Python hash/set semantics (`Job` is `PartialEq` only; messages hold `Arc<Job>`) |
| test_compatibility_considers_each_group_separately | ported: `compatibility_considers_each_group_separately` (+ VRAM boundary) |
| test_status_reports_free_gpus_per_group | ported: `status_reports_free_gpus_per_group` (`Status::validate`) |
| test_status_order_puts_a_restart_after_any_earlier_version | ported: `status_order_puts_a_restart_after_any_earlier_version` |
| test_messages_are_registered_and_names_must_be_unique | skipped: registry/duplicate-name is a Python metaclass mechanic (Rust enum + macro) |
| test_messages_are_frozen | skipped: dataclass immutability |
| test_boot_reaches_every_component_and_timer_keys_are_namespaced | ported: `node_compose::boot_reaches_...` |
| test_timer_fires_only_at_its_owner_with_the_prefix_removed | ported: `timer_fires_only_at_its_owner...` |
| test_messages_and_events_route_by_type | ported: `messages_and_events_route_by_type` |
| test_unhandled_messages_are_dropped | ported: `unhandled_messages_are_dropped` |
| test_conflicting_components_are_rejected | ported: `conflicting_components_are_rejected` (accepts conflict); skipped: duplicate component name (roles are fixed fields) |
| test_context_reads_are_bound_by_node | ported: `context_reads_are_bound_by_node` |
| test_random_streams_are_deterministic_and_independent | ported: `random_streams_are_deterministic_and_independent` (`rng(p) is rng(p)` identity skipped) |
| test_core_does_not_import_io_or_global_randomness | ported analog: `core_does_not_use_io_clocks_or_global_randomness` (source scan) |
| test_only_runtimes_import_io_runtimes | skipped: Python import graph (bins are separate targets) |
| test_state_size_counts_the_records_a_node_holds | ported: `state_size_counts_the_records_a_node_holds` (dissemination view part covered by runner tests) |
| test_state_size_counts_the_join_directory | ported: `state_size_counts_the_join_directory` -- REAL DIVERGENCE fixed (see below) |

Extra: `member_ordering_and_liveness` (Member key/live; Python covers it only indirectly).

## tests/test_scenarios.py

| Python test | Rust |
|---|---|
| test_stale_views_compete_and_the_worker_settles_it | ported: `scenario_sim::stale_views_...` |
| test_crashed_worker_job_is_rerun_on_another_worker | ported: `crashed_worker_job_is_rerun_on_another_worker` |
| test_lost_status_messages_are_bridged_by_forwarding | ported: `lost_status_messages_are_bridged_by_forwarding` |

## tests/test_scenario_files.py

| Python test | Rust |
|---|---|
| test_scenario_parses_every_section | covered: `scenarios::tests::parses_every_section` |
| test_bad_scenarios_are_rejected[14 cases] | covered: `bad_scenarios_are_rejected` (all 14 + 2 more) |
| test_names_must_be_lists | covered (case in `bad_scenarios_are_rejected`) |
| test_bad_scenario_files_are_usage_errors | covered: `bad_files_are_errors` (argparse wrapper skipped) |
| test_examples_name_nodes_in_both_clusters[all files] | covered: `scenario_files.rs`; ported now: also checks `runner::cluster(6, 6)` |
| test_scenario_parses_joins_and_leaves | covered: `parses_joins_and_leaves` |
| test_simulator_rejects_joins_without_a_builder_or_of_existing_nodes | covered (builder) + ported (already exist): `simulator_rejects_joins_of_existing_nodes` |
| test_losses_round_trip_through_data | covered: `losses_round_trip_through_data` |
| test_random_crashes_resolve_per_seed | covered: `random_crashes_resolve_per_seed` |
| test_random_crashes_default_to_while_jobs_arrive | covered structurally (exact `Random("crashes:3")` stream skipped) |
| test_partitions_cut_both_ways_but_not_inside | covered: `partitions_cut_both_ways_but_not_inside` |
| test_simulator_applies_crashes_like_direct_calls | ported: `simulator_applies_crashes_like_direct_calls` |
| test_a_partitioned_worker_keeps_running_and_the_job_runs_twice | ported |
| test_simulator_refuses_unresolved_or_unknown_scenarios | covered: `apply_rejects_bad_scenarios` |

Extra: constructor bounds, malformed documents (incl. invalid join GPU groups now rejected via validating constructors), crash overlap boundary, probability-1 loss draws nothing.

## tests/test_workloads.py

| Python test | Rust |
|---|---|
| test_matches_the_legacy_generator_exactly | skipped: depends on Python `random` stream; replaced by statistical `interarrival_mean_and_profile_frequencies_match_the_distribution` (mean gap, exp tail, profile 1/3 shares, runtime means) and `jobs_are_valid_and_follow_the_profiles` |
| test_arrivals_increase_and_seeds_are_reproducible | ported: `arrivals_increase_and_seeds_are_reproducible` |
| test_rejects_invalid_parameters | ported: rate <= 0 panics (`rejects_*`); count < 0 not representable (`usize`) |

Extra: `heterogeneous_keeps_arrivals_and_draws_speedups_from_the_set`.

## tests/test_codec.py (type-validation part only)

| Python test | Rust |
|---|---|
| decode runs model validation (`free_gpus` > count, "within") | Types now offer `Status::validate`/`Job::validate`/`NodeSpec::validate`; codec owner should call them on decode (codec.rs untouched here) |

## Divergences fixed

- `StateSize` lacked `directory` (Python counts SWIM's cross-cell join directory in `total`). Added `directory`, `MembershipRole::directory_len` (default 0; SWIM implements it); affects the state-size metric in `runner.rs`.
- No construction-time validation: added `GpuGroup::new`, `NodeSpec::checked`, `Job::checked`, `Status::checked` and `validate()`; used in scenario join parsing, workload generators and `runner::cluster`.
