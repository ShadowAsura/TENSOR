# Membership test audit

Python tests in `tests/test_swim.py`, `test_cell_membership.py`,
`test_cell_joins.py`, `test_cell_contacts.py`, `test_contact_table.py`,
`test_dynamic_membership.py`, `test_coordinator_membership.py`.
"swim.rs" = unit tests in `src/membership/swim.rs`; "cm" =
`tests/cluster_membership.rs` (added by this audit); "props" =
`tests/membership_props.rs` (added by this audit).

Source comparison (`swim.py`, `contacts.py`, `coordinator.py`, `static.py` vs
the Rust): no logic divergence found. Checked: suspicion timers and stale-key
checks, refute rule (`about_me`), piggyback order/limit/retransmit count,
round-robin target list, indirect probes, relays, dead-contact probing,
forget timers (dead_ttl vs rumor lifetime), join retry/redirect/directory,
contact table back-off and drop, lease expiry, departed vs dead records in the
registry. Only deliberate differences: constructor errors of
`CoordinatorMembership` are panics, and the RNG stream.

## test_swim.py

| Python test | Rust |
|---|---|
| boot_with_introducers_joins_until_answered | swim.rs same name |
| introducer_answers_with_everything_it_knows | swim.rs same name |
| ping_is_acked_with_piggybacked_updates | swim.rs |
| missed_probe_leads_to_indirect_probes_then_suspicion_then_death | swim.rs |
| an_acked_probe_raises_no_suspicion | swim.rs |
| relays_ping_requests_and_their_acks | swim.rs |
| suspected_node_refutes_and_the_refutation_wins | swim.rs |
| messages_to_a_suspect_carry_its_record_so_it_can_refute | swim.rs |
| records_from_an_earlier_life_are_ignored | swim.rs |
| leave_marks_itself_left_and_tells_others | swim.rs |
| dead_records_last_dead_ttl_and_departed_ones_only_the_rumor_lifetime | swim.rs |
| a_refuted_death_is_not_forgotten | swim.rs |
| rejects_bad_parameters | swim.rs |
| nodes_find_each_other_through_introducers | swim.rs |
| a_crashed_node_is_declared_dead_everywhere_and_a_restart_brings_it_back | swim.rs |
| a_healed_partition_merges_again | swim.rs |
| lost_messages_cause_no_false_deaths | swim.rs |
| a_node_added_later_joins_and_a_leaving_node_is_marked_left | swim.rs |
| a_forgotten_node_that_restarts_joins_again | swim.rs |
| a_partition_longer_than_dead_ttl_leaves_two_clusters | swim.rs |
| links_are_fixed_contacts_that_swim_ignores | swim.rs |

(The swim.rs cluster tests use a stub dissemination, not gossip + FirstFit;
only membership is asserted in the Python ones too.)

## test_cell_membership.py

| Python test | Rust |
|---|---|
| swim_scope_ignores_seeds_and_records_outside_it | swim.rs scope_ignores_seeds_and_records_outside_it |
| without_scope_swim_is_unchanged | swim.rs without_scope_swim_is_unchanged |
| cells_are_not_trivial_in_the_test_cluster | ported now (cm; seed searched, Rust hashes differ) |
| each_node_starts_knowing_only_its_cell | ported now (cm; introducer assertion skipped: field not reachable through the trait, behavior covered by cm joiner tests) |
| listed_introducers_apply_only_to_their_own_cell | skipped: introducer list is private state behind `dyn MembershipRole`; swim.rs / cm joiner tests cover the effect |
| config_rejects_bad_cells[cells=0] | ported now at builder level (cm bad_cell_counts_and_contacts_are_rejected); the "positive number of cells" message is `from_config`, skipped |
| views_stay_inside_cells_and_a_crash_is_detected_by_its_cell_only | ported now with real `clusters::swim` (cm); also swim.rs hand-built |
| static_cells_are_fixed_groups_that_know_only_their_cell | ported now (cm, `Layout::Static`); the heartbeat assertion lives in `from_config` wiring, covered by cluster tests |
| static_cells_reject_joiners_and_bad_counts | skipped: `from_config`; bad counts ported (cm) |
| cell_members_covers_every_node_once | ported now (cm) |
| jobs_run_within_their_cell[swim] / [static] | ported now (cm jobs_run_within_their_cell, both layouts) |
| static_cells_link_to_the_cells_the_graph_names | ported now (cm) |
| contacts_option_sets_links_per_cell_and_is_checked | ported now (cm contacts_option_sets_links_per_cell, static and swim; check in bad_cell_counts...) |
| swim_cells_get_the_same_links_as_static_cells | ported now (cm) |
| swim_never_tracks_its_contacts | ported now (cm) |
| joiners_get_contacts_from_the_initial_workers | ported now (cm) |
| swim_cells_check_the_contacts_option | ported now (cm) |

## test_cell_joins.py

| Python test | Rust |
|---|---|
| a_join_from_another_cell_is_redirected_to_that_cells_directory_entries | swim.rs same name |
| a_join_from_the_same_cell_is_answered_with_the_member_list_as_before | swim.rs |
| the_directory_remembers_the_joiner_and_keeps_only_the_newest | swim.rs |
| redirects_offer_a_different_few_each_time | swim.rs |
| links_into_the_joiners_cell_are_offered_too | swim.rs |
| an_introducer_that_knows_nobody_in_the_cell_says_so | swim.rs |
| without_cells_a_foreign_join_is_just_a_join | swim.rs |
| a_joiner_follows_a_redirect_and_a_redirect_with_nobody_makes_it_the_first | swim.rs |
| a_late_redirect_still_lets_two_first_nodes_meet | swim.rs |
| the_first_joiner_in_an_empty_cell_forms_it_and_a_later_one_finds_it | swim.rs (hand config) + ported now with the real factory (cm) |
| two_joiners_that_start_together_in_an_empty_cell_still_meet | swim.rs + cm (the "together" variant) |
| introducers_know_a_few_initial_workers_of_every_other_cell_from_the_start | skipped as stated (private `_directory`); replaced by cm a_joiner_in_a_populated_cell_finds_it_through_the_entry_points_directory (behavioral) |
| only_joiners_join_through_the_entry_points_and_initial_workers_do_not | skipped: introducers private (from_config-shaped); effect covered by cm joiner tests |
| directory_options_are_checked[directory_size, redirect_size] | swim.rs (constructor) + ported now through the factory (cm directory_options_are_checked_when_a_node_is_built) |

## test_cell_contacts.py

| Python test | Rust |
|---|---|
| every_tick_probes_the_next_contact_and_answered_probes_keep_it_a_link | swim.rs same name |
| probes_are_sent_only_every_link_probe_every_ticks | swim.rs |
| a_contact_that_stops_answering_is_hidden_then_dropped_and_replaced | swim.rs |
| a_reply_that_names_nobody_new_changes_nothing | swim.rs |
| a_short_cell_is_asked_about_from_a_different_source_each_time | swim.rs |
| a_cell_mate_can_be_asked_when_there_is_no_entry_point_or_contact | swim.rs |
| requests_back_off_while_nothing_new_is_found | swim.rs |
| serving_a_request_for_the_own_cell_names_live_members_but_not_the_asker | swim.rs |
| serving_a_request_for_another_cell_uses_the_directory_and_live_contacts | swim.rs |
| a_request_reporting_dead_nodes_makes_the_directory_forget_them | swim.rs |
| a_ping_from_another_cell_gets_a_bare_ack_and_costs_no_retransmissions | swim.rs |
| without_cells_links_are_fixed_and_there_is_no_maintenance | swim.rs |
| link_probe_settings_are_checked | swim.rs |
| contacts_that_crash_for_good_are_replaced_by_live_nodes_of_that_cell | swim.rs (hand config) + ported now with real factory (cm) |
| a_cell_formed_by_joiners_becomes_reachable_from_the_cells_that_link_to_it | ported now (cm) |

## test_contact_table.py

All nine tests plus `settings_are_checked[target=0, drop_after=0, retry=0,
retry_max=1]` are covered one-to-one by tests of the same names in
`contacts.rs`.

## test_dynamic_membership.py

| Python test | Rust |
|---|---|
| a_permanently_crashed_node_no_longer_blocks_the_ring | tests/cluster_faults.rs |
| membership_interrupts_jobs_on_a_dead_worker_without_heartbeats | cluster_faults.rs |
| random_workload_with_a_join_and_a_leave_loses_nothing[seed 0,1,2] | cluster_faults.rs (loops over the three seeds) |
| a_leaving_scheduler_hands_off_its_queue | cluster_faults.rs |
| config_builds_swim_nodes_with_joiners_and_addresses | skipped: `from_config` (HTTP agent) |
| config_rejects_bad_membership[4 cases] | skipped: `from_config` |
| single_neighborhood_memberships_have_no_links | static_.rs neighbors_are_members_with_no_links |

## test_coordinator_membership.py

| Python test | Rust |
|---|---|
| worker_joins_until_answered_then_renews_and_reports | coordinator.rs same name |
| coordinator_registers_expires_and_takes_back | coordinator.rs |
| dead_busy_worker_is_noticed_by_its_lease | ported now (cm) |
| dead_idle_worker_receives_no_placements | ported now (cm) |
| lost_boot_report_is_repaired_and_a_joiner_gets_work | ported now (cm) |
| config_selects_the_registry | skipped: `from_config` (registry selection is covered by runner.rs) |
| coordinator_forgets_departed_workers_at_once_and_dead_ones_later | coordinator.rs |

## Extra tests (not in Python)

* cm: `a_leaving_registry_worker_is_forgotten_and_gets_no_more_work`,
  `a_registry_worker_that_restarts_is_registered_again`,
  `a_cell_run_is_deterministic`.
* props: `random_events_keep_the_view_consistent` (40 random event streams:
  piggyback limit, live set vs records, own record never suspect/dead,
  monotone version), `a_suspicion_timer_that_outlives_a_refutation_does_nothing`,
  `a_node_never_lists_itself_as_an_introducer_or_seed`,
  `a_join_reply_stops_the_join_retries_and_a_second_one_changes_nothing_else`.
