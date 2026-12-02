# Protocol audit: Python tests vs Rust

Legend: "covered" = an equivalent Rust test already existed; "ported now" = added by this audit; "skipped" = not portable (reason).

## test_gossip.py
| Python test | Rust |
|---|---|
| test_ring_with_shortcuts_matches_the_legacy_layout[case*] | covered: `topology.rs::ring_with_shortcuts_structure_and_legacy_shapes` (legacy JSON layouts, Python `random` stream; structure asserted) |
| test_ring_with_shortcuts_is_symmetric_and_includes_the_ring | covered: `topology.rs::stable_ring_symmetric_and_includes_ring` |
| test_full_mesh | covered: `topology.rs::full_mesh_policy_and_layout` |
| test_each_round_pushes_own_status_to_one_neighbor_and_rearms | covered: `gossip.rs::each_round_pushes_own_status_to_one_neighbor_and_rearms` |
| test_peer_choice_is_deterministic_per_seed | covered: `gossip.rs::peer_choice_is_deterministic_per_seed` |
| test_push_carries_fresh_records_only | covered: `gossip.rs::push_carries_fresh_records_only` |
| test_received_records_are_filtered_and_ordered | covered: `gossip.rs::received_records_are_filtered_and_ordered` |
| test_capacity_notices_only_when_capacity_appears | covered: `gossip.rs::capacity_notices_only_when_capacity_appears` |
| test_lookup_returns_own_status_then_fresh_neighbors | covered: `gossip.rs::lookup_returns_own_status_then_fresh_neighbors` |
| test_idle_node_stays_in_the_view | covered: `gossip.rs::idle_node_stays_in_the_view` |
| test_node_without_neighbors_only_rearms | covered: `gossip.rs::node_without_neighbors_only_rearms` |
| test_gossip_cluster_completes_every_job_without_overbooking[ring] / [full] | covered: `cluster_p2p.rs::gossip_cluster_completes_every_job_without_overbooking` (loops both layouts) |
| test_gossip_runs_are_deterministic | covered: `cluster_p2p.rs::gossip_runs_are_deterministic` |
| test_simulator_stops_when_jobs_finish_despite_periodic_timers | covered: `cluster_p2p.rs::simulator_stops_when_jobs_finish_despite_periodic_timers` |

## test_periodic.py
| each_interval_pushes_only_own_status_to_every_neighbor | covered: `periodic.rs` same name |
|---|---|
| received_records_are_used_until_stale | covered: `periodic.rs` same name |
| nodes_without_a_worker_or_neighbors_only_rearm | covered: `periodic.rs` same name |
| periodic_cluster_completes_every_job_without_overbooking | covered: `cluster_p2p.rs` same name |
| periodic_runs_are_deterministic | covered: `cluster_p2p.rs::periodic_and_sampling_runs_are_deterministic` |
| from_config_builds_periodic_nodes | skipped: Python JSON-config loader (`clusters.from_config`) has no Rust counterpart; builder wiring covered by `cluster_p2p.rs` and `runner.rs` |

## test_sampling.py
| lookup_probes_a_sample_and_answers_when_all_reply, sample_is_seeded_and_varies_between_lookups, timeout_answers_with_the_replies_that_arrived, reply_about_a_different_node_is_not_used, no_peers_to_probe_answers_immediately_with_own_status, probes_are_answered_with_this_workers_status, own_freed_gpus_notify_the_scheduler | covered: `sampling.rs` same names |
|---|---|
| sampling_cluster_completes_every_job_without_overbooking | covered: `cluster_p2p.rs` same name |
| sampling_runs_are_deterministic | covered: `cluster_p2p.rs::periodic_and_sampling_runs_are_deterministic` |
| from_config_builds_sampling_nodes | skipped: `from_config` not in Rust (see above) |

## test_centralized.py
| first_fit_takes_nodes_then_groups_in_order_without_overcommitting, strict_fifo_blocks_behind_the_head_and_backfill_does_not, first_fit_respects_type_and_vram | covered: `first_fit.rs::{strict_blocks_and_backfill_skips, capacity_shrinks_and_groups_in_order}` (type/vram via `Job::can_use`, also `worker.rs::reserve_rejects_without_changing_state`) |
|---|---|
| strict_fifo_matches_the_legacy_centralized_baseline[seed42-100jobs, seed7-200jobs, seed3-150jobs, seed11-80jobs] | ported now: `cluster_centralized.rs::strict_fifo_keeps_the_legacy_baseline_invariants` (same 4 cases from the recorded JSON; exact timelines are Python-`random` outputs so asserted: all complete once, no overbooking, start >= arrival, finish - start == runtime on the GPU type used, node type matches, FIFO start order) |
| backfill_never_delays_this_workload_relative_to_strict_fifo | covered: `cluster_centralized.rs` same name |
| mixed_gpu_node_runs_jobs_on_the_right_groups | covered |
| network_latency_delays_but_never_double_books | covered |

## test_worker_component.py
All 10 tests (reserve_grants_atomically..., reserve_rejects..., rejection_carries_current_status..., unspecified_group..., duplicate_request_repeats_the_grant, start_runs_the_job..., only_the_holder_can_start..., lease_expiry_releases..., lease_timer_after_start_does_nothing, worker_requires_gpus_and_a_positive_lease): covered in `worker.rs` under the same names.

## test_scheduler_assumptions.py
| stale_record_after_a_grant..., updates_while_the_request_is_in_flight..., release_assumption_frees_gpus..., record_from_before_both_grant_and_release..., rejection_status_corrects_the_view..., rejection_without_status_sends_no_correction | covered: `scheduler.rs` same names |
|---|---|
| coordinator_view_ignores_records_that_arrive_out_of_order | covered: `centralized.rs::coordinator_keeps_newest_filters_live_and_notifies` |

## test_forwarding.py (scheduler level)
| ring_forwarding_follows_the_ring_and_ends_laps, ring_hold_is_validated_and_jitter_stays_in_range | covered: `forwarding/ring.rs` |
|---|---|
| unplaceable_head_is_forwarded..., unplaceable_job_is_held..., held_job_is_placed_if_capacity_appears..., forwarded_job_is_owned_by_the_receiver..., lap_end_waits_for_the_retry_timer..., without_a_forwarding_policy_jobs_stay_put | covered: `scheduler.rs` same names |
| forwarding_lets_every_job_reach_a_neighborhood..., forwarding_runs_are_deterministic | covered: `cluster_p2p.rs` |

## test_crashes.py
| job_on_a_crashed_worker_is_rerun_elsewhere, restart_is_noticed_from_the_new_incarnation..., long_jobs_stay_alive_on_heartbeats, crashed_scheduler_loses_its_jobs, a_node_can_crash_and_restart_repeatedly | covered: `cluster_faults.rs` |
|---|---|
| crash_arguments_are_checked | partly covered (`a_restart_needs_a_rebuildable_node`, `crashing_for_good_needs_no_rebuild`); ported now: `crashing_an_unknown_node_is_rejected`, `restart_must_follow_the_crash` |
| http_nodes_take_their_boot_time_as_incarnation | skipped: HTTP runtime not ported |

## test_message_loss.py
| retransmitter_resends_until_acknowledged_or_out_of_sends | covered: `retransmit.rs::resends_then_gives_up`, `ack_cancels_and_drop_to_abandons` |
|---|---|
| message_loss_matching_and_validation | covered: `scenarios.rs::loss_matching_and_probability`, `bad_scenarios_are_rejected` |
| lost_reserve_reply_is_resent_and_granted_once, unconfirmed_start_is_abandoned..., lost_job_finished_is_resent..., worker_stops_resending_when_acks_never_arrive | covered: `cluster_centralized.rs` |
| forwarded_job_is_kept_until_acknowledged, resent_handoff_is_acknowledged_but_not_accepted_twice, unacknowledged_forward_is_abandoned..., job_that_laps_back_before_its_ack_is_taken_back | covered: `scheduler.rs` |
| every_job_completes_despite_random_loss[3-0.1, 5-0.2] | covered: `cluster_faults.rs::every_job_completes_despite_random_loss` (both params) |
| lossy_runs_are_deterministic | covered |

## test_service_model.py
| cost_is_per_event_plus_per_status_carried, no_service_model_means_instant_handling, busy_node_queues_work..., coordinator_scan_work_grows_with_the_cluster, service_model_runs_are_deterministic | covered: `cluster_centralized.rs` |
|---|---|
| negative_service_times_are_rejected | ported now: `negative_service_times_are_rejected`; added `ServiceModel::new` (validating constructor) in `sim.rs` |

## test_beehive.py
| local_first_and_unused_reservations_are_released, late_grant_after_timeout_is_released, routing_wait_survives_retry_and_hop_limit, simulation_completes_heterogeneous_workload..., lost_release_expires..., crashed_worker_job_is_retried | covered: `beehive.rs` and `cluster_p2p.rs` |
|---|---|
| config_constructs_beehive | covered: `beehive.rs::constructor_validates_and_selects_forwarding`; Python `from_config` itself skipped |

## Extra tests added (beyond the Python suite)
- `worker.rs`: release of running/unknown reservation; same request id from two schedulers; retried request answered while leaving; rejected request not memoized; JobFinished capped at `max_sends`; heartbeat re-arm after idle; per-holder heartbeats.
- `scheduler.rs`: resubmitting known/finished job; duplicate/unknown JobFinished; late/unknown ReserveReply, StartReply, Heartbeat, ForwardAck, LookupReply; late grant after abandoning; failed start requeues; arrivals at a leaving scheduler are forwarded; membership alive/suspect/newer-boot/left handling.
- `cluster_faults.rs`: periodic/sampling/beehive under random loss (no overbooking, everything completes); same designs with a crash+restart under loss (every job done or recorded lost).

## Source comparison (Python vs Rust), no divergence found in
`worker.py`, `retransmit.py`, `scheduler.py` (rounds, assumptions, forwarding, hold, abandon, liveness, membership, leave), `beehive.py`, `dissemination/*`, `runtime/sim.py` (queueing, timer tokens, crash/restart/start, down-node drops). Minor non-behavioral differences: periodic pushes iterate neighbors in set order, not sorted (affects only same-instant event tie order); gossip/sampling pick uniformly from set order instead of the sorted list (same distribution); `ServiceModel` validation is in a new constructor rather than on struct literal.
