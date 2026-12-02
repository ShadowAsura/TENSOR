# Audit: topology, cells, cell forwarding

Legend: covered = equivalent Rust test exists; skipped = not portable.

| Python test | Rust |
|---|---|
| test_topology: stable_hash_and_ring_order_do_not_depend_on_input_order | covered: topology::ring_order_independent_of_input_order |
| stable_ring_is_symmetric_and_includes_the_ring[seed 0-4 x radius 1,2] | covered: topology::stable_ring_symmetric_and_includes_ring (all 10 cases); extended by ported-now stable_ring_is_symmetric_for_many_sizes_radii_and_seeds |
| stable_ring_on_tiny_clusters | covered: stable_ring_tiny_clusters |
| churn_only_moves_links_near_the_changed_node[seed 0-4] | covered: churn_only_moves_links_near_the_changed_node; added a_join_changes_few_links |
| full_mesh_policy | covered: full_mesh_policy_and_layout |
| dynamic_ring_forwarding_follows_live_members_and_matches_stable_ring[seed 0-4] | covered: ring::dynamic_ring_follows_live_members_and_matches_stable_ring |
| dynamic_ring_forwarding_skips_a_dead_successor | covered: ring::dynamic_ring_skips_a_dead_successor |
| test_cells: cell_of_is_stable_and_in_range | covered: cell_of_stable_in_range_and_even |
| cell_of_spreads_nodes_roughly_evenly | covered (same test); added cell_sizes_are_balanced_and_contacts_respect_the_limit |
| links_are_symmetric_and_include_the_ring[seed x radius] | covered: cell_links_symmetric_and_include_ring; added cell_links_are_symmetric_for_many_sizes |
| graph_is_connected_with_small_degree_and_diameter[1,2,3,5,16,64] | covered: cell_graph_connected_small_degree |
| tiny_graphs, invalid_arguments | covered: tiny_cell_graphs_and_invalid_arguments |
| contacts_lie_only_in_linked_cells... | covered: contacts_lie_in_linked_cells_only |
| contacts_are_deterministic_and_spread | covered: contacts_deterministic_spread_and_checks (exact inequality across seeds checked structurally) |
| contacts_skip_empty_cells_and_check_arguments | covered (same test) |
| node_contacts_match_cell_contacts_and_work_for_outsiders | covered |
| test_cell_forwarding: hops_in_cell..., without_a_within_policy..., within_policy_passes..., within_hops_none..., any_forwarding_policy..., leaves_for_an_unvisited_cell..., keeps_the_hold, ring_in_cells_builds_the_standard_policies | covered: forwarding/cells.rs tests of the same names |
| bee_cell_forwarding_walks_the_cell... | covered: beehive::bee_cell_forwarding_walks_the_cell_for_within_hops_then_crosses |
| a_job_that_fits_only_in_another_cell_gets_there[gossip,periodic,sampling,beehive x static,swim] | covered: tests/cluster_cells.rs (loops all 8) |
| a_job_gets_past_dead_contacts[static,swim] | covered (submit time differs for swim, documented) |
| gossip_and_periodic_leave_the_cell_at_once_by_default, sampling_and_beehive_pass..., cell_hops_overrides... | covered: cells::ring_in_cells_builds_the_standard_policies, clusters default_cell_hops, tests/runner.rs cell_hops_defaults_per_design |
| cell_hops_must_be_a_nonnegative_integer_or_null[-1,1.5,"two",True] | skipped: Option<usize> makes these unrepresentable (no JSON config path) |
| gossip_and_periodic_only_ever_forward_across_cells[2], sampling_tries_a_few..., beehive_with_no_cell_hops... | covered: tests/cluster_cells.rs |
| test_forwarding: ring_forwarding_follows_the_ring_and_ends_laps | covered: ring::fixed_ring_follows_the_ring_and_ends_laps |
| ring_hold_is_validated_and_jitter_stays_in_range | covered: ring::hold_is_validated_and_jitter_stays_in_range |
| legacy_ring_layouts.json | skipped: recorded Python blake2b/Random layouts; structure tested in ring_with_shortcuts_structure_and_legacy_shapes |

Divergence review (Python vs Rust, side by side): ring.py, cells.py, BeeCellForwarding,
topology cell_of/cell_links/node_contacts/cell_contacts/StableRing. No logic divergence found
(hop counting, visited handling, hold/jitter, tie-breaking of the rendezvous pick, contact
ranking all match). Only difference: Rust CellCrossing keeps its own RNG rather than sharing
the Beehive rng (random stream only).
