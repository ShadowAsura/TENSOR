//! Randomized and edge-case checks of the membership components through
//! their public interface (beyond the Python suite).

use torch::interfaces::{Component, Ctx, MembershipRole};
use torch::types::events::{Action, Event, TimerKey};
use torch::types::ids::{NodeId, Tag};
use torch::membership::swim::{SwimConfig, SwimMembership};
use torch::types::messages::{Ack, Join, JoinReply, Message, Ping, PingReq};
use torch::node::NodeInfo;
use torch::topology::FullMesh;
use torch::types::{Member, MemberState, NodeSpec};
use torch::util::{ord_map, OrdMap, Rng};

fn id(s: &str) -> NodeId {
    NodeId::new(s)
}

fn info(node: &str, incarnation: u64) -> NodeInfo {
    NodeInfo { spec: NodeSpec::new(id(node), vec![]), incarnation, seed: 7, address: None }
}

fn drive(m: &mut SwimMembership, me: &NodeInfo, event: Event) -> Vec<Action> {
    let ctx = Ctx {
        spec: &me.spec,
        incarnation: me.incarnation,
        seed: me.seed,
        address: None,
        membership: None,
        worker: None,
    };
    let mut out = Vec::new();
    m.handle(&event, 0.0, &ctx, &mut out);
    out
}

fn swim(node: &str, cfg: SwimConfig) -> (SwimMembership, NodeInfo) {
    let i = info(node, 1);
    (SwimMembership::new(&i, Box::new(FullMesh), cfg).unwrap(), i)
}

fn updates_of(actions: &[Action]) -> Vec<&Vec<Member>> {
    actions
        .iter()
        .filter_map(|a| match a {
            Action::Send { msg: Message::Ping(p), .. } => Some(&p.updates),
            Action::Send { msg: Message::PingReq(p), .. } => Some(&p.updates),
            Action::Send { msg: Message::Ack(p), .. } => Some(&p.updates),
            _ => None,
        })
        .collect()
}

fn member(rng: &mut Rng, nodes: &[NodeId]) -> Member {
    let state = [MemberState::Alive, MemberState::Suspect, MemberState::Dead, MemberState::Left][rng.below(4)];
    Member {
        node_id: nodes[rng.below(nodes.len())],
        boot: rng.below(3) as u64,
        refute: rng.below(3) as u64,
        state,
        address: None,
    }
}

/// Drive a component with random messages, timers and leaves and check
/// invariants after every event.
#[test]
fn random_events_keep_the_view_consistent() {
    let nodes: Vec<NodeId> = (0..7).map(|i| id(&format!("n{i}"))).collect();
    for seed in 0..40u64 {
        let mut rng = Rng::seeded(seed, &[1], "props");
        let cfg = SwimConfig {
            seeds: nodes[1..4].to_vec(),
            introducers: vec![nodes[1]],
            piggyback_limit: 3,
            dead_ttl: 30.0,
            ..Default::default()
        };
        let (mut m, me) = swim("n0", cfg);
        let mut timers: OrdMap<TimerKey, ()> = ord_map();
        let mut last_version = m.view_version();
        let mut actions = drive(&mut m, &me, Event::Boot);
        let mut seq = 0u64;
        for step in 0..400 {
            for a in &actions {
                match a {
                    Action::SetTimer { key, .. } => {
                        timers.insert(*key, ());
                    }
                    Action::CancelTimer { key } => {
                        timers.shift_remove(key);
                    }
                    _ => {}
                }
                if let Action::Send { msg: Message::Ping(_), to } = a {
                    assert_ne!(*to, id("n0"), "a ping to itself");
                }
            }
            for u in updates_of(&actions) {
                assert!(u.len() <= 3, "piggyback limit exceeded: {}", u.len());
            }
            // invariants
            let mine = m.member(id("n0")).unwrap();
            assert_eq!(mine.boot, 1);
            assert!(matches!(mine.state, MemberState::Alive | MemberState::Left), "step {step}: {:?}", mine.state);
            for n in &nodes {
                let expect = m.member(*n).map_or(false, |r| r.live());
                assert_eq!(m.live().contains(n), expect, "live set out of step for {n}");
            }
            assert!(m.neighbors().iter().all(|n| *n != id("n0")));
            assert!(m.view_version() >= last_version);
            last_version = m.view_version();
            // next event
            seq += 1;
            let sender = nodes[1 + rng.below(nodes.len() - 1)];
            let tag = Tag::new(sender, seq);
            let event = match rng.below(8) {
                0 | 1 => Event::Received {
                    sender,
                    msg: Ping { seq: tag, updates: (0..rng.below(5)).map(|_| member(&mut rng, &nodes)).collect() }.into(),
                },
                2 => Event::Received {
                    sender,
                    msg: PingReq { seq: tag, target: nodes[1 + rng.below(nodes.len() - 1)], updates: vec![] }.into(),
                },
                3 => Event::Received {
                    sender,
                    msg: Ack { seq: tag, target: sender, updates: vec![member(&mut rng, &nodes)] }.into(),
                },
                4 => Event::Received { sender, msg: Join { member: member(&mut rng, &nodes) }.into() },
                5 => Event::Received {
                    sender,
                    msg: JoinReply { members: (0..3).map(|_| member(&mut rng, &nodes)).collect() }.into(),
                },
                6 if step == 300 => Event::Leave,
                _ => match timers.keys().nth(rng.below(timers.len().max(1))).copied() {
                    Some(k) => {
                        timers.shift_remove(&k);
                        Event::TimerFired(k)
                    }
                    None => Event::Boot,
                },
            };
            // a second Boot is not a thing that happens
            let event = if matches!(event, Event::Boot) { Event::Leave } else { event };
            actions = drive(&mut m, &me, event);
        }
    }
}

#[test]
fn a_suspicion_timer_that_outlives_a_refutation_does_nothing() {
    let (mut m, me) = swim("a", SwimConfig { seeds: vec![id("b"), id("c")], ..Default::default() });
    drive(&mut m, &me, Event::Boot);
    let suspect = Member { node_id: id("b"), boot: 0, refute: 0, state: MemberState::Suspect, address: None };
    let a = drive(&mut m, &me, Event::Received { sender: id("c"), msg: Ping { seq: Tag::new(id("c"), 1), updates: vec![suspect] }.into() });
    let key = a
        .iter()
        .find_map(|x| match x {
            Action::SetTimer { key, .. } if m.member(id("b")).is_some() && key.a == id("b").0 as u64 => Some(*key),
            _ => None,
        })
        .expect("a suspicion timer");
    let alive = Member { node_id: id("b"), boot: 0, refute: 1, state: MemberState::Alive, address: None };
    drive(&mut m, &me, Event::Received { sender: id("c"), msg: Ping { seq: Tag::new(id("c"), 2), updates: vec![alive.clone()] }.into() });
    drive(&mut m, &me, Event::TimerFired(key));
    assert_eq!(m.member(id("b")).unwrap(), &alive);
}

#[test]
fn a_node_never_lists_itself_as_an_introducer_or_seed() {
    let (m, _) = swim("a", SwimConfig { seeds: vec![id("a"), id("b")], introducers: vec![id("a")], ..Default::default() });
    assert!(m.joined(), "an introducer list holding only itself leaves nobody to join through");
    assert!(m.introducers().is_empty());
    assert_eq!(m.view_len(), 2);
}

#[test]
fn a_join_reply_stops_the_join_retries_and_a_second_one_changes_nothing_else() {
    let (mut m, me) = swim("a", SwimConfig { introducers: vec![id("b")], ..Default::default() });
    let boot = drive(&mut m, &me, Event::Boot);
    assert!(boot.iter().any(|a| matches!(a, Action::Send { msg: Message::Join(_), .. })));
    assert!(!m.joined());
    let reply = JoinReply { members: vec![Member::new(id("b"), 1)] };
    let first = drive(&mut m, &me, Event::Received { sender: id("b"), msg: reply.clone().into() });
    assert!(first.iter().any(|a| matches!(a, Action::CancelTimer { .. })));
    assert!(m.joined());
    let second = drive(&mut m, &me, Event::Received { sender: id("b"), msg: reply.into() });
    assert!(!second.iter().any(|a| matches!(a, Action::CancelTimer { .. } | Action::SetTimer { .. })));
}
