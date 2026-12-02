//! SWIM membership with the optimizations listed in section 4 of
//! <https://www.cs.cornell.edu/projects/Quicksilver/public_pdfs/SWIM.pdf>
//! (mirrors `torchsched/membership/swim.py`).
//!
//! Every `period` seconds, ping one member, chosen round-robin from a list
//! shuffled each time it is used up (4.3: round-robin probe target selection).
//!
//! * No ack within `ping_timeout`: ask `indirect_probes` other members to
//!   ping the target for us (`PingReq`).
//! * Still no ack when the period ends: the target is `suspect` (4.2:
//!   suspicion). A suspect that does not refute within `suspicion_timeout`
//!   is `dead`.
//! * A node that hears itself suspected or declared dead increments its
//!   `refute` number and spreads `alive`, which overrides the rumor.
//! * A restarted node has a higher `boot`, which overrides anything said
//!   about its earlier life.
//!
//! Updates ride on pings, ping requests and acks (4.1: infection-style
//! dissemination). Up to `piggyback_limit` of these ride per message, each
//! sent `retransmit_mult * ceil(log2(n + 1))` times, freshest first. A
//! message to a node we hold as suspect or dead also carries our record of
//! it, so it can refute at once.
//!
//! Joining: on Boot, the node sends `Join` to its `introducers` every
//! `join_retry` seconds until one replies with its member list. `seeds` are
//! assumed alive from the start (at boot 0, so their real records override
//! them).
//!
//! Healing: every `dead_probe_every` periods, the node also pings one random
//! dead member; if it answers, it refutes.
//!
//! Leaving (the `Leave` event): the node marks itself `left` and spreads it,
//! at once to `indirect_probes` members and then on every message.
//!
//! Forgetting: a departed record is forgotten after `rumor_lifetime`; a dead
//! one after `dead_ttl` seconds (at least `rumor_lifetime`).
//!
//! Scope: with `scope`, the node tracks only the nodes it accepts (its own
//! cell). `links` are fixed contacts in other cells; with `cells`, contacts
//! are instead kept by a [`ContactTable`]: probed, replaced, and found by
//! asking (`ContactRequest`). Join requests from other cells are redirected
//! (`JoinRedirect`).
//!
//! The live, neighbor and link sets are cached and updated incrementally;
//! neighborhoods are recomputed (once per handled event) only when the set
//! of live members changed.

use std::rc::Rc;

use crate::interfaces::{Component, Ctx, MembershipRole, NodeSet, TopologyPolicy};
use crate::types::events::{Action, Event, EventKind, TimerKey};
use crate::types::ids::{NodeId, RequestId, Tag};
use crate::membership::contacts::{sort_by_name, ContactTable};
use crate::types::messages::{
    Ack, ContactReply, ContactRequest, Join, JoinRedirect, JoinReply, MembershipChanged, Message, MsgKind, Ping,
    PingReq,
};
use crate::node::NodeInfo;
use crate::types::{Member, MemberState};
use crate::util::{ord_map, ord_set, FxMap, OrdMap, Rng};

const T_TICK: u8 = 1;
const T_PING_TIMEOUT: u8 = 2; // a, b = the probe's seq (node, n)
const T_SUSPECT: u8 = 3; // a = node
const T_JOIN: u8 = 4;
const T_FORGET: u8 = 5; // a = node

type RecordKey = (u64, u64, u8);

/// Cell-aware options (`cell_of` given in Python). All fields but `cell_of`
/// have the Python defaults; use [`CellsConfig::new`] and override.
#[derive(Clone)]
pub struct CellsConfig {
    /// Which cell a node is in.
    pub cell_of: Rc<dyn Fn(NodeId) -> u32>,
    /// Nodes of other cells to remember from the start (introducer directory).
    pub directory: Vec<NodeId>,
    /// Cells to keep contacts in.
    pub linked_cells: Vec<u32>,
    /// Contacts wanted per linked cell (default 5).
    pub contacts_per_cell: usize,
    /// Nodes (anywhere) to ask for contacts (default none).
    pub entry_points: Vec<NodeId>,
    /// Probe the next contact every this many ticks (default 2, >= 1).
    pub link_probe_every: u64,
    /// Consecutive unanswered probes before a contact is dropped (default 2).
    pub link_misses: u32,
    /// Initial wait, in ticks, between requests for contacts (default 2).
    pub contact_retry: u64,
    /// Cap on that wait (default 120).
    pub contact_retry_max: u64,
}

impl CellsConfig {
    pub fn new(cell_of: Rc<dyn Fn(NodeId) -> u32>) -> CellsConfig {
        CellsConfig {
            cell_of,
            directory: Vec::new(),
            linked_cells: Vec::new(),
            contacts_per_cell: 5,
            entry_points: Vec::new(),
            link_probe_every: 2,
            link_misses: 2,
            contact_retry: 2,
            contact_retry_max: 120,
        }
    }
}

/// SWIM options. `SwimConfig::default()` has the Python defaults.
#[derive(Clone)]
pub struct SwimConfig {
    /// Nodes to `Join` through on Boot (self is ignored).
    pub introducers: Vec<NodeId>,
    /// Nodes assumed alive (boot 0) from the start (out-of-scope ones ignored).
    pub seeds: Vec<NodeId>,
    /// Track only nodes this accepts (plus self). None: everyone.
    pub scope: Option<Rc<dyn Fn(NodeId) -> bool>>,
    /// Fixed contacts in other cells (used as `links()` when `cells` is None,
    /// as the initial contacts otherwise).
    pub links: Vec<NodeId>,
    /// Enables the cells variant.
    pub cells: Option<CellsConfig>,
    /// Directory entries kept per cell (default 8, >= 1).
    pub directory_size: usize,
    /// Nodes named in a `JoinRedirect`/`ContactReply` (default 3, >= 1).
    pub redirect_size: usize,
    /// Protocol period, seconds (default 0.5).
    pub period: f64,
    /// Direct-ack wait; must satisfy `0 < ping_timeout < period` (default 0.2).
    pub ping_timeout: f64,
    /// Helpers asked per failed probe (default 3).
    pub indirect_probes: usize,
    /// Suspect -> dead delay (default 1.5).
    pub suspicion_timeout: f64,
    /// Updates per message (default 8, >= 1).
    pub piggyback_limit: usize,
    /// Retransmit multiplier (default 3, >= 1).
    pub retransmit_mult: u32,
    /// Seconds between `Join` retries (default 1.0).
    pub join_retry: f64,
    /// Ping a dead member every this many periods (default 5, >= 1).
    pub dead_probe_every: u64,
    /// Seconds a dead record is kept (default 300; at least `rumor_lifetime`).
    pub dead_ttl: f64,
}

impl Default for SwimConfig {
    fn default() -> SwimConfig {
        SwimConfig {
            introducers: Vec::new(),
            seeds: Vec::new(),
            scope: None,
            links: Vec::new(),
            cells: None,
            directory_size: 8,
            redirect_size: 3,
            period: 0.5,
            ping_timeout: 0.2,
            indirect_probes: 3,
            suspicion_timeout: 1.5,
            piggyback_limit: 8,
            retransmit_mult: 3,
            join_retry: 1.0,
            dead_probe_every: 5,
            dead_ttl: 300.0,
        }
    }
}

struct Probe {
    target: NodeId,
    seq: RequestId,
    acked: bool,
}

struct Relay {
    requester: NodeId,
    /// The requester's sequence number.
    seq: RequestId,
    target: NodeId,
    /// When it was created, to forget unanswered relays.
    tick: u64,
}

pub struct SwimMembership {
    me: NodeId,
    incarnation: u64,
    topology: Box<dyn TopologyPolicy>,
    scope: Option<Rc<dyn Fn(NodeId) -> bool>>,
    cell_of: Option<Rc<dyn Fn(NodeId) -> u32>>,
    entry_points: Vec<NodeId>,
    link_probe_every: u64,
    contacts: Option<ContactTable>,
    fixed_links: NodeSet,
    /// seq -> (contact, tick sent)
    link_probes: OrdMap<RequestId, (NodeId, u64)>,
    directory_size: usize,
    redirect_size: usize,
    /// cell -> members of other cells it knows of, oldest first
    directory: OrdMap<u32, OrdMap<NodeId, Member>>,
    introducers: Vec<NodeId>,
    period: f64,
    ping_timeout: f64,
    indirect_probes: usize,
    suspicion_timeout: f64,
    piggyback_limit: usize,
    retransmit_mult: u32,
    join_retry: f64,
    dead_probe_every: u64,
    dead_ttl: f64,

    members: OrdMap<NodeId, Member>,
    version: u64,
    /// Alive or suspect members, this node included unless it left.
    live: NodeSet,
    live_dirty: bool,
    neighbors: NodeSet,
    /// node -> sends left for its record
    broadcasts: FxMap<NodeId, u32>,
    pending_scratch: Vec<(u32, NodeId)>,
    changed: Vec<Member>,
    timers: Vec<Action>,
    joined: bool,
    tick: u64,
    order: Vec<NodeId>,
    next: usize,
    probe: Option<Probe>,
    relays: FxMap<RequestId, Relay>,
    /// node -> key when suspected
    suspected: FxMap<NodeId, RecordKey>,
    /// node -> key of the dead or departed record due to be forgotten
    forget: FxMap<NodeId, RecordKey>,
    due_scratch: Vec<u32>,
    rng: Rng,
    next_seq: u64,
}

impl SwimMembership {
    /// Build SWIM membership for the node described by `info` (its id,
    /// incarnation = `boot`, seed, address). `topology` chooses neighborhoods
    /// from the live set. Errors (with the Python messages) on invalid
    /// parameters. The RNG stream is `Rng::seeded(info.seed, [node hash,
    /// incarnation], "swim")`.
    ///
    /// Register it as the node's membership; it accepts `Ping`, `PingReq`,
    /// `Ack`, `Join`, `JoinReply`, `JoinRedirect`, `ContactRequest` and
    /// `ContactReply`, and tells the node's own scheduler about changes with
    /// `MembershipChanged`.
    pub fn new(
        info: &NodeInfo,
        topology: Box<dyn TopologyPolicy>,
        cfg: SwimConfig,
    ) -> Result<SwimMembership, String> {
        if !(0.0 < cfg.ping_timeout && cfg.ping_timeout < cfg.period) {
            return Err("ping_timeout must be positive and shorter than period".into());
        }
        if cfg.suspicion_timeout <= 0.0 || cfg.join_retry <= 0.0 {
            return Err("timeouts must be positive".into());
        }
        if cfg.piggyback_limit < 1 || cfg.retransmit_mult < 1 {
            return Err("invalid SWIM parameters".into());
        }
        if cfg.dead_probe_every < 1 {
            return Err("dead_probe_every must be at least 1".into());
        }
        if cfg.directory_size < 1 || cfg.redirect_size < 1 {
            return Err("directory_size and redirect_size must be at least 1".into());
        }
        let me = info.spec.node_id;
        let mut fixed_links = ord_set();
        fixed_links.extend(cfg.links.iter().copied());
        let mut contacts = None;
        let mut cell_of = None;
        let mut entry_points = Vec::new();
        let mut link_probe_every = 1;
        if let Some(c) = &cfg.cells {
            if c.link_probe_every < 1 {
                return Err("link_probe_every must be at least 1".into());
            }
            contacts = Some(ContactTable::new(
                me,
                c.linked_cells.iter().copied(),
                c.cell_of.clone(),
                c.contacts_per_cell,
                cfg.links.iter().copied(),
                c.link_misses,
                c.contact_retry,
                c.contact_retry_max,
            )?);
            cell_of = Some(c.cell_of.clone());
            entry_points = c.entry_points.iter().copied().filter(|e| *e != me).collect();
            link_probe_every = c.link_probe_every;
        }
        let mut introducers: Vec<NodeId> = Vec::new();
        for i in &cfg.introducers {
            if *i != me && !introducers.contains(i) {
                introducers.push(*i);
            }
        }
        let mut me_rec = Member::new(me, info.incarnation);
        me_rec.address = info.address.as_deref().map(Into::into);
        let mut members = ord_map();
        members.insert(me, me_rec);
        let mut m = SwimMembership {
            me,
            incarnation: info.incarnation,
            topology,
            scope: cfg.scope,
            cell_of,
            entry_points,
            link_probe_every,
            contacts,
            fixed_links,
            link_probes: ord_map(),
            directory_size: cfg.directory_size,
            redirect_size: cfg.redirect_size,
            directory: ord_map(),
            joined: introducers.is_empty(),
            introducers,
            period: cfg.period,
            ping_timeout: cfg.ping_timeout,
            indirect_probes: cfg.indirect_probes,
            suspicion_timeout: cfg.suspicion_timeout,
            piggyback_limit: cfg.piggyback_limit,
            retransmit_mult: cfg.retransmit_mult,
            join_retry: cfg.join_retry,
            dead_probe_every: cfg.dead_probe_every,
            dead_ttl: cfg.dead_ttl,
            members,
            version: 0,
            live: ord_set(),
            live_dirty: false,
            neighbors: ord_set(),
            broadcasts: FxMap::default(),
            pending_scratch: Vec::new(),
            changed: Vec::new(),
            timers: Vec::new(),
            tick: 0,
            order: Vec::new(),
            next: 0,
            probe: None,
            relays: FxMap::default(),
            suspected: FxMap::default(),
            forget: FxMap::default(),
            due_scratch: Vec::new(),
            rng: Rng::seeded(info.seed, &[me.hash(), info.incarnation], "swim"),
            next_seq: 0,
        };
        m.live.insert(me);
        if let (Some(c), Some(cell_of)) = (&cfg.cells, &m.cell_of) {
            let cell_of = cell_of.clone();
            for node in &c.directory {
                if *node != me {
                    m.remember(cell_of(*node), Member::new(*node, 0));
                }
            }
        }
        for seed in &cfg.seeds {
            if *seed != me && m.in_scope(*seed) && !m.members.contains_key(seed) {
                m.members.insert(*seed, Member::new(*seed, 0));
                m.live.insert(*seed);
            }
        }
        let lifetime = m.rumor_lifetime();
        if m.dead_ttl < lifetime {
            return Err(format!(
                "dead_ttl ({}s) must be at least the time a rumor lives ({}s)",
                m.dead_ttl, lifetime
            ));
        }
        m.recompute_neighbors();
        Ok(m)
    }

    /// The address advertised by a contact, if it is one and told us.
    pub fn link_address(&self, node_id: NodeId) -> Option<&str> {
        self.contacts.as_ref().and_then(|c| c.address_of(node_id))
    }

    /// Whether the node has finished joining (always true without introducers).
    pub fn joined(&self) -> bool {
        self.joined
    }

    /// The introducers (self removed), in the order given.
    pub fn introducers(&self) -> &[NodeId] {
        &self.introducers
    }

    /// Per-cell directory sizes, for state accounting and tests.
    pub fn directory_cells(&self) -> impl Iterator<Item = (u32, usize)> + '_ {
        self.directory.iter().map(|(c, b)| (*c, b.len()))
    }

    /// How long, at most, a record keeps spreading at the current size: each
    /// node rebroadcasts it for `retransmit_mult * ceil(log2(n + 1))` periods
    /// and the last node learns it about that long after the first.
    pub fn rumor_lifetime(&self) -> f64 {
        2.0 * self.retransmits() as f64 * self.period
    }

    // ---- helpers ---------------------------------------------------------

    fn in_scope(&self, node: NodeId) -> bool {
        node == self.me || self.scope.as_ref().map_or(true, |s| s(node))
    }

    fn retransmits(&self) -> u32 {
        let count = self.live.len() as u64;
        // ceil(log2(count + 1)); count >= 1 always (this node), so x >= 2.
        let x = count + 1;
        let ceil_log = if x <= 1 { 0 } else { 64 - (x - 1).leading_zeros() };
        self.retransmit_mult * ceil_log.max(1)
    }

    fn enqueue(&mut self, node: NodeId) {
        let n = self.retransmits();
        self.broadcasts.insert(node, n);
    }

    fn new_seq(&mut self) -> RequestId {
        self.next_seq += 1;
        Tag::new(self.me, (self.incarnation << 40) | self.next_seq)
    }

    fn recompute_neighbors(&mut self) {
        self.live_dirty = false;
        self.neighbors = if self.live.contains(&self.me) {
            self.topology.neighbors(self.me, &self.live)
        } else {
            let mut with_me = self.live.clone();
            with_me.insert(self.me);
            self.topology.neighbors(self.me, &with_me)
        };
    }

    fn my_record(&self) -> &Member {
        &self.members[&self.me]
    }

    /// Updates for one message: the least-sent first, plus our record of the
    /// receiver if we hold it as anything but alive. Each update taken uses
    /// up one of its sends.
    fn piggyback(&mut self, to: NodeId) -> Vec<Member> {
        let mut chosen: Vec<Member> = Vec::new();
        let mut about_receiver = false;
        if let Some(m) = self.members.get(&to) {
            if m.state != MemberState::Alive {
                chosen.push(m.clone());
                about_receiver = true;
            }
        }
        if self.broadcasts.is_empty() {
            return chosen;
        }
        let mut pending = std::mem::take(&mut self.pending_scratch);
        pending.clear();
        pending.extend(self.broadcasts.iter().map(|(n, c)| (*c, *n)));
        pending.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        for &(_, node) in &pending {
            if chosen.len() >= self.piggyback_limit {
                break;
            }
            if node == to && about_receiver {
                continue;
            }
            if let Some(m) = self.members.get(&node) {
                chosen.push(m.clone());
                let left = self.broadcasts.get_mut(&node).unwrap();
                *left -= 1;
                if *left == 0 {
                    self.broadcasts.remove(&node);
                }
            }
        }
        self.pending_scratch = pending;
        chosen
    }

    fn send_ping(&mut self, to: NodeId, seq: RequestId, out: &mut Vec<Action>) {
        let updates = self.piggyback(to);
        out.push(Action::send(to, Ping { seq, updates }));
    }

    // ---- records ---------------------------------------------------------

    fn merge(&mut self, updates: &[Member]) {
        for update in updates {
            if update.node_id == self.me {
                self.about_me(update);
                continue;
            }
            if !self.in_scope(update.node_id) {
                continue;
            }
            let new = match self.members.get(&update.node_id) {
                Some(old) if update.key() <= old.key() => continue,
                Some(old) if update.address.is_none() && old.address.is_some() => {
                    let mut m = update.clone();
                    m.address = old.address.clone();
                    m
                }
                _ => update.clone(),
            };
            self.set(new);
        }
    }

    fn about_me(&mut self, update: &Member) {
        let me = self.my_record();
        if update.boot != me.boot || update.state == MemberState::Alive {
            return; // about an earlier life, or nothing to refute
        }
        if me.state == MemberState::Left || update.key() <= me.key() {
            return;
        }
        let mut new = me.clone();
        new.refute = me.refute.max(update.refute) + 1;
        self.set(new);
    }

    /// Store a newer record, spread it, and report it to the scheduler.
    fn set(&mut self, member: Member) {
        let node_id = member.node_id;
        let key = member.key();
        let state = member.state;
        let is_live = member.live();
        self.changed.push(member.clone());
        self.members.insert(node_id, member);
        self.version += 1;
        if is_live {
            if self.live.insert(node_id) {
                self.live_dirty = true;
            }
        } else if self.live.shift_remove(&node_id) {
            self.live_dirty = true;
        }
        self.enqueue(node_id);
        if state == MemberState::Suspect {
            self.suspected.insert(node_id, key);
            self.timers
                .push(Action::set_timer(TimerKey::with(T_SUSPECT, node_id.0 as u64), self.suspicion_timeout));
        } else if self.suspected.remove(&node_id).is_some() {
            self.timers.push(Action::cancel_timer(TimerKey::with(T_SUSPECT, node_id.0 as u64)));
        }
        if is_live || node_id == self.me {
            if self.forget.remove(&node_id).is_some() {
                self.timers.push(Action::cancel_timer(TimerKey::with(T_FORGET, node_id.0 as u64)));
            }
        } else {
            self.forget.insert(node_id, key);
            // The cluster may have grown since dead_ttl was checked.
            let mut ttl = self.rumor_lifetime();
            if state == MemberState::Dead {
                ttl = ttl.max(self.dead_ttl);
            }
            self.timers.push(Action::set_timer(TimerKey::with(T_FORGET, node_id.0 as u64), ttl));
        }
    }

    /// Drop a dead or departed record that has outlived its rumors. Live
    /// membership is unchanged, so the scheduler is not told.
    fn forget_record(&mut self, node_id: NodeId) {
        let Some(key) = self.forget.remove(&node_id) else { return };
        match self.members.get(&node_id) {
            Some(m) if m.key() == key => {}
            _ => return,
        }
        self.members.shift_remove(&node_id);
        self.broadcasts.remove(&node_id);
        self.version += 1;
    }

    // ---- probing ---------------------------------------------------------

    fn on_tick(&mut self, out: &mut Vec<Action>) {
        out.push(Action::set_timer(TimerKey::local(T_TICK), self.period));
        self.tick += 1;
        // The previous period's probe failed: suspect its target.
        if let Some(probe) = self.probe.take() {
            if !probe.acked {
                if let Some(m) = self.members.get(&probe.target) {
                    if m.state == MemberState::Alive {
                        let mut new = m.clone();
                        new.state = MemberState::Suspect;
                        self.set(new);
                    }
                }
            }
        }
        let tick = self.tick;
        self.relays.retain(|_, r| r.tick + 1 >= tick);

        if let Some(target) = self.next_target() {
            let seq = self.new_seq();
            self.probe = Some(Probe { target, seq, acked: false });
            self.send_ping(target, seq, out);
            out.push(Action::set_timer(
                TimerKey::with2(T_PING_TIMEOUT, seq.node.0 as u64, seq.n),
                self.ping_timeout,
            ));
        }
        if self.tick % self.dead_probe_every == 0 {
            let mut dead: Vec<NodeId> =
                self.members.iter().filter(|(_, m)| m.state == MemberState::Dead).map(|(n, _)| *n).collect();
            if !dead.is_empty() {
                sort_by_name(&mut dead);
                // Its ack needs no tracking: if the node is alive, the
                // refutation it piggybacks brings it back.
                let node = *self.rng.choice(&dead);
                let seq = self.new_seq();
                self.send_ping(node, seq, out);
            }
        }
        self.maintain_contacts(out);
    }

    /// The next live member in a round-robin over a shuffled list.
    fn next_target(&mut self) -> Option<NodeId> {
        for _ in 0..2 {
            while self.next < self.order.len() {
                let node = self.order[self.next];
                self.next += 1;
                if node != self.me && self.members.get(&node).map_or(false, |m| m.live()) {
                    return Some(node);
                }
            }
            self.order.clear();
            self.order.extend(self.live.iter().copied().filter(|n| *n != self.me));
            sort_by_name(&mut self.order);
            self.rng.shuffle(&mut self.order);
            self.next = 0;
            if self.order.is_empty() {
                return None;
            }
        }
        None
    }

    fn ping_timed_out(&mut self, seq: RequestId, out: &mut Vec<Action>) {
        let target = match &self.probe {
            Some(p) if p.seq == seq && !p.acked => p.target,
            _ => return,
        };
        let mut helpers: Vec<NodeId> =
            self.live.iter().copied().filter(|n| *n != self.me && *n != target).collect();
        sort_by_name(&mut helpers);
        let k = self.indirect_probes.min(helpers.len());
        for helper in self.rng.sample(&helpers, k) {
            let updates = self.piggyback(helper);
            out.push(Action::send(helper, PingReq { seq, target, updates }));
        }
    }

    fn acked(&mut self, seq: RequestId, target: NodeId, out: &mut Vec<Action>) {
        if let Some(relay) = self.relays.remove(&seq) {
            if relay.target != target {
                return;
            }
            let updates = self.piggyback(relay.requester);
            out.push(Action::send(relay.requester, Ack { seq: relay.seq, target, updates }));
            return;
        }
        if let Some(p) = &mut self.probe {
            if p.seq == seq && p.target == target {
                p.acked = true;
                out.push(Action::cancel_timer(TimerKey::with2(T_PING_TIMEOUT, seq.node.0 as u64, seq.n)));
            }
        }
        // else: late, or from a dead member (its refutation is in the updates)
    }

    fn suspicion_expired(&mut self, node_id: NodeId) {
        let Some(key) = self.suspected.remove(&node_id) else { return };
        let Some(member) = self.members.get(&node_id) else { return };
        if member.key() != key {
            return;
        }
        let mut new = member.clone();
        new.state = MemberState::Dead;
        self.set(new);
    }

    // ---- contacts in other cells ----------------------------------------

    /// Once a tick: count unanswered probes as misses, probe the next contact
    /// every `link_probe_every` ticks, and ask for more contacts in any
    /// linked cell that is short of them.
    fn maintain_contacts(&mut self, out: &mut Vec<Action>) {
        let tick = self.tick;
        let Some(table) = self.contacts.as_mut() else { return };
        self.link_probes.retain(|_, (node, sent)| {
            if *sent < tick {
                table.missed(*node);
                false
            } else {
                true
            }
        });
        if tick % self.link_probe_every == 0 {
            if let Some(node) = table.probe_next() {
                self.probe_link(node, out);
            }
        }
        let table = self.contacts.as_ref().unwrap();
        let mut due = std::mem::take(&mut self.due_scratch);
        due.clear();
        table.due_into(tick, &mut due);
        for &cell in &due {
            self.ask_for_contacts(cell, out);
        }
        self.due_scratch = due;
    }

    fn probe_link(&mut self, node: NodeId, out: &mut Vec<Action>) {
        let seq = self.new_seq();
        self.link_probes.insert(seq, (node, self.tick));
        out.push(Action::send(node, Ping { seq, updates: Vec::new() }));
    }

    /// Ask someone for nodes in `cell`: a contact there, an entry point, or a
    /// cell-mate (who holds contacts for the same cells), a different one
    /// each time we ask.
    fn ask_for_contacts(&mut self, cell: u32, out: &mut Vec<Action>) {
        let table = self.contacts.as_mut().expect("contacts");
        let attempt = table.asked(cell, self.tick);
        let mut mates: Vec<NodeId> = self.live.iter().copied().filter(|n| *n != self.me).collect();
        sort_by_name(&mut mates);
        let mut sources: Vec<NodeId> = table.known(cell).map(|m| m.node_id).collect();
        sources.extend(self.entry_points.iter().copied());
        if !mates.is_empty() {
            sources.push(*self.rng.choice(&mates));
        }
        let mut unique: Vec<NodeId> = Vec::with_capacity(sources.len());
        for s in sources {
            if !unique.contains(&s) {
                unique.push(s);
            }
        }
        if unique.is_empty() {
            return;
        }
        let to = unique[((attempt - 1) % unique.len() as u64) as usize];
        let dead = self.contacts.as_mut().unwrap().take_dead(cell);
        out.push(Action::send(to, ContactRequest { cell, dead }));
    }

    /// Name a few live nodes of `cell`: our own cell's members, or for
    /// another cell, the directory and our live contacts there.
    fn serve_contacts(&mut self, sender: NodeId, cell: u32, dead: &[NodeId], out: &mut Vec<Action>) {
        let Some(cell_of) = self.cell_of.clone() else { return };
        if let Some(bucket) = self.directory.get_mut(&cell) {
            for n in dead {
                bucket.shift_remove(n);
            }
        }
        let mut pool: OrdMap<NodeId, Member> = ord_map();
        if cell == cell_of(self.me) {
            for (n, m) in &self.members {
                if m.live() {
                    pool.insert(*n, m.clone());
                }
            }
        } else {
            if let Some(bucket) = self.directory.get(&cell) {
                for (n, m) in bucket {
                    pool.insert(*n, m.clone());
                }
            }
            if let Some(table) = &self.contacts {
                for m in table.known(cell) {
                    pool.insert(m.node_id, m.clone());
                }
            }
        }
        pool.shift_remove(&sender);
        let mut names: Vec<NodeId> = pool.keys().copied().collect();
        sort_by_name(&mut names);
        let k = self.redirect_size.min(names.len());
        let chosen = self.rng.sample(&names, k);
        let members = chosen.iter().map(|n| pool[n].clone()).collect();
        out.push(Action::send(sender, ContactReply { cell, members }));
    }

    fn adopt_contacts(&mut self, cell: u32, members: &[Member], out: &mut Vec<Action>) {
        let Some(table) = self.contacts.as_mut() else { return };
        for n in table.adopt(cell, members) {
            self.probe_link(n, out);
        }
    }

    // ---- joining and leaving --------------------------------------------

    fn join(&mut self, out: &mut Vec<Action>) {
        let me = self.my_record().clone();
        for node in &self.introducers {
            out.push(Action::send(*node, Join { member: me.clone() }));
        }
        out.push(Action::set_timer(TimerKey::local(T_JOIN), self.join_retry));
    }

    /// Note a member of another cell in the directory, newest last, keeping
    /// at most `directory_size` per cell.
    fn remember(&mut self, cell: u32, member: Member) {
        let bucket = self.directory.entry(cell).or_insert_with(ord_map);
        bucket.shift_remove(&member.node_id);
        bucket.insert(member.node_id, member);
        while bucket.len() > self.directory_size {
            bucket.shift_remove_index(0);
        }
    }

    /// A node from another cell asks to join. Remember it, and point it at a
    /// few nodes of its own cell: from the directory, or this node's links
    /// into that cell. A different few each time, so a joiner whose first
    /// picks are down finds a live one on a retry.
    fn redirect(&mut self, sender: NodeId, member: &Member, out: &mut Vec<Action>) {
        let Some(cell_of) = self.cell_of.clone() else { return };
        let cell = cell_of(member.node_id);
        let mut known: OrdMap<NodeId, Member> = ord_map();
        if let Some(bucket) = self.directory.get(&cell) {
            for (n, m) in bucket {
                if *n != member.node_id {
                    known.insert(*n, m.clone());
                }
            }
        }
        for n in &self.fixed_links {
            if cell_of(*n) == cell && *n != member.node_id {
                known.entry(*n).or_insert_with(|| Member::new(*n, 0));
            }
        }
        self.remember(cell, member.clone());
        let mut names: Vec<NodeId> = known.keys().copied().collect();
        sort_by_name(&mut names);
        let k = self.redirect_size.min(names.len());
        let chosen = self.rng.sample(&names, k);
        let members = chosen.iter().map(|n| known[n].clone()).collect();
        out.push(Action::send(sender, JoinRedirect { cell, members }));
    }

    /// An introducer outside our cell named nodes of ours to join through.
    /// None named: we are probably the first node in our cell. A redirect is
    /// acted on even once joined, so two nodes that each found the cell empty
    /// can still meet.
    fn redirected(&mut self, cell: u32, members: &[Member], out: &mut Vec<Action>) {
        let me = self.my_record().clone();
        match &self.cell_of {
            Some(c) if c(self.me) == cell => {}
            _ => return,
        }
        let fresh: Vec<Member> =
            members.iter().filter(|m| !self.members.contains_key(&m.node_id)).cloned().collect();
        self.merge(&fresh);
        for m in &fresh {
            out.push(Action::send(m.node_id, Join { member: me.clone() }));
        }
        if members.is_empty() && !self.joined {
            self.joined = true;
            out.push(Action::cancel_timer(TimerKey::local(T_JOIN)));
        }
    }

    fn leave(&mut self, out: &mut Vec<Action>) {
        let me = self.my_record();
        if me.state == MemberState::Left {
            return;
        }
        let mut new = me.clone();
        new.state = MemberState::Left;
        self.set(new);
        let mut peers: Vec<NodeId> = self.live.iter().copied().filter(|n| *n != self.me).collect();
        sort_by_name(&mut peers);
        let k = self.indirect_probes.max(1).min(peers.len());
        for peer in self.rng.sample(&peers, k) {
            let seq = self.new_seq();
            self.send_ping(peer, seq, out);
        }
    }

    // ---- dispatch --------------------------------------------------------

    fn dispatch(&mut self, event: &Event, out: &mut Vec<Action>) {
        match event {
            Event::Boot => {
                self.enqueue(self.me);
                out.push(Action::set_timer(TimerKey::local(T_TICK), self.period));
                if !self.joined {
                    self.join(out);
                }
            }
            Event::Leave => self.leave(out),
            Event::TimerFired(key) => match key.kind {
                T_TICK => self.on_tick(out),
                T_PING_TIMEOUT => {
                    // Seq tags carry this node's id; `key.a` is the node index.
                    self.ping_timed_out(Tag::new(NodeId(key.a as u32), key.b), out)
                }
                T_SUSPECT => self.suspicion_expired(NodeId(key.a as u32)),
                T_JOIN => {
                    if !self.joined {
                        self.join(out);
                    }
                }
                T_FORGET => self.forget_record(NodeId(key.a as u32)),
                _ => {}
            },
            Event::Received { sender, msg } => self.on_message(*sender, msg, out),
            _ => {}
        }
    }

    fn on_message(&mut self, sender: NodeId, msg: &Message, out: &mut Vec<Action>) {
        match msg {
            Message::Ping(Ping { seq, updates }) => {
                self.merge(updates);
                if !self.in_scope(sender) {
                    // A contact in another cell probing us: nothing we
                    // piggyback would mean anything to it, and sending it
                    // would use up the retransmissions our own cell needs.
                    out.push(Action::send(sender, Ack { seq: *seq, target: self.me, updates: Vec::new() }));
                } else {
                    let updates = self.piggyback(sender);
                    out.push(Action::send(sender, Ack { seq: *seq, target: self.me, updates }));
                }
            }
            Message::PingReq(PingReq { seq, target, updates }) => {
                self.merge(updates);
                let relay_seq = self.new_seq();
                self.relays.insert(relay_seq, Relay { requester: sender, seq: *seq, target: *target, tick: self.tick });
                self.send_ping(*target, relay_seq, out);
            }
            Message::Ack(Ack { seq, target, updates }) => {
                if let Some((contact, _)) = self.link_probes.shift_remove(seq) {
                    if let Some(table) = self.contacts.as_mut() {
                        if contact == *target {
                            table.acked(*target);
                        }
                        return;
                    }
                }
                self.merge(updates);
                self.acked(*seq, *target, out);
            }
            Message::ContactRequest(ContactRequest { cell, dead }) => self.serve_contacts(sender, *cell, dead, out),
            Message::ContactReply(ContactReply { cell, members }) => self.adopt_contacts(*cell, members, out),
            Message::Join(Join { member }) => {
                if !self.in_scope(member.node_id) {
                    self.redirect(sender, member, out);
                    return;
                }
                self.merge(std::slice::from_ref(member));
                let members = self.members.values().cloned().collect();
                out.push(Action::send(sender, JoinReply { members }));
            }
            Message::JoinRedirect(JoinRedirect { cell, members }) => self.redirected(*cell, members, out),
            Message::JoinReply(JoinReply { members }) => {
                self.merge(members);
                if !self.joined {
                    self.joined = true;
                    out.push(Action::cancel_timer(TimerKey::local(T_JOIN)));
                }
            }
            _ => {}
        }
    }
}

impl Component for SwimMembership {
    fn accepts(&self) -> &'static [EventKind] {
        &[
            EventKind::Msg(MsgKind::Ping),
            EventKind::Msg(MsgKind::PingReq),
            EventKind::Msg(MsgKind::Ack),
            EventKind::Msg(MsgKind::Join),
            EventKind::Msg(MsgKind::JoinReply),
            EventKind::Msg(MsgKind::JoinRedirect),
            EventKind::Msg(MsgKind::ContactRequest),
            EventKind::Msg(MsgKind::ContactReply),
        ]
    }

    fn handle(&mut self, event: &Event, _now: f64, _ctx: &Ctx<'_>, out: &mut Vec<Action>) {
        self.dispatch(event, out);
        out.append(&mut self.timers);
        if !self.changed.is_empty() {
            let changes = std::mem::take(&mut self.changed);
            out.push(Action::send(self.me, MembershipChanged { changes }));
        }
        if self.live_dirty {
            self.recompute_neighbors();
        }
    }
}

impl SwimMembership {
    /// Nodes of other cells held in the join directory.
    pub fn directory_count(&self) -> usize {
        self.directory.values().map(|b| b.len()).sum()
    }
}

impl MembershipRole for SwimMembership {
    fn directory_len(&self) -> usize {
        self.directory_count()
    }
    fn view_len(&self) -> usize {
        self.members.len()
    }
    fn member(&self, id: NodeId) -> Option<&Member> {
        self.members.get(&id)
    }
    fn view_version(&self) -> u64 {
        self.version
    }
    fn live(&self) -> &NodeSet {
        &self.live
    }
    fn neighbors(&self) -> &NodeSet {
        &self.neighbors
    }
    fn links(&self) -> &NodeSet {
        match &self.contacts {
            Some(t) => t.links(),
            None => &self.fixed_links,
        }
    }
    fn members(&self) -> Vec<&Member> {
        self.members.values().collect()
    }
    fn link_address(&self, id: NodeId) -> Option<&str> {
        SwimMembership::link_address(self, id)
    }
    fn address_hints(&self) -> Vec<NodeId> {
        self.introducers.iter().chain(self.entry_points.iter()).copied().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interfaces::DisseminationRole;
    use crate::types::ids::NodeId;
    use crate::node::Node;
    use crate::scenarios::{MessageLoss, Partition};
    use crate::runtime::sim::Simulator;
    use crate::testkit::info;
    use crate::types::NodeSpec;
    use crate::util::{hash_str, FxSet};
    use MemberState::{Alive, Dead, Left, Suspect};

    // ---- test doubles ----

    /// Radius-1 ring over the live nodes, ordered by name.
    struct Ring1;
    impl TopologyPolicy for Ring1 {
        fn name(&self) -> &'static str {
            "ring1"
        }
        fn neighbors(&self, node: NodeId, live: &NodeSet) -> NodeSet {
            let mut all: Vec<NodeId> = live.iter().copied().collect();
            sort_by_name(&mut all);
            let mut out = ord_set();
            if let Some(i) = all.iter().position(|n| *n == node) {
                let n = all.len();
                for j in [(i + n - 1) % n, (i + 1) % n] {
                    if all[j] != node {
                        out.insert(all[j]);
                    }
                }
            }
            out
        }
    }

    /// Everyone live but the node itself.
    struct Mesh;
    impl TopologyPolicy for Mesh {
        fn name(&self) -> &'static str {
            "mesh"
        }
        fn neighbors(&self, node: NodeId, live: &NodeSet) -> NodeSet {
            live.iter().copied().filter(|n| *n != node).collect()
        }
    }

    struct Dis;
    impl Component for Dis {
        fn accepts(&self) -> &'static [EventKind] {
            &[]
        }
        fn handle(&mut self, _: &Event, _: f64, _: &Ctx<'_>, _: &mut Vec<Action>) {}
    }
    impl DisseminationRole for Dis {}

    fn id(s: &str) -> NodeId {
        NodeId::new(s)
    }
    fn ids(v: &[&str]) -> Vec<NodeId> {
        v.iter().map(|s| id(s)).collect()
    }
    fn set(v: &[&str]) -> NodeSet {
        v.iter().map(|s| id(s)).collect()
    }
    fn tag(node: &str, n: u64) -> Tag {
        Tag::new(id(node), n)
    }
    fn mem(node: &str, boot: u64, refute: u64, state: MemberState) -> Member {
        Member { node_id: id(node), boot, refute, state, address: None }
    }
    fn m0(node: &str, boot: u64) -> Member {
        Member::new(id(node), boot)
    }

    fn node_info(node: &str, incarnation: u64) -> NodeInfo {
        let mut i = info(NodeSpec::new(id(node), vec![]));
        i.incarnation = incarnation;
        i
    }

    fn swim_with(node: &str, cfg: SwimConfig) -> SwimMembership {
        SwimMembership::new(&node_info(node, 1), Box::new(Ring1), cfg).unwrap()
    }
    fn swim(node: &str) -> SwimMembership {
        swim_with(node, SwimConfig::default())
    }
    fn seeded(node: &str, seeds: &[&str]) -> SwimMembership {
        swim_with(node, SwimConfig { seeds: ids(seeds), ..Default::default() })
    }

    fn drive(m: &mut SwimMembership, event: Event) -> Vec<Action> {
        let spec = NodeSpec::new(m.me, vec![]);
        let ctx = Ctx { spec: &spec, incarnation: 1, seed: 0, address: None, membership: None, worker: None };
        let mut out = Vec::new();
        m.handle(&event, 0.0, &ctx, &mut out);
        out
    }
    fn recv(m: &mut SwimMembership, from: &str, msg: impl Into<Message>) -> Vec<Action> {
        drive(m, Event::Received { sender: id(from), msg: msg.into() })
    }
    fn fire(m: &mut SwimMembership, key: TimerKey) -> Vec<Action> {
        drive(m, Event::TimerFired(key))
    }
    fn tick(m: &mut SwimMembership) -> Vec<Action> {
        fire(m, TimerKey::local(T_TICK))
    }
    fn boot(m: &mut SwimMembership) -> Vec<Action> {
        drive(m, Event::Boot)
    }

    fn sent(actions: &[Action]) -> Vec<(NodeId, &Message)> {
        actions
            .iter()
            .filter_map(|a| match a {
                Action::Send { to, msg } => Some((*to, msg)),
                _ => None,
            })
            .collect()
    }
    fn pings(actions: &[Action]) -> Vec<(NodeId, &Ping)> {
        sent(actions)
            .into_iter()
            .filter_map(|(to, m)| if let Message::Ping(p) = m { Some((to, p)) } else { None })
            .collect()
    }
    fn pingreqs(actions: &[Action]) -> Vec<(NodeId, &PingReq)> {
        sent(actions)
            .into_iter()
            .filter_map(|(to, m)| if let Message::PingReq(p) = m { Some((to, p)) } else { None })
            .collect()
    }
    fn acks(actions: &[Action]) -> Vec<(NodeId, &Ack)> {
        sent(actions)
            .into_iter()
            .filter_map(|(to, m)| if let Message::Ack(p) = m { Some((to, p)) } else { None })
            .collect()
    }
    fn joins(actions: &[Action]) -> Vec<NodeId> {
        sent(actions)
            .into_iter()
            .filter_map(|(to, m)| if let Message::Join(_) = m { Some(to) } else { None })
            .collect()
    }
    fn join_reply(actions: &[Action]) -> &JoinReply {
        sent(actions)
            .into_iter()
            .find_map(|(_, m)| if let Message::JoinReply(r) = m { Some(r) } else { None })
            .expect("a JoinReply")
    }
    fn redirect_of(actions: &[Action]) -> &JoinRedirect {
        sent(actions)
            .into_iter()
            .find_map(|(_, m)| if let Message::JoinRedirect(r) = m { Some(r) } else { None })
            .expect("a JoinRedirect")
    }
    fn requests(actions: &[Action]) -> Vec<(NodeId, &ContactRequest)> {
        sent(actions)
            .into_iter()
            .filter_map(|(to, m)| if let Message::ContactRequest(p) = m { Some((to, p)) } else { None })
            .collect()
    }
    fn contact_reply(actions: &[Action]) -> &ContactReply {
        sent(actions)
            .into_iter()
            .find_map(|(_, m)| if let Message::ContactReply(r) = m { Some(r) } else { None })
            .expect("a ContactReply")
    }
    fn changes(actions: &[Action]) -> Vec<Member> {
        sent(actions)
            .into_iter()
            .filter_map(|(_, m)| if let Message::MembershipChanged(c) = m { Some(c.changes.clone()) } else { None })
            .flatten()
            .collect()
    }
    fn has_timer(actions: &[Action], key: TimerKey, delay: f64) -> bool {
        actions.iter().any(|a| matches!(a, Action::SetTimer { key: k, delay: d } if *k == key && (*d - delay).abs() < 1e-9))
    }
    fn has_cancel(actions: &[Action], key: TimerKey) -> bool {
        actions.iter().any(|a| matches!(a, Action::CancelTimer { key: k } if *k == key))
    }
    fn names(v: &[Member]) -> FxSet<NodeId> {
        v.iter().map(|m| m.node_id).collect()
    }
    fn rec(m: &SwimMembership, n: &str) -> Member {
        m.member(id(n)).unwrap().clone()
    }
    fn suspect_key(n: &str) -> TimerKey {
        TimerKey::with(T_SUSPECT, id(n).0 as u64)
    }
    fn forget_key(n: &str) -> TimerKey {
        TimerKey::with(T_FORGET, id(n).0 as u64)
    }
    fn ping_timeout_key(seq: Tag) -> TimerKey {
        TimerKey::with2(T_PING_TIMEOUT, seq.node.0 as u64, seq.n)
    }

    // ---- one component (tests/test_swim.py) ----

    #[test]
    fn boot_with_introducers_joins_until_answered() {
        let mut m = swim_with("a", SwimConfig { introducers: ids(&["b", "a"]), ..Default::default() });
        let actions = boot(&mut m);
        assert_eq!(joins(&actions), ids(&["b"]));
        assert!(has_timer(&actions, TimerKey::local(T_JOIN), 1.0));
        assert_eq!(joins(&fire(&mut m, TimerKey::local(T_JOIN))).len(), 1);
        let reply = JoinReply { members: vec![m0("b", 1), mem("c", 1, 0, Dead)] };
        let actions = recv(&mut m, "b", reply);
        assert_eq!(*m.live(), set(&["a", "b"]));
        assert_eq!(names(&changes(&actions)), [id("b"), id("c")].into_iter().collect());
        assert!(fire(&mut m, TimerKey::local(T_JOIN)).is_empty());
    }

    #[test]
    fn introducer_answers_with_everything_it_knows() {
        let mut m = seeded("a", &["b"]);
        boot(&mut m);
        let mut z = m0("z", 1);
        z.address = Some("http://z".into());
        let actions = recv(&mut m, "z", Join { member: z });
        let reply = join_reply(&actions);
        assert_eq!(names(&reply.members), [id("a"), id("b"), id("z")].into_iter().collect());
        assert_eq!(m.member(id("z")).unwrap().address.as_deref(), Some("http://z"));
        assert!(m.live().contains(&id("z")));
    }

    #[test]
    fn ping_is_acked_with_piggybacked_updates() {
        let mut m = seeded("a", &["b"]);
        boot(&mut m);
        let actions = recv(&mut m, "b", Ping { seq: tag("b", 1), updates: vec![] });
        let a = acks(&actions);
        assert_eq!(a.len(), 1);
        let (to, ack) = a[0];
        assert_eq!((to, ack.seq, ack.target), (id("b"), tag("b", 1), id("a")));
        assert!(ack.updates.iter().any(|u| u.node_id == id("a")));
    }

    #[test]
    fn missed_probe_leads_to_indirect_probes_then_suspicion_then_death() {
        let mut m = swim_with(
            "a",
            SwimConfig { seeds: ids(&["b", "c", "d"]), indirect_probes: 2, suspicion_timeout: 1.5, ..Default::default() },
        );
        boot(&mut m);
        let actions = tick(&mut m);
        let p = pings(&actions);
        assert_eq!(p.len(), 1);
        let (target, seq) = (p[0].0, p[0].1.seq);
        let helpers = fire(&mut m, ping_timeout_key(seq));
        let h = pingreqs(&helpers);
        assert_eq!(h.len(), 2);
        assert!(h.iter().all(|(to, r)| r.target == target && *to != target));
        let actions = tick(&mut m);
        assert_eq!(m.member(target).unwrap().state, Suspect);
        assert!(m.live().contains(&target));
        assert!(has_timer(&actions, TimerKey::with(T_SUSPECT, target.0 as u64), 1.5));
        let actions = fire(&mut m, TimerKey::with(T_SUSPECT, target.0 as u64));
        assert_eq!(m.member(target).unwrap().state, Dead);
        assert!(!m.live().contains(&target) && !m.neighbors().contains(&target));
        assert_eq!(changes(&actions).iter().map(|c| c.state).collect::<Vec<_>>(), vec![Dead]);
    }

    #[test]
    fn an_acked_probe_raises_no_suspicion() {
        let mut m = seeded("a", &["b"]);
        boot(&mut m);
        let actions = tick(&mut m);
        let seq = pings(&actions)[0].1.seq;
        let a = recv(&mut m, "b", Ack { seq, target: id("b"), updates: vec![] });
        assert!(has_cancel(&a, ping_timeout_key(seq)));
        tick(&mut m);
        assert_eq!(m.member(id("b")).unwrap().state, Alive);
    }

    #[test]
    fn relays_ping_requests_and_their_acks() {
        let mut m = seeded("a", &["b", "c"]);
        boot(&mut m);
        let actions = recv(&mut m, "b", PingReq { seq: tag("b", 7), target: id("c"), updates: vec![] });
        let p = pings(&actions);
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].0, id("c"));
        let relay_seq = p[0].1.seq;
        let actions = recv(&mut m, "c", Ack { seq: relay_seq, target: id("c"), updates: vec![] });
        let a = acks(&actions);
        assert_eq!(a.len(), 1);
        assert_eq!((a[0].0, a[0].1.seq, a[0].1.target), (id("b"), tag("b", 7), id("c")));
    }

    #[test]
    fn suspected_node_refutes_and_the_refutation_wins() {
        let mut m = seeded("a", &["b"]);
        boot(&mut m);
        let rumor = mem("a", 1, 0, Suspect);
        let actions = recv(&mut m, "b", Ping { seq: tag("b", 1), updates: vec![rumor.clone()] });
        let me = rec(&m, "a");
        assert!(me.state == Alive && me.refute == 1);
        assert!(acks(&actions)[0].1.updates.contains(&me));
        // Elsewhere, the refutation overrides the suspicion.
        let mut other = seeded("b", &["a"]);
        boot(&mut other);
        recv(&mut other, "c", Ping { seq: tag("c", 1), updates: vec![rumor] });
        assert_eq!(rec(&other, "a").state, Suspect);
        let actions = recv(&mut other, "a", Ping { seq: tag("a", 1), updates: vec![me.clone()] });
        assert_eq!(rec(&other, "a"), me);
        assert!(has_cancel(&actions, suspect_key("a")));
    }

    #[test]
    fn messages_to_a_suspect_carry_its_record_so_it_can_refute() {
        let mut m = seeded("a", &["b"]);
        boot(&mut m);
        recv(&mut m, "c", Ping { seq: tag("c", 1), updates: vec![mem("b", 0, 0, Suspect)] });
        let actions = recv(&mut m, "b", Ping { seq: tag("b", 1), updates: vec![] });
        assert!(acks(&actions)[0].1.updates.contains(&mem("b", 0, 0, Suspect)));
    }

    #[test]
    fn records_from_an_earlier_life_are_ignored() {
        let mut m = SwimMembership::new(
            &node_info("a", 2),
            Box::new(Ring1),
            SwimConfig { seeds: ids(&["b"]), ..Default::default() },
        )
        .unwrap();
        boot(&mut m);
        recv(&mut m, "b", Ping { seq: tag("b", 1), updates: vec![mem("a", 1, 5, Dead)] });
        assert_eq!(rec(&m, "a"), m0("a", 2));
        // A restart (higher boot) overrides a death.
        recv(&mut m, "b", Ping { seq: tag("b", 2), updates: vec![mem("c", 1, 0, Dead)] });
        recv(&mut m, "b", Ping { seq: tag("b", 3), updates: vec![m0("c", 2)] });
        assert_eq!(rec(&m, "c"), m0("c", 2));
    }

    #[test]
    fn leave_marks_itself_left_and_tells_others() {
        let mut m = seeded("a", &["b", "c"]);
        boot(&mut m);
        let actions = drive(&mut m, Event::Leave);
        assert_eq!(rec(&m, "a").state, Left);
        let p = pings(&actions);
        assert!(!p.is_empty());
        assert!(p.iter().all(|(_, p)| p.updates.contains(&mem("a", 1, 0, Left))));
        // Rumors about a departed node do not bring it back.
        recv(&mut m, "b", Ping { seq: tag("b", 1), updates: vec![mem("a", 1, 0, Suspect)] });
        assert_eq!(rec(&m, "a").state, Left);
        // A second Leave does nothing.
        assert!(drive(&mut m, Event::Leave).is_empty());
    }

    #[test]
    fn dead_records_last_dead_ttl_and_departed_ones_only_the_rumor_lifetime() {
        let mut m = swim_with(
            "a",
            SwimConfig { seeds: ids(&["b", "c", "d", "e"]), dead_ttl: 20.0, ..Default::default() },
        );
        boot(&mut m);
        let actions = recv(&mut m, "b", Ping { seq: tag("b", 1), updates: vec![mem("c", 0, 0, Dead)] });
        assert!(has_timer(&actions, forget_key("c"), 20.0));
        let actions = recv(&mut m, "b", Ping { seq: tag("b", 2), updates: vec![mem("d", 0, 0, Left)] });
        let lifetime = m.rumor_lifetime();
        assert!(lifetime < 20.0 && has_timer(&actions, forget_key("d"), lifetime));
        let live = m.live().clone();
        let version = m.view_version();
        for n in ["c", "d"] {
            let actions = fire(&mut m, forget_key(n));
            assert!(changes(&actions).is_empty());
        }
        assert_eq!(m.view_len(), 3);
        assert!(m.member(id("c")).is_none() && m.member(id("d")).is_none());
        assert_eq!(*m.live(), live);
        assert!(m.view_version() > version);
        // Forgotten records are no longer gossiped or probed.
        for _ in 1..20 {
            let a = tick(&mut m);
            for (to, p) in pings(&a) {
                assert!(to == id("b") || to == id("e"));
                assert!(!names(&p.updates).contains(&id("c")) && !names(&p.updates).contains(&id("d")));
            }
            for (to, p) in pingreqs(&a) {
                assert!(to == id("b") || to == id("e"));
                assert!(!names(&p.updates).contains(&id("c")));
            }
        }
    }

    #[test]
    fn a_refuted_death_is_not_forgotten() {
        let mut m = swim_with("a", SwimConfig { seeds: ids(&["b", "c"]), dead_ttl: 20.0, ..Default::default() });
        boot(&mut m);
        recv(&mut m, "b", Ping { seq: tag("b", 1), updates: vec![mem("c", 0, 0, Dead)] });
        let actions = recv(&mut m, "c", Ping { seq: tag("c", 1), updates: vec![mem("c", 0, 1, Alive)] });
        assert!(has_cancel(&actions, forget_key("c")));
        fire(&mut m, forget_key("c")); // a stale timer
        assert_eq!(rec(&m, "c"), mem("c", 0, 1, Alive));
    }

    #[test]
    fn rejects_bad_parameters() {
        let err = |cfg: SwimConfig| SwimMembership::new(&node_info("a", 1), Box::new(Ring1), cfg).err();
        assert!(err(SwimConfig { period: 0.5, ping_timeout: 0.5, ..Default::default() }).is_some());
        assert!(err(SwimConfig { dead_probe_every: 0, ..Default::default() }).is_some());
        let all = ids(&["n0", "n1", "n2", "n3", "n4", "n5"]);
        // A record must outlive the rumors about it: 2 * 3 * ceil(log2(7)) * 0.5 s.
        let e = err(SwimConfig { seeds: all.clone(), dead_ttl: 8.9, ..Default::default() }).unwrap();
        assert!(e.contains("dead_ttl"), "{e}");
        let ok = swim_with("a", SwimConfig { seeds: all, dead_ttl: 9.0, ..Default::default() });
        assert_eq!(ok.rumor_lifetime(), 9.0);
        let e = err(SwimConfig { directory_size: 0, ..Default::default() }).unwrap();
        assert!(e.contains("directory_size and redirect_size"));
    }

    #[test]
    fn retransmit_count_is_ceil_log2() {
        for (n, expect) in [(1u32, 1u32), (2, 2), (3, 2), (4, 3), (7, 3), (8, 4), (15, 4), (16, 5)] {
            let seeds: Vec<NodeId> = (1..n).map(|i| id(&format!("s{i}"))).collect();
            let m = swim_with("a", SwimConfig { seeds, ..Default::default() });
            assert_eq!(m.live().len() as u32, n);
            assert_eq!(m.retransmits(), 3 * expect, "n = {n}");
        }
    }

    #[test]
    fn links_are_fixed_contacts_that_swim_ignores() {
        let mut m = swim_with("a", SwimConfig { seeds: ids(&["b"]), links: ids(&["x", "y"]), ..Default::default() });
        assert_eq!(*m.links(), set(&["x", "y"]));
        boot(&mut m);
        assert_eq!(*m.links(), set(&["x", "y"]));
        assert_eq!(*m.live(), set(&["a", "b"]));
        assert!(swim("a").links().is_empty());
    }

    #[test]
    fn neighbors_follow_the_live_set() {
        let mut m = seeded("b", &["a", "c"]);
        assert_eq!(*m.neighbors(), set(&["a", "c"]));
        recv(&mut m, "a", Ping { seq: tag("a", 1), updates: vec![mem("c", 0, 0, Dead)] });
        assert_eq!(*m.neighbors(), set(&["a"]));
        // A refute-only change leaves the live set, hence neighbors, alone.
        recv(&mut m, "a", Ping { seq: tag("a", 2), updates: vec![mem("a", 0, 3, Alive)] });
        assert_eq!(*m.neighbors(), set(&["a"]));
    }

    // ---- scope and cells, one component (test_cell_membership/joins/contacts) ----

    fn cell_of(n: NodeId) -> u32 {
        match n.name().as_bytes()[0] {
            b'a' => 0,
            b'b' => 1,
            _ => 2,
        }
    }

    fn cell_swim(node: &str, edit: impl FnOnce(&mut SwimConfig, &mut CellsConfig)) -> SwimMembership {
        let mine = cell_of(id(node));
        let mut cfg = SwimConfig { scope: Some(Rc::new(move |n| cell_of(n) == mine)), ..Default::default() };
        let mut cells = CellsConfig::new(Rc::new(cell_of));
        edit(&mut cfg, &mut cells);
        cfg.cells = Some(cells);
        SwimMembership::new(&node_info(node, 1), Box::new(Mesh), cfg).unwrap()
    }

    #[test]
    fn scope_ignores_seeds_and_records_outside_it() {
        let inside: Rc<dyn Fn(NodeId) -> bool> = Rc::new(|n| n == id("a") || n == id("b"));
        let mut m = SwimMembership::new(
            &node_info("a", 1),
            Box::new(Mesh),
            SwimConfig { seeds: ids(&["b", "x"]), scope: Some(inside), ..Default::default() },
        )
        .unwrap();
        assert_eq!(*m.live(), set(&["a", "b"]));
        recv(&mut m, "b", Ping { seq: tag("b", 1), updates: vec![m0("y", 1), m0("c", 1)] });
        assert_eq!(*m.live(), set(&["a", "b"]));
        assert_eq!(m.view_len(), 2);
    }

    #[test]
    fn without_scope_swim_is_unchanged() {
        let m = seeded("a", &["b", "x"]);
        assert_eq!(*m.live(), set(&["a", "b", "x"]));
    }

    fn join_msg(m: &mut SwimMembership, joiner: &str) -> Vec<Action> {
        recv(m, joiner, Join { member: m0(joiner, 1) })
    }

    #[test]
    fn a_join_from_another_cell_is_redirected_to_that_cells_directory_entries() {
        let mut intro = cell_swim("a1", |_, c| c.directory = ids(&["b1", "b2", "c1"]));
        let out = join_msg(&mut intro, "b3");
        let r = redirect_of(&out);
        assert_eq!(r.cell, 1);
        assert_eq!(names(&r.members), [id("b1"), id("b2")].into_iter().collect()); // not c1, not b3
        assert_eq!(*intro.live(), set(&["a1"]));
    }

    #[test]
    fn a_join_from_the_same_cell_is_answered_with_the_member_list() {
        let mut intro = cell_swim("a1", |c, _| c.seeds = ids(&["a2"]));
        let out = join_msg(&mut intro, "a3");
        assert_eq!(names(&join_reply(&out).members), [id("a1"), id("a2"), id("a3")].into_iter().collect());
        assert_eq!(*intro.live(), set(&["a1", "a2", "a3"]));
    }

    #[test]
    fn the_directory_remembers_the_joiner_and_keeps_only_the_newest() {
        let mut intro = cell_swim("a1", |c, _| {
            c.directory_size = 3;
            c.redirect_size = 10;
        });
        for i in 0..6 {
            join_msg(&mut intro, &format!("b{i}"));
        }
        let out = join_msg(&mut intro, "b9");
        assert_eq!(names(&redirect_of(&out).members), [id("b3"), id("b4"), id("b5")].into_iter().collect());
    }

    #[test]
    fn redirects_offer_a_different_few_each_time() {
        let mut intro = cell_swim("a1", |c, cells| {
            cells.directory = (0..8).map(|i| id(&format!("b{i}"))).collect();
            c.redirect_size = 2;
        });
        let mut seen = FxSet::default();
        for _ in 0..30 {
            let out = join_msg(&mut intro, "b9");
            seen.extend(names(&redirect_of(&out).members));
        }
        assert!(seen.len() > 4);
    }

    #[test]
    fn links_into_the_joiners_cell_are_offered_too() {
        let mut intro = cell_swim("a1", |c, _| c.links = ids(&["b7", "c7"]));
        let out = join_msg(&mut intro, "b3");
        assert_eq!(names(&redirect_of(&out).members), [id("b7")].into_iter().collect());
    }

    #[test]
    fn an_introducer_that_knows_nobody_in_the_cell_says_so() {
        let mut intro = cell_swim("a1", |_, _| {});
        let out = join_msg(&mut intro, "b3");
        let r = redirect_of(&out);
        assert!(r.cell == 1 && r.members.is_empty());
    }

    #[test]
    fn without_cells_a_foreign_join_is_just_a_join() {
        let mut flat = SwimMembership::new(&node_info("a1", 1), Box::new(Mesh), SwimConfig::default()).unwrap();
        let out = join_msg(&mut flat, "b3");
        assert_eq!(names(&join_reply(&out).members), [id("a1"), id("b3")].into_iter().collect());
    }

    #[test]
    fn a_joiner_follows_a_redirect_and_a_redirect_with_nobody_makes_it_the_first() {
        let mk = || cell_swim("b3", |c, _| c.introducers = ids(&["a1"]));
        let mut joiner = mk();
        boot(&mut joiner);
        let out = recv(&mut joiner, "a1", JoinRedirect { cell: 1, members: vec![m0("b1", 0), m0("b2", 0)] });
        assert_eq!(joins(&out).into_iter().collect::<FxSet<_>>(), [id("b1"), id("b2")].into_iter().collect());
        assert_eq!(*joiner.live(), set(&["b1", "b2", "b3"])); // so SWIM will probe them
        assert!(!joiner.joined());
        let mut alone = mk();
        boot(&mut alone);
        let out = recv(&mut alone, "a1", JoinRedirect { cell: 1, members: vec![] });
        assert!(alone.joined() && has_cancel(&out, TimerKey::local(T_JOIN)));
    }

    #[test]
    fn a_late_redirect_still_lets_two_first_nodes_meet() {
        let mut node = cell_swim("b3", |c, _| c.introducers = ids(&["a1"]));
        boot(&mut node);
        recv(&mut node, "a1", JoinRedirect { cell: 1, members: vec![] }); // first in the cell
        let out = recv(&mut node, "a2", JoinRedirect { cell: 1, members: vec![m0("b4", 0)] });
        assert_eq!(joins(&out), ids(&["b4"]));
        assert!(recv(&mut node, "a2", JoinRedirect { cell: 1, members: vec![m0("b4", 0)] }).is_empty());
        assert!(recv(&mut node, "a2", JoinRedirect { cell: 2, members: vec![m0("c1", 0)] }).is_empty());
    }

    fn maintained(edit: impl FnOnce(&mut SwimConfig, &mut CellsConfig)) -> SwimMembership {
        cell_swim("a1", |c, cells| {
            cells.linked_cells = vec![1, 2];
            c.links = ids(&["b1", "b2", "c1"]);
            cells.contacts_per_cell = 2;
            cells.entry_points = ids(&["c9"]);
            cells.link_probe_every = 1;
            cells.link_misses = 2;
            cells.contact_retry = 1;
            cells.contact_retry_max = 4;
            edit(c, cells);
        })
    }

    /// Tick `count` times from tick number `start`, answering every contact
    /// probe except those to `silent`.
    fn run_ticks(m: &mut SwimMembership, count: usize, silent: &[&str]) -> Vec<Action> {
        let mut all = Vec::new();
        for _ in 0..count {
            let actions = tick(m);
            let to_ack: Vec<(NodeId, Tag)> = pings(&actions).iter().map(|(to, p)| (*to, p.seq)).collect();
            for (to, seq) in to_ack {
                if !silent.iter().any(|s| id(s) == to) {
                    recv(m, to.name(), Ack { seq, target: to, updates: vec![] });
                }
            }
            all.extend(actions);
        }
        all
    }

    fn ping_targets(actions: &[Action]) -> Vec<NodeId> {
        pings(actions).into_iter().map(|(to, _)| to).collect()
    }

    #[test]
    fn every_tick_probes_the_next_contact_and_answered_probes_keep_it_a_link() {
        let mut m = maintained(|_, _| {});
        let out = run_ticks(&mut m, 6, &[]);
        assert_eq!(ping_targets(&out), ids(&["b1", "b2", "c1", "b1", "b2", "c1"]));
        assert_eq!(*m.links(), set(&["b1", "b2", "c1"]));
    }

    #[test]
    fn probes_are_sent_only_every_link_probe_every_ticks() {
        let mut m = maintained(|_, c| c.link_probe_every = 3);
        let out = run_ticks(&mut m, 6, &[]);
        assert_eq!(pings(&out).len(), 2);
    }

    #[test]
    fn a_contact_that_stops_answering_is_hidden_then_dropped_and_replaced() {
        let mut m = maintained(|_, _| {});
        let mut out = run_ticks(&mut m, 2, &["b1"]);
        assert!(!m.links().contains(&id("b1"))); // missed once: not used for forwarding
        out.extend(run_ticks(&mut m, 6, &["b1"]));
        assert!(!m.links().contains(&id("b1")) && m.link_address(id("b1")).is_none());
        assert!(requests(&out).iter().any(|(_, r)| r.cell == 1 && r.dead == ids(&["b1"])));
        // the reply names a new node; it is probed, and used once it answers
        let mut b3 = m0("b3", 0);
        b3.address = Some("http://b3".into());
        let reply = recv(&mut m, "b2", ContactReply { cell: 1, members: vec![b3] });
        let p = pings(&reply);
        assert_eq!(p.iter().map(|(to, _)| *to).collect::<Vec<_>>(), ids(&["b3"]));
        assert!(!m.links().contains(&id("b3")));
        let seq = p[0].1.seq;
        recv(&mut m, "b3", Ack { seq, target: id("b3"), updates: vec![] });
        assert!(m.links().contains(&id("b3")) && m.link_address(id("b3")) == Some("http://b3"));
    }

    #[test]
    fn a_reply_that_names_nobody_new_changes_nothing() {
        let mut m = maintained(|_, _| {});
        assert!(recv(&mut m, "b2", ContactReply { cell: 1, members: vec![m0("b1", 0)] }).is_empty());
        assert_eq!(*m.links(), set(&["b1", "b2", "c1"]));
        assert!(recv(&mut m, "b2", ContactReply { cell: 0, members: vec![m0("a2", 0)] }).is_empty());
    }

    #[test]
    fn a_short_cell_is_asked_about_from_a_different_source_each_time() {
        let mut m = maintained(|c, _| {
            c.links = ids(&["b1", "b2"]);
            c.seeds = ids(&["a2"]); // nothing in cell 2
        });
        let out = run_ticks(&mut m, 12, &[]);
        let asks: Vec<(NodeId, u32)> = requests(&out).iter().map(|(to, r)| (*to, r.cell)).collect();
        let cell2: Vec<NodeId> = asks.iter().filter(|(_, c)| *c == 2).map(|(t, _)| *t).collect();
        assert_eq!(cell2[..4], ids(&["c9", "a2", "c9", "a2"])[..]); // entry point first, then a cell-mate
        assert!(asks.iter().all(|(_, c)| *c == 2)); // cell 1 is full
    }

    #[test]
    fn a_cell_mate_can_be_asked_when_there_is_no_entry_point_or_contact() {
        let mut m = maintained(|c, cells| {
            c.links = ids(&["b1", "b2"]);
            cells.entry_points = vec![];
            c.seeds = ids(&["a2"]);
        });
        let out = run_ticks(&mut m, 4, &[]);
        let asks: FxSet<NodeId> = requests(&out).iter().map(|(to, _)| *to).collect();
        assert_eq!(asks, [id("a2")].into_iter().collect());
        let mut lonely = maintained(|c, cells| {
            c.links = ids(&["b1", "b2"]);
            cells.entry_points = vec![];
        });
        assert!(!tick(&mut lonely).is_empty()); // no one to ask: no crash
    }

    #[test]
    fn requests_back_off_while_nothing_new_is_found() {
        let mut m = maintained(|c, _| c.links = ids(&["b1", "b2"]));
        let ticks: Vec<usize> = (1..=20).filter(|_| !requests(&run_ticks(&mut m, 1, &[])).is_empty()).collect();
        // (the filter closure's argument is the tick number)
        let gaps: Vec<usize> = ticks.windows(2).map(|w| w[1] - w[0]).collect();
        assert_eq!(gaps[..3], [1, 2, 4]);
        assert_eq!(*gaps.iter().max().unwrap(), 4);
    }

    #[test]
    fn serving_a_request_for_the_own_cell_names_live_members_but_not_the_asker() {
        let mut m = cell_swim("b1", |c, _| c.seeds = ids(&["b2", "b3"]));
        let out = recv(&mut m, "a1", ContactRequest { cell: 1, dead: vec![] });
        let r = contact_reply(&out);
        assert_eq!(r.cell, 1);
        assert_eq!(names(&r.members), [id("b1"), id("b2"), id("b3")].into_iter().collect());
        let out = recv(&mut m, "b2", ContactRequest { cell: 1, dead: vec![] });
        assert!(!names(&contact_reply(&out).members).contains(&id("b2")));
    }

    #[test]
    fn serving_a_request_for_another_cell_uses_the_directory_and_live_contacts() {
        let mut m = cell_swim("a1", |c, cells| {
            cells.directory = ids(&["c5", "c6"]);
            cells.linked_cells = vec![1, 2];
            c.links = ids(&["c1"]);
            cells.contacts_per_cell = 3;
            c.redirect_size = 10;
        });
        let out = recv(&mut m, "b1", ContactRequest { cell: 2, dead: vec![] });
        assert_eq!(names(&contact_reply(&out).members), [id("c5"), id("c6"), id("c1")].into_iter().collect());
    }

    #[test]
    fn a_request_reporting_dead_nodes_makes_the_directory_forget_them() {
        let mut m = cell_swim("a1", |c, cells| {
            cells.directory = ids(&["c5", "c6"]);
            c.redirect_size = 10;
        });
        let out = recv(&mut m, "b1", ContactRequest { cell: 2, dead: ids(&["c5"]) });
        assert_eq!(names(&contact_reply(&out).members), [id("c6")].into_iter().collect());
    }

    #[test]
    fn a_ping_from_another_cell_gets_a_bare_ack_and_costs_no_retransmissions() {
        let mut m = cell_swim("b1", |c, _| c.seeds = ids(&["b2"]));
        boot(&mut m);
        let before = m.broadcasts.clone();
        assert!(!before.is_empty());
        let out = recv(&mut m, "a1", Ping { seq: tag("a1", 1), updates: vec![] });
        assert!(acks(&out)[0].1.updates.is_empty());
        assert_eq!(m.broadcasts, before);
        let own = recv(&mut m, "b2", Ping { seq: tag("b2", 1), updates: vec![] }); // a cell-mate still gets updates
        assert!(!acks(&own)[0].1.updates.is_empty());
    }

    #[test]
    fn without_cells_links_are_fixed_and_there_is_no_maintenance() {
        let mut m = swim_with("a1", SwimConfig { links: ids(&["x"]), ..Default::default() });
        assert_eq!(*m.links(), set(&["x"]));
        assert!(m.contacts.is_none());
        let out = run_ticks(&mut m, 5, &[]);
        assert!(pings(&out).is_empty() && requests(&out).is_empty());
    }

    #[test]
    fn link_probe_settings_are_checked() {
        let bad = |edit: fn(&mut CellsConfig)| {
            let mut cells = CellsConfig::new(Rc::new(cell_of));
            edit(&mut cells);
            SwimMembership::new(
                &node_info("a1", 1),
                Box::new(Mesh),
                SwimConfig { cells: Some(cells), ..Default::default() },
            )
            .err()
            .unwrap()
        };
        assert!(bad(|c| c.link_probe_every = 0).contains("link_probe_every"));
        assert!(bad(|c| c.contacts_per_cell = 0).contains("invalid contact settings"));
    }

    // ---- a cluster in the simulator ----

    type CfgFn = Rc<dyn Fn(NodeId) -> SwimConfig>;

    fn build(node: NodeId, incarnation: u64, cfg: CfgFn, mesh: bool) -> Node {
        let mut i = info(NodeSpec::new(node, vec![]));
        i.incarnation = incarnation;
        let topo: Box<dyn TopologyPolicy> = if mesh { Box::new(Mesh) } else { Box::new(Ring1) };
        let swim = SwimMembership::new(&i, topo, cfg(node)).unwrap();
        let mut n = Node::new(i, Box::new(swim), Box::new(Dis), None, None);
        let cfg2 = cfg.clone();
        n.rebuild = Some(Rc::new(move |inc| build(node, inc, cfg2.clone(), mesh)));
        n
    }

    fn sim_of(all: &[&str], cfg: CfgFn, mesh: bool) -> Simulator {
        let nodes = all.iter().map(|n| build(id(n), 1, cfg.clone(), mesh)).collect();
        Simulator::new(nodes, 0.02, 1, None)
    }

    const IDS: [&str; 6] = ["n0", "n1", "n2", "n3", "n4", "n5"];

    fn ring_cfg(seeds: bool, dead_ttl: f64) -> CfgFn {
        Rc::new(move |_| SwimConfig {
            introducers: ids(&IDS[..2]),
            seeds: if seeds { ids(&IDS) } else { vec![] },
            dead_ttl,
            ..Default::default()
        })
    }

    fn live_of(sim: &Simulator, n: &str) -> NodeSet {
        sim.nodes[&id(n)].membership.live().clone()
    }
    fn state_of(sim: &Simulator, at: &str, n: &str) -> Option<MemberState> {
        sim.nodes[&id(at)].membership.member(id(n)).map(|m| m.state)
    }

    #[test]
    fn nodes_find_each_other_through_introducers() {
        let mut sim = sim_of(&IDS, ring_cfg(false, 300.0), false);
        sim.run(Some(3.0), false);
        for n in IDS {
            assert_eq!(live_of(&sim, n), set(&IDS), "{n}");
            let expect = Ring1.neighbors(id(n), &set(&IDS));
            assert_eq!(*sim.nodes[&id(n)].membership.neighbors(), expect);
        }
    }

    #[test]
    fn a_crashed_node_is_declared_dead_everywhere_and_a_restart_brings_it_back() {
        let mut sim = sim_of(&IDS, ring_cfg(true, 300.0), false);
        sim.crash(id("n3"), 1.0, Some(12.0));
        sim.run(Some(9.0), false);
        for n in IDS.iter().filter(|n| **n != "n3") {
            assert_eq!(state_of(&sim, n, "n3"), Some(Dead), "{n}");
            let m = &sim.nodes[&id(n)].membership;
            assert!(!m.live().contains(&id("n3")) && !m.neighbors().contains(&id("n3")));
        }
        sim.run(Some(16.0), false);
        for n in IDS {
            assert_eq!(state_of(&sim, n, "n3"), Some(Alive), "{n}");
            assert_eq!(sim.nodes[&id(n)].membership.member(id("n3")).unwrap().boot, 2);
        }
    }

    #[test]
    fn a_healed_partition_merges_again() {
        let mut sim = sim_of(&IDS, ring_cfg(true, 300.0), false);
        sim.partitions.push(Partition {
            nodes: [id("n0"), id("n1")].into_iter().collect(),
            at: 1.0,
            heal_at: Some(10.0),
        });
        sim.run(Some(9.0), false);
        assert_eq!(state_of(&sim, "n2", "n0"), Some(Dead));
        assert_eq!(state_of(&sim, "n0", "n2"), Some(Dead));
        sim.run(Some(30.0), false);
        for n in IDS {
            assert_eq!(live_of(&sim, n), set(&IDS), "{n}");
        }
    }

    #[test]
    fn lost_messages_cause_no_false_deaths() {
        let mut sim = Simulator::new(
            IDS.iter().map(|n| build(id(n), 1, ring_cfg(true, 300.0), false)).collect(),
            0.02,
            1,
            None,
        );
        sim.losses.push(MessageLoss {
            start: 0.0,
            end: None,
            probability: 0.05,
            kinds: None,
            senders: None,
            receivers: None,
        });
        sim.run(Some(60.0), false);
        for n in IDS {
            assert_eq!(live_of(&sim, n), set(&IDS), "{n}");
        }
    }

    #[test]
    fn a_node_added_later_joins_and_a_leaving_node_is_marked_left() {
        let cfg = ring_cfg(true, 300.0);
        let mut sim = sim_of(&IDS, cfg.clone(), false);
        let late_cfg: CfgFn = Rc::new(|_| SwimConfig { introducers: ids(&IDS[..2]), ..Default::default() });
        sim.add_node(build(id("late"), 1, late_cfg, false), 2.0);
        sim.leave(id("n4"), 4.0, 2.0);
        sim.run(Some(10.0), false);
        let mut expect = set(&IDS);
        expect.shift_remove(&id("n4"));
        expect.insert(id("late"));
        for n in IDS.iter().chain(["late"].iter()).filter(|n| **n != "n4") {
            assert_eq!(live_of(&sim, n), expect, "{n}");
            assert_eq!(state_of(&sim, n, "n4"), Some(Left), "{n}");
        }
    }

    #[test]
    fn a_forgotten_node_that_restarts_joins_again() {
        let mut sim = sim_of(&IDS, ring_cfg(true, 10.0), false);
        sim.crash(id("n3"), 1.0, Some(30.0));
        sim.run(Some(25.0), false);
        for n in IDS.iter().filter(|n| **n != "n3") {
            assert_eq!(state_of(&sim, n, "n3"), None, "{n}");
        }
        sim.run(Some(36.0), false);
        for n in IDS {
            assert_eq!(state_of(&sim, n, "n3"), Some(Alive), "{n}");
            assert_eq!(live_of(&sim, n), set(&IDS), "{n}");
        }
    }

    #[test]
    fn a_partition_longer_than_dead_ttl_leaves_two_clusters() {
        // The documented hazard: both sides forget each other before the
        // network heals, so nothing brings them back together.
        let mut sim = sim_of(&IDS, ring_cfg(true, 10.0), false);
        sim.partitions.push(Partition {
            nodes: [id("n0"), id("n1")].into_iter().collect(),
            at: 1.0,
            heal_at: Some(30.0),
        });
        sim.run(Some(60.0), false);
        for n in IDS {
            let side = if n == "n0" || n == "n1" { set(&["n0", "n1"]) } else { set(&["n2", "n3", "n4", "n5"]) };
            assert_eq!(live_of(&sim, n), side, "{n}");
            assert_eq!(sim.nodes[&id(n)].membership.view_len(), side.len(), "{n}");
        }
    }

    // ---- cells in the simulator (test_cell_joins / test_cell_contacts) ----

    fn hcell(cells: u32) -> Rc<dyn Fn(NodeId) -> u32> {
        Rc::new(move |n| (hash_str(n.name()) % cells as u64) as u32)
    }

    /// Cells as in `clusters::swim`: scope = own cell, contacts into every
    /// other cell (all linked here), introducers `n0`, `n1` as entry points.
    fn cells_cfg(initial: &[String], cells: u32, contacts: usize, intro: &[&str]) -> CfgFn {
        let initial: Vec<NodeId> = initial.iter().map(|s| id(s)).collect();
        let intro = ids(intro);
        let cell = hcell(cells);
        Rc::new(move |node| {
            let mine = cell(node);
            let c2 = cell.clone();
            let mut cc = CellsConfig::new(cell.clone());
            cc.linked_cells = (0..cells).filter(|c| *c != mine).collect();
            cc.contacts_per_cell = contacts;
            cc.contact_retry = 1;
            cc.contact_retry_max = 8;
            cc.entry_points = intro.clone();
            let mut per_cell: FxMap<u32, usize> = FxMap::default();
            let mut links = Vec::new();
            for n in &initial {
                let c = cell(*n);
                if c != mine && *per_cell.entry(c).or_insert(0) < contacts {
                    *per_cell.get_mut(&c).unwrap() += 1;
                    links.push(*n);
                }
            }
            cc.directory = initial.iter().copied().filter(|n| cell(*n) != mine).collect();
            let is_initial = initial.contains(&node);
            SwimConfig {
                introducers: if is_initial {
                    vec![]
                } else {
                    intro.clone()
                },
                seeds: initial.iter().copied().filter(|n| c2(*n) == mine).collect(),
                scope: Some(Rc::new(move |n| c2(n) == mine)),
                links,
                cells: Some(cc),
                ..Default::default()
            }
        })
    }

    fn cell_ids(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("n{i}")).collect()
    }

    #[test]
    fn the_first_joiner_in_an_empty_cell_forms_it_and_a_later_one_finds_it() {
        let cells = 8;
        let initial = cell_ids(6);
        let cell = hcell(cells);
        let taken: FxSet<u32> = initial.iter().map(|n| cell(id(n))).collect();
        let mut by_cell: FxMap<u32, Vec<String>> = FxMap::default();
        for i in 0..400 {
            let name = format!("j{i}");
            if !taken.contains(&cell(id(&name))) {
                by_cell.entry(cell(id(&name))).or_default().push(name);
            }
        }
        let mut pairs: Vec<&Vec<String>> = by_cell.values().filter(|v| v.len() >= 2).collect();
        pairs.sort();
        let (first, second) = (id(&pairs[0][0]), id(&pairs[0][1]));
        let cfg = cells_cfg(&initial, cells, 2, &["n0", "n1"]);
        for (t2, label) in [(6.0, "later"), (2.0, "together")] {
            let refs: Vec<&str> = initial.iter().map(|s| s.as_str()).collect();
            let mut sim = sim_of(&refs, cfg.clone(), true);
            sim.add_node(build(first, 1, cfg.clone(), true), 2.0);
            sim.add_node(build(second, 1, cfg.clone(), true), t2);
            sim.run(Some(14.0), false);
            let both: NodeSet = [first, second].into_iter().collect();
            for n in [first, second] {
                assert_eq!(*sim.nodes[&n].membership.live(), both, "{label}: {n}");
            }
            for n in &initial {
                let live = sim.nodes[&id(n)].membership.live();
                assert!(!live.contains(&first) && !live.contains(&second), "{label}: {n}");
            }
        }
    }

    #[test]
    fn contacts_that_crash_for_good_are_replaced_by_live_nodes_of_that_cell() {
        let cells = 3;
        let initial = cell_ids(60);
        let cell = hcell(cells);
        let cfg = cells_cfg(&initial, cells, 3, &[]);
        let refs: Vec<&str> = initial.iter().map(|s| s.as_str()).collect();
        let mut sim = sim_of(&refs, cfg, true);
        let victim = id("n0");
        let links = |sim: &Simulator| sim.nodes[&victim].membership.links().clone();
        let target = (0..cells).find(|c| *c != cell(victim)).unwrap();
        let original: NodeSet = links(&sim).iter().copied().filter(|n| cell(*n) == target).collect();
        let other: NodeSet = links(&sim).iter().copied().filter(|n| cell(*n) != target).collect();
        assert_eq!(original.len(), 3);
        for n in &original {
            sim.crash(*n, 1.0, None); // and never restart
        }
        sim.run(Some(40.0), false);
        let now: NodeSet = links(&sim).iter().copied().filter(|n| cell(*n) == target).collect();
        assert_eq!(now.len(), 3);
        assert!(now.iter().all(|n| !original.contains(n)));
        let still_other: NodeSet = links(&sim).iter().copied().filter(|n| cell(*n) != target).collect();
        assert_eq!(still_other, other);
    }

    #[test]
    fn views_stay_inside_cells_and_a_crash_is_detected_by_its_cell_only() {
        let cells = 3;
        let initial = cell_ids(12);
        let cell = hcell(cells);
        let cfg = cells_cfg(&initial, cells, 2, &[]);
        let refs: Vec<&str> = initial.iter().map(|s| s.as_str()).collect();
        let mut sim = sim_of(&refs, cfg, true);
        let victim = id("n0");
        sim.crash(victim, 2.0, None);
        sim.run(Some(15.0), false);
        for n in &initial {
            let n = id(n);
            if n == victim {
                continue;
            }
            let expect: NodeSet = initial
                .iter()
                .map(|s| id(s))
                .filter(|x| cell(*x) == cell(n) && !(*x == victim))
                .collect();
            let m = &sim.nodes[&n].membership;
            assert_eq!(*m.live(), expect, "{n}");
            assert!(m.view_len() <= initial.len());
            assert!(m.links().iter().all(|l| cell(*l) != cell(n)));
        }
    }
}
