//! A node's contacts in other cells: which are alive, and when to ask for
//! more (mirrors `torchsched/membership/contacts.py`).

use std::rc::Rc;

use crate::interfaces::NodeSet;
use crate::types::ids::NodeId;
use crate::types::Member;
use crate::util::{ord_map, ord_set, FxMap, OrdMap};

/// Sort node ids by name (what Python's `sorted` does), so orders do not
/// depend on the order ids happened to be interned in.
pub fn sort_by_name(nodes: &mut [NodeId]) {
    nodes.sort_unstable_by(|a, b| a.name().cmp(b.name()));
}

#[derive(Clone, Debug)]
struct Contact {
    member: Member,
    /// Has answered a probe (or was given by configuration).
    verified: bool,
    /// Unanswered probes in a row.
    misses: u32,
}

impl Contact {
    fn usable(&self) -> bool {
        self.verified && self.misses == 0
    }
}

/// Up to `target` contacts in each of the `linked` cells.
///
/// Pure bookkeeping, with no messages or clocks: the owner probes contacts
/// one at a time (`probe_next`), reports what came back (`acked`,
/// `missed`), and asks for more when `due` names a cell that has fewer than
/// `target` (then `adopt`s what it is told).
///
/// A contact counts as a link (`links`) only once it has answered a probe
/// and has not missed one since. Contacts from `initial` are trusted until a
/// probe says otherwise. One that misses `drop_after` probes in a row is
/// dropped, and remembered as dead for the next request (`take_dead`) so the
/// node it asks can forget it too.
///
/// Asking for more backs off: the wait between requests for one cell doubles
/// each time, from `retry` up to `retry_max` (in ticks), and starts over
/// after a request brings someone new.
///
/// `links()` is a cached set, refreshed only when a contact's usability
/// changes.
pub struct ContactTable {
    me: NodeId,
    cell_of: Rc<dyn Fn(NodeId) -> u32>,
    target: usize,
    drop_after: u32,
    retry: u64,
    retry_max: u64,
    buckets: OrdMap<u32, OrdMap<NodeId, Contact>>,
    order: Vec<NodeId>,
    next: usize,
    dead: FxMap<u32, Vec<NodeId>>,
    /// cell -> ticks to wait after the next request
    wait: FxMap<u32, u64>,
    /// cell -> earliest tick of the next request
    due: FxMap<u32, u64>,
    attempts: FxMap<u32, u64>,
    links: NodeSet,
}

impl ContactTable {
    /// `me` is never a contact. `linked` are the cells to keep contacts in,
    /// `target` the contacts wanted per cell, `initial` trusted contacts
    /// (those outside `linked` are ignored). A contact is dropped after
    /// `drop_after` misses; requests for more wait `retry` ticks, doubling up
    /// to `retry_max`. Errors with "invalid contact settings" if
    /// `target < 1`, `drop_after < 1`, `retry < 1` or `retry_max < retry`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        me: NodeId,
        linked: impl IntoIterator<Item = u32>,
        cell_of: Rc<dyn Fn(NodeId) -> u32>,
        target: usize,
        initial: impl IntoIterator<Item = NodeId>,
        drop_after: u32,
        retry: u64,
        retry_max: u64,
    ) -> Result<ContactTable, String> {
        if target < 1 || drop_after < 1 || retry < 1 || retry_max < retry {
            return Err("invalid contact settings".into());
        }
        let mut cells: Vec<u32> = linked.into_iter().collect();
        cells.sort_unstable();
        cells.dedup();
        let mut buckets = ord_map();
        for c in cells {
            buckets.insert(c, ord_map());
        }
        let mut table = ContactTable {
            me,
            cell_of,
            target,
            drop_after,
            retry,
            retry_max,
            buckets,
            order: Vec::new(),
            next: 0,
            dead: FxMap::default(),
            wait: FxMap::default(),
            due: FxMap::default(),
            attempts: FxMap::default(),
            links: ord_set(),
        };
        for node_id in initial {
            let cell = (table.cell_of)(node_id);
            if node_id != me {
                if let Some(bucket) = table.buckets.get_mut(&cell) {
                    bucket
                        .insert(node_id, Contact { member: Member::new(node_id, 0), verified: true, misses: 0 });
                }
            }
        }
        table.refresh();
        Ok(table)
    }

    fn refresh(&mut self) {
        self.links.clear();
        for bucket in self.buckets.values() {
            for (id, c) in bucket {
                if c.usable() {
                    self.links.insert(*id);
                }
            }
        }
    }

    // ---- What is held ----------------------------------------------------

    /// Contacts to forward jobs to: verified and not currently missing probes.
    pub fn links(&self) -> &NodeSet {
        &self.links
    }

    /// The live links into `cell`, as members (with addresses, if known).
    pub fn known(&self, cell: u32) -> impl Iterator<Item = &Member> + '_ {
        self.buckets.get(&cell).into_iter().flat_map(|b| b.values()).filter(|c| c.usable()).map(|c| &c.member)
    }

    /// Contacts held for `cell`, whether or not they have been verified.
    pub fn count(&self, cell: u32) -> usize {
        self.buckets.get(&cell).map_or(0, |b| b.len())
    }

    /// The address a contact advertised, if it is one and told us.
    pub fn address_of(&self, node_id: NodeId) -> Option<&str> {
        self.buckets.values().find_map(|b| b.get(&node_id)).and_then(|c| c.member.address.as_deref())
    }

    // ---- Keeping them alive ---------------------------------------------

    fn contact(&self, node_id: NodeId) -> Option<&Contact> {
        self.buckets.get(&(self.cell_of)(node_id)).and_then(|b| b.get(&node_id))
    }

    fn contact_mut(&mut self, node_id: NodeId) -> Option<&mut Contact> {
        let cell = (self.cell_of)(node_id);
        self.buckets.get_mut(&cell).and_then(|b| b.get_mut(&node_id))
    }

    /// The next contact to probe, in a round-robin over all of them.
    pub fn probe_next(&mut self) -> Option<NodeId> {
        for _ in 0..2 {
            while self.next < self.order.len() {
                let node_id = self.order[self.next];
                self.next += 1;
                if self.contact(node_id).is_some() {
                    return Some(node_id);
                }
            }
            self.order.clear();
            for bucket in self.buckets.values() {
                self.order.extend(bucket.keys().copied());
            }
            sort_by_name(&mut self.order);
            self.next = 0;
            if self.order.is_empty() {
                return None;
            }
        }
        None
    }

    /// A probe of `node_id` was answered: it is verified and has no misses.
    pub fn acked(&mut self, node_id: NodeId) {
        let mut changed = false;
        if let Some(c) = self.contact_mut(node_id) {
            changed = !c.usable();
            c.verified = true;
            c.misses = 0;
        }
        if changed {
            self.refresh();
        }
    }

    /// A probe of `node_id` went unanswered. True if that dropped it.
    pub fn missed(&mut self, node_id: NodeId) -> bool {
        let cell = (self.cell_of)(node_id);
        let drop_after = self.drop_after;
        let Some(c) = self.contact_mut(node_id) else { return false };
        c.misses += 1;
        let dropped = c.misses >= drop_after;
        if dropped {
            self.buckets.get_mut(&cell).unwrap().shift_remove(&node_id);
            self.dead.entry(cell).or_default().push(node_id);
        }
        self.refresh();
        dropped
    }

    // ---- Asking for more -------------------------------------------------

    /// Push (in ascending cell order) the linked cells with fewer than
    /// `target` contacts that may be asked about at `tick`.
    pub fn due_into(&self, tick: u64, out: &mut Vec<u32>) {
        for (cell, bucket) in &self.buckets {
            if bucket.len() < self.target && tick >= self.due.get(cell).copied().unwrap_or(0) {
                out.push(*cell);
            }
        }
    }

    /// Linked cells with fewer than `target` contacts that may be asked now.
    pub fn due(&self, tick: u64) -> Vec<u32> {
        let mut v = Vec::new();
        self.due_into(tick, &mut v);
        v
    }

    /// Note a request for `cell` at `tick`. Returns how many have been made
    /// for it, so the owner can try a different source each time.
    pub fn asked(&mut self, cell: u32, tick: u64) -> u64 {
        let wait = self.wait.get(&cell).copied().unwrap_or(self.retry).min(self.retry_max);
        self.due.insert(cell, tick + wait);
        self.wait.insert(cell, (wait * 2).min(self.retry_max));
        let n = self.attempts.entry(cell).or_insert(0);
        *n += 1;
        *n
    }

    /// Contacts dropped in `cell` since the last call (reported once).
    pub fn take_dead(&mut self, cell: u32) -> Vec<NodeId> {
        self.dead.remove(&cell).unwrap_or_default()
    }

    /// Take new, unverified contacts in `cell` while there is room. They
    /// count as links once a probe is answered. Returns who was added.
    pub fn adopt<'a>(&mut self, cell: u32, members: impl IntoIterator<Item = &'a Member>) -> Vec<NodeId> {
        let me = self.me;
        let target = self.target;
        let cell_of = self.cell_of.clone();
        let Some(bucket) = self.buckets.get_mut(&cell) else { return Vec::new() };
        let mut added = Vec::new();
        for member in members {
            if bucket.len() >= target {
                break;
            }
            let id = member.node_id;
            if id == me || bucket.contains_key(&id) || cell_of(id) != cell {
                continue;
            }
            bucket.insert(id, Contact { member: member.clone(), verified: false, misses: 0 });
            added.push(id);
        }
        if !added.is_empty() {
            self.wait.remove(&cell); // someone new: ask again soon if still short
            self.due.insert(cell, 0);
            // New contacts are unverified, so `links` is unchanged.
        }
        added
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell_of(n: NodeId) -> u32 {
        (n.name().as_bytes()[0] - b'a') as u32
    }

    fn id(s: &str) -> NodeId {
        NodeId::new(s)
    }

    fn ids(v: &[&str]) -> Vec<NodeId> {
        v.iter().map(|s| id(s)).collect()
    }

    fn set(v: &[&str]) -> NodeSet {
        v.iter().map(|s| id(s)).collect()
    }

    struct Opts {
        initial: Vec<&'static str>,
        target: usize,
        drop_after: u32,
        retry: u64,
        retry_max: u64,
    }

    fn opts() -> Opts {
        Opts { initial: vec!["b1", "b2", "c1", "d1"], target: 2, drop_after: 2, retry: 2, retry_max: 8 }
    }

    fn build(o: Opts) -> Result<ContactTable, String> {
        ContactTable::new(
            id("a1"),
            [1, 2],
            Rc::new(cell_of),
            o.target,
            o.initial.iter().map(|s| id(s)),
            o.drop_after,
            o.retry,
            o.retry_max,
        )
    }

    fn table() -> ContactTable {
        build(opts()).unwrap()
    }

    fn members(v: &[&str]) -> Vec<Member> {
        v.iter()
            .map(|s| {
                let mut m = Member::new(id(s), 0);
                m.address = Some(format!("http://{s}").into());
                m
            })
            .collect()
    }

    #[test]
    fn initial_contacts_are_trusted_but_only_in_linked_cells() {
        let c = table();
        assert_eq!(*c.links(), set(&["b1", "b2", "c1"]));
        assert_eq!((c.count(1), c.count(3)), (2, 0));
        let known: Vec<NodeId> = c.known(1).map(|m| m.node_id).collect();
        assert_eq!(known, ids(&["b1", "b2"]));
    }

    #[test]
    fn probing_goes_round_robin_and_stops_when_there_are_none() {
        let mut c = table();
        let got: Vec<_> = (0..6).map(|_| c.probe_next().unwrap()).collect();
        assert_eq!(got, ids(&["b1", "b2", "c1", "b1", "b2", "c1"]));
        assert_eq!(build(Opts { initial: vec![], ..opts() }).unwrap().probe_next(), None);
    }

    #[test]
    fn a_missed_probe_hides_a_contact_and_an_answer_restores_it() {
        let mut c = table();
        assert!(!c.missed(id("b1")));
        assert!(!c.links().contains(&id("b1")) && c.count(1) == 2);
        c.acked(id("b1"));
        assert!(c.links().contains(&id("b1")));
    }

    #[test]
    fn enough_missed_probes_drop_a_contact_and_remember_it_as_dead() {
        let mut c = table();
        c.missed(id("b1"));
        assert!(c.missed(id("b1")));
        assert!(c.count(1) == 1 && !c.links().contains(&id("b1")));
        assert_eq!(c.take_dead(1), ids(&["b1"]));
        assert!(c.take_dead(1).is_empty());
        assert!(!c.missed(id("b9")) && !c.missed(id("b1")));
    }

    #[test]
    fn adopted_contacts_count_as_links_only_after_an_answer() {
        let mut c = table();
        c.missed(id("b1"));
        c.missed(id("b1"));
        assert_eq!(c.adopt(1, &members(&["b3", "b4"])), ids(&["b3"]));
        assert!(!c.links().contains(&id("b3")) && c.count(1) == 2);
        c.acked(id("b3"));
        assert!(c.links().contains(&id("b3")));
        assert_eq!(c.address_of(id("b3")), Some("http://b3"));
        assert_eq!(c.address_of(id("zz")), None);
    }

    #[test]
    fn adopt_ignores_me_duplicates_other_cells_and_unlinked_cells() {
        let mut c = build(Opts { initial: vec![], ..opts() }).unwrap();
        assert_eq!(c.adopt(1, &members(&["a1", "c9", "b1", "b1", "b2", "b3"])), ids(&["b1", "b2"]));
        assert!(c.adopt(3, &members(&["d1"])).is_empty());
        assert!(c.adopt(2, &[]).is_empty());
    }

    #[test]
    fn asking_backs_off_until_someone_new_turns_up() {
        let mut c = build(Opts { initial: vec!["b1"], ..opts() }).unwrap();
        assert_eq!(c.due(0), vec![1, 2]);
        assert_eq!(c.asked(1, 0), 1);
        assert!(c.due(1) == vec![2] && c.due(2) == vec![1, 2]);
        assert_eq!(c.asked(1, 2), 2);
        assert!(!c.due(5).contains(&1) && c.due(6).contains(&1));
        c.asked(1, 6);
        c.asked(1, 14);
        c.asked(1, 22);
        assert!(!c.due(29).contains(&1) && c.due(30).contains(&1));
        assert_eq!(c.adopt(1, &members(&["b2"])), ids(&["b2"]));
        assert_eq!(c.count(1), 2);
        assert!(!c.due(100).contains(&1));
    }

    #[test]
    fn a_full_cell_is_not_asked_about_and_new_contacts_reset_the_wait() {
        let mut c = build(Opts { initial: vec!["b1"], target: 3, ..opts() }).unwrap();
        c.asked(1, 0);
        c.asked(1, 2);
        c.asked(1, 6);
        assert!(!c.due(7).contains(&1));
        c.adopt(1, &members(&["b2"]));
        assert!(c.due(7).contains(&1));
        assert!(build(Opts { target: 1, ..opts() }).unwrap().due(0).is_empty());
    }

    #[test]
    fn settings_are_checked() {
        for o in [
            Opts { target: 0, ..opts() },
            Opts { drop_after: 0, ..opts() },
            Opts { retry: 0, ..opts() },
            Opts { retry_max: 1, ..opts() },
        ] {
            assert_eq!(build(o).err().as_deref(), Some("invalid contact settings"));
        }
    }
}
