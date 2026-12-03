//! Combine components into one node that a runtime drives.

use std::rc::Rc;

use crate::interfaces::{Ctx, DisseminationRole, MembershipRole, SchedulerRole, WorkerRole};
use crate::types::events::{Action, Comp, Event, EventKind};
use crate::types::ids::NodeId;
use crate::types::messages::MsgKind;
use crate::types::NodeSpec;

/// Records about other nodes a node holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StateSize {
    pub members: usize,
    pub links: usize,
    pub statuses: usize,
    /// Join-directory records (nodes of other cells SWIM keeps for joiners).
    pub directory: usize,
}

impl StateSize {
    pub fn total(&self) -> usize {
        self.members + self.links + self.statuses + self.directory
    }
}

/// Identity facts every component of a node can read through `Ctx`.
#[derive(Clone, Debug)]
pub struct NodeInfo {
    pub spec: NodeSpec,
    pub incarnation: u64,
    pub seed: u64,
    pub address: Option<String>,
}

impl NodeInfo {
    /// Build the read-only context handed to a component.
    pub fn ctx<'a>(
        &'a self,
        membership: Option<&'a dyn MembershipRole>,
        worker: Option<&'a dyn WorkerRole>,
    ) -> Ctx<'a> {
        Ctx {
            spec: &self.spec,
            incarnation: self.incarnation,
            seed: self.seed,
            address: self.address.as_deref(),
            membership,
            worker,
        }
    }
}

/// Every node has membership and dissemination. A node without GPU groups
/// has no worker; a node that never receives jobs has no scheduler.
///
/// * `Boot` and `Leave` go to every component, in order worker, membership,
///   dissemination, scheduler.
/// * Other events go to the component whose `accepts` contains their kind.
/// * `TimerFired` goes to the component whose timer it is. `Node` stamps
///   each `SetTimer`/`CancelTimer` key with the emitting component.
pub struct Node {
    pub info: NodeInfo,
    pub worker: Option<Box<dyn WorkerRole>>,
    pub membership: Box<dyn MembershipRole>,
    pub dissemination: Box<dyn DisseminationRole>,
    pub scheduler: Option<Box<dyn SchedulerRole>>,
    /// Makes a fresh copy of this node with a given incarnation (a restart).
    pub rebuild: Option<Rc<dyn Fn(u64) -> Node>>,
    msg_routes: Vec<Option<Comp>>,
    submitted_route: Option<Comp>,
    finished_route: Option<Comp>,
}

impl Node {
    pub fn new(
        info: NodeInfo,
        membership: Box<dyn MembershipRole>,
        dissemination: Box<dyn DisseminationRole>,
        scheduler: Option<Box<dyn SchedulerRole>>,
        worker: Option<Box<dyn WorkerRole>>,
    ) -> Node {
        let mut node = Node {
            info,
            worker,
            membership,
            dissemination,
            scheduler,
            rebuild: None,
            msg_routes: vec![None; MsgKind::ALL.len()],
            submitted_route: None,
            finished_route: None,
        };
        let mut claims: Vec<(Comp, &'static [EventKind])> = Vec::new();
        if let Some(w) = &node.worker {
            claims.push((Comp::Worker, w.accepts()));
        }
        claims.push((Comp::Membership, node.membership.accepts()));
        claims.push((Comp::Dissemination, node.dissemination.accepts()));
        if let Some(s) = &node.scheduler {
            claims.push((Comp::Scheduler, s.accepts()));
        }
        for (comp, kinds) in claims {
            for kind in kinds {
                let slot = match kind {
                    EventKind::Msg(k) => &mut node.msg_routes[*k as usize],
                    EventKind::JobSubmitted => &mut node.submitted_route,
                    EventKind::ExecutionFinished => &mut node.finished_route,
                };
                assert!(slot.is_none(), "{kind:?} accepted by two components");
                *slot = Some(comp);
            }
        }
        node
    }

    pub fn node_id(&self) -> NodeId {
        self.info.spec.node_id
    }

    /// The address membership has learned for `node_id`, if any (a contact
    /// in another cell is not a member, but may have advertised one).
    pub fn address_of(&self, node_id: NodeId) -> Option<&str> {
        match self.membership.member(node_id) {
            Some(member) => member.address.as_deref(),
            None => self.membership.link_address(node_id),
        }
    }

    pub fn state_size(&self) -> StateSize {
        StateSize {
            members: self.membership.view_len(),
            links: self.membership.links().len(),
            statuses: self.dissemination.view_len(),
            directory: self.membership.directory_len(),
        }
    }

    /// Candidates the scheduler examined since the last call.
    pub fn take_checks(&mut self) -> u64 {
        self.scheduler.as_mut().map_or(0, |s| s.take_checks())
    }

    /// Handle `event`, appending the actions to `out` in order.
    pub fn handle(&mut self, event: &Event, now: f64, out: &mut Vec<Action>) {
        match event {
            Event::Boot | Event::Leave => {
                for comp in [Comp::Worker, Comp::Membership, Comp::Dissemination, Comp::Scheduler] {
                    self.dispatch(comp, event, now, out);
                }
            }
            Event::TimerFired(key) => self.dispatch(key.comp, event, now, out),
            _ => {
                let route = match event.kind() {
                    Some(EventKind::Msg(k)) => self.msg_routes[k as usize],
                    Some(EventKind::JobSubmitted) => self.submitted_route,
                    Some(EventKind::ExecutionFinished) => self.finished_route,
                    None => None,
                };
                // Unrouted messages are dropped, as a real node would.
                if let Some(comp) = route {
                    self.dispatch(comp, event, now, out);
                }
            }
        }
    }

    fn dispatch(&mut self, comp: Comp, event: &Event, now: f64, out: &mut Vec<Action>) {
        let start = out.len();
        let info = &self.info;
        let ctx = |membership, worker| info.ctx(membership, worker);
        match comp {
            Comp::Worker => {
                if let Some(w) = self.worker.as_mut() {
                    w.handle(event, now, &ctx(Some(&*self.membership), None), out);
                }
            }
            Comp::Membership => {
                self.membership.handle(event, now, &ctx(None, self.worker.as_deref()), out);
            }
            Comp::Dissemination => {
                self.dissemination.handle(
                    event,
                    now,
                    &ctx(Some(&*self.membership), self.worker.as_deref()),
                    out,
                );
            }
            Comp::Scheduler => {
                if let Some(s) = self.scheduler.as_mut() {
                    s.handle(event, now, &ctx(Some(&*self.membership), self.worker.as_deref()), out);
                }
            }
        }
        for action in &mut out[start..] {
            match action {
                Action::SetTimer { key, .. } | Action::CancelTimer { key } => key.comp = comp,
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod state_size_tests {
    use super::StateSize;

    #[test]
    fn total_counts_the_join_directory() {
        let size = StateSize { members: 2, links: 3, statuses: 4, directory: 7 };
        assert_eq!(size.total(), 16);
        assert_eq!(StateSize::default().directory, 0);
    }
}
