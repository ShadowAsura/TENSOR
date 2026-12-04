//! Plain data shared by every component and runtime: ids, models, messages,
//! events and actions, and metrics.

pub mod events;
pub mod ids;
pub mod messages;
pub mod metrics;
mod models;

pub use models::*;
