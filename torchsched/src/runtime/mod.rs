//! Runtimes that drive nodes: the deterministic simulator, and (behind the
//! `http` feature) one node as an HTTP service.

#[cfg(feature = "http")]
pub mod http;
pub mod sim;
