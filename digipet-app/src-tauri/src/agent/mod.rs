//! The agent boundary: everything an AI is allowed to touch, and nothing else.
//!
//! Layout, outermost first:
//!
//!   `provider.rs`  a trait. Something proposes an action. Untrusted.
//!   `models.rs`    the vocabulary of proposals and results.
//!   `tools.rs`     the closed list of capabilities.
//!   `router.rs`    the gate. Trusted. Runs proposals, or refuses them.
//!   `engine.rs`    the loop, with the step, repeat and rate limits.
//!   `mock.rs`      a provider with no model in it, used as the default.
//!
//! The rule the whole module exists to enforce: **an agent proposes, the
//! router disposes**. No provider gets a `Db`, a `Path`, a `DeliveryManager`
//! or a command string. The most dangerous thing any provider can express is
//! "start a delivery for file_id X to the desktop", and even that is checked
//! against the index and re-validated against the allowlisted roots before a
//! byte is copied.
//!
//! Consequently there is no prompt-injection payload that grants filesystem
//! access, because there is no code path from agent output to an arbitrary
//! path. A malicious file name can at worst cause a wrong-but-permitted
//! action -- delivering the wrong allowlisted file to the desktop -- which is
//! also the failure mode of a plain misunderstanding.

pub mod command;
#[cfg(test)]
mod corpus;
pub mod engine;
pub mod errors;
pub mod mock;
pub mod models;
pub mod provider;
pub mod router;
pub mod tools;

#[cfg(test)]
mod tests;

use std::sync::{Arc, Mutex};

use crate::delivery::manager::DeliveryManager;
use crate::files::db::Db;

/// Build the default engine: the mock provider over the real router.
///
/// The mock is the default deliberately. A local model is an upgrade, not a
/// dependency -- DigiPet must fetch files on a machine with no model runtime
/// installed and no network connection.
pub fn build_default(
    db: Arc<Mutex<Db>>,
    delivery: Arc<DeliveryManager>,
) -> Arc<engine::AgentEngine> {
    let router = router::ToolRouter::new(db, delivery);
    engine::AgentEngine::new(Arc::new(mock::MockAgentProvider::new()), router)
}
