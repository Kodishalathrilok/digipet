//! The agent boundary: everything an AI is allowed to touch, and nothing else.
//!
//! Layout, outermost first:
//!
//!   `provider.rs`  a trait. Something proposes an action. Untrusted.
//!   `models.rs`    the vocabulary of proposals and results.
//!   `tools.rs`     the closed list of capabilities.
//!   `router.rs`    the gate. Trusted. Runs proposals, or refuses them.
//!   `engine.rs`    the loop, with the step, repeat and rate limits, and
//!                  `next_action`, the only way a provider is consulted.
//!   `mock.rs`      a provider with no model in it, used as the default. Its
//!                  `follow_up` makes every decision after the first step,
//!                  for every provider.
//!   `ollama.rs`    a provider backed by a local model. Benchmark-only for
//!                  now; the default is still `mock.rs`.
//!   `gemini.rs`    a provider backed by a hosted model, opt-in via
//!                  `AI_MODE=cloud`.
//!
//! Two rules, both enforced in code rather than in a prompt.
//!
//! **An agent proposes, the router disposes.** No provider gets a `Db`, a
//! `Path`, a `DeliveryManager` or a command string, and every action passes
//! the router's allowlist and typed arguments before anything runs.
//!
//! **A model reads the request; Rust chooses the file.** A provider is asked
//! once per request, for the opening action, and is shown the request alone --
//! never a candidate name, a `file_id` or a search result. Its opening action
//! may only search, ask or answer. Retrieval, constraint checks, ambiguity and
//! the choice of file all happen afterwards in deterministic Rust. This is
//! `engine::next_action`, it applies to cloud and local providers alike, and
//! `isolation_tests.rs` drives the real engine to prove it.
//!
//! Consequently there is no prompt-injection payload that grants filesystem
//! access, because there is no code path from agent output to an arbitrary
//! path, and no model is shown file names it could be manipulated by. The
//! remaining exposure is the request itself: a model can misread it, and the
//! constraint guard and ambiguity rules are what catch a misreading before it
//! becomes a delivery. They are heuristics, tested against the frozen cases,
//! not a proof.

pub mod clarify;
#[cfg(test)]
mod clarify_tests;
pub mod command;
pub mod constraint;
#[cfg(test)]
mod constraint_tests;
#[cfg(test)]
mod corpus;
pub mod engine;
pub mod errors;
pub mod mock;
pub mod gemini;
#[cfg(test)]
mod gemini_tests;
#[cfg(test)]
mod isolation_tests;
pub mod models;
pub mod ollama;
pub mod provider;
pub mod router;
pub mod tools;
#[cfg(test)]
mod task_tests;
pub mod when;
#[cfg(test)]
mod when_tests;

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
/// `AI_MODE=cloud` opts into the hosted brain; anything else stays local.
///
/// The default is deliberately `local`. Sending a user's typed requests to a
/// third party is not something that should start happening because a
/// dependency updated or a flag defaulted the other way -- it takes an
/// explicit choice, made once, in the environment.
///
/// A cloud mode that cannot start does **not** abort and does not silently do
/// nothing: it says why, loudly, and runs the deterministic keyword brain
/// instead. That is the "safe local parsing" fallback rather than a guess --
/// no request is sent, and DigiPet keeps fetching files on a machine with no
/// key and no connection.
pub fn build_default(
    db: Arc<Mutex<Db>>,
    delivery: Arc<DeliveryManager>,
) -> Arc<engine::AgentEngine> {
    let router = router::ToolRouter::new(db, delivery);

    let provider: Arc<dyn provider::AgentProvider> =
        if std::env::var("AI_MODE").as_deref() == Ok("cloud") {
            match gemini::CloudLlmProvider::from_env() {
                Ok(p) => {
                    eprintln!("[agent] cloud brain enabled (model {})", p.model());
                    Arc::new(p)
                }
                Err(e) => {
                    eprintln!("[agent] AI_MODE=cloud could not start: {e}");
                    eprintln!("[agent] falling back to the local keyword brain. Nothing was sent.");
                    Arc::new(mock::MockAgentProvider::new())
                }
            }
        } else {
            Arc::new(mock::MockAgentProvider::new())
        };

    engine::AgentEngine::new(provider, router)
}
