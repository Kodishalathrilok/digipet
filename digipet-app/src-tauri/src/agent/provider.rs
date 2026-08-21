//! The provider seam.
//!
//! An `AgentProvider` is asked "given what has happened so far, what next?"
//! and answers with one `AgentAction`. That is the entire interface. It says
//! nothing about how the answer is produced: a lookup table, a local model
//! over stdio, a future hosted API. Swapping providers must never require a
//! change in `router.rs`, and a provider must never be able to widen what the
//! router permits.
//!
//! The trait is intentionally not `async`. The agent runs on its own thread,
//! never on the pet thread, so a provider that blocks for two seconds blocks
//! nothing that is being rendered. Adding an executor to the app for this
//! would be a large dependency to buy nothing.

use super::errors::AgentError;
use super::models::{AgentAction, AgentContext};

pub trait AgentProvider: Send + Sync {
    /// Shown in logs and in the UI so the user can tell what is deciding.
    fn name(&self) -> &'static str;

    fn decide(&self, ctx: &AgentContext) -> Result<AgentAction, AgentError>;
}

/// Parse one action out of raw provider text.
///
/// Any provider that emits text -- which is every LLM -- funnels through this,
/// so the tolerance for model sloppiness lives in one place instead of being
/// reinvented per backend. It tolerates surrounding prose and ```json fences,
/// because small local models produce both constantly. It does not tolerate an
/// unknown action or an unknown tool: `AgentAction` deserialisation enforces
/// the allowlist, and the router checks again afterwards.
///
/// Not called in this build, and kept deliberately. `MockAgentProvider`
/// constructs actions directly in Rust, so nothing yet emits text that needs
/// parsing -- but this is the entry point every future provider goes through:
/// a local model over stdio produces a string, and this is the one place that
/// turns a string into a validated action. It is covered by tests, so deleting
/// it would mean re-deriving the tolerance for fenced, chatty model output
/// later and without them.
#[allow(dead_code)]
pub fn parse_action(raw: &str) -> Result<AgentAction, AgentError> {
    let text = raw.trim();
    let candidate = extract_json_object(text)
        .ok_or_else(|| AgentError::BadOutput("no JSON object in the reply".into()))?;
    serde_json::from_str::<AgentAction>(&candidate)
        .map_err(|e| AgentError::BadOutput(e.to_string()))
}

/// Find the first balanced `{...}` run, ignoring braces inside strings.
///
/// A plain `find('{')..rfind('}')` breaks on the very common case of a model
/// emitting one object followed by a chatty sentence containing a brace, and
/// naive brace counting breaks on `{"query": "}"}`. Both happen often enough
/// to be worth the twenty lines.
#[allow(dead_code)] // reached only through parse_action; see the note there
fn extract_json_object(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let start = text.find('{')?;
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;

    for i in start..bytes.len() {
        let c = bytes[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if c == b'\\' {
                escaped = true;
            } else if c == b'"' {
                in_string = false;
            }
            continue;
        }
        match c {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(text[start..=i].to_string());
                }
            }
            _ => {}
        }
    }
    None
}
