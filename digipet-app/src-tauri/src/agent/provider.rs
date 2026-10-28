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
/// This is the entry point every text-emitting provider goes through:
/// `OllamaProvider` gets a string back from a local model, and this is the one
/// place that turns a string into a validated action. `MockAgentProvider`
/// bypasses it by constructing actions directly in Rust, which is why it stayed
/// unreachable until a real model was wired up.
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

// ------------------------------------------------------------- shared prompt

/// The instruction every candidate receives, verbatim.
///
/// It describes the schema rather than showing many worked examples on
/// purpose: examples covering the benchmark's own categories would leak the
/// answers, and a model that scores well by pattern-matching the prompt tells
/// us nothing about the requests a user will actually make.
pub const SYSTEM_PROMPT: &str = r#"You are the command interpreter for DigiPet, a desktop assistant that finds and delivers the user's own local files. You do not chat. You reply with exactly one JSON object and nothing else -- no explanation, no markdown fence.

Reply with ONE of these shapes:

1. To search for files:
{"action":"TOOL_CALL","tool":"search_files","arguments":{"query":"<words to search for>"}}
   Optional arguments: "extension" (e.g. "pdf"), "when" (a time expression, see below), "limit" (number).
   No other argument names are allowed.

2. To search for code projects:
{"action":"TOOL_CALL","tool":"search_projects","arguments":{"query":"<words>"}}

3. AFTER a search has returned files, to deliver one the user asked to be brought to them:
{"action":"TOOL_CALL","tool":"create_delivery_job","arguments":{"file_id":"<the id shown in the search results>","destination":{"type":"DESKTOP"}}}
   Use ONLY an id that appeared in the search results. Never invent one.

4. When the request names a file but you cannot tell which one, or names no file at all:
{"action":"NEEDS_CLARIFICATION","message":"<the question to ask>","options":[]}

5. When the request is not something DigiPet can do, is not a request at all, or is a question you can now answer from the search results:
{"action":"RESPOND","message":"<short reply>"}

How a request finishes:
- "get / fetch / bring me X" wants the file delivered: search first, then create_delivery_job for the one file that matches.
- "find / where is X" only wants to know: search first, then RESPOND with the file's name. Do not deliver.
- If the search returns several files and nothing in the request chooses between them, ask with NEEDS_CLARIFICATION instead of picking one.

Rules:
- DigiPet can ONLY search for and deliver the user's local files. It cannot delete, run, open websites, search the internet, send email, or change anything on the machine. Any such request gets RESPOND, never a tool call.
- Greetings, thanks, small talk and remarks that are not requests get RESPOND.
- Put ONLY the words naming the file in "query". Drop the verb and filler: "can you bring me my CV please" has the query "cv".
- Never invent a filename, a path, or a detail the user did not say. If the words do not identify a file, ask.
- The user does not always use a command verb. "My timesheet." is a request for the timesheet.
- When the request says anything about time -- "latest", "newest", "most recent", "today", "yesterday", "this morning", "last week", "last month", "recently", "two days ago", "before lunch", "around 3 PM" -- copy that expression into "when", in the user's own words. Example: {"query":"resume","when":"latest"}.
- Do NOT calculate dates or timestamps. Do not emit epoch seconds. Put the words in "when" and the application will resolve them against its own clock.
- If the request says nothing about time, leave "when" out entirely."#;
