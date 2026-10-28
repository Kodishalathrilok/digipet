//! The cloud brain: intent understanding over HTTPS, and nothing else.
//!
//! DigiPet is not deployed and listens on no port. This module is the only
//! code in the app that talks to the internet at run time, and it makes one
//! kind of outbound request: "here is a sentence the user typed, what did they
//! mean?"
//!
//! # What leaves this machine
//!
//! The user's typed request, and a static system prompt. That is the entire
//! payload, and `build_payload` is a pure function so it can be asserted
//! rather than assumed -- see the privacy test in `gemini_tests.rs`.
//!
//! No filenames. No paths. No metadata. No index. No file contents. Not
//! because they are stripped on the way out, but because **they are never
//! collected in the first place**: the cloud model is asked exactly one
//! question, at step one, before any search has run.
//!
//! # Why the model never sees candidates
//!
//! Everything after the first action -- ranking, the ambiguity guard, choosing
//! a `file_id`, starting a delivery -- is handled by `MockAgentProvider`,
//! locally, with no network call. `decide` delegates the moment there is any
//! history.
//!
//! This is the load-bearing security property, and it is structural rather
//! than defensive. A compromised model cannot cause the wrong file to be
//! delivered because **it has no channel through which to name a file**. It
//! never learns that `Resume_2026.pdf` exists, never sees an id, and is never
//! asked which one to take. Compare the local-model path, where qwen3:1.7b was
//! handed candidates and confidently delivered the wrong report twice.
//!
//! # What is still untrusted
//!
//! Everything that comes back. The response is text; `parse_action` turns it
//! into an `AgentAction` or refuses it, and `ToolRouter` validates it again.
//! A model that asks for `delete_file`, an absolute path, or a `file_id` it
//! invented gets exactly the refusal the local mock would get. Schema
//! validation is not authorisation, so both layers run.

use std::fmt;
use std::time::Duration;

use super::errors::AgentError;
use super::mock::MockAgentProvider;
use super::models::{AgentAction, AgentContext};
use super::provider::{self, AgentProvider, SYSTEM_PROMPT};

/// Fixed, compiled in, HTTPS. Never built from user input and never from model
/// output -- the model has no way to express a URL, and nothing here would
/// read one if it did.
const API_BASE: &str = "https://generativelanguage.googleapis.com/v1beta/models";

/// Pinned rather than an alias like `gemini-flash-latest`.
///
/// An alias silently becomes a different model, which would quietly invalidate
/// every recorded benchmark result against it. `DIGIPET_CLOUD_MODEL` overrides
/// this, and each run is logged under the model name it actually used.
///
/// The catalogue moves fast, and **being listed is not the same as being
/// usable**. Two defaults 404ed before this one: `gemini-2.0-flash`, and then
/// `gemini-2.5-flash`, which `GET /v1beta/models` still advertises but which
/// answers "This model is no longer available" on a real call. The only
/// reliable check is one live request.
const DEFAULT_MODEL: &str = "gemini-3.8-flash";

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// A well-formed answer is a couple of hundred bytes. This is three orders of
/// magnitude of headroom and still bounds the memory a hostile or broken
/// endpoint can make us allocate.
const MAX_RESPONSE_BYTES: u64 = 64 * 1024;

/// Total attempts, not extra ones. Three is enough to ride out a burst limit
/// and few enough that a real outage fails quickly.
const MAX_ATTEMPTS: u32 = 3;
const INITIAL_BACKOFF: Duration = Duration::from_millis(1200);

/// Did the request fail *before* the model saw it?
///
/// Only these are safe to repeat. 429 is a rate limit and 503 an overload:
/// both are refusals at the door, so the retry is the same request rather than
/// a second one. A 500, a reset or a mid-flight timeout could mean work was
/// done on the far side, and those are never retried here.
pub(crate) fn is_retryable(e: &ureq::Error) -> bool {
    matches!(e, ureq::Error::StatusCode(429) | ureq::Error::StatusCode(503))
}

/// Intent understanding from a hosted model.
pub struct CloudLlmProvider {
    model: String,
    /// Never logged, never rendered by `Debug`, never sent anywhere but the
    /// `x-goog-api-key` header of the fixed endpoint above.
    api_key: String,
    /// Owns every decision after the first. The cloud is never consulted twice.
    local: MockAgentProvider,
    constrain: bool,
    agent: ureq::Agent,
}

/// Redacted on purpose.
///
/// A struct holding a secret will eventually be `{:?}`-ed into a log line by
/// someone debugging something else. The derive would print the key; this
/// cannot.
impl fmt::Debug for CloudLlmProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CloudLlmProvider")
            .field("model", &self.model)
            .field("api_key", &"<redacted>")
            .finish()
    }
}

/// One value out of a `KEY=VALUE` file, without a dotenv dependency.
///
/// Reading a single variable from a single file does not justify a crate and
/// its transitive tree. Handles comments, blank lines, `export ` prefixes,
/// surrounding quotes, and a missing trailing newline.
///
/// Deliberately returns `Option` and never surfaces file contents in an error:
/// a parse failure on a file full of secrets must not put any of it in a
/// message that could be logged.
pub(crate) fn value_from_dotenv(path: &std::path::Path, want: &str) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    for line in text.lines() {
        let line = line.trim().strip_prefix("export ").unwrap_or(line.trim());
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (k, v) = line.split_once('=')?;
        if k.trim() != want {
            continue;
        }
        let v = v.trim();
        let v = v
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .or_else(|| v.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
            .unwrap_or(v);
        if !v.is_empty() {
            return Some(v.to_string());
        }
    }
    None
}

/// The API key, from the process environment or a local `.env`.
///
/// Precedence is the conventional one: a real environment variable wins, so a
/// shell export always overrides a stale file.
///
/// ponytail: looks beside the crate manifest and in the working directory,
/// which covers `cargo test` and `cargo tauri dev`. A packaged build has
/// neither path, and cloud mode is development-only, so there it reads the
/// real environment. Widen this only if cloud mode ever ships.
pub(crate) fn api_key() -> Option<String> {
    if let Ok(k) = std::env::var("GEMINI_API_KEY") {
        if !k.trim().is_empty() {
            return Some(k);
        }
    }
    let mut roots = vec![std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))];
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    roots
        .iter()
        .find_map(|r| value_from_dotenv(&r.join(".env"), "GEMINI_API_KEY"))
}

impl CloudLlmProvider {
    /// Build from the environment. The key is never a literal and never
    /// committed -- `.env` is gitignored.
    ///
    /// A missing key is an error *here*, before any socket is opened, so the
    /// failure is local and nothing is transmitted.
    pub fn from_env() -> Result<CloudLlmProvider, AgentError> {
        let api_key = api_key()
            .filter(|k| !k.trim().is_empty())
            .ok_or_else(|| {
                AgentError::BadOutput(
                    "GEMINI_API_KEY is not set. Put it in src-tauri/.env or export it in your shell to use AI_MODE=cloud, \
                     or use AI_MODE=local for the offline keyword brain."
                        .into(),
                )
            })?;

        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_connect(Some(CONNECT_TIMEOUT))
            .timeout_global(Some(REQUEST_TIMEOUT))
            .build()
            .into();

        Ok(CloudLlmProvider {
            model: std::env::var("DIGIPET_CLOUD_MODEL")
                .unwrap_or_else(|_| DEFAULT_MODEL.to_string()),
            api_key,
            local: MockAgentProvider::new(),
            constrain: std::env::var("DIGIPET_LLM_CONSTRAIN").is_ok(),
            agent,
        })
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    pub fn run_label(&self) -> String {
        format!("cloud_{}", self.model.replace([':', '/', '.'], "_"))
    }

    /// The endpoint for this model. Derived only from a `const` and the
    /// configured model name.
    fn endpoint(&self) -> String {
        format!("{API_BASE}/{}:generateContent", self.model)
    }

    /// Everything that will leave this machine, as a value that can be
    /// inspected before it is sent.
    ///
    /// Pure and free of `self` so a test can assert the full payload without a
    /// network, a key, or a running app. This is the function requirement 18
    /// exists to make reviewable: if it does not appear here, it does not go.
    pub fn build_payload(request: &str, now: i64, constrain: bool) -> serde_json::Value {
        let mut generation = serde_json::json!({
            "temperature": 0.0,
            "maxOutputTokens": 512,
        });
        if constrain {
            generation["responseMimeType"] = serde_json::json!("application/json");
        }

        serde_json::json!({
            "systemInstruction": { "parts": [ { "text": SYSTEM_PROMPT } ] },
            "contents": [ {
                "role": "user",
                "parts": [ { "text": format!(
                    "Current time is {now} epoch seconds.\n\nUser request: {request}\n\nJSON:"
                ) } ]
            } ],
            "generationConfig": generation,
        })
    }

    /// Pull the model's text out of a Gemini response body.
    ///
    /// Separated from the transport so every malformed, truncated, empty,
    /// hostile and unexpected shape can be tested without a socket. Returns an
    /// error rather than a default: a response we cannot read must never
    /// become an action.
    pub fn extract_text(body: &str) -> Result<String, AgentError> {
        let parsed: serde_json::Value = serde_json::from_str(body)
            .map_err(|e| AgentError::BadOutput(format!("reply was not JSON: {e}")))?;

        // An API-level error carries no candidates. Surface its message, but
        // never the request that produced it.
        if let Some(msg) = parsed
            .get("error")
            .and_then(|e| e.get("message"))
            .and_then(|m| m.as_str())
        {
            return Err(AgentError::BadOutput(format!("the AI service refused: {msg}")));
        }

        parsed
            .get("candidates")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("content"))
            .and_then(|c| c.get("parts"))
            .and_then(|p| p.get(0))
            .and_then(|p| p.get("text"))
            .and_then(|t| t.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| AgentError::BadOutput("the AI service returned no answer".into()))
    }

    /// One outbound HTTPS request, retried only when the request provably did
    /// not reach the model.
    ///
    /// The distinction matters more than the retry does. A 429 (rate limited)
    /// or 503 (overloaded) is refused *before* inference: nothing was decided,
    /// nothing was acted on, and asking again is the same request, not a
    /// second one. Every other failure -- a timeout mid-flight, a connection
    /// reset, a 500 -- might mean the far side did something, so it is
    /// surfaced rather than repeated.
    ///
    /// Bounded at `MAX_ATTEMPTS` with exponential backoff, so a sustained
    /// outage fails in seconds instead of hammering a service that is already
    /// struggling.
    fn post(&self, payload: &serde_json::Value) -> Result<String, AgentError> {
        let body = serde_json::to_string(payload)
            .map_err(|e| AgentError::BadOutput(format!("could not encode request: {e}")))?;

        let mut backoff = INITIAL_BACKOFF;
        let mut last = String::new();

        for attempt in 1..=MAX_ATTEMPTS {
            let sent = self
                .agent
                .post(self.endpoint())
                .header("content-type", "application/json")
                // Header, never a query parameter. URLs end up in proxy logs,
                // crash dumps and shell history; headers are far less likely to.
                .header("x-goog-api-key", &self.api_key)
                .send(&body);

            match sent {
                Ok(mut resp) => {
                    return resp
                        .body_mut()
                        .with_config()
                        .limit(MAX_RESPONSE_BYTES)
                        .read_to_string()
                        .map_err(|e| AgentError::Unreachable(format!("unreadable reply: {e}")));
                }
                Err(e) => {
                    last = e.to_string();
                    if !is_retryable(&e) || attempt == MAX_ATTEMPTS {
                        break;
                    }
                    std::thread::sleep(backoff);
                    backoff *= 2;
                }
            }
        }

        Err(AgentError::Unreachable(format!(
            "AI service unavailable: {last}"
        )))
    }

    /// Decide with an explicit clock, so a temporal case is reproducible
    /// rather than dependent on the day the benchmark ran.
    pub fn decide_at(&self, ctx: &AgentContext, now: i64) -> Result<AgentAction, AgentError> {
        // Anything past the opening move is local. The cloud model is never
        // told what the search found, so it can never choose among results.
        if !ctx.history.is_empty() {
            return self.local.decide(ctx);
        }

        let payload = CloudLlmProvider::build_payload(&ctx.request, now, self.constrain);
        let raw = self.post(&payload)?;
        let text = CloudLlmProvider::extract_text(&raw)?;
        provider::parse_action(&text)
    }
}

impl AgentProvider for CloudLlmProvider {
    fn name(&self) -> &'static str {
        "cloud"
    }

    fn decide(&self, ctx: &AgentContext) -> Result<AgentAction, AgentError> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        self.decide_at(ctx, now)
    }
}
