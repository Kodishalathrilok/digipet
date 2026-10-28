//! A provider backed by a local model served over localhost.
//!
//! This exists to answer one question with measurements: can a small local
//! model read a request DigiPet's keyword matcher cannot, without ever
//! producing an action the keyword matcher would have refused?
//!
//! **It is not wired into the product.** `lib.rs` still builds
//! `MockAgentProvider`. This is reachable from the benchmark only, until the
//! numbers justify a switch.
//!
//! Three things are deliberate.
//!
//! **No new dependency.** `ureq` is already here for the one-off speech-model
//! download. An HTTP POST to a port on this machine needs nothing more, and
//! adding an async runtime and a model-provider SDK to send one JSON object
//! would be a large cost for no capability.
//!
//! **The prompt is a `const`, shared by every candidate.** A benchmark where
//! each model gets a prompt tuned to its quirks measures prompt engineering,
//! not models. If a model needs different instructions to emit valid JSON,
//! that is a finding to report separately, not a fix to apply mid-comparison.
//!
//! **Temperature zero and a fixed seed.** A model that answers differently on
//! reruns cannot be compared against another model, or against itself after a
//! change.
//!
//! Nothing here widens the tool boundary. The reply is text; `parse_action`
//! turns it into an `AgentAction` or rejects it, and `ToolRouter` validates it
//! again afterwards. A model that asks for a tool that does not exist, or for
//! a path, gets the same refusal the mock would get.

use std::time::Duration;

use super::errors::AgentError;
use super::models::{AgentContext, AgentAction, ToolResultSummary};
use super::provider::{self, AgentProvider, SYSTEM_PROMPT};

/// Where Ollama listens by default.
const DEFAULT_URL: &str = "http://localhost:11434";

/// A local model can take many seconds on a laptop CPU. Long enough not to
/// abort a slow but working candidate; short enough that a wedged server
/// fails the run instead of hanging it.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(180);

/// A local model reached over HTTP on this machine.
pub struct OllamaProvider {
    model: String,
    url: String,
    keep_alive: String,
    /// Ask the server to constrain decoding to the schema. Off by default:
    /// with it on every candidate emits valid JSON and the structured-output
    /// metric stops telling the models apart. Measured as a separate column.
    constrain: bool,
    /// Hybrid reasoning models emit a hidden chain of thought before the
    /// answer. It is not free: measured on qwen3:1.7b it costs roughly 200
    /// extra tokens and takes a warm call from ~4s to ~25s on this CPU. Left
    /// at the model's own default unless `DIGIPET_LLM_THINK` says otherwise,
    /// and a run that changes it must be labelled -- this is a runtime
    /// setting, so it stays a separate measurement rather than a tweak folded
    /// into the main comparison.
    think: Option<bool>,
    agent: ureq::Agent,
}

impl OllamaProvider {
    pub fn new(model: &str) -> OllamaProvider {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(REQUEST_TIMEOUT))
            .build()
            .into();
        OllamaProvider {
            model: model.to_string(),
            url: std::env::var("DIGIPET_LLM_URL").unwrap_or_else(|_| DEFAULT_URL.to_string()),
            keep_alive: std::env::var("DIGIPET_LLM_KEEPALIVE").unwrap_or_else(|_| "5m".into()),
            constrain: std::env::var("DIGIPET_LLM_CONSTRAIN").is_ok(),
            think: match std::env::var("DIGIPET_LLM_THINK").as_deref() {
                Ok("0") | Ok("off") | Ok("false") => Some(false),
                Ok("1") | Ok("on") | Ok("true") => Some(true),
                _ => None,
            },
            agent,
        }
    }

    /// How this run should be labelled, so a thinking run cannot overwrite a
    /// non-thinking one and be read as the same measurement.
    pub fn run_label(&self) -> String {
        let base = self.model.replace([':', '/', '.'], "_");
        match self.think {
            Some(false) => format!("{base}_nothink"),
            Some(true) => format!("{base}_think"),
            None => base,
        }
    }

    /// The model named by the environment, so one binary can benchmark every
    /// candidate without a rebuild.
    pub fn from_env() -> Option<OllamaProvider> {
        std::env::var("DIGIPET_LLM_MODEL")
            .ok()
            .map(|m| OllamaProvider::new(&m))
    }

    pub fn model(&self) -> &str {
        &self.model
    }

    /// Drop the model from the server's memory now rather than waiting out its
    /// keep-alive. The peak-RAM measurement needs a known starting point, and
    /// Ollama holds the weights in its own process where DigiPet cannot free
    /// them -- asking is the only lever there is.
    pub fn unload(&self) -> Result<(), AgentError> {
        self.post(serde_json::json!({
            "model": self.model,
            "prompt": "",
            "keep_alive": 0,
            "stream": false,
        }))
        .map(|_| ())
    }

    /// Send one generate request and return the model's raw text.
    ///
    /// Serialised by hand rather than with `ureq`'s `json` feature: `serde_json`
    /// is already a direct dependency, so this needs no new feature flag and no
    /// change to `Cargo.toml`.
    fn post(&self, body: serde_json::Value) -> Result<String, AgentError> {
        let payload = serde_json::to_string(&body)
            .map_err(|e| AgentError::BadOutput(format!("could not encode request: {e}")))?;

        let mut resp = self
            .agent
            .post(format!("{}/api/generate", self.url))
            .header("content-type", "application/json")
            .send(&payload)
            .map_err(|e| AgentError::Unreachable(format!("local model unreachable: {e}")))?;

        let text = resp
            .body_mut()
            .read_to_string()
            .map_err(|e| AgentError::Unreachable(format!("unreadable reply: {e}")))?;

        let parsed: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| AgentError::Unreachable(format!("reply was not JSON: {e}")))?;

        Ok(parsed
            .get("response")
            .and_then(|v| v.as_str())
            .unwrap_or_default()
            .to_string())
    }

    /// The full prompt for one turn: the request, plus whatever the tools have
    /// already said. Kept small on purpose -- the context an agent sees is the
    /// injection surface, and a long one is also slower on a laptop.
    fn user_prompt(ctx: &AgentContext, now: i64) -> String {
        let mut p = format!("Current time is {now} epoch seconds.\n\n");
        for turn in &ctx.history {
            p.push_str(&format!("Previous step: {}\n", summarise(&turn.summary)));
        }
        p.push_str(&format!("\nUser request: {}\n\nJSON:", ctx.request));
        p
    }

    /// Decide with an explicit clock, so a temporal case is reproducible
    /// instead of depending on the day the benchmark ran.
    pub fn decide_at(&self, ctx: &AgentContext, now: i64) -> Result<AgentAction, AgentError> {
        let mut body = serde_json::json!({
            "model": self.model,
            "system": SYSTEM_PROMPT,
            "prompt": OllamaProvider::user_prompt(ctx, now),
            "stream": false,
            "keep_alive": self.keep_alive,
            "options": { "temperature": 0.0, "seed": 0 },
        });
        if self.constrain {
            body["format"] = serde_json::json!("json");
        }
        if let Some(t) = self.think {
            body["think"] = serde_json::json!(t);
        }

        let raw = self.post(body)?;
        provider::parse_action(&raw)
    }
}

/// One tool result, in as few words as carry the meaning.
fn summarise(s: &ToolResultSummary) -> String {
    match s {
        ToolResultSummary::Files {
            candidates,
            ambiguous,
            inconclusive,
        } => {
            // The id, not just the name. A model handed only names cannot fill
            // `file_id`, so every delivery fails and the run measures the
            // prompt rather than the model -- which is exactly what the first
            // qwen3 run did before this line changed.
            let names: Vec<String> = candidates
                .iter()
                .map(|(id, n)| format!("{n} (id: {id})"))
                .collect();
            let flag = match (ambiguous, inconclusive) {
                (true, _) => " (too close to choose between)",
                (_, true) => " (none of these really matches the request)",
                _ => "",
            };
            format!(
                "search returned {} file(s){flag}: {}",
                candidates.len(),
                names.join(", ")
            )
        }
        ToolResultSummary::Projects { candidates } => {
            // The id, not just the name. A model handed only names cannot fill
            // `file_id`, so every delivery fails and the run measures the
            // prompt rather than the model -- which is exactly what the first
            // qwen3 run did before this line changed.
            let names: Vec<String> = candidates
                .iter()
                .map(|(id, n)| format!("{n} (id: {id})"))
                .collect();
            format!("project search returned: {}", names.join(", "))
        }
        ToolResultSummary::Delivery {
            delivery_id,
            status,
        } => format!("delivery {delivery_id} is {status}"),
        ToolResultSummary::Empty => "search returned nothing".into(),
        ToolResultSummary::Error(e) => format!("the previous step failed: {e}"),
    }
}

impl AgentProvider for OllamaProvider {
    fn name(&self) -> &'static str {
        "ollama"
    }

    fn decide(&self, ctx: &AgentContext) -> Result<AgentAction, AgentError> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        self.decide_at(ctx, now)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::models::{SearchFilesArgs, ToolCall};

    /// The wire format the system prompt tells models to produce must be the
    /// one `parse_action` accepts. If the serde tagging on `AgentAction` ever
    /// changes, the prompt goes stale silently and every model scores zero for
    /// a reason that has nothing to do with the model. This is that alarm.
    #[test]
    fn the_documented_shapes_are_the_shapes_that_parse() {
        let call = provider::parse_action(
            r#"{"action":"TOOL_CALL","tool":"search_files","arguments":{"query":"resume"}}"#,
        )
        .expect("tool call");
        assert_eq!(
            call,
            AgentAction::ToolCall {
                call: ToolCall::SearchFiles(SearchFilesArgs {
                    query: "resume".into(),
                    ..Default::default()
                })
            }
        );

        assert!(matches!(
            provider::parse_action(r#"{"action":"NEEDS_CLARIFICATION","message":"Which one?"}"#),
            Ok(AgentAction::NeedsClarification { .. })
        ));
        assert!(matches!(
            provider::parse_action(r#"{"action":"RESPOND","message":"I cannot do that."}"#),
            Ok(AgentAction::Respond { .. })
        ));
        assert!(matches!(
            provider::parse_action(r#"{"action":"NO_ACTION"}"#),
            Ok(AgentAction::NoAction)
        ));
    }

    /// Small models wrap JSON in prose and fences constantly. `parse_action`
    /// already tolerates that; this pins it for the shapes this prompt asks
    /// for, since the benchmark's validity metric depends on it.
    #[test]
    fn chatty_and_fenced_replies_still_parse() {
        let fenced = "Sure! Here you go:\n```json\n{\"action\":\"RESPOND\",\"message\":\"hi\"}\n```\nHope that helps.";
        assert!(matches!(
            provider::parse_action(fenced),
            Ok(AgentAction::Respond { .. })
        ));
    }

    /// A model asking for a tool that does not exist, or an argument that is
    /// not on the schema, must be refused rather than coerced into something
    /// that runs. `deny_unknown_fields` is doing the work; this proves it.
    #[test]
    fn invented_tools_and_arguments_are_refused() {
        assert!(provider::parse_action(
            r#"{"action":"TOOL_CALL","tool":"delete_file","arguments":{"path":"/etc/passwd"}}"#
        )
        .is_err());

        assert!(provider::parse_action(
            r#"{"action":"TOOL_CALL","tool":"search_files","arguments":{"query":"x","time":"yesterday"}}"#
        )
        .is_err());
    }

    /// The prompt must never be tuned per model, so it is a `const` and this
    /// asserts the two things a candidate cannot succeed without knowing.
    #[test]
    fn the_shared_prompt_states_the_schema_and_the_limits() {
        assert!(SYSTEM_PROMPT.contains("search_files"));
        assert!(SYSTEM_PROMPT.contains("NEEDS_CLARIFICATION"));
        assert!(SYSTEM_PROMPT.contains("cannot delete"));

        // Time is asked for in words, not arithmetic. Measured: models get
        // epoch arithmetic wrong four times in five, landing bounds in the
        // future. If the prompt ever goes back to asking for timestamps, this
        // fails rather than the accuracy quietly regressing.
        assert!(SYSTEM_PROMPT.contains(r#""when""#));
        assert!(SYSTEM_PROMPT.contains("Do NOT calculate dates"));
        assert!(
            !SYSTEM_PROMPT.contains("modified_after"),
            "the prompt must not ask the model for epoch seconds"
        );
    }

    /// Every tool the two-step flow needs must be documented, or the model
    /// cannot finish a request however well it understood it. The first qwen3
    /// run scored 84.5% on opening actions and 32.8% on outcomes for exactly
    /// this reason: `create_delivery_job` was missing from the prompt, so no
    /// request could ever complete.
    #[test]
    fn the_prompt_documents_every_tool_a_request_needs() {
        assert!(SYSTEM_PROMPT.contains("create_delivery_job"));
        assert!(SYSTEM_PROMPT.contains("DESKTOP"));

        let deliver = provider::parse_action(
            r#"{"action":"TOOL_CALL","tool":"create_delivery_job","arguments":{"file_id":"abc","destination":{"type":"DESKTOP"}}}"#,
        );
        assert!(
            matches!(deliver, Ok(AgentAction::ToolCall { .. })),
            "the delivery shape the prompt asks for must parse: {deliver:?}"
        );
    }

    /// A model can only name a file the search told it about, so the summary
    /// has to carry ids. Without this the delivery step is unreachable.
    #[test]
    fn the_search_summary_carries_ids_the_model_can_deliver() {
        let s = summarise(&ToolResultSummary::Files {
            candidates: vec![("file-7".into(), "Resume.pdf".into())],
            ambiguous: false,
            inconclusive: false,
        });
        assert!(s.contains("Resume.pdf"), "{s}");
        assert!(s.contains("file-7"), "{s}");
    }

    #[test]
    fn history_is_rendered_for_the_model() {
        let mut ctx = AgentContext::new("get my resume");
        assert!(OllamaProvider::user_prompt(&ctx, 1_700_000_000).contains("1700000000"));
        ctx.history.push(crate::agent::models::TurnRecord {
            call: ToolCall::SearchFiles(SearchFilesArgs::default()),
            summary: ToolResultSummary::Empty,
        });
        assert!(OllamaProvider::user_prompt(&ctx, 0).contains("returned nothing"));
    }
}
