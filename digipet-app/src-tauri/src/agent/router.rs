//! The trusted boundary.
//!
//! Everything an agent proposes passes through here, and nothing else reaches
//! the index, the filesystem or the delivery manager. The router's job is to
//! be boring and suspicious: confirm the tool is on the allowlist, confirm the
//! arguments deserialise into their typed form, then hand off to a subsystem
//! that already knows how to do the work safely.
//!
//! The router grants no new capability. Every path through it is one the
//! deterministic system supported before any agent existed -- `search_files`,
//! `DeliveryManager::create`, and so on, each of which still performs its own
//! validation. If the router were removed, nothing would become *safer*; if
//! the validation inside those subsystems were removed, the router alone would
//! not save us. Defence in depth, both layers load-bearing.

use std::sync::{Arc, Mutex};

use super::errors::ToolError;
use super::models::{AgentAction, ToolCall, ToolResult, ToolResultSummary};
use super::tools::{self, ToolName};
use crate::delivery::manager::DeliveryManager;
use crate::files::db::Db;
use crate::files::search::{get_file_metadata, search_files, SearchQuery};
use crate::projects::detector::search_projects;
use crate::projects::models::ProjectMeta;

/// Upper bound on tool calls per user request.
///
/// A provider that keeps calling tools -- refining a search that never
/// satisfies it -- must not be able to run indefinitely on a laptop battery.
/// Eight is comfortably more than any legitimate flow here needs; the longest
/// real one is search, then create_delivery_job.
pub const MAX_AGENT_STEPS: usize = 8;

/// Results are capped before they reach the agent. A model handed 200 file
/// names will pick a worse one than a model handed 10, and a long list is also
/// a long injection surface.
const MAX_RESULTS: usize = 10;

pub struct ToolRouter {
    db: Arc<Mutex<Db>>,
    delivery: Arc<DeliveryManager>,
}

impl ToolRouter {
    pub fn new(db: Arc<Mutex<Db>>, delivery: Arc<DeliveryManager>) -> Arc<ToolRouter> {
        Arc::new(ToolRouter { db, delivery })
    }

    /// Parse an untrusted `{"tool": ..., "arguments": {...}}` payload.
    ///
    /// This is the actual entry point for model output. The name is checked
    /// against the allowlist *before* deserialisation so that an unknown tool
    /// reports as unknown rather than as a confusing serde error, and so the
    /// rejection reason is unambiguous in the log.
    #[allow(dead_code)] // the JSON seam for a text-emitting provider; see parse_action
    pub fn parse_call(raw: &serde_json::Value) -> Result<ToolCall, ToolError> {
        let name = raw
            .get("tool")
            .and_then(|v| v.as_str())
            .ok_or_else(|| ToolError::MalformedArguments("missing 'tool'".into()))?;

        if ToolName::parse(name).is_none() {
            return Err(ToolError::UnknownTool(name.to_string()));
        }
        serde_json::from_value::<ToolCall>(raw.clone())
            .map_err(|e| ToolError::MalformedArguments(e.to_string()))
    }

    pub fn execute(&self, call: &ToolCall) -> Result<ToolResult, ToolError> {
        match call {
            ToolCall::SearchFiles(a) => {
                if a.query.trim().is_empty()
                    && a.extension.is_none()
                    && a.modified_after.is_none()
                    && a.modified_before.is_none()
                    && a.when.is_none()
                {
                    return Err(ToolError::MalformedArguments(
                        "search needs a query or a filter".into(),
                    ));
                }
                // The model says *when* in words; the clock lives here. An
                // unrecognised expression resolves to nothing, which leaves the
                // action carrying no bound for the constraint guard to find --
                // a question, rather than an invented window.
                let resolved = a
                    .when
                    .as_deref()
                    .and_then(|w| super::when::resolve(w, crate::files::models::now_secs()));
                let (when_after, when_before, prefer_recent) = match resolved {
                    Some(super::when::Resolved::Window { after, before }) => (after, before, false),
                    Some(super::when::Resolved::Newest) => (None, None, true),
                    None => (None, None, false),
                };

                let res = {
                    let db = self.db.lock().map_err(|_| poisoned())?;
                    search_files(
                        &db.conn,
                        &SearchQuery {
                            // Local concept normalisation, before retrieval and
                            // never inside it. Ranking, the coverage floor and
                            // the ambiguity margin all see a query with the
                            // describing words removed and known synonyms in
                            // their filename form -- and are otherwise exactly
                            // as they were measured.
                            query: crate::files::concept::normalize(&a.query),
                            extension: a.extension.clone(),
                            // An explicit epoch still wins if a model sends
                            // one, but nothing asks it to any more.
                            modified_after: a.modified_after.or(when_after),
                            modified_before: a.modified_before.or(when_before),
                            prefer_recent,
                            // A directory cannot be delivered, so it must not
                            // be offered as a candidate or create false
                            // ambiguity between it and the file inside it.
                            is_directory: Some(false),
                            limit: Some(a.limit.unwrap_or(MAX_RESULTS).min(MAX_RESULTS)),
                        },
                    )
                    .map_err(|e| ToolError::Unavailable(e.to_string()))?
                };
                Ok(ToolResult::Files {
                    ambiguous: res.ambiguous,
                    inconclusive: res.inconclusive,
                    results: res.results.into_iter().map(|h| h.meta).collect(),
                })
            }

            ToolCall::SearchProjects(a) => {
                let found = {
                    let db = self.db.lock().map_err(|_| poisoned())?;
                    search_projects(
                        &db.conn,
                        &a.query,
                        a.limit.unwrap_or(MAX_RESULTS).min(MAX_RESULTS),
                    )
                    .map_err(|e| ToolError::Unavailable(e.to_string()))?
                };
                Ok(ToolResult::Projects {
                    results: found.iter().map(ProjectMeta::from).collect(),
                })
            }

            ToolCall::GetFileMetadata(a) => {
                let file = {
                    let db = self.db.lock().map_err(|_| poisoned())?;
                    get_file_metadata(&db.conn, &a.file_id)
                        .map_err(|e| ToolError::Unavailable(e.to_string()))?
                };
                Ok(ToolResult::File { file })
            }

            ToolCall::CreateDeliveryJob(a) => {
                // `create` re-resolves the file_id against the index and then
                // revalidates the resolved path against the roots, so a stale
                // or fabricated id fails here rather than copying anything.
                let job = self
                    .delivery
                    .create(&a.file_id, a.destination, a.operation)
                    .map_err(ToolError::Rejected)?;
                let job = self
                    .delivery
                    .start(&job.delivery_id)
                    .map_err(ToolError::Rejected)?;
                Ok(ToolResult::Delivery {
                    delivery_id: job.delivery_id,
                    status: job.status.as_str().to_string(),
                })
            }

            ToolCall::GetDeliveryJob(a) => {
                let job = self
                    .delivery
                    .get(&a.delivery_id)
                    .ok_or_else(|| ToolError::NotFound("delivery".into()))?;
                Ok(ToolResult::Delivery {
                    delivery_id: job.delivery_id,
                    status: job.status.as_str().to_string(),
                })
            }

            ToolCall::CancelDelivery(a) => {
                let job = self
                    .delivery
                    .cancel(&a.delivery_id)
                    .map_err(ToolError::Rejected)?;
                Ok(ToolResult::Delivery {
                    delivery_id: job.delivery_id,
                    status: job.status.as_str().to_string(),
                })
            }
        }
    }

    /// Run a call and record it, in the form the agent is allowed to see.
    pub fn execute_summarized(
        &self,
        call: &ToolCall,
    ) -> (Result<ToolResult, ToolError>, ToolResultSummary) {
        let result = self.execute(call);
        let summary = summarize(&result);
        (result, summary)
    }
}

/// A poisoned index mutex means an indexer thread panicked. Report it as a
/// subsystem outage rather than panicking the agent thread too.
fn poisoned() -> ToolError {
    ToolError::Unavailable("the file index is not available".into())
}

/// Compress a result into what the agent may reason over: ids and names only.
pub fn summarize(result: &Result<ToolResult, ToolError>) -> ToolResultSummary {
    match result {
        Err(e) => ToolResultSummary::Error(e.to_string()),
        Ok(ToolResult::Files {
            results,
            ambiguous,
            inconclusive,
        }) => {
            if results.is_empty() {
                ToolResultSummary::Empty
            } else {
                ToolResultSummary::Files {
                    candidates: results
                        .iter()
                        .map(|m| (m.file_id.clone(), m.name.clone()))
                        .collect(),
                    ambiguous: *ambiguous,
                    inconclusive: *inconclusive,
                }
            }
        }
        Ok(ToolResult::Projects { results }) => {
            if results.is_empty() {
                ToolResultSummary::Empty
            } else {
                ToolResultSummary::Projects {
                    candidates: results
                        .iter()
                        .map(|p| (p.project_id.clone(), p.name.clone()))
                        .collect(),
                }
            }
        }
        Ok(ToolResult::File { file }) => match file {
            None => ToolResultSummary::Empty,
            Some(m) => ToolResultSummary::Files {
                candidates: vec![(m.file_id.clone(), m.name.clone())],
                ambiguous: false,
                // A metadata lookup by id answers exactly what was asked.
                inconclusive: false,
            },
        },
        Ok(ToolResult::Delivery {
            delivery_id,
            status,
        }) => ToolResultSummary::Delivery {
            delivery_id: delivery_id.clone(),
            status: status.clone(),
        },
    }
}

/// Second check on a provider's chosen action.
///
/// Redundant with `parse_call` for anything that arrived as JSON, and that is
/// the point: a provider implemented in Rust builds an `AgentAction` directly
/// and never passes through the parser, so the allowlist check must also exist
/// on this path.
pub fn validate_action(action: &AgentAction) -> Result<(), ToolError> {
    match action {
        AgentAction::ToolCall { call } => {
            let n = call.name();
            if tools::ALL.contains(&n) {
                Ok(())
            } else {
                Err(ToolError::UnknownTool(n.as_str().into()))
            }
        }
        _ => Ok(()),
    }
}
