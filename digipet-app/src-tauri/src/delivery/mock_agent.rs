//! A deterministic stand-in for the future AI agent.
//!
//! No model, no API, no network. It exists to prove the pipeline from a phrase
//! to a file on the desktop works end to end before any of that is introduced,
//! and to pin down the behaviour the real agent must copy.
//!
//! The important part is what it refuses to do: when the search reports
//! ambiguity it returns NEEDS_CLARIFICATION rather than taking the top hit. A
//! voice agent that guesses between two similarly-named files will eventually
//! deliver the wrong one, and the user will have no idea why.

use std::sync::{Arc, Mutex};

use super::manager::DeliveryManager;
use super::models::{DeliveryDestination, DeliveryOperation, FetchOutcome};
use crate::files::db::Db;
use crate::files::search::{search_files, SearchQuery};

/// "Fetch my resume" -> search, judge, and start a delivery only if confident.
pub fn fetch(
    manager: &Arc<DeliveryManager>,
    db: &Arc<Mutex<Db>>,
    query: &str,
    destination: DeliveryDestination,
) -> Result<FetchOutcome, String> {
    let results = {
        let d = db.lock().unwrap();
        search_files(
            &d.conn,
            &SearchQuery {
                query: query.to_string(),
                // Directories are not deliverable, so they must not be offered
                // as candidates or create false ambiguity.
                is_directory: Some(false),
                limit: Some(5),
                ..Default::default()
            },
        )
        .map_err(|e| e.to_string())?
    };

    if results.results.is_empty() {
        return Ok(FetchOutcome::NotFound);
    }
    if results.ambiguous {
        return Ok(FetchOutcome::NeedsClarification {
            candidates: results.results.into_iter().map(|h| h.meta).collect(),
        });
    }

    let top = &results.results[0];
    let job = manager.create(&top.meta.file_id, destination, DeliveryOperation::Copy)?;
    manager.start(&job.delivery_id)?;
    Ok(FetchOutcome::Started {
        delivery_id: job.delivery_id,
        file_id: top.meta.file_id.clone(),
        name: top.meta.name.clone(),
    })
}
