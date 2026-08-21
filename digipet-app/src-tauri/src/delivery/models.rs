//! Delivery job, destination, and the guarded state machine.
//!
//! The whole point of the machine is that the visible behaviour and the real
//! filesystem operation cannot drift apart. The copy happens in exactly one
//! state -- `DeliveringFile` -- so "the cat brought this here" is true rather
//! than theatre: nothing is copied when the job is created, when the search
//! runs, or when the cat starts walking.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DeliveryStatus {
    Created,
    FileFound,
    CatGoingToFile,
    CatPickingUp,
    CatCarrying,
    CatGoingToDestination,
    CatDropping,
    DeliveringFile,
    Delivered,
    Failed,
    Cancelled,
}

impl DeliveryStatus {
    pub fn as_str(self) -> &'static str {
        use DeliveryStatus::*;
        match self {
            Created => "CREATED",
            FileFound => "FILE_FOUND",
            CatGoingToFile => "CAT_GOING_TO_FILE",
            CatPickingUp => "CAT_PICKING_UP",
            CatCarrying => "CAT_CARRYING",
            CatGoingToDestination => "CAT_GOING_TO_DESTINATION",
            CatDropping => "CAT_DROPPING",
            DeliveringFile => "DELIVERING_FILE",
            Delivered => "DELIVERED",
            Failed => "FAILED",
            Cancelled => "CANCELLED",
        }
    }

    pub fn parse(s: &str) -> Option<DeliveryStatus> {
        use DeliveryStatus::*;
        Some(match s {
            "CREATED" => Created,
            "FILE_FOUND" => FileFound,
            "CAT_GOING_TO_FILE" => CatGoingToFile,
            "CAT_PICKING_UP" => CatPickingUp,
            "CAT_CARRYING" => CatCarrying,
            "CAT_GOING_TO_DESTINATION" => CatGoingToDestination,
            "CAT_DROPPING" => CatDropping,
            "DELIVERING_FILE" => DeliveringFile,
            "DELIVERED" => Delivered,
            "FAILED" => Failed,
            "CANCELLED" => Cancelled,
            _ => return None,
        })
    }

    /// Terminal states accept no further transition, in either direction.
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            DeliveryStatus::Delivered | DeliveryStatus::Failed | DeliveryStatus::Cancelled
        )
    }

    /// The single successor in the happy path, if there is one.
    pub fn next(self) -> Option<DeliveryStatus> {
        use DeliveryStatus::*;
        Some(match self {
            Created => FileFound,
            FileFound => CatGoingToFile,
            CatGoingToFile => CatPickingUp,
            CatPickingUp => CatCarrying,
            CatCarrying => CatGoingToDestination,
            CatGoingToDestination => CatDropping,
            CatDropping => DeliveringFile,
            DeliveringFile => Delivered,
            _ => return None,
        })
    }

    /// Guard. Forward one step, or abort -- nothing else.
    ///
    /// Skipping ahead is rejected deliberately: jumping straight to
    /// `DeliveringFile` would copy a file the cat never appeared to fetch,
    /// which is the one behaviour this design exists to prevent.
    pub fn can_transition_to(self, to: DeliveryStatus) -> bool {
        if self.is_terminal() {
            return false;
        }
        if matches!(to, DeliveryStatus::Failed | DeliveryStatus::Cancelled) {
            return true;
        }
        self.next() == Some(to)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DeliveryOperation {
    /// The only operation for now. The original is never touched.
    Copy,
}

impl DeliveryOperation {
    pub fn as_str(self) -> &'static str {
        "COPY"
    }
    pub fn parse(s: &str) -> Option<DeliveryOperation> {
        (s == "COPY").then_some(DeliveryOperation::Copy)
    }
}

/// Where a delivery should end up.
///
/// Structural on purpose. The future agent picks a *kind* of destination; it
/// can never hand over a filesystem path, so there is no request it can make
/// that lands a file somewhere arbitrary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum DeliveryDestination {
    Desktop,
    /// Where the file should *appear*. The file itself still lands in the
    /// Desktop folder; this only decides where the cat drops it.
    ///
    /// `screen` currently supports 0 (primary) only. It is carried through the
    /// model rather than assumed everywhere so multi-monitor is a change in
    /// one place later.
    ScreenPosition {
        screen: u32,
        x: i32,
        y: i32,
    },
}

impl DeliveryDestination {
    pub fn screen(&self) -> u32 {
        match self {
            DeliveryDestination::Desktop => 0,
            DeliveryDestination::ScreenPosition { screen, .. } => *screen,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeliveryJob {
    pub delivery_id: String,
    pub file_id: String,
    pub destination: DeliveryDestination,
    pub operation: DeliveryOperation,
    pub status: DeliveryStatus,
    /// Only set once the file actually exists at the destination.
    pub delivered_path: Option<String>,
    pub error: Option<String>,
    pub created_at: i64,
    pub updated_at: i64,
}

/// What the mock agent (and later the real one) reports back.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "outcome", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum FetchOutcome {
    /// A single confident candidate; a job was created.
    Started {
        delivery_id: String,
        file_id: String,
        name: String,
    },
    /// Several plausible candidates. The agent must ask, never guess.
    NeedsClarification {
        candidates: Vec<crate::files::models::FileMeta>,
    },
    NotFound,
}

#[derive(Debug, Clone)]
pub struct ResolvedDestination {
    /// Directory the file is written into.
    pub dir: PathBuf,
    /// Where on screen the cat walks to drop it.
    pub drop_x: i32,
}
