//! Index progress, shared between the indexer thread and the command thread.
//!
//! Atomics rather than a mutex around the whole struct: the indexer bumps
//! counters constantly and a reader must never be able to stall it. Reading
//! produces a consistent-enough snapshot for a progress display; it is not a
//! transactional view and does not need to be.

use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex};

use super::models::{now_secs, IndexState, IndexStatus};

#[derive(Default)]
struct Inner {
    state: AtomicU8,
    roots: AtomicU64,
    files_seen: AtomicU64,
    dirs_seen: AtomicU64,
    indexed: AtomicU64,
    skipped: AtomicU64,
    errors: AtomicU64,
    started_at: AtomicI64,
    finished_at: AtomicI64,
    cancelled: AtomicBool,
    last_error: Mutex<Option<String>>,
}

#[derive(Clone, Default)]
pub struct StatusHandle(Arc<Inner>);

const NOT_STARTED: u8 = 0;
const INDEXING: u8 = 1;
const COMPLETE: u8 = 2;
const FAILED: u8 = 3;

impl StatusHandle {
    pub fn new() -> StatusHandle {
        StatusHandle::default()
    }

    pub fn begin(&self) {
        self.0.state.store(INDEXING, Ordering::Release);
        self.0.started_at.store(now_secs(), Ordering::Release);
        self.0.finished_at.store(0, Ordering::Release);
        for c in [
            &self.0.files_seen,
            &self.0.dirs_seen,
            &self.0.indexed,
            &self.0.skipped,
            &self.0.errors,
        ] {
            c.store(0, Ordering::Release);
        }
    }

    pub fn finish(&self) {
        // A scan that hit errors but still completed is Complete with a
        // non-zero error count -- Failed is reserved for "did not finish".
        if self.0.state.load(Ordering::Acquire) == INDEXING {
            self.0.state.store(COMPLETE, Ordering::Release);
        }
        self.0.finished_at.store(now_secs(), Ordering::Release);
    }

    pub fn fail(&self, msg: &str) {
        self.0.state.store(FAILED, Ordering::Release);
        self.0.finished_at.store(now_secs(), Ordering::Release);
        *self.0.last_error.lock().unwrap() = Some(msg.to_string());
    }

    pub fn set_roots(&self, n: usize) {
        self.0.roots.store(n as u64, Ordering::Release);
    }
    pub fn file_seen(&self) {
        self.0.files_seen.fetch_add(1, Ordering::Relaxed);
    }
    pub fn dir_seen(&self) {
        self.0.dirs_seen.fetch_add(1, Ordering::Relaxed);
    }
    pub fn indexed(&self, n: u64) {
        self.0.indexed.fetch_add(n, Ordering::Relaxed);
    }
    pub fn skip(&self) {
        self.0.skipped.fetch_add(1, Ordering::Relaxed);
    }
    pub fn error(&self, msg: &str) {
        self.0.errors.fetch_add(1, Ordering::Relaxed);
        *self.0.last_error.lock().unwrap() = Some(msg.to_string());
    }

    pub fn cancel(&self) {
        self.0.cancelled.store(true, Ordering::Release);
    }
    pub fn cancelled(&self) -> bool {
        self.0.cancelled.load(Ordering::Acquire)
    }

    pub fn snapshot(&self) -> IndexStatus {
        let z = |v: i64| if v == 0 { None } else { Some(v) };
        IndexStatus {
            state: match self.0.state.load(Ordering::Acquire) {
                INDEXING => IndexState::Indexing,
                COMPLETE => IndexState::Complete,
                FAILED => IndexState::Failed,
                _ => IndexState::NotStarted,
            },
            roots: self.0.roots.load(Ordering::Relaxed) as usize,
            files_seen: self.0.files_seen.load(Ordering::Relaxed),
            directories_seen: self.0.dirs_seen.load(Ordering::Relaxed),
            files_indexed: self.0.indexed.load(Ordering::Relaxed),
            skipped: self.0.skipped.load(Ordering::Relaxed),
            errors: self.0.errors.load(Ordering::Relaxed),
            started_at: z(self.0.started_at.load(Ordering::Acquire)),
            finished_at: z(self.0.finished_at.load(Ordering::Acquire)),
            last_error: self.0.last_error.lock().unwrap().clone(),
        }
    }
}

#[allow(dead_code)]
const _: () = {
    // NOT_STARTED is the Default for AtomicU8, which is what makes
    // StatusHandle::default() report NotStarted without extra wiring.
    assert!(NOT_STARTED == 0);
};
