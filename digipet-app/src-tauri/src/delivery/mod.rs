//! Delivery: turning a file_id into a file that physically arrives somewhere.
//!
//! Owns the delivery state machine and the filesystem operation. It does not
//! own movement -- the platform does -- and it does not own search or the
//! index -- `files/` does.

pub mod filesystem;
pub mod manager;
pub mod mock_agent;
pub mod models;

#[cfg(test)]
mod tests;
