//! Project detection: which indexed directories look like code projects.
//!
//! Metadata only. Nothing here reads a manifest's contents or runs a build
//! tool.

pub mod detector;
pub mod models;

#[cfg(test)]
mod tests;
