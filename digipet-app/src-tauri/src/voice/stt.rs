//! The speech-to-text seam, and the rule for choosing an implementation.
//!
//! One trait, two objects: a provider that can be asked to start listening,
//! and a session that owns one period of listening and yields one transcript.
//! Splitting them is what makes push-to-talk expressible -- the session exists
//! for exactly as long as the user holds the control, and consuming it
//! releases the microphone.
//!
//! Nothing above this line knows which engine is running:
//!
//! ```text
//! Whisper  (primary -- local, accurate, needs a model file)
//!    v  falls back to
//! SAPI     (built into Windows, no download, less accurate)
//!    v  falls back to
//! Unavailable  (reports why, rather than the feature vanishing)
//! ```
//!
//! No audio ever leaves the machine on any of these paths. Both real
//! implementations run locally; a provider that posted audio to a server would
//! be a violation of the design, not a configuration option.

use std::sync::Arc;

use super::models::{Transcript, VoiceError};

pub trait SttProvider: Send + Sync {
    fn name(&self) -> &'static str;

    /// Cheap pre-flight, so the UI can grey out the talk button rather than
    /// failing on press. Must not open the microphone.
    fn check(&self) -> Result<(), VoiceError>;

    /// Open the microphone and begin recognising.
    fn start(&self) -> Result<Box<dyn SttSession>, VoiceError>;

    /// Which model is loaded, where that means anything.
    fn model_name(&self) -> Option<String> {
        None
    }
}

pub trait SttSession: Send {
    /// Stop capturing and return what was said.
    ///
    /// Takes `Box<Self>` so the session is consumed: there is no way to use a
    /// finished session, and no way to leave the microphone open by forgetting
    /// to close it.
    fn finish(self: Box<Self>) -> Result<Transcript, VoiceError>;

    /// Abandon the session without producing a transcript.
    fn cancel(self: Box<Self>);

    /// True once the session has recorded all it is going to.
    ///
    /// The duration cap stops the microphone, but something still has to
    /// notice and transcribe. A UI holding the talk control polls this and
    /// releases on its own; without it the cap would silently truncate a long
    /// utterance and wait for a release that might be a minute away.
    fn is_complete(&self) -> bool {
        false
    }
}

// ------------------------------------------------------------------ choosing

/// Which implementation to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    Whisper,
    Sapi,
    Unavailable,
}

/// The selection rule, with the platform factored out so it can be tested.
///
/// The probes are closures, and that is load-bearing rather than tidy. Probing
/// SAPI is not free: `check` creates the shared recogniser, which starts
/// `sapisvr.exe` and leaves roughly 85 MB resident for the rest of the session.
/// An earlier version took two `bool`s, which forced both probes to run before
/// a decision -- so every launch paid for the SAPI service even when Whisper
/// was going to win. Taking closures makes the fallback genuinely lazy, and
/// lets a test assert that the SAPI probe is never called on the happy path.
///
/// An explicit preference is honoured if that provider works, and otherwise
/// falls through: asking for Whisper on a machine with no model should still
/// leave the user able to talk to the cat.
pub fn choose(
    preference: Option<&str>,
    whisper_ok: impl FnOnce() -> bool,
    sapi_ok: impl FnOnce() -> bool,
) -> Choice {
    match preference.map(str::trim).filter(|p| !p.is_empty()) {
        Some(p) if p.eq_ignore_ascii_case("sapi") => {
            if sapi_ok() {
                Choice::Sapi
            } else if whisper_ok() {
                Choice::Whisper
            } else {
                Choice::Unavailable
            }
        }
        // Anything else named, including "whisper", means the default order.
        // An unrecognised value is not an error worth refusing to start over.
        _ => {
            if whisper_ok() {
                Choice::Whisper
            } else if sapi_ok() {
                Choice::Sapi
            } else {
                Choice::Unavailable
            }
        }
    }
}

/// The result of selection: what to use, and what went wrong on the way.
pub struct Selection {
    pub provider: Arc<dyn SttProvider>,
    pub choice: Choice,
    /// Why Whisper was skipped, when it was. Shown to the user, because
    /// "the model is not installed" is an actionable message and silently
    /// running the worse engine is not.
    pub whisper_error: Option<String>,
    pub reason: Option<String>,
}

/// Build the real provider for this machine.
///
/// `DIGIPET_STT=sapi` forces the fallback; `DIGIPET_STT=whisper` is the
/// default and is accepted for symmetry.
pub fn select() -> Selection {
    let preference = std::env::var("DIGIPET_STT").ok();

    // Each provider is built at most once, inside its probe, and the built
    // value is stashed for the winner to take. `choose` decides the order and
    // stops as soon as one succeeds, so on the common path -- model installed,
    // Whisper wins -- the SAPI arm never runs and `sapisvr.exe` never starts.
    let mut whisper_slot: Option<Arc<dyn SttProvider>> = None;
    let mut sapi_slot: Option<Arc<dyn SttProvider>> = None;
    let mut whisper_error: Option<String> = None;
    let mut sapi_error: Option<String> = None;

    let choice = choose(
        preference.as_deref(),
        || {
            // Building a WhisperStt does not load the model -- it checks the
            // file exists and is plausible, which is a stat and four bytes.
            match build_whisper() {
                Ok(p) => {
                    whisper_slot = Some(p);
                    true
                }
                Err(e) => {
                    whisper_error = Some(e.to_string());
                    false
                }
            }
        },
        || {
            // This one is expensive: `check` creates the shared recogniser.
            match build_sapi() {
                Ok(p) => {
                    sapi_slot = Some(p);
                    true
                }
                Err(e) => {
                    sapi_error = Some(e.to_string());
                    false
                }
            }
        },
    );

    match choice {
        Choice::Whisper => Selection {
            provider: whisper_slot.expect("choose() returns Whisper only when its probe succeeded"),
            choice,
            whisper_error,
            reason: None,
        },
        Choice::Sapi => Selection {
            provider: sapi_slot.expect("choose() returns Sapi only when its probe succeeded"),
            choice,
            whisper_error,
            reason: None,
        },
        Choice::Unavailable => {
            let reason = whisper_error
                .clone()
                .or(sapi_error)
                .unwrap_or_else(|| "no speech engine is available".into());
            Selection {
                provider: Arc::new(UnavailableStt {
                    reason: reason.clone(),
                }),
                choice,
                whisper_error,
                reason: Some(reason),
            }
        }
    }
}

#[cfg(windows)]
fn build_whisper() -> Result<Arc<dyn SttProvider>, VoiceError> {
    super::whisper::WhisperStt::new().map(|w| -> Arc<dyn SttProvider> { Arc::new(w) })
}

#[cfg(not(windows))]
fn build_whisper() -> Result<Arc<dyn SttProvider>, VoiceError> {
    Err(VoiceError::Unsupported)
}

/// SAPI's constructor only spawns its COM thread; `check` is what proves an
/// engine exists -- and what starts the system speech service. Both must pass
/// for it to count as available.
#[cfg(windows)]
fn build_sapi() -> Result<Arc<dyn SttProvider>, VoiceError> {
    super::sapi::SapiStt::new()
        .and_then(|s| s.check().map(|()| -> Arc<dyn SttProvider> { Arc::new(s) }))
}

#[cfg(not(windows))]
fn build_sapi() -> Result<Arc<dyn SttProvider>, VoiceError> {
    Err(VoiceError::Unsupported)
}

/// Used where speech is unavailable: non-Windows builds, no model and no SAPI.
/// Every call fails with a reason the UI can display, which is better than the
/// feature silently not existing.
pub struct UnavailableStt {
    pub reason: String,
}

impl SttProvider for UnavailableStt {
    fn name(&self) -> &'static str {
        "unavailable"
    }
    fn check(&self) -> Result<(), VoiceError> {
        Err(VoiceError::NoEngine(self.reason.clone()))
    }
    fn start(&self) -> Result<Box<dyn SttSession>, VoiceError> {
        Err(VoiceError::NoEngine(self.reason.clone()))
    }
}

// -------------------------------------------------------------------- doubles

/// A provider that returns a fixed transcript. Tests drive the whole
/// voice-to-agent path with this, so the plumbing is exercised without a
/// microphone, a model, or a several-second inference.
#[cfg(test)]
pub struct ScriptedStt {
    pub text: String,
    /// Fail at `start`, as a missing device would.
    pub fail_start: Option<VoiceError>,
}

#[cfg(test)]
impl ScriptedStt {
    pub fn saying(text: &str) -> ScriptedStt {
        ScriptedStt {
            text: text.to_string(),
            fail_start: None,
        }
    }
}

#[cfg(test)]
impl SttProvider for ScriptedStt {
    fn name(&self) -> &'static str {
        "scripted"
    }
    fn check(&self) -> Result<(), VoiceError> {
        match &self.fail_start {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }
    fn start(&self) -> Result<Box<dyn SttSession>, VoiceError> {
        if let Some(e) = &self.fail_start {
            return Err(e.clone());
        }
        Ok(Box::new(ScriptedSession {
            text: self.text.clone(),
        }))
    }
}

#[cfg(test)]
pub struct ScriptedSession {
    text: String,
}

#[cfg(test)]
impl SttSession for ScriptedSession {
    fn finish(self: Box<Self>) -> Result<Transcript, VoiceError> {
        if self.text.is_empty() {
            return Err(VoiceError::NoSpeech);
        }
        Ok(Transcript {
            text: self.text,
            confidence: Some(1.0),
            provider: "scripted",
        })
    }
    fn cancel(self: Box<Self>) {}
}
