//! Voice types, shared by the capture layer and the app layer.

use serde::Serialize;

use crate::agent::models::AgentOutcome;

/// What the microphone is doing. Push-to-talk means these are driven by the
/// user holding a control, never by the app deciding to listen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum VoiceState {
    /// Not listening. The only state the app sits in on its own.
    Idle,
    /// The user is holding the talk control; audio is being captured.
    Listening,
    /// Capture stopped; the recogniser is finishing the phrase.
    Transcribing,
    /// The agent is acting on the transcript.
    Thinking,
    /// Voice is unavailable on this machine, with a reason.
    Unavailable,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Transcript {
    pub text: String,
    /// 0..1 where the engine reports one. Whisper gives a mean token
    /// probability; SAPI's is coarser. Used for display and for a low-
    /// confidence warning -- never as a gate on whether to act, because a
    /// threshold that silently drops commands is worse than a wrong one the
    /// user can see and correct.
    pub confidence: Option<f32>,
    /// Which engine produced this, e.g. "whisper" or "sapi". Carried so the
    /// user can tell which one is running when accuracy differs.
    pub provider: &'static str,
}

impl Transcript {
    pub fn is_empty(&self) -> bool {
        self.text.trim().is_empty()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum VoiceError {
    /// No capture device, or the device is in use elsewhere.
    NoMicrophone(String),
    /// No speech engine on this machine.
    NoEngine(String),
    /// The speech model is not installed yet. Carries what it would cost to
    /// fetch, so the prompt can say "this needs a 32 MB download" rather than
    /// just refusing.
    ModelMissing { model: String, bytes: u64 },
    /// The model is present but unusable -- truncated, wrong file, or a failed
    /// load.
    ModelInvalid(String),
    /// The engine started but produced nothing.
    NoSpeech,
    /// Already listening, or not listening when asked to stop.
    WrongState(&'static str),
    /// The platform call failed.
    Platform(String),
    /// Voice is not implemented on this target. Only ever constructed on
    /// non-Windows builds, hence dead on the target this ships for.
    #[cfg_attr(windows, allow(dead_code))]
    Unsupported,
}

impl std::fmt::Display for VoiceError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VoiceError::NoMicrophone(m) => write!(f, "no microphone available: {m}"),
            VoiceError::NoEngine(m) => write!(f, "no speech recogniser available: {m}"),
            VoiceError::ModelMissing { model, bytes } => write!(
                f,
                "the {model} speech model is not installed ({} MB download required)",
                bytes / 1_000_000
            ),
            VoiceError::ModelInvalid(m) => write!(f, "the speech model is unusable: {m}"),
            VoiceError::NoSpeech => write!(f, "I did not hear anything"),
            VoiceError::WrongState(m) => write!(f, "{m}"),
            VoiceError::Platform(m) => write!(f, "speech failed: {m}"),
            VoiceError::Unsupported => write!(f, "voice input is not supported on this system"),
        }
    }
}

impl std::error::Error for VoiceError {}

/// The result of one push-to-talk press: what was heard, and what was done.
///
/// Both halves are returned together so the UI can show the transcript even
/// when the agent could not act on it. "I heard 'fetch my rissole' and could
/// not find it" is a debuggable message; "I could not find it" is not.
#[derive(Debug, Clone, Serialize)]
pub struct VoiceCommandResult {
    pub transcript: String,
    pub confidence: Option<f32>,
    pub outcome: AgentOutcome,
}

/// What the app can report about voice support without turning the mic on.
#[derive(Debug, Clone, Serialize)]
pub struct VoiceCapabilities {
    pub available: bool,
    /// Which STT implementation is in use: "whisper", "sapi", or "unavailable".
    pub provider: &'static str,
    /// Set when the provider is Whisper, e.g. "tiny.en".
    pub model: Option<String>,
    pub microphone_count: usize,
    /// Present when `available` is false.
    pub reason: Option<String>,
    /// True when Whisper was preferred but could not start and SAPI took over.
    pub using_fallback: bool,
    pub push_to_talk_only: bool,
}
