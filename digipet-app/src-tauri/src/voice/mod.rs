//! Voice input: hold a control, speak, release, and the cat acts.
//!
//! Push-to-talk only, and that is a design decision rather than a first step
//! that will be relaxed. Always-on listening means a microphone open on a
//! user's desktop indefinitely, a wake-word engine burning CPU forever, and a
//! category of accident -- the cat acting on a half-heard sentence from a
//! phone call -- that push-to-talk simply does not have. The microphone opens
//! on press and closes on release; there is no code path that opens it
//! otherwise.
//!
//! The chain is linear and every link is replaceable:
//!
//! ```text
//! press -> SttProvider -> Transcript -> AgentEngine -> AgentOutcome
//! ```
//!
//! Voice is only an input. It produces the same `String` that typing produces
//! and hands it to the same agent, so nothing downstream can be reached by
//! speech that could not be reached by text. This module must never call
//! `search_files`, `create_delivery_job`, or any filesystem API -- it ends at
//! `Transcript`, and the agent takes it from there. That boundary is what
//! keeps "the cat misheard me" and "the cat did something it should not be
//! able to do" separate categories of bug.

pub mod audio;
pub mod capture;
pub mod model;
pub mod models;
#[cfg(windows)]
pub mod sapi;
pub mod stt;
#[cfg(windows)]
pub mod whisper;

#[cfg(test)]
mod brain_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod trace;

use std::sync::{Arc, Mutex};

use models::{Transcript, VoiceCapabilities, VoiceCommandResult, VoiceError, VoiceState};
use stt::{Choice, SttProvider, SttSession};

use crate::agent::engine::AgentEngine;
use crate::agent::models::AgentOutcome;

pub struct VoiceService {
    provider: Arc<dyn SttProvider>,
    agent: Arc<AgentEngine>,
    state: Mutex<VoiceState>,
    /// The open session, if the user is currently holding the talk control.
    session: Mutex<Option<Box<dyn SttSession>>>,
    microphones: usize,
    unavailable_reason: Option<String>,
    /// Set when Whisper was preferred but unusable, so the UI can offer to
    /// fetch the model instead of leaving the user on the weaker engine
    /// without explanation.
    whisper_error: Option<String>,
    using_fallback: bool,
    /// Progress of a model download, when one is running.
    download: Mutex<Option<model::Progress>>,
}

impl VoiceService {
    /// Build the service for this machine, degrading rather than failing.
    ///
    /// A machine with no microphone, no model and no recogniser gets a service
    /// whose `capabilities()` says exactly that. Returning an error instead
    /// would mean either aborting startup over an optional feature, or
    /// scattering `Option` checks through the app layer.
    pub fn new(agent: Arc<AgentEngine>) -> Arc<VoiceService> {
        let microphones = audio::microphone_count().unwrap_or(0);
        let selection = stt::select();

        let mut unavailable_reason = selection.reason.clone();
        if unavailable_reason.is_none() && microphones == 0 {
            unavailable_reason = Some("no microphone is connected".into());
        }

        let using_fallback = selection.choice == Choice::Sapi && selection.whisper_error.is_some();

        match selection.choice {
            Choice::Unavailable => eprintln!(
                "[voice] unavailable: {}",
                unavailable_reason.as_deref().unwrap_or("unknown")
            ),
            _ => {
                eprintln!(
                    "[voice] provider={}{} microphones={} push-to-talk",
                    selection.provider.name(),
                    selection
                        .provider
                        .model_name()
                        .map(|m| format!(" model={m}"))
                        .unwrap_or_default(),
                    microphones
                );
                if using_fallback {
                    eprintln!(
                        "[voice] whisper unavailable, using sapi: {}",
                        selection.whisper_error.as_deref().unwrap_or("unknown")
                    );
                }
            }
        }

        Arc::new(VoiceService {
            state: Mutex::new(if unavailable_reason.is_some() {
                VoiceState::Unavailable
            } else {
                VoiceState::Idle
            }),
            provider: selection.provider,
            agent,
            session: Mutex::new(None),
            microphones,
            unavailable_reason,
            whisper_error: selection.whisper_error,
            using_fallback,
            download: Mutex::new(None),
        })
    }

    /// Build a service over an arbitrary provider. Tests use this to run the
    /// full press-speak-release path without a microphone or a model.
    #[cfg(test)]
    pub fn with_provider(
        agent: Arc<AgentEngine>,
        provider: Arc<dyn SttProvider>,
    ) -> Arc<VoiceService> {
        Arc::new(VoiceService {
            provider,
            agent,
            state: Mutex::new(VoiceState::Idle),
            session: Mutex::new(None),
            microphones: 1,
            unavailable_reason: None,
            whisper_error: None,
            using_fallback: false,
            download: Mutex::new(None),
        })
    }

    pub fn capabilities(&self) -> VoiceCapabilities {
        VoiceCapabilities {
            available: self.unavailable_reason.is_none(),
            provider: self.provider.name(),
            model: self.provider.model_name(),
            microphone_count: self.microphones,
            reason: self
                .unavailable_reason
                .clone()
                .or_else(|| self.whisper_error.clone()),
            using_fallback: self.using_fallback,
            push_to_talk_only: true,
        }
    }

    pub fn state(&self) -> VoiceState {
        *self.state.lock().unwrap()
    }

    fn set_state(&self, s: VoiceState) {
        *self.state.lock().unwrap() = s;
    }

    // ------------------------------------------------------- model management

    /// What the configured model's situation is on disk.
    ///
    /// Reports the live download state when one is running, so a caller can
    /// poll this one function rather than needing a second progress channel.
    pub fn model_status(&self) -> model::ModelStatus {
        let spec = model::configured_spec();
        if let Ok(g) = self.download.lock() {
            if let Some(p) = g.as_ref() {
                if let Ok(state) = p.lock() {
                    if matches!(*state, model::ModelState::Downloading { .. }) {
                        return model::ModelStatus {
                            model: *spec,
                            directory: model::models_dir()
                                .map(|d| crate::safepath::display_path(&d).display().to_string())
                                .unwrap_or_default(),
                            state: state.clone(),
                        };
                    }
                }
            }
        }
        model::ModelStatus {
            model: *spec,
            directory: model::models_dir()
                .map(|d| crate::safepath::display_path(&d).display().to_string())
                .unwrap_or_default(),
            state: model::inspect(spec),
        }
    }

    /// Fetch the model. Explicit: nothing calls this except a user action.
    ///
    /// Returns immediately; poll `model_status`. Restarting the app afterwards
    /// picks Whisper up, because selection happens at startup -- swapping the
    /// provider live would mean tearing down a provider that might be mid
    /// -press, for a case that happens once per installation.
    pub fn download_model(&self) -> Result<(), VoiceError> {
        let spec = model::configured_spec();

        {
            let mut g = self
                .download
                .lock()
                .map_err(|_| VoiceError::Platform("download state poisoned".into()))?;
            if let Some(p) = g.as_ref() {
                if matches!(*p.lock().unwrap(), model::ModelState::Downloading { .. }) {
                    return Err(VoiceError::WrongState("a download is already running"));
                }
            }
            let progress = model::new_progress(model::ModelState::Downloading {
                received: 0,
                total: spec.approx_bytes,
            });
            *g = Some(progress.clone());

            // Off any thread that matters: this is a 30 MB transfer.
            std::thread::Builder::new()
                .name("digipet-model-fetch".into())
                .spawn(move || match model::download(spec, progress) {
                    Ok(p) => eprintln!(
                        "[voice] model ready at {}",
                        crate::safepath::display_path(&p).display()
                    ),
                    Err(e) => eprintln!("[voice] model download failed: {e}"),
                })
                .map_err(|e| VoiceError::Platform(format!("download thread: {e}")))?;
        }
        Ok(())
    }

    /// Discard a half-finished download so a retry starts clean.
    pub fn clear_model_download(&self) {
        model::clear_partial(model::configured_spec());
        if let Ok(mut g) = self.download.lock() {
            *g = None;
        }
    }

    // ---------------------------------------------------------- push-to-talk

    /// The talk control went down.
    pub fn start_listening(&self) -> Result<(), VoiceError> {
        if let Some(r) = &self.unavailable_reason {
            return Err(VoiceError::NoEngine(r.clone()));
        }
        let mut slot = self
            .session
            .lock()
            .map_err(|_| VoiceError::Platform("voice state poisoned".into()))?;
        if slot.is_some() {
            return Err(VoiceError::WrongState("already listening"));
        }
        let session = self.provider.start()?;
        *slot = Some(session);
        self.set_state(VoiceState::Listening);
        Ok(())
    }

    /// The talk control came up: transcribe, then act.
    ///
    /// Blocking, and deliberately so -- it is called from a worker thread, and
    /// transcription taking a second is the normal case rather than an error.
    /// Returns the transcript even when the agent could do nothing with it:
    /// "I heard 'fetch my rissole'" tells the user why nothing happened, and
    /// "I could not find that" does not.
    pub fn stop_listening(&self) -> Result<VoiceCommandResult, VoiceError> {
        let session = {
            let mut slot = self
                .session
                .lock()
                .map_err(|_| VoiceError::Platform("voice state poisoned".into()))?;
            slot.take().ok_or(VoiceError::WrongState("not listening"))?
        };

        self.set_state(VoiceState::Transcribing);
        let stt_started = std::time::Instant::now();
        let transcript = match session.finish() {
            Ok(t) => t,
            Err(e) => {
                self.set_state(VoiceState::Idle);
                return Err(e);
            }
        };
        if transcript.is_empty() {
            self.set_state(VoiceState::Idle);
            return Err(VoiceError::NoSpeech);
        }

        // The transcript is logged because a user debugging a misheard command
        // needs to see what the engine actually produced. Audio never is, and
        // there is nothing else about the utterance to log.
        // Three things are logged, separately, because they fail separately:
        // what the recogniser heard, what the brain did with it, and how long
        // each took. A single combined line makes a slow model and a misheard
        // word look the same from the outside.
        //
        // Audio is never logged, and neither is any credential.
        let stt_ms = stt_started.elapsed().as_millis();
        eprintln!(
            "[voice] heard {:?} via {} (conf {}, stt {stt_ms}ms)",
            transcript.text,
            transcript.provider,
            transcript
                .confidence
                .map(|c| format!("{c:.2}"))
                .unwrap_or_else(|| "n/a".into()),
        );

        self.set_state(VoiceState::Thinking);
        let brain_started = std::time::Instant::now();
        let outcome = self.act(&transcript);
        let brain_ms = brain_started.elapsed().as_millis();
        eprintln!(
            "[voice] {} (brain {brain_ms}ms, total {}ms)",
            outcome.message(),
            stt_ms + brain_ms
        );
        self.set_state(VoiceState::Idle);

        Ok(VoiceCommandResult {
            transcript: transcript.text,
            confidence: transcript.confidence,
            outcome,
        })
    }

    /// Whether the current press has hit the 30-second cap and should be
    /// released. A UI polls this while the talk control is held.
    pub fn should_auto_stop(&self) -> bool {
        self.session
            .lock()
            .map(|s| s.as_ref().map(|s| s.is_complete()).unwrap_or(false))
            .unwrap_or(false)
    }

    /// Abandon a press without acting on it.
    pub fn cancel(&self) {
        if let Ok(mut slot) = self.session.lock() {
            if let Some(s) = slot.take() {
                s.cancel();
            }
        }
        if self.state() != VoiceState::Unavailable {
            self.set_state(VoiceState::Idle);
        }
    }

    /// Hand a transcript to the agent.
    ///
    /// The single point where voice reaches anything else, and it reaches
    /// exactly one thing. Keeping it to one line makes the boundary auditable.
    ///
    /// The transcript goes through **verbatim**. Nothing here rewrites it,
    /// trims it or second-guesses it: what the recogniser produced is what the
    /// brain reads, so a bad transcript fails visibly instead of being quietly
    /// repaired into something that looks like a command.
    ///
    /// What does travel with it is the recogniser's confidence, which used to
    /// be attached to the result *after* the action had already run -- useful
    /// for a log and useless for a decision.
    fn act(&self, transcript: &Transcript) -> AgentOutcome {
        self.agent
            .handle_utterance(&transcript.text, transcript.confidence)
    }

    /// The typed equivalent of a press. Always available, even when speech is
    /// not, which is what keeps the app usable with no model and no mic.
    pub fn handle_text(&self, request: &str) -> VoiceCommandResult {
        VoiceCommandResult {
            transcript: request.to_string(),
            confidence: None,
            outcome: self.agent.handle(request),
        }
    }
}
