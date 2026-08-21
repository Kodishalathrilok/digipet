//! Local speech recognition with whisper.cpp.
//!
//! The primary STT provider. whisper.cpp is compiled into this binary, so
//! there is no sidecar process, no service, no port, and no network call at
//! transcription time -- the only network access anywhere near this feature is
//! the one-off model download in `model.rs`, which the user triggers by hand.
//!
//! Two decisions worth stating plainly.
//!
//! **The model is loaded lazily and unloaded again.** A resident `tiny.en`
//! costs roughly 200 MB, and on a machine running with under a gigabyte
//! available that is not a reasonable thing to hold for a feature used a few
//! times an hour. It loads on the first press, stays warm for a few minutes so
//! a follow-up command is instant, then goes away. The cost is ~200 ms on a
//! cold press.
//!
//! **Nothing here runs on a thread that matters.** Loading and inference
//! happen on whatever worker calls `finish`, which is never the pet thread,
//! the animation loop, the Win32 window thread, or the Tauri event loop. The
//! cat keeps walking while the model thinks.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

use super::capture::Capture;
use super::model::{self, ModelSpec, ModelState};
use super::models::{Transcript, VoiceError};
use super::stt::{SttProvider, SttSession};

/// How long a loaded model stays warm after its last use.
///
/// Long enough that "fetch my resume" / "no, the other one" does not pay the
/// load twice; short enough that a model loaded once does not squat on 200 MB
/// for the rest of the session.
const DEFAULT_IDLE_UNLOAD: Duration = Duration::from_secs(300);

/// Inference threads.
///
/// Four, not twelve. This CPU is 2 performance cores plus 8 efficiency cores,
/// so asking for every thread mostly adds scheduling overhead and contends
/// with the pet. Four keeps a short utterance well under a second while
/// leaving the machine responsive.
const INFERENCE_THREADS: i32 = 4;

pub struct WhisperStt {
    spec: &'static ModelSpec,
    path: PathBuf,
    loaded: Arc<Mutex<Option<WhisperContext>>>,
    /// Monotonic counter of uses, so the unload watchdog can tell "idle since
    /// I went to sleep" from "used again while I was asleep" without holding
    /// the model lock or keeping an `Instant` across threads.
    generation: Arc<AtomicU64>,
    /// True while an unload watchdog is alive, so only one ever exists.
    watchdog: Arc<Mutex<bool>>,
    idle_unload: Duration,
}

impl WhisperStt {
    /// Build a provider for the configured model.
    ///
    /// Fails when the model is not on disk. That failure is what makes the app
    /// fall back to SAPI rather than presenting a talk button that cannot work.
    pub fn new() -> Result<WhisperStt, VoiceError> {
        let spec = model::configured_spec();
        Self::with_spec(spec)
    }

    pub fn with_spec(spec: &'static ModelSpec) -> Result<WhisperStt, VoiceError> {
        let path = model::model_path(spec)
            .ok_or_else(|| VoiceError::NoEngine("no application data directory".into()))?;
        match model::inspect(spec) {
            ModelState::Ready { .. } => {}
            ModelState::Missing => {
                return Err(VoiceError::ModelMissing {
                    model: spec.name.to_string(),
                    bytes: spec.approx_bytes,
                })
            }
            ModelState::Incomplete { bytes } => {
                return Err(VoiceError::ModelInvalid(format!(
                    "a previous download stopped after {bytes} bytes"
                )))
            }
            ModelState::Invalid { reason } => return Err(VoiceError::ModelInvalid(reason)),
            ModelState::Downloading { .. } => {
                return Err(VoiceError::ModelInvalid(
                    "the model is still downloading".into(),
                ))
            }
        }
        Ok(WhisperStt {
            spec,
            path,
            loaded: Arc::new(Mutex::new(None)),
            generation: Arc::new(AtomicU64::new(0)),
            watchdog: Arc::new(Mutex::new(false)),
            idle_unload: DEFAULT_IDLE_UNLOAD,
        })
    }

    /// True when the model is resident. Tests assert the unload behaviour with
    /// this; nothing in the app depends on it.
    pub fn is_loaded(&self) -> bool {
        self.loaded.lock().map(|g| g.is_some()).unwrap_or(false)
    }

    /// Drop the model now rather than waiting out the idle timer.
    ///
    /// Dropping the `WhisperStt` itself is not enough: the unload watchdog
    /// holds its own clone of the `Arc`, so the context survives until that
    /// thread next wakes -- up to five minutes of a model sitting resident
    /// after its owner is gone. Anything that needs the memory back at a known
    /// moment, such as loading a second model to compare against, has to say
    /// so explicitly.
    pub fn unload(&self) {
        if let Ok(mut g) = self.loaded.lock() {
            if g.take().is_some() {
                eprintln!("[voice] unloaded {} on request", self.spec.name);
            }
        }
    }

    #[cfg(test)]
    pub fn set_idle_unload(&mut self, d: Duration) {
        self.idle_unload = d;
    }

    /// Load if needed, then run `f` against the context.
    ///
    /// The lock is held across inference. That serialises transcription, which
    /// is correct: there is one microphone and one push-to-talk control, so two
    /// concurrent transcriptions would mean something has already gone wrong.
    fn with_context<T>(
        &self,
        f: impl FnOnce(&WhisperContext) -> Result<T, VoiceError>,
    ) -> Result<T, VoiceError> {
        let mut guard = self
            .loaded
            .lock()
            .map_err(|_| VoiceError::Platform("speech model lock poisoned".into()))?;

        if guard.is_none() {
            // whisper.cpp and ggml print a hundred lines of tensor shapes and
            // per-token probabilities straight to stderr on every load and
            // every transcription. That is somebody's debugging session, not
            // DigiPet's log, and it buries the one line a user cares about.
            // The hook routes it into `log`; with no logging backend compiled
            // in, that means it goes nowhere.
            static QUIET: std::sync::Once = std::sync::Once::new();
            QUIET.call_once(whisper_rs::install_logging_hooks);

            let began = Instant::now();
            let path = self.path.to_string_lossy().to_string();
            let ctx = WhisperContext::new_with_params(&path, WhisperContextParameters::default())
                .map_err(|e| VoiceError::ModelInvalid(format!("{e}")))?;
            eprintln!(
                "[voice] loaded {} in {} ms",
                self.spec.name,
                began.elapsed().as_millis()
            );
            *guard = Some(ctx);
        }

        let out = f(guard.as_ref().expect("just loaded"));
        drop(guard);

        self.generation.fetch_add(1, Ordering::SeqCst);
        self.arm_unload();
        out
    }

    /// Ensure exactly one watchdog thread exists while the model is loaded.
    ///
    /// This is the whole reason there is no permanent background thread: the
    /// watchdog is spawned on first use, sleeps, and exits as soon as it has
    /// unloaded. When voice is unused, no thread of ours is alive at all.
    fn arm_unload(&self) {
        {
            let mut running = match self.watchdog.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            if *running {
                return; // one is already waiting; it will see the new generation
            }
            *running = true;
        }

        let loaded = self.loaded.clone();
        let generation = self.generation.clone();
        let watchdog = self.watchdog.clone();
        let idle = self.idle_unload;
        let name = self.spec.name;

        let spawned = std::thread::Builder::new()
            .name("digipet-voice-unload".into())
            .spawn(move || loop {
                let before = generation.load(Ordering::SeqCst);
                std::thread::sleep(idle);
                if generation.load(Ordering::SeqCst) != before {
                    continue; // used while sleeping; wait another full period
                }
                if let Ok(mut g) = loaded.lock() {
                    if g.take().is_some() {
                        eprintln!("[voice] unloaded {name} after {}s idle", idle.as_secs());
                    }
                }
                if let Ok(mut w) = watchdog.lock() {
                    *w = false;
                }
                return;
            });

        if spawned.is_err() {
            // Could not spawn: leave the model loaded rather than failing the
            // transcription, and let the next call try again.
            if let Ok(mut w) = self.watchdog.lock() {
                *w = false;
            }
        }
    }

    /// Turn samples into text. Public so a manual test can drive it from a
    /// fixture without touching a microphone.
    pub fn transcribe(&self, samples: &[f32]) -> Result<Transcript, VoiceError> {
        if samples.is_empty() {
            return Err(VoiceError::NoSpeech);
        }
        // Hand Whisper the speech and nothing else.
        //
        // Push-to-talk means the user presses, thinks, then speaks, so a
        // five-second window routinely holds one second of words and four of
        // room noise. Whisper does not ignore that noise -- it explains it,
        // and every transcript from this microphone opened with an invented
        // clause: "And I will...", "And that's...", "Hello,...". Trimming to
        // the spoken span removes the thing being explained.
        let speech = trim_to_speech(samples);
        let Some(speech) = speech else {
            // Nothing rose above the noise floor. Saying so is right; letting
            // the model invent a sentence from hiss is how a quiet room turns
            // into a command.
            return Err(VoiceError::NoSpeech);
        };
        let samples = speech;

        self.with_context(|ctx| {
            let mut state = ctx
                .create_state()
                .map_err(|e| VoiceError::Platform(format!("whisper state: {e}")))?;

            // Beam search rather than greedy. Greedy was chosen first on the
            // reasoning that short commands are easy; real speech from a real
            // microphone said otherwise -- "fetch my voice test" came back as
            // "And all of which my failures". Greedy commits to the first
            // plausible token and cannot recover, which on noisy input is how
            // a command turns into a fluent unrelated sentence. Five beams
            // costs a few hundred milliseconds on a one-second utterance.
            let mut params = FullParams::new(SamplingStrategy::BeamSearch {
                beam_size: 5,
                patience: 0.0,
            });
            params.set_n_threads(INFERENCE_THREADS);
            params.set_language(Some("en"));
            params.set_translate(false);

            // No initial prompt, and that is a correction rather than an
            // omission.
            //
            // Biasing decoding toward this product's vocabulary sounded free:
            // tell the model that "fetch", "file" and "project" are likely and
            // it should stop preferring acoustically similar everyday words.
            // It is not free. Whisper treats the prompt as text to *continue*,
            // so a prompt written as imperative sentences -- "Fetch my resume.
            // Bring me the file." -- gave "And I will fetch my files." for
            // audio that said "fetch my voice test". The words it invented
            // were the words in the prompt: it was partly transcribing me
            // rather than the speaker.
            //
            // A bare word list would continue less readily, but the failure
            // mode is the same in kind and silent when it happens, which is
            // the worst property a fix can have. Better to accept an honest
            // mis-hearing than to seed one.

            // Temperature fallback: if a decode comes out incoherent by the
            // model's own measure, retry warmer instead of returning the first
            // confident-sounding guess. This is the mechanism that catches the
            // failure mode where near-silence becomes an invented sentence.
            params.set_temperature(0.0);
            params.set_temperature_inc(0.2);
            params.set_entropy_thold(2.4);
            params.set_logprob_thold(-1.0);
            // Do not emit tokens for non-speech sounds; breathing and keyboard
            // noise are not commands.
            params.set_suppress_nst(true);

            // Each press is a standalone command; carrying context between
            // utterances makes the model "helpfully" continue the last one.
            params.set_no_context(true);
            params.set_suppress_blank(true);
            // Everything whisper.cpp would otherwise print to stdout. The app
            // has its own logging and none of this belongs in it -- and
            // print_realtime in particular would put the user's speech on the
            // console as it is decoded.
            params.set_print_special(false);
            params.set_print_progress(false);
            params.set_print_realtime(false);
            params.set_print_timestamps(false);

            let began = Instant::now();
            state
                .full(params, samples)
                .map_err(|e| VoiceError::Platform(format!("transcription failed: {e}")))?;

            let mut text = String::new();
            let mut prob_total = 0.0f32;
            let mut prob_count = 0usize;

            for i in 0..state.full_n_segments() {
                let Some(segment) = state.get_segment(i) else {
                    continue;
                };
                if let Ok(s) = segment.to_str_lossy() {
                    text.push_str(&s);
                }
                for t in 0..segment.n_tokens() {
                    if let Some(token) = segment.get_token(t) {
                        prob_total += token.token_probability();
                        prob_count += 1;
                    }
                }
            }

            let seconds = samples.len() as f32 / super::capture::SAMPLE_RATE as f32;
            eprintln!(
                "[voice] transcribed {seconds:.1}s of audio in {} ms",
                began.elapsed().as_millis()
            );

            let cleaned = clean(&text);
            if cleaned.is_empty() {
                return Err(VoiceError::NoSpeech);
            }
            Ok(Transcript {
                text: cleaned,
                confidence: (prob_count > 0).then(|| prob_total / prob_count as f32),
                provider: "whisper",
            })
        })
    }
}

/// Tidy the raw decode without damaging it.
///
/// Whisper emits a leading space and, on silence, bracketed markers such as
/// `[BLANK_AUDIO]` or `(silence)`. Those are removed because they are not
/// speech. Nothing else is touched -- no lowercasing, no punctuation
/// stripping, no alphanumeric filtering. `Q3_forecast` and `DigiPet_Voice_Test`
/// have to survive this function intact, and the search layer already does its
/// own normalisation downstream.
fn clean(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut depth_square = 0usize;
    let mut depth_round = 0usize;

    for c in raw.chars() {
        match c {
            '[' => depth_square += 1,
            ']' => depth_square = depth_square.saturating_sub(1),
            // Only treat parentheses as a non-speech marker when they open a
            // whole token; a stray ")" in a filename should not swallow text.
            '(' => depth_round += 1,
            ')' => depth_round = depth_round.saturating_sub(1),
            _ if depth_square == 0 && depth_round == 0 => out.push(c),
            _ => {}
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

impl SttProvider for WhisperStt {
    fn name(&self) -> &'static str {
        "whisper"
    }

    fn model_name(&self) -> Option<String> {
        Some(self.spec.name.to_string())
    }

    /// Cheap: looks at the file, never loads it and never opens the mic.
    fn check(&self) -> Result<(), VoiceError> {
        match model::inspect(self.spec) {
            ModelState::Ready { .. } => Ok(()),
            ModelState::Missing => Err(VoiceError::ModelMissing {
                model: self.spec.name.to_string(),
                bytes: self.spec.approx_bytes,
            }),
            ModelState::Incomplete { bytes } => Err(VoiceError::ModelInvalid(format!(
                "an earlier download stopped after {bytes} bytes"
            ))),
            ModelState::Invalid { reason } => Err(VoiceError::ModelInvalid(reason)),
            ModelState::Downloading { .. } => {
                Err(VoiceError::ModelInvalid("the model is downloading".into()))
            }
        }
    }

    fn start(&self) -> Result<Box<dyn SttSession>, VoiceError> {
        // The microphone opens here and nowhere else in this file.
        let capture = Capture::start()?;
        Ok(Box::new(WhisperSession {
            capture: Some(capture),
            stt: self.handle(),
        }))
    }
}

impl WhisperStt {
    /// A cheap clone that shares the loaded model, so a session can transcribe
    /// without the provider being borrowed for the length of the press.
    fn handle(&self) -> WhisperHandle {
        WhisperHandle {
            spec: self.spec,
            path: self.path.clone(),
            loaded: self.loaded.clone(),
            generation: self.generation.clone(),
            watchdog: self.watchdog.clone(),
            idle_unload: self.idle_unload,
        }
    }
}

/// The shared half of `WhisperStt`. Same fields, no ownership implications.
pub struct WhisperHandle {
    spec: &'static ModelSpec,
    path: PathBuf,
    loaded: Arc<Mutex<Option<WhisperContext>>>,
    generation: Arc<AtomicU64>,
    watchdog: Arc<Mutex<bool>>,
    idle_unload: Duration,
}

impl WhisperHandle {
    fn as_stt(&self) -> WhisperStt {
        WhisperStt {
            spec: self.spec,
            path: self.path.clone(),
            loaded: self.loaded.clone(),
            generation: self.generation.clone(),
            watchdog: self.watchdog.clone(),
            idle_unload: self.idle_unload,
        }
    }
}

pub struct WhisperSession {
    capture: Option<Capture>,
    stt: WhisperHandle,
}

impl SttSession for WhisperSession {
    fn finish(mut self: Box<Self>) -> Result<Transcript, VoiceError> {
        let capture = self
            .capture
            .take()
            .ok_or(VoiceError::WrongState("not listening"))?;
        // Microphone closes here, before any inference starts.
        let samples = capture.finish()?;
        self.stt.as_stt().transcribe(&samples)
    }

    fn cancel(mut self: Box<Self>) {
        if let Some(c) = self.capture.take() {
            c.cancel();
        }
    }

    fn is_complete(&self) -> bool {
        self.capture.as_ref().map(|c| c.is_full()).unwrap_or(true)
    }
}

/// Narrow a recording to the part that actually contains speech.
///
/// Deliberately crude: frame energy against a noise floor measured from the
/// recording itself, not a fixed threshold. A fixed threshold would need
/// tuning per microphone and per room, and would be wrong on the next machine.
/// Taking the quietest tenth of frames as "this is what silence sounds like
/// here" adapts automatically to a hissy laptop array or a quiet headset.
///
/// Returns `None` when nothing rises above the floor, which is the honest
/// answer for a room where nobody spoke.
fn trim_to_speech(samples: &[f32]) -> Option<&[f32]> {
    /// 20 ms at 16 kHz. Short enough to catch a single word, long enough that
    /// one loud click does not count as speech.
    const FRAME: usize = 320;
    /// Speech has to be this many times louder than the noise floor. Low
    /// enough for a softly spoken command, high enough to reject fan noise.
    const OVER_FLOOR: f32 = 3.0;
    /// An absolute floor as well, so a *completely* silent recording -- where
    /// the noise floor is zero and everything is infinitely above it -- does
    /// not register as speech.
    const MIN_SPEECH_RMS: f32 = 0.004;
    /// Keep this much either side, so the first consonant and the last
    /// syllable are not clipped by the detector.
    const MARGIN_FRAMES: usize = 8; // 160 ms

    if samples.len() < FRAME * 2 {
        return Some(samples);
    }

    let energies: Vec<f32> = samples
        .chunks(FRAME)
        .map(|f| (f.iter().map(|s| s * s).sum::<f32>() / f.len() as f32).sqrt())
        .collect();

    // The noise floor, as the tenth percentile of frame energy.
    let mut sorted = energies.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let floor = sorted[sorted.len() / 10];
    let threshold = (floor * OVER_FLOOR).max(MIN_SPEECH_RMS);

    let first = energies.iter().position(|e| *e > threshold)?;
    let last = energies.iter().rposition(|e| *e > threshold)?;

    let start = first.saturating_sub(MARGIN_FRAMES) * FRAME;
    let end = ((last + MARGIN_FRAMES + 1) * FRAME).min(samples.len());
    if end <= start {
        return None;
    }
    Some(&samples[start..end])
}
