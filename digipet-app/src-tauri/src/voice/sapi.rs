//! Speech recognition via the recogniser already on the machine -- the
//! **fallback** provider. Whisper is primary; see `whisper.rs`.
//!
//! SAPI earns its place by needing nothing: no model file, no download, no
//! build-time toolchain. On a machine where the Whisper model has not been
//! fetched yet, or where fetching it failed, this is what keeps the talk
//! button working.
//!
//! An earlier version of this comment argued SAPI was also the cheaper option
//! on memory. That was wrong, and worth recording rather than quietly fixing:
//! creating the shared recogniser spawns `sapisvr.exe`, measured here at
//! 155 MB working set / 130 MB private, and it stays resident long after the
//! microphone closes. That is the same order as a resident `tiny.en`, so the
//! real trade is accuracy against a one-off download -- not accuracy against
//! memory. Whisper wins that trade on the phrases DigiPet cares about, which
//! are filenames.
//!
//! Everything COM lives on one dedicated thread. SAPI objects are apartment
//! -threaded and none of them are `Send`, so rather than fight that, the
//! thread owns them for the process lifetime and the rest of the app talks to
//! it over a channel. That also keeps `CoInitializeEx` out of the pet thread
//! and the Tauri command threads, where a stray apartment initialisation would
//! be a lasting hazard for other COM users.
//!
//! While nobody is talking, the thread blocks in `recv()`. It costs nothing.

use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use windows::core::{Interface, PWSTR};
use windows::Win32::Media::Speech::{
    ISpRecoContext, ISpRecoGrammar, ISpRecoResult, ISpRecognizer, SpSharedRecognizer,
    SPEI_FALSE_RECOGNITION, SPEI_HYPOTHESIS, SPEI_RECOGNITION, SPEI_RESERVED1, SPEI_RESERVED2,
    SPET_LPARAM_IS_OBJECT, SPEVENT, SPLO_STATIC, SPPHRASE, SPRST_ACTIVE, SPRS_ACTIVE,
    SPRS_INACTIVE,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, CLSCTX_ALL,
    COINIT_APARTMENTTHREADED,
};

use super::models::{Transcript, VoiceError};
use super::stt::{SttProvider, SttSession};

/// Whole-phrase selector for `ISpRecoResult::GetText`. SAPI spells this
/// `SP_GETWHOLEPHRASE`; the crate does not export the constant.
const SP_GETWHOLEPHRASE: u32 = u32::MAX;

/// `SPFEI` from sapi.h: the event bit, plus the two reserved bits SAPI uses to
/// distinguish a real interest mask from a stray value.
const fn spfei(event: i32) -> u64 {
    (1u64 << event) | (1u64 << SPEI_RESERVED1.0) | (1u64 << SPEI_RESERVED2.0)
}

/// How long to keep draining after the user releases the talk control.
///
/// SAPI decides a phrase is finished only after a short trailing silence, so
/// the final -- and usually only complete -- recognition arrives *after* the
/// button is up. Cutting the session off at the release would throw away the
/// whole utterance most of the time. A second and a half is long enough for
/// the engine to settle and short enough that the pause reads as thinking.
const DRAIN_TIMEOUT: Duration = Duration::from_millis(1500);

/// Poll interval while listening. SAPI signals a Win32 event when something
/// happens, but polling at 50 ms keeps the loop simple and is invisible in a
/// CPU profile next to the recogniser's own cost.
const POLL: Duration = Duration::from_millis(50);

enum Cmd {
    Check(Sender<Result<(), VoiceError>>),
    Start(Sender<Result<(), VoiceError>>),
    Finish(Sender<Result<Transcript, VoiceError>>),
    Cancel,
}

pub struct SapiStt {
    tx: Mutex<Sender<Cmd>>,
}

impl SapiStt {
    /// Start the COM thread. Fails only if the thread cannot be spawned; a
    /// missing recogniser surfaces from `check`, not from here, so the app can
    /// start normally on a machine without speech.
    pub fn new() -> Result<SapiStt, VoiceError> {
        let (tx, rx) = channel::<Cmd>();
        std::thread::Builder::new()
            .name("digipet-voice".into())
            .spawn(move || worker(rx))
            .map_err(|e| VoiceError::Platform(format!("voice thread: {e}")))?;
        Ok(SapiStt { tx: Mutex::new(tx) })
    }

    fn send<T>(&self, make: impl FnOnce(Sender<T>) -> Cmd) -> Result<Receiver<T>, VoiceError> {
        let (rtx, rrx) = channel::<T>();
        self.tx
            .lock()
            .map_err(|_| VoiceError::Platform("voice thread poisoned".into()))?
            .send(make(rtx))
            .map_err(|_| VoiceError::Platform("voice thread has stopped".into()))?;
        Ok(rrx)
    }
}

impl SttProvider for SapiStt {
    fn name(&self) -> &'static str {
        "sapi"
    }

    fn check(&self) -> Result<(), VoiceError> {
        self.send(Cmd::Check)?
            .recv()
            .map_err(|_| VoiceError::Platform("voice thread has stopped".into()))?
    }

    fn start(&self) -> Result<Box<dyn SttSession>, VoiceError> {
        self.send(Cmd::Start)?
            .recv()
            .map_err(|_| VoiceError::Platform("voice thread has stopped".into()))??;
        Ok(Box::new(SapiSession {
            tx: self
                .tx
                .lock()
                .map_err(|_| VoiceError::Platform("voice thread poisoned".into()))?
                .clone(),
        }))
    }
}

/// A handle to one period of listening. Holds no COM objects -- those stay on
/// the worker thread -- so it is `Send` without any unsafe assertion.
pub struct SapiSession {
    tx: Sender<Cmd>,
}

impl SttSession for SapiSession {
    fn finish(self: Box<Self>) -> Result<Transcript, VoiceError> {
        let (rtx, rrx) = channel();
        self.tx
            .send(Cmd::Finish(rtx))
            .map_err(|_| VoiceError::Platform("voice thread has stopped".into()))?;
        // The worker drains for up to DRAIN_TIMEOUT before replying, so allow
        // for that plus slack rather than blocking forever on a wedged thread.
        rrx.recv_timeout(DRAIN_TIMEOUT + Duration::from_secs(2))
            .map_err(|_| VoiceError::Platform("speech recognition timed out".into()))?
    }

    fn cancel(self: Box<Self>) {
        let _ = self.tx.send(Cmd::Cancel);
    }
}

// ------------------------------------------------------------------- worker

/// What one active listening session owns.
struct Session {
    context: ISpRecoContext,
    grammar: ISpRecoGrammar,
    /// Completed phrases, in order.
    phrases: Vec<String>,
    /// Best in-progress guess, used only if no phrase ever completes.
    hypothesis: Option<String>,
    confidence: Option<f32>,
}

fn worker(rx: Receiver<Cmd>) {
    unsafe {
        // An apartment-threaded COM apartment, matching what SAPI expects.
        let hr = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
        if hr.is_err() {
            // Reply to everything with the failure rather than exiting
            // silently, otherwise every later send looks like a dead thread.
            while let Ok(cmd) = rx.recv() {
                let e = VoiceError::Platform(format!("CoInitializeEx: {hr:?}"));
                match cmd {
                    Cmd::Check(r) => drop(r.send(Err(e))),
                    Cmd::Start(r) => drop(r.send(Err(e))),
                    Cmd::Finish(r) => drop(r.send(Err(e))),
                    Cmd::Cancel => {}
                }
            }
            return;
        }

        // Created once and kept. Building the shared recogniser takes long
        // enough to be noticeable, and doing it per press would put that delay
        // between the user pressing talk and the microphone opening.
        let mut recognizer: Option<ISpRecognizer> = None;
        let mut session: Option<Session> = None;

        loop {
            // Blocking when idle, polling when listening. This is the whole
            // reason voice costs nothing when it is not in use.
            let cmd = if session.is_some() {
                match rx.recv_timeout(POLL) {
                    Ok(c) => Some(c),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => None,
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                }
            } else {
                match rx.recv() {
                    Ok(c) => Some(c),
                    Err(_) => break,
                }
            };

            if let Some(s) = session.as_mut() {
                collect_events(s);
            }

            match cmd {
                None => {}
                Some(Cmd::Check(reply)) => {
                    let _ = reply.send(ensure_recognizer(&mut recognizer).map(|_| ()));
                }
                Some(Cmd::Start(reply)) => {
                    if session.is_some() {
                        let _ = reply.send(Err(VoiceError::WrongState("already listening")));
                        continue;
                    }
                    match ensure_recognizer(&mut recognizer).and_then(|r| begin(r)) {
                        Ok(s) => {
                            session = Some(s);
                            let _ = reply.send(Ok(()));
                        }
                        Err(e) => {
                            let _ = reply.send(Err(e));
                        }
                    }
                }
                Some(Cmd::Finish(reply)) => {
                    let Some(mut s) = session.take() else {
                        let _ = reply.send(Err(VoiceError::WrongState("not listening")));
                        continue;
                    };
                    let _ = reply.send(end(&mut s));
                }
                Some(Cmd::Cancel) => {
                    if let Some(s) = session.take() {
                        let _ = s.grammar.SetDictationState(SPRS_INACTIVE);
                    }
                }
            }
        }

        drop(session);
        drop(recognizer);
        CoUninitialize();
    }
}

unsafe fn ensure_recognizer(slot: &mut Option<ISpRecognizer>) -> Result<ISpRecognizer, VoiceError> {
    if let Some(r) = slot {
        return Ok(r.clone());
    }
    // The *shared* recogniser, not the in-process one. Shared means the audio
    // device is managed by the system speech service and released properly if
    // this process dies mid-phrase, which matters for something holding a
    // microphone open on a user's desktop.
    let recognizer: ISpRecognizer =
        unsafe { CoCreateInstance(&SpSharedRecognizer, None, CLSCTX_ALL) }
            .map_err(|e| VoiceError::NoEngine(format!("{e}")))?;
    *slot = Some(recognizer.clone());
    Ok(recognizer)
}

unsafe fn begin(recognizer: ISpRecognizer) -> Result<Session, VoiceError> {
    unsafe {
        let context = recognizer
            .CreateRecoContext()
            .map_err(|e| VoiceError::Platform(format!("reco context: {e}")))?;

        let interest =
            spfei(SPEI_RECOGNITION.0) | spfei(SPEI_HYPOTHESIS.0) | spfei(SPEI_FALSE_RECOGNITION.0);
        context
            .SetInterest(interest, interest)
            .map_err(|e| VoiceError::Platform(format!("set interest: {e}")))?;

        let grammar = context
            .CreateGrammar(1)
            .map_err(|e| VoiceError::Platform(format!("create grammar: {e}")))?;
        // Free dictation rather than a fixed command grammar. A command
        // grammar would recognise "fetch my resume" far more reliably, but it
        // cannot recognise a filename it was never given -- and filenames are
        // the entire point.
        grammar
            .LoadDictation(None, SPLO_STATIC)
            .map_err(|e| VoiceError::NoEngine(format!("dictation unavailable: {e}")))?;

        // Opening the microphone is these two calls, and nothing before them.
        recognizer
            .SetRecoState(SPRST_ACTIVE)
            .map_err(|e| VoiceError::NoMicrophone(format!("{e}")))?;
        grammar
            .SetDictationState(SPRS_ACTIVE)
            .map_err(|e| VoiceError::NoMicrophone(format!("{e}")))?;

        Ok(Session {
            context,
            grammar,
            phrases: Vec::new(),
            hypothesis: None,
            confidence: None,
        })
    }
}

/// Stop listening, wait for the engine to finish the phrase, and report.
unsafe fn end(s: &mut Session) -> Result<Transcript, VoiceError> {
    unsafe {
        // Close the microphone first. Everything after this is the engine
        // finishing what it already heard.
        let _ = s.grammar.SetDictationState(SPRS_INACTIVE);

        let deadline = Instant::now() + DRAIN_TIMEOUT;
        while Instant::now() < deadline {
            collect_events(s);
            if !s.phrases.is_empty() {
                // Give a moment for a trailing word, then stop waiting.
                std::thread::sleep(POLL);
                collect_events(s);
                break;
            }
            std::thread::sleep(POLL);
        }

        let text = if !s.phrases.is_empty() {
            s.phrases.join(" ")
        } else if let Some(h) = &s.hypothesis {
            // Better a partial guess the user can see and correct than a flat
            // "I heard nothing" when they clearly said something.
            h.clone()
        } else {
            return Err(VoiceError::NoSpeech);
        };

        if text.trim().is_empty() {
            return Err(VoiceError::NoSpeech);
        }
        Ok(Transcript {
            text: text.trim().to_string(),
            confidence: s.confidence,
            provider: "sapi",
        })
    }
}

/// Drain whatever SAPI has queued. Non-blocking.
unsafe fn collect_events(s: &mut Session) {
    unsafe {
        loop {
            let mut event = SPEVENT::default();
            let mut fetched: u32 = 0;
            if s.context.GetEvents(1, &mut event, &mut fetched).is_err() || fetched == 0 {
                return;
            }

            // SPEVENT packs both enums into one i32: the event id in the low
            // 16 bits, the lParam type in the high 16.
            let event_id = event._bitfield & 0xFFFF;
            let lparam_type = (event._bitfield >> 16) & 0xFFFF;

            if lparam_type == SPET_LPARAM_IS_OBJECT.0 && event.lParam.0 != 0 {
                // The event owns a reference; `from_raw` takes it over, so the
                // result is released when `result` drops. Getting this wrong
                // leaks a COM object per utterance.
                let result: ISpRecoResult =
                    ISpRecoResult::from_raw(event.lParam.0 as *mut core::ffi::c_void);

                if let Some(text) = phrase_text(&result) {
                    if event_id == SPEI_RECOGNITION.0 {
                        s.confidence = phrase_confidence(&result).or(s.confidence);
                        s.phrases.push(text);
                    } else if event_id == SPEI_HYPOTHESIS.0 {
                        s.hypothesis = Some(text);
                    }
                    // SPEI_FALSE_RECOGNITION is deliberately dropped: it means
                    // the engine heard speech it could not resolve, and acting
                    // on that would be acting on noise.
                }
            }
        }
    }
}

unsafe fn phrase_text(result: &ISpRecoResult) -> Option<String> {
    unsafe {
        let mut raw = PWSTR::null();
        result
            .GetText(SP_GETWHOLEPHRASE, SP_GETWHOLEPHRASE, true, &mut raw, None)
            .ok()?;
        if raw.is_null() {
            return None;
        }
        let text = raw.to_string().ok();
        // SAPI allocated this with CoTaskMemAlloc; the caller frees it.
        CoTaskMemFree(Some(raw.0 as *const core::ffi::c_void));
        text
    }
}

unsafe fn phrase_confidence(result: &ISpRecoResult) -> Option<f32> {
    unsafe {
        let phrase: *mut SPPHRASE = result.GetPhrase().ok()?;
        if phrase.is_null() {
            return None;
        }
        let c = (*phrase).Base.Rule.SREngineConfidence;
        CoTaskMemFree(Some(phrase as *const core::ffi::c_void));
        Some(c.clamp(0.0, 1.0))
    }
}
