//! Microphone capture, for exactly as long as the user holds the talk control.
//!
//! SAPI consumed the audio stream itself and handed back text, so DigiPet
//! never touched a sample. Whisper needs the samples, so this module exists --
//! and with it, a property that has to be maintained by hand rather than by
//! architecture:
//!
//! **Audio lives in one `Vec<f32>`, in memory, for the length of one press.**
//! It is never written to disk, never logged, never sent anywhere, and is
//! dropped as soon as the transcript is produced. There is no path from here
//! to a file, and there should never be one -- if a future change needs audio
//! on disk, that is a decision to argue about, not a refactor to slip in.
//!
//! Capture is WASAPI in shared mode with `AUTOCONVERTPCM`, which asks Windows
//! to hand over exactly 16 kHz mono regardless of what the hardware runs at.
//! The alternative -- capture at the device's native 48 kHz stereo and
//! resample in Rust -- means writing a decimating low-pass filter and getting
//! it right, to reproduce something the OS already does correctly.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::models::VoiceError;

/// What Whisper expects. Not a preference -- the model is trained at 16 kHz.
pub const SAMPLE_RATE: u32 = 16_000;

/// Hard ceiling on one utterance.
///
/// A stuck talk control must not grow a buffer without bound, and 30 seconds
/// of 16 kHz mono float is under 2 MB, which bounds the worst case at
/// something harmless. On reaching it, capture stops and transcribes what it
/// has rather than discarding the recording -- the user said something, and
/// throwing it away because they ran long is the wrong failure.
pub const MAX_UTTERANCE: Duration = Duration::from_secs(30);

const MAX_SAMPLES: usize = (SAMPLE_RATE as usize) * 30;

/// How long the capture thread waits for a buffer before re-checking whether
/// it has been told to stop. Short enough that release feels immediate.
const WAIT_MS: u32 = 100;

/// One 16-bit sample as whisper.cpp wants it.
///
/// Divided by 32768 rather than 32767 so the negative extreme is exactly -1.0.
/// The asymmetry is inherent to two's complement and costs a fraction of a dB
/// at the positive end; the alternative introduces a DC offset.
#[inline]
pub fn pcm16_to_f32(s: i16) -> f32 {
    s as f32 / 32768.0
}

/// A running capture. Dropping it stops the microphone.
pub struct Capture {
    stop: Arc<AtomicBool>,
    /// Filled by the capture thread; taken by `finish`.
    samples: Arc<Mutex<Vec<f32>>>,
    thread: Option<std::thread::JoinHandle<()>>,
    /// Set by the capture thread when it stopped on its own -- a device
    /// disappearing mid-sentence, or the duration cap.
    ended_early: Arc<Mutex<Option<VoiceError>>>,
}

impl Capture {
    /// Open the microphone and start recording.
    ///
    /// Returns only once the device is confirmed open, so a missing or busy
    /// microphone is an error the caller sees immediately rather than an empty
    /// recording discovered on release.
    #[cfg(windows)]
    pub fn start() -> Result<Capture, VoiceError> {
        let stop = Arc::new(AtomicBool::new(false));
        let samples = Arc::new(Mutex::new(Vec::with_capacity(SAMPLE_RATE as usize * 4)));
        let ended_early = Arc::new(Mutex::new(None));
        let (ready_tx, ready_rx) = channel::<Result<(), VoiceError>>();

        let stop_t = stop.clone();
        let samples_t = samples.clone();
        let ended_t = ended_early.clone();
        let thread = std::thread::Builder::new()
            .name("digipet-capture".into())
            .spawn(move || {
                let outcome = windows_impl::run(stop_t, samples_t, ready_tx);
                if let Err(e) = outcome {
                    *ended_t.lock().unwrap() = Some(e);
                }
            })
            .map_err(|e| VoiceError::Platform(format!("capture thread: {e}")))?;

        // Wait for the device to open, not for audio to arrive.
        match ready_rx.recv_timeout(Duration::from_secs(5)) {
            Ok(Ok(())) => Ok(Capture {
                stop,
                samples,
                thread: Some(thread),
                ended_early,
            }),
            Ok(Err(e)) => {
                let _ = thread.join();
                Err(e)
            }
            Err(_) => {
                stop.store(true, Ordering::SeqCst);
                Err(VoiceError::NoMicrophone(
                    "the microphone did not open in time".into(),
                ))
            }
        }
    }

    #[cfg(not(windows))]
    pub fn start() -> Result<Capture, VoiceError> {
        Err(VoiceError::Unsupported)
    }

    /// Stop the microphone and take the recording.
    pub fn finish(mut self) -> Result<Vec<f32>, VoiceError> {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        if let Some(e) = self.ended_early.lock().unwrap().take() {
            return Err(e);
        }
        let captured = std::mem::take(&mut *self.samples.lock().unwrap());
        if captured.is_empty() {
            return Err(VoiceError::NoSpeech);
        }
        Ok(captured)
    }

    /// Stop and discard. Used when the user releases without wanting to act.
    pub fn cancel(mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        self.samples.lock().unwrap().clear();
    }

    /// Whether the duration cap has been hit, so the caller can stop on its own.
    pub fn is_full(&self) -> bool {
        self.samples
            .lock()
            .map(|s| s.len() >= MAX_SAMPLES)
            .unwrap_or(false)
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        // Belt and braces: whatever happens, the microphone closes.
        self.stop.store(true, Ordering::SeqCst);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[cfg(windows)]
mod windows_impl {
    use super::*;
    use windows::core::Interface;
    use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
    use windows::Win32::Media::Audio::{
        eCapture, eConsole, AudioCategory_Speech, AudioClientProperties, IAudioCaptureClient,
        IAudioClient, IAudioClient2, IMMDeviceEnumerator, MMDeviceEnumerator,
        AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM,
        AUDCLNT_STREAMFLAGS_EVENTCALLBACK, AUDCLNT_STREAMOPTIONS_RAW, WAVEFORMATEX,
        WAVE_FORMAT_PCM,
    };
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_ALL, COINIT_MULTITHREADED,
    };
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    /// 200 ms of buffer, in 100-nanosecond units. Generous: the thread only
    /// has to keep up with a 16 kHz mono stream, and a larger buffer costs
    /// nothing while making a scheduling hiccup harmless.
    const BUFFER_DURATION_HNS: i64 = 2_000_000;

    pub fn run(
        stop: Arc<AtomicBool>,
        samples: Arc<Mutex<Vec<f32>>>,
        ready: std::sync::mpsc::Sender<Result<(), VoiceError>>,
    ) -> Result<(), VoiceError> {
        unsafe {
            // WASAPI is happiest in a multi-threaded apartment, and this thread
            // is ours alone, so there is nothing to conflict with.
            let hr = CoInitializeEx(None, COINIT_MULTITHREADED);
            let initialized = hr.is_ok();
            let result = capture_loop(&stop, &samples, &ready);
            if initialized {
                CoUninitialize();
            }
            result
        }
    }

    unsafe fn capture_loop(
        stop: &AtomicBool,
        samples: &Mutex<Vec<f32>>,
        ready: &std::sync::mpsc::Sender<Result<(), VoiceError>>,
    ) -> Result<(), VoiceError> {
        unsafe {
            // Everything up to `Start` is setup; a failure here is reported
            // through `ready` so the caller's `start()` fails rather than
            // returning a Capture that will never produce anything.
            let setup = (|| -> Result<(IAudioClient, IAudioCaptureClient, HANDLE), VoiceError> {
                let enumerator: IMMDeviceEnumerator =
                    CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
                        .map_err(|e| VoiceError::Platform(format!("device enumerator: {e}")))?;
                let device = enumerator
                    .GetDefaultAudioEndpoint(eCapture, eConsole)
                    .map_err(|e| VoiceError::NoMicrophone(format!("{e}")))?;
                let client: IAudioClient = device
                    .Activate(CLSCTX_ALL, None)
                    .map_err(|e| VoiceError::NoMicrophone(format!("{e}")))?;

                // A raw stream was tried here and removed. Recording it for
                // whoever reaches for it next, because the reasoning is sound
                // and the result still was not.
                //
                // Laptop mic arrays run a chain of audio processing objects --
                // noise suppression, AEC, beamforming, AGC -- tuned for video
                // calls rather than recognisers, and the usual advice is to
                // bypass them with AUDCLNT_STREAMOPTIONS_RAW via
                // IAudioClient2::SetClientProperties before Initialize.
                //
                // Intel Smart Sound accepted it, and recognition did not
                // improve. What did change is that the unprocessed stream
                // carries far more background noise, so the silence trimmer
                // found speech across 4.4 seconds of a five-second window
                // instead of 1.6 -- handing Whisper back the noise that
                // trimming exists to remove. Measurably worse, for no measured
                // gain, so it is gone rather than kept on the theory that it
                // ought to help.

                // 16-bit PCM rather than float: AUTOCONVERTPCM is reliable for
                // integer formats across drivers, and i16 -> f32 is one
                // division. Asking for float here occasionally trips the
                // format negotiation on older drivers for no benefit.
                let format = WAVEFORMATEX {
                    wFormatTag: WAVE_FORMAT_PCM as u16,
                    nChannels: 1,
                    nSamplesPerSec: SAMPLE_RATE,
                    nAvgBytesPerSec: SAMPLE_RATE * 2,
                    nBlockAlign: 2,
                    wBitsPerSample: 16,
                    cbSize: 0,
                };

                // AUTOCONVERTPCM makes Windows resample and downmix from
                // whatever the microphone array actually produces. Without it,
                // Initialize fails on any device not natively at 16 kHz mono,
                // which is nearly all of them. Deliberately without
                // SRC_DEFAULT_QUALITY.
                //
                // The microphone runs at 48 kHz and Whisper needs 16 kHz, so
                // something has to resample. `SRC_DEFAULT_QUALITY` asks for the
                // converter optimised for speed rather than quality -- which is
                // the wrong side of that trade when the consumer is a speech
                // model rather than a meter. The saving is microseconds on a
                // signal we then spend a second transcribing.
                //
                // Set in the first version without thinking it through, then
                // removed after real-voice recognition came out far worse than
                // the synthesized-speech benchmark predicted.
                client
                    .Initialize(
                        AUDCLNT_SHAREMODE_SHARED,
                        AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM,
                        BUFFER_DURATION_HNS,
                        0,
                        &format,
                        None,
                    )
                    .map_err(|e| VoiceError::NoMicrophone(format!("cannot open at 16 kHz: {e}")))?;

                let event = CreateEventW(None, false, false, None)
                    .map_err(|e| VoiceError::Platform(format!("capture event: {e}")))?;
                client
                    .SetEventHandle(event)
                    .map_err(|e| VoiceError::Platform(format!("set event handle: {e}")))?;

                let capture: IAudioCaptureClient = client
                    .GetService()
                    .map_err(|e| VoiceError::Platform(format!("capture client: {e}")))?;

                client
                    .Start()
                    .map_err(|e| VoiceError::NoMicrophone(format!("cannot start capture: {e}")))?;
                Ok((client, capture, event))
            })();

            let (client, capture, event) = match setup {
                Ok(v) => {
                    let _ = ready.send(Ok(()));
                    v
                }
                Err(e) => {
                    let _ = ready.send(Err(e.clone()));
                    return Err(e);
                }
            };

            let mut hit_cap = false;
            while !stop.load(Ordering::SeqCst) {
                // Returns on the driver's cadence, or on timeout so the stop
                // flag is still checked promptly when the room is silent.
                let _ = WaitForSingleObject(event, WAIT_MS);
                if !drain(&capture, samples, &mut hit_cap)? || hit_cap {
                    break;
                }
                let _ = WAIT_OBJECT_0;
            }

            let _ = client.Stop();
            let _ = CloseHandle(event);

            if hit_cap {
                eprintln!(
                    "[voice] reached the {}s limit; transcribing what was captured",
                    MAX_UTTERANCE.as_secs()
                );
            }
            Ok(())
        }
    }

    /// Move every queued packet into the buffer. Returns false if the device
    /// went away.
    unsafe fn drain(
        capture: &IAudioCaptureClient,
        samples: &Mutex<Vec<f32>>,
        hit_cap: &mut bool,
    ) -> Result<bool, VoiceError> {
        unsafe {
            loop {
                let available = match capture.GetNextPacketSize() {
                    Ok(n) => n,
                    // The device disappearing mid-sentence is not fatal: keep
                    // what was captured and let the caller transcribe it.
                    Err(_) => return Ok(false),
                };
                if available == 0 {
                    return Ok(true);
                }

                let mut data: *mut u8 = std::ptr::null_mut();
                let mut frames: u32 = 0;
                let mut flags: u32 = 0;
                if capture
                    .GetBuffer(&mut data, &mut frames, &mut flags, None, None)
                    .is_err()
                {
                    return Ok(false);
                }

                {
                    let mut buf = samples.lock().unwrap();
                    let room = MAX_SAMPLES.saturating_sub(buf.len());
                    let take = (frames as usize).min(room);

                    if flags & (AUDCLNT_BUFFERFLAGS_SILENT.0 as u32) != 0 {
                        // Windows signals a silent packet by setting a flag
                        // rather than zeroing the memory; reading it would be
                        // reading whatever was there before.
                        buf.extend(std::iter::repeat_n(0.0f32, take));
                    } else if !data.is_null() {
                        let pcm = std::slice::from_raw_parts(data as *const i16, frames as usize);
                        // i16 -> f32 in -1.0..1.0, which is what whisper.cpp
                        // wants. 32768 not 32767: it makes the negative end
                        // exact and costs nothing at the positive end.
                        buf.extend(pcm[..take].iter().copied().map(pcm16_to_f32));
                    }

                    if buf.len() >= MAX_SAMPLES {
                        *hit_cap = true;
                    }
                }

                let _ = capture.ReleaseBuffer(frames);
                if *hit_cap {
                    return Ok(true);
                }
            }
        }
    }
}
