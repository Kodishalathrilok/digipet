//! Where the Whisper model lives, how it gets there, and whether to trust it.
//!
//! The model is a 30-60 MB binary blob that cannot ship in the installer
//! without tripling its size, so it is acquired on first use. Three rules
//! shape everything here:
//!
//! 1. **Never silently.** A download starts only when something explicitly
//!    calls `download`, which happens only when the user asks. Merely wanting
//!    to talk to the cat does not reach out to the network.
//! 2. **Never half a model.** Bytes land in a `.part` file and are renamed
//!    into place only after the whole transfer succeeds and the file passes
//!    inspection. An interrupted download leaves a `.part` behind, which is
//!    detectable, resumable-by-retry, and never loadable by mistake.
//! 3. **Always replaceable by hand.** The directory layout and file names are
//!    plain and documented, so an offline machine can have the file copied in
//!    over USB and everything works with no network at all.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use serde::Serialize;

/// A model DigiPet knows how to use.
///
/// Adding `base.en` later is this table plus nothing else -- the loader, the
/// provider and the capture path are all size-agnostic.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ModelSpec {
    /// The name used in configuration, e.g. "tiny.en".
    pub name: &'static str,
    pub file_name: &'static str,
    pub url: &'static str,
    /// Published size, for the "this will download N MB" prompt.
    pub approx_bytes: u64,
    /// Anything smaller than this is not a plausible copy of this model.
    /// Guards against a truncated transfer that still renamed successfully,
    /// and against an HTML error page saved under the model's name.
    pub min_bytes: u64,
}

/// The default. `tiny.en` rather than `base.en` because this machine runs with
/// under a gigabyte available and `base.en` roughly doubles resident cost for
/// an accuracy gain we have not measured yet.
pub const DEFAULT_MODEL: &str = "tiny.en";

/// Quantized q5_1 weights from the whisper.cpp model repository. Free to
/// download, no account, no key, no paid host.
pub const KNOWN_MODELS: &[ModelSpec] = &[
    ModelSpec {
        name: "tiny.en",
        file_name: "ggml-tiny.en-q5_1.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-tiny.en-q5_1.bin",
        approx_bytes: 32_600_000,
        min_bytes: 20_000_000,
    },
    ModelSpec {
        name: "base.en",
        file_name: "ggml-base.en-q5_1.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en-q5_1.bin",
        approx_bytes: 59_700_000,
        min_bytes: 40_000_000,
    },
    // Available, not default. Originally ruled out on memory: this machine
    // runs with well under a gigabyte free, and a resident `small.en` would
    // have been indefensible.
    //
    // Lazy loading changed that calculus. The model is loaded on a press and
    // unloaded after an idle timeout, so its cost is a spike lasting one
    // transcription rather than a permanent tenant. That is a different
    // question from the one the original decision answered.
    //
    // It earns its place because `tiny.en` and `base.en` both failed on a real
    // speaker with an accent in a room with background noise -- not marginally,
    // but on every phrase, with high confidence. Model capacity is the one
    // variable left after capture was verified correct by ear.
    ModelSpec {
        name: "small.en",
        file_name: "ggml-small.en-q5_1.bin",
        url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en-q5_1.bin",
        approx_bytes: 190_000_000,
        min_bytes: 120_000_000,
    },
];

pub fn spec_for(name: &str) -> Option<&'static ModelSpec> {
    KNOWN_MODELS.iter().find(|m| m.name == name)
}

/// Which model this installation should use.
///
/// `DIGIPET_WHISPER_MODEL=base.en` switches it with no code change, which is
/// what makes the eventual benchmark a configuration exercise rather than a
/// patch.
pub fn configured_spec() -> &'static ModelSpec {
    let want = std::env::var("DIGIPET_WHISPER_MODEL").unwrap_or_else(|_| DEFAULT_MODEL.into());
    spec_for(&want).unwrap_or_else(|| {
        if !want.is_empty() && want != DEFAULT_MODEL {
            eprintln!("[voice] unknown model {want:?}, using {DEFAULT_MODEL}");
        }
        spec_for(DEFAULT_MODEL).expect("the default model must be in KNOWN_MODELS")
    })
}

/// `%LOCALAPPDATA%\digipet\models`. Beside the database, deliberately not in
/// Documents or Downloads -- those are indexed, and an indexer that discovers
/// its own speech model is a small absurdity worth avoiding.
pub fn models_dir() -> Option<PathBuf> {
    let dir = crate::known_folders::app_data_dir()?.join("models");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir)
}

pub fn model_path(spec: &ModelSpec) -> Option<PathBuf> {
    Some(models_dir()?.join(spec.file_name))
}

fn part_path(spec: &ModelSpec) -> Option<PathBuf> {
    Some(models_dir()?.join(format!("{}.part", spec.file_name)))
}

// -------------------------------------------------------------------- state

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "state", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ModelState {
    /// Not on disk. The user has never been asked, or said no.
    Missing,
    /// A `.part` file is present: a previous attempt did not finish.
    Incomplete {
        bytes: u64,
    },
    /// Present but not a usable model file.
    Invalid {
        reason: String,
    },
    Downloading {
        received: u64,
        total: u64,
    },
    Ready {
        bytes: u64,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelStatus {
    pub model: ModelSpec,
    /// Display path. Shown so a user can drop the file in by hand.
    pub directory: String,
    pub state: ModelState,
}

/// Look at the disk and say what is there. Cheap; no model is loaded.
pub fn inspect(spec: &ModelSpec) -> ModelState {
    let Some(dir) = models_dir() else {
        return ModelState::Invalid {
            reason: "the application data directory is unavailable".into(),
        };
    };
    inspect_in(&dir, spec)
}

/// The directory-taking form.
///
/// Split out so the model-management tests can point at a temporary directory
/// instead of the real `%LOCALAPPDATA%`. A test that depended on whether this
/// developer's machine happened to have the model installed would pass or fail
/// for reasons unrelated to the code.
pub fn inspect_in(dir: &Path, spec: &ModelSpec) -> ModelState {
    let path = dir.join(spec.file_name);
    if !path.exists() {
        let part = dir.join(format!("{}.part", spec.file_name));
        if let Ok(md) = std::fs::metadata(&part) {
            return ModelState::Incomplete { bytes: md.len() };
        }
        return ModelState::Missing;
    }
    match verify(&path, spec) {
        Ok(bytes) => ModelState::Ready { bytes },
        Err(reason) => ModelState::Invalid { reason },
    }
}

/// Is this file plausibly the model it claims to be?
///
/// Two checks, and an honest note about a third. Size catches truncation and
/// the classic "saved the error page" failure. The GGML magic catches a file
/// that is the right size but the wrong thing entirely.
///
/// What is deliberately *not* here is a pinned SHA-256. Publishing a digest I
/// have not verified against the real artefact would be security theatre --
/// a constant that looks authoritative while proving nothing. Instead the hash
/// of whatever was downloaded is recorded beside the file (see `download`), so
/// later tampering is detectable even though first-fetch trust rests on TLS.
pub fn verify(path: &Path, spec: &ModelSpec) -> Result<u64, String> {
    let md = std::fs::metadata(path).map_err(|e| format!("cannot read the model file: {e}"))?;
    let len = md.len();
    if len < spec.min_bytes {
        return Err(format!(
            "the file is {len} bytes, too small to be {}",
            spec.name
        ));
    }
    let mut f = std::fs::File::open(path).map_err(|e| format!("cannot open the model: {e}"))?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)
        .map_err(|e| format!("cannot read the model header: {e}"))?;
    // The endianness trap, recorded because the first version of this got it
    // wrong and rejected a perfectly good 32 MB download.
    //
    // whisper.cpp writes `GGML_FILE_MAGIC` (0x67676d6c) as a little-endian
    // u32, so the bytes on disk read `6c 6d 67 67` -- "lmgg", not "ggml". GGUF
    // stores its magic as four ASCII characters in order, so that one really
    // does read "GGUF". Comparing the parsed integer rather than the raw bytes
    // makes which convention applies explicit.
    const GGML_MAGIC: u32 = 0x6767_6d6c;
    let as_le = u32::from_le_bytes(magic);
    if as_le != GGML_MAGIC && &magic != b"GGUF" {
        return Err("this file is not a ggml model".into());
    }
    Ok(len)
}

// ----------------------------------------------------------------- download

/// Shared progress, so the UI can poll while a transfer runs.
pub type Progress = Arc<Mutex<ModelState>>;

pub fn new_progress(initial: ModelState) -> Progress {
    Arc::new(Mutex::new(initial))
}

/// Fetch the model. Blocking; call it from a worker thread.
///
/// Never called except from an explicit user action -- there is no code path
/// that reaches this from starting the app or from pressing talk.
pub fn download(spec: &'static ModelSpec, progress: Progress) -> Result<PathBuf, String> {
    let dest = model_path(spec).ok_or("the application data directory is unavailable")?;
    let part = part_path(spec).ok_or("the application data directory is unavailable")?;

    if dest.exists() {
        if let Ok(bytes) = verify(&dest, spec) {
            *progress.lock().unwrap() = ModelState::Ready { bytes };
            return Ok(dest);
        }
        // A file that is present but invalid is replaced rather than appended
        // to; resuming into a corrupt file just produces a bigger corrupt file.
        let _ = std::fs::remove_file(&dest);
    }
    // Always restart. Range-resume would need a server that honours it and an
    // integrity story for the bytes already on disk; for a 32 MB file, retry
    // is simpler and cannot produce a subtly spliced model.
    let _ = std::fs::remove_file(&part);

    set(
        &progress,
        ModelState::Downloading {
            received: 0,
            total: spec.approx_bytes,
        },
    );

    let resp = ureq::get(spec.url)
        .call()
        .map_err(|e| format!("download failed: {e}"))?;

    let total = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(spec.approx_bytes);

    let mut reader = resp.into_body().into_reader();
    let mut file = std::fs::File::create(&part)
        .map_err(|e| format!("cannot write to the models directory: {e}"))?;

    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    let mut received: u64 = 0;
    loop {
        let n = match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) => {
                // Leave the .part behind: `inspect` reports Incomplete, which
                // is a more useful thing for the user to see than silence.
                set(&progress, ModelState::Incomplete { bytes: received });
                return Err(format!("download interrupted: {e}"));
            }
        };
        if let Err(e) = file.write_all(&buf[..n]) {
            set(&progress, ModelState::Incomplete { bytes: received });
            return Err(format!("cannot write the model: {e}"));
        }
        hasher.update(&buf[..n]);
        received += n as u64;
        set(&progress, ModelState::Downloading { received, total });
    }
    if let Err(e) = file.sync_all() {
        set(&progress, ModelState::Incomplete { bytes: received });
        return Err(format!("cannot flush the model to disk: {e}"));
    }
    drop(file);

    // Inspect *before* the rename, so a bad transfer never occupies the real
    // name even briefly.
    if let Err(reason) = verify(&part, spec) {
        let _ = std::fs::remove_file(&part);
        set(
            &progress,
            ModelState::Invalid {
                reason: reason.clone(),
            },
        );
        return Err(reason);
    }
    std::fs::rename(&part, &dest).map_err(|e| format!("cannot install the model: {e}"))?;

    // Record what we got. Not a trust anchor for this download -- TLS was --
    // but it makes a later silent modification of the file visible.
    let digest = hasher.finish();
    let _ = std::fs::write(dest.with_extension("bin.sha256"), &digest);
    eprintln!(
        "[voice] model {} installed ({received} bytes, sha256 {digest})",
        spec.name
    );

    set(&progress, ModelState::Ready { bytes: received });
    Ok(dest)
}

fn set(p: &Progress, s: ModelState) {
    if let Ok(mut g) = p.lock() {
        *g = s;
    }
}

/// Remove a stalled partial download so the next attempt starts clean.
pub fn clear_partial(spec: &ModelSpec) {
    if let Some(part) = part_path(spec) {
        let _ = std::fs::remove_file(part);
    }
}

// ------------------------------------------------------------------- sha256

/// A small SHA-256, so recording the digest of a downloaded file does not pull
/// in a cryptography crate for one non-security-critical use.
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffered: usize,
    length: u64,
}

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

impl Default for Sha256 {
    fn default() -> Self {
        Sha256::new()
    }
}

impl Sha256 {
    pub fn new() -> Sha256 {
        Sha256 {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buffer: [0u8; 64],
            buffered: 0,
            length: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.length = self.length.wrapping_add(data.len() as u64);
        if self.buffered > 0 {
            let take = (64 - self.buffered).min(data.len());
            self.buffer[self.buffered..self.buffered + take].copy_from_slice(&data[..take]);
            self.buffered += take;
            data = &data[take..];
            if self.buffered == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffered = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buffered = data.len();
        }
    }

    pub fn finish(mut self) -> String {
        let bits = self.length.wrapping_mul(8);
        self.update(&[0x80]);
        while self.buffered != 56 {
            self.update(&[0x00]);
        }
        // `update` counted the padding; the length field must be the original.
        let block = {
            let mut b = self.buffer;
            b[56..64].copy_from_slice(&bits.to_be_bytes());
            b
        };
        self.compress(&block);
        self.state
            .iter()
            .map(|w| format!("{w:08x}"))
            .collect::<String>()
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (s, v) in self
            .state
            .iter_mut()
            .zip([a, b, c, d, e, f, g, h].into_iter())
        {
            *s = s.wrapping_add(v);
        }
    }
}
