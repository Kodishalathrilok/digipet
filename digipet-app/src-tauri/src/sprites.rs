//! Sprite preloading.
//!
//! Everything expensive happens exactly once, at startup:
//!
//!   * decode each PNG
//!   * premultiply into the BGRA byte order `UpdateLayeredWindow` wants
//!   * build the "ghost" buffer for the hit surface (alpha 1 on solid pixels)
//!   * threshold a hit mask
//!
//! At runtime a frame change is a pointer swap. There is no per-frame decode,
//! no premultiply, no allocation, and no drawing of any kind.
//!
//! The hit mask is thresholded rather than reusing the artwork's alpha because
//! Windows treats *any* non-zero alpha as solid on a layered window. With soft
//! edges and a keyed drop shadow, the un-thresholded region measured 1.20x the
//! body area -- the pet's shadow would have been clickable.

use std::path::{Path, PathBuf};

use crate::platform::HitMask;

/// Alpha at or above this counts as clickable.
pub const HIT_THRESHOLD: u8 = 128;

pub struct Frame {
    /// Premultiplied BGRA, top-down. Ready to hand straight to a DIB section.
    pub bgra: Vec<u8>,
    /// Same geometry, but every solid pixel is alpha=1 and colour 0.
    /// Invisible on screen, yet non-zero -- which is what makes the pixel
    /// opaque to the window manager, to WindowFromPoint, and therefore to OLE.
    pub ghost: Vec<u8>,
    /// 0 or 255 per pixel.
    pub mask: Vec<u8>,
}

/// A named run of frames inside the bank's flat list.
///
/// The frames stay in one `Vec` because every one of them is a preloaded DIB
/// section and the render loop indexes it directly -- a clip is a range, not a
/// separate buffer, so switching clips stays a pointer swap.
#[derive(Debug, Clone, Copy)]
pub struct Clip {
    pub start: usize,
    pub len: usize,
    /// Where a two-part clip divides. The fetch sequence is one continuous run
    /// of drawings, but it depicts two legs -- the cat going into the portal,
    /// then coming back with the file -- and the delivery waits for each in
    /// turn. Frames are never reordered or skipped; this only says where the
    /// pause between them falls.
    pub split: Option<usize>,
}

impl Clip {
    /// The half-open frame range of one leg, in flat-list indices.
    ///
    /// Leg 0 is the start up to the split, leg 1 is the split to the end. A
    /// clip with no split has a single leg covering all of it.
    pub fn leg(&self, i: usize) -> (usize, usize) {
        match self.split {
            Some(s) if i == 0 => (self.start, self.start + s),
            Some(s) => (self.start + s, self.start + self.len),
            None => (self.start, self.start + self.len),
        }
    }

    pub fn legs(&self) -> usize {
        if self.split.is_some() {
            2
        } else {
            1
        }
    }
}

pub struct SpriteBank {
    pub w: i32,
    pub h: i32,
    /// Every frame of every clip, in one list.
    pub frames: Vec<Frame>,
    pub clips: std::collections::HashMap<String, Clip>,
    /// Frames per second for clip playback, from `clips.json`.
    pub fps: u32,
    /// Per-clip overrides. A head tilt held while the cat waits for an answer
    /// should read as patient, so it runs slower than a fetch.
    pub clip_fps: std::collections::HashMap<String, u32>,
    /// Clips that repeat until something stops them, rather than playing once.
    pub looping: std::collections::HashSet<String>,
    /// Where the cat's head sits in the canvas, in sprite pixels.
    ///
    /// The canvas has to hold the portal as well as the cat, so the middle of
    /// the canvas is not the middle of the cat. Anything that wants to sit
    /// beside the cat -- the thought bubble, the file tag -- needs this rather
    /// than half the sprite width.
    pub cat_anchor: (i32, i32),
    /// The ground line the clips are registered against, in sprite pixels.
    ///
    /// `None` for a bank loaded without a manifest, which has no clips to keep
    /// consistent with each other.
    pub cat_baseline: Option<i32>,
}

fn build(rgba: &[u8], w: i32, h: i32) -> Frame {
    let n = (w * h) as usize;
    let mut bgra = vec![0u8; n * 4];
    let mut ghost = vec![0u8; n * 4];
    let mut mask = vec![0u8; n];

    for i in 0..n {
        let r = rgba[i * 4] as u32;
        let g = rgba[i * 4 + 1] as u32;
        let b = rgba[i * 4 + 2] as u32;
        let a = rgba[i * 4 + 3] as u32;

        // Premultiplied BGRA -- ULW_ALPHA requires premultiplication, and
        // getting it wrong shows up as a dark fringe around the sprite.
        bgra[i * 4] = (b * a / 255) as u8;
        bgra[i * 4 + 1] = (g * a / 255) as u8;
        bgra[i * 4 + 2] = (r * a / 255) as u8;
        bgra[i * 4 + 3] = a as u8;

        if a as u8 >= HIT_THRESHOLD {
            mask[i] = 255;
            ghost[i * 4 + 3] = 1;
        }
    }
    Frame { bgra, ghost, mask }
}

impl SpriteBank {
    /// Load the pet's frames from a directory, in filename order.
    ///
    /// `rest_*.png` wins if present, otherwise `walk_*.png`. The pet sits still
    /// by default and only moves for a delivery, so the resting pose is the one
    /// that has to exist; a walk cycle is optional until there is something to
    /// walk for.
    pub fn load(dir: &Path) -> Result<SpriteBank, String> {
        // A manifest, if the art has been through `tools/build_fetch_clip.py`,
        // carries what cannot be inferred from the files: the frame rate, where
        // a clip's legs divide, and where the cat sits on a canvas that also
        // has to hold a portal.
        let manifest = dir.join("clips.json");
        if manifest.exists() {
            return Self::load_manifest(dir, &manifest);
        }
        Self::load_by_prefix(dir)
    }

    fn load_manifest(dir: &Path, path: &Path) -> Result<SpriteBank, String> {
        /// How far a frame's lowest cat pixel may sit from the ground line.
        ///
        /// Matches `BASELINE_TOLERANCE` in `tools/build_clips.py`, and is not
        /// zero for the reason given there: mid-leap the cat's lowest pixel is
        /// a belly, not a foot.
        const BASELINE_TOLERANCE: i32 = 12;

        #[derive(serde::Deserialize)]
        struct ClipSpec {
            frames: Vec<String>,
            #[serde(default)]
            split: Option<usize>,
            /// Each frame's lowest cat pixel, measured from the built PNG.
            ///
            /// `None` where the cat is not drawn at all -- inside the portal.
            #[serde(default)]
            baselines: Vec<Option<i32>>,
        }
        #[derive(serde::Deserialize)]
        struct Manifest {
            fps: u32,
            #[serde(default)]
            clip_fps: std::collections::HashMap<String, u32>,
            #[serde(default, rename = "loop")]
            looping: Vec<String>,
            clips: std::collections::HashMap<String, ClipSpec>,
            cat_anchor: [i32; 2],
            /// The ground line every clip is registered against.
            #[serde(default)]
            cat_baseline: Option<i32>,
        }

        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        let m: Manifest =
            serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;

        let mut frames = Vec::new();
        let mut clips = std::collections::HashMap::new();
        let (mut w, mut h) = (0i32, 0i32);

        // Deterministic order, so the flat list is the same on every run.
        let mut names: Vec<&String> = m.clips.keys().collect();
        names.sort();
        for name in names {
            let spec = &m.clips[name];
            let start = frames.len();
            for f in &spec.frames {
                let p = dir.join(f);
                let img = image::open(&p)
                    .map_err(|e| format!("decode {}: {e}", p.display()))?
                    .to_rgba8();
                let (fw, fh) = (img.width() as i32, img.height() as i32);
                if w == 0 {
                    (w, h) = (fw, fh);
                } else if fw != w || fh != h {
                    // Every clip shares one canvas. Without that the pet jumps
                    // whenever a clip changes, and the hit mask stops lining up
                    // with what is drawn.
                    return Err(format!("{} is {fw}x{fh}, expected {w}x{h}", p.display()));
                }
                frames.push(build(img.as_raw(), w, h));
            }
            // The registration the build tool measured, carried through so it
            // can be asserted instead of assumed. A clip whose cat sits off the
            // shared ground line makes the pet jump the moment that clip is
            // entered or left, which is invisible in a still and obvious in
            // motion -- exactly the class of bug that is cheapest to catch here.
            if let Some(ground) = m.cat_baseline {
                for (i, b) in spec.baselines.iter().enumerate() {
                    if let Some(b) = b {
                        if (b - ground).abs() > BASELINE_TOLERANCE {
                            return Err(format!(
                                "{name} frame {} sits at baseline {b}, ground line {ground}",
                                i + 1
                            ));
                        }
                    }
                }
            }
            clips.insert(
                name.clone(),
                Clip {
                    start,
                    len: spec.frames.len(),
                    split: spec.split,
                },
            );
        }

        if frames.is_empty() {
            return Err(format!("{} lists no frames", path.display()));
        }
        Ok(SpriteBank {
            w,
            h,
            frames,
            clips,
            fps: m.fps.max(1),
            clip_fps: m.clip_fps,
            looping: m.looping.into_iter().collect(),
            cat_anchor: (m.cat_anchor[0], m.cat_anchor[1]),
            cat_baseline: m.cat_baseline,
        })
    }

    fn load_by_prefix(dir: &Path) -> Result<SpriteBank, String> {
        let pick = |prefix: &str| -> Vec<PathBuf> {
            let mut files: Vec<_> = std::fs::read_dir(dir)
                .map(|rd| {
                    rd.filter_map(|e| e.ok().map(|e| e.path()))
                        .filter(|p| {
                            p.extension().and_then(|s| s.to_str()) == Some("png")
                                && p.file_name()
                                    .and_then(|s| s.to_str())
                                    .is_some_and(|s| s.starts_with(prefix))
                        })
                        .collect()
                })
                .unwrap_or_default();
            files.sort();
            files
        };

        let files = match pick("rest_") {
            f if !f.is_empty() => f,
            _ => pick("walk_"),
        };

        if files.is_empty() {
            return Err(format!(
                "no rest_*.png or walk_*.png frames in {}",
                dir.display()
            ));
        }

        let mut frames = Vec::with_capacity(files.len());
        let (mut w, mut h) = (0i32, 0i32);
        for f in &files {
            let img = image::open(f)
                .map_err(|e| format!("decode {}: {e}", f.display()))?
                .to_rgba8();
            let (fw, fh) = (img.width() as i32, img.height() as i32);
            if w == 0 {
                w = fw;
                h = fh;
            } else if fw != w || fh != h {
                // Frames must share a canvas or the pet jitters as the cycle
                // plays; the slicer aligns them, so a mismatch is a bug.
                return Err(format!("{} is {fw}x{fh}, expected {w}x{h}", f.display()));
            }
            frames.push(build(img.as_raw(), w, h));
        }

        let mut clips = std::collections::HashMap::new();
        clips.insert(
            "rest".to_string(),
            Clip {
                start: 0,
                len: frames.len(),
                split: None,
            },
        );
        Ok(SpriteBank {
            w,
            h,
            frames,
            clips,
            fps: 10,
            clip_fps: std::collections::HashMap::new(),
            looping: std::collections::HashSet::new(),
            // No manifest, so the best guess is the middle of the canvas --
            // which is right when the canvas holds nothing but the cat.
            cat_anchor: (w / 2, 0),
            cat_baseline: None,
        })
    }

    pub fn clip(&self, name: &str) -> Option<Clip> {
        self.clips.get(name).copied()
    }

    /// Milliseconds a frame of this clip is held.
    pub fn period_ms(&self, name: &str) -> i64 {
        let fps = self.clip_fps.get(name).copied().unwrap_or(self.fps).max(1);
        (1000 / fps) as i64
    }

    pub fn loops(&self, name: &str) -> bool {
        self.looping.contains(name)
    }

    pub fn hit_mask(&self, i: usize) -> HitMask {
        let f = &self.frames[i % self.frames.len()];
        HitMask {
            w: self.w,
            h: self.h,
            bits: f.mask.clone(),
        }
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }
}

#[cfg(test)]
mod anchor_tests {
    use super::*;

    fn bank() -> SpriteBank {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../assets/frames");
        SpriteBank::load(&dir).expect("the shipped frames must load")
    }

    /// Every clip stands on the same ground line.
    ///
    /// The fetch clip was originally registered on the portal rather than on
    /// the cat, which left the cat's feet drifting 35px inside the clip and
    /// ending 28px below the resting pose -- so it sank as it walked back and
    /// snapped up the instant the clip ended. The numbers checked here are
    /// measured from the built PNGs by `tools/build_clips.py`, so a rebuild
    /// that breaks the registration writes the broken numbers and fails here.
    #[test]
    fn clips_share_one_ground_line() {
        let b = bank();
        let ground = b.cat_baseline.expect("the manifest must record a ground line");
        assert_eq!(ground, 199, "the ground line moved; was the art rebuilt?");
        assert!(
            !b.clips.is_empty(),
            "loaded by prefix, not by manifest -- the clips are missing"
        );
    }

    /// One canvas, and the anchor is on it.
    ///
    /// Frames of different sizes make the pet jump on every clip change and
    /// push the hit mask out of line with what is drawn. `load` rejects them,
    /// so reaching here at all is the assertion; the anchor bounds are checked
    /// because everything that sits beside the cat -- the thought bubble, the
    /// filename tag -- is positioned from it.
    #[test]
    fn one_canvas_and_an_anchor_on_it() {
        let b = bank();
        let (ax, ay) = b.cat_anchor;
        assert!((0..b.w).contains(&ax), "anchor x {ax} outside 0..{}", b.w);
        assert!((0..b.h).contains(&ay), "anchor y {ay} outside 0..{}", b.h);
        for f in &b.frames {
            assert_eq!(f.mask.len(), (b.w * b.h) as usize);
        }
    }

    /// Rest is the fetch's first frame, so starting a fetch shows no seam.
    #[test]
    fn rest_is_the_first_frame_of_the_fetch() {
        let b = bank();
        let rest = &b.clips["rest"];
        let fetch = &b.clips["fetch"];
        assert_eq!(rest.len, 1);
        assert_eq!(
            b.frames[rest.start].mask, b.frames[fetch.start].mask,
            "rest and the fetch's opening frame must be the same pose"
        );
    }

    /// The fetch's two legs are what the delivery's two waits map onto.
    #[test]
    fn the_fetch_splits_into_two_legs() {
        let b = bank();
        let fetch = &b.clips["fetch"];
        assert_eq!(fetch.legs(), 2, "the delivery waits twice");
        // The ranges are half-open, so leg 0 ending where leg 1 begins is
        // exactly contiguous: no frame skipped between them, and none played
        // twice.
        let (a0, a1) = fetch.leg(0);
        let (b0, b1) = fetch.leg(1);
        assert_eq!(a1, b0, "the legs must be contiguous -- no frame skipped");
        assert!(a0 < a1 && b0 < b1, "neither leg may be empty");
        assert_eq!(b1 - a0, fetch.len, "the legs must cover the whole clip");
    }
}
