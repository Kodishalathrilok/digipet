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

use std::path::Path;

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

pub struct SpriteBank {
    pub w: i32,
    pub h: i32,
    pub frames: Vec<Frame>,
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
    /// Load `walk_*.png` from a directory, in filename order.
    pub fn load(dir: &Path) -> Result<SpriteBank, String> {
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| format!("cannot read {}: {e}", dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension().and_then(|s| s.to_str()) == Some("png")
                    && p.file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.starts_with("walk_"))
            })
            .collect();
        files.sort();

        if files.is_empty() {
            return Err(format!("no walk_*.png frames in {}", dir.display()));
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
                return Err(format!(
                    "{} is {fw}x{fh}, expected {w}x{h}",
                    f.display()
                ));
            }
            frames.push(build(img.as_raw(), w, h));
        }

        Ok(SpriteBank { w, h, frames })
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
