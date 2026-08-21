//! Placeholder dragon sprite with a genuinely non-rectangular alpha
//! silhouette. Built procedurally so the probe has no asset dependencies.
//!
//! The shape deliberately has concavities (between the legs, under the neck,
//! notch behind the wing) so that alpha hit-testing can be proven to be real
//! rather than a bounding-box test: there are interior points of the bounding
//! box that must NOT be hits.

pub const SPRITE_W: i32 = 180;
pub const SPRITE_H: i32 = 150;

pub struct Sprite {
    pub w: i32,
    pub h: i32,
    /// One byte per pixel, row-major, top-down. 0 = fully transparent.
    pub alpha: Vec<u8>,
    /// Premultiplied BGRA, row-major, top-down. Ready for UpdateLayeredWindow.
    pub bgra: Vec<u8>,
}

fn ellipse(px: f32, py: f32, cx: f32, cy: f32, rx: f32, ry: f32) -> bool {
    let dx = (px - cx) / rx;
    let dy = (py - cy) / ry;
    dx * dx + dy * dy <= 1.0
}

fn triangle(px: f32, py: f32, a: (f32, f32), b: (f32, f32), c: (f32, f32)) -> bool {
    let sign = |p: (f32, f32), q: (f32, f32), r: (f32, f32)| {
        (p.0 - r.0) * (q.1 - r.1) - (q.0 - r.0) * (p.1 - r.1)
    };
    let d1 = sign((px, py), a, b);
    let d2 = sign((px, py), b, c);
    let d3 = sign((px, py), c, a);
    let neg = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
    let pos = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
    !(neg && pos)
}

/// True where the dragon is solid. Facing right.
fn dragon_hit(x: f32, y: f32) -> bool {
    // Body
    if ellipse(x, y, 88.0, 88.0, 42.0, 30.0) { return true; }
    // Neck
    if ellipse(x, y, 122.0, 62.0, 16.0, 26.0) { return true; }
    // Head
    if ellipse(x, y, 143.0, 40.0, 22.0, 16.0) { return true; }
    // Snout
    if triangle(x, y, (160.0, 34.0), (178.0, 42.0), (158.0, 48.0)) { return true; }
    // Horn
    if triangle(x, y, (136.0, 26.0), (142.0, 6.0), (148.0, 26.0)) { return true; }
    // Wing (raised, leaves a notch between wing and tail)
    if triangle(x, y, (78.0, 66.0), (44.0, 14.0), (104.0, 52.0)) { return true; }
    // Tail
    if triangle(x, y, (56.0, 92.0), (6.0, 120.0), (58.0, 106.0)) { return true; }
    // Front leg
    if ellipse(x, y, 108.0, 116.0, 11.0, 22.0) { return true; }
    // Back leg  (gap between the two legs is the key concavity)
    if ellipse(x, y, 66.0, 116.0, 11.0, 22.0) { return true; }
    false
}

impl Sprite {
    pub fn build(flash: bool) -> Sprite {
        let w = SPRITE_W;
        let h = SPRITE_H;
        let mut alpha = vec![0u8; (w * h) as usize];
        let mut bgra = vec![0u8; (w * h * 4) as usize];

        // Body colour; flashes on file drop.
        let (r, g, b) = if flash { (255u32, 196u32, 64u32) } else { (74u32, 168u32, 120u32) };

        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) as usize;
                // 2x2 supersample so the silhouette edge is not aliased into
                // a hard staircase -- also gives us partial alpha values to
                // prove the hit test uses a real threshold.
                let mut cover = 0;
                for sy in 0..2 {
                    for sx in 0..2 {
                        let fx = x as f32 + 0.25 + sx as f32 * 0.5;
                        let fy = y as f32 + 0.25 + sy as f32 * 0.5;
                        if dragon_hit(fx, fy) { cover += 1; }
                    }
                }
                let a = (cover * 255 / 4) as u8;
                alpha[idx] = a;

                // Premultiplied BGRA for UpdateLayeredWindow.
                let af = a as u32;
                bgra[idx * 4]     = (b * af / 255) as u8;
                bgra[idx * 4 + 1] = (g * af / 255) as u8;
                bgra[idx * 4 + 2] = (r * af / 255) as u8;
                bgra[idx * 4 + 3] = a;
            }
        }
        Sprite { w, h, alpha, bgra }
    }

    /// Raw alpha at a sprite-local point, 0 outside the bitmap.
    pub fn alpha_at(&self, x: i32, y: i32) -> u8 {
        if x < 0 || y < 0 || x >= self.w || y >= self.h {
            return 0;
        }
        self.alpha[(y * self.w + x) as usize]
    }

    /// Alpha hit test in sprite-local coordinates.
    /// Threshold of 128 keeps the feathered edge from being clickable.
    pub fn hit_local(&self, x: i32, y: i32) -> bool {
        if x < 0 || y < 0 || x >= self.w || y >= self.h { return false; }
        self.alpha[(y * self.w + x) as usize] >= 128
    }

    /// Rebuild only the colour channels, preserving the alpha mask.
    /// Used for the drop flash so we never rebuild the silhouette.
    pub fn recolour(&mut self, r: u32, g: u32, b: u32) {
        for i in 0..(self.w * self.h) as usize {
            let af = self.alpha[i] as u32;
            self.bgra[i * 4]     = (b * af / 255) as u8;
            self.bgra[i * 4 + 1] = (g * af / 255) as u8;
            self.bgra[i * 4 + 2] = (r * af / 255) as u8;
            self.bgra[i * 4 + 3] = self.alpha[i];
        }
    }

    /// An alpha mask where every solid pixel is given alpha=1 instead of its
    /// real value. Renders as effectively invisible but, critically, is still
    /// non-zero -- which is what makes the pixel opaque to hit-testing on a
    /// per-pixel-alpha layered window. Used by variants R3 and A for the
    /// invisible hit-target window.
    pub fn ghost_bgra(&self) -> Vec<u8> {
        let mut out = vec![0u8; self.bgra.len()];
        for i in 0..(self.w * self.h) as usize {
            if self.alpha[i] >= 128 {
                out[i * 4] = 0;
                out[i * 4 + 1] = 0;
                out[i * 4 + 2] = 0;
                out[i * 4 + 3] = 1; // alpha 1: invisible to the eye, solid to the mouse
            }
        }
        out
    }
}
