//! The real [`Metrics`]: a font file the caller supplies, rasterised with `ab_glyph`.
//!
//! Each character is drawn as its own glyph, left to right. That is correct for Latin and
//! for the base letters and standalone signs of Bengali; conjuncts, reordered vowel signs
//! and ligatures need a shaper and are not produced here.

use std::path::Path;

use ab_glyph::{point, Font as _, FontVec, PxScale, ScaleFont as _};
use porosh_image::Mask;

use crate::error::{invalid, Error, Result};
use crate::layout::{line_offset, Align, Spacing, TextBlock};
use crate::metrics::Metrics;

/// Largest side of a rendered text block, in pixels.
pub const MAX_BLOCK_SIDE: usize = 16384;

/// A loaded font. The bytes always come from the caller; the crate ships no font.
pub struct Font {
    inner: FontVec,
}

impl Font {
    /// A font from the bytes of a `.ttf` or `.otf` file.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_collection(bytes, 0)
    }

    /// Face `index` of a font collection (`.ttc`); index 0 also reads a plain font file.
    pub fn from_collection(bytes: Vec<u8>, index: u32) -> Result<Self> {
        FontVec::try_from_vec_and_index(bytes, index)
            .map(|inner| Self { inner })
            .map_err(|_| Error::Font("the data is not a font this crate can read".into()))
    }

    /// A font read from a file.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path)
            .map_err(|error| Error::Font(format!("cannot read {}: {error}", path.display())))?;
        Self::from_bytes(bytes)
    }

    /// Whether the font has a glyph for `ch`.
    pub fn has_glyph(&self, ch: char) -> bool {
        self.inner.glyph_id(ch).0 != 0
    }

    /// The characters of `text` the font cannot draw (white space is never reported).
    pub fn missing_glyphs(&self, text: &str) -> Vec<char> {
        let mut missing: Vec<char> = Vec::new();
        for ch in text.chars() {
            if !ch.is_whitespace() && !self.has_glyph(ch) && !missing.contains(&ch) {
                missing.push(ch);
            }
        }
        missing
    }

    /// `ab_glyph` scales by line height; this turns an em size into that scale.
    fn scale(&self, size: f32) -> PxScale {
        match self.inner.units_per_em() {
            Some(units) if units > 0.0 => {
                PxScale::from(size * self.inner.height_unscaled() / units)
            }
            _ => PxScale::from(size),
        }
    }

    /// Coverage of a measured block: one value per pixel, 0 to 1, the block's top-left
    /// corner at (0, 0).
    pub fn rasterise(&self, block: &TextBlock, spacing: &Spacing, align: Align) -> Result<Mask> {
        spacing.check()?;
        if !block.width.is_finite() || !block.height.is_finite() {
            return invalid("the text block has no usable size");
        }
        let width = block.width.ceil().max(1.0) as usize;
        let height = block.height.ceil().max(1.0) as usize;
        if width > MAX_BLOCK_SIDE || height > MAX_BLOCK_SIDE {
            return invalid(format!("the text is larger than {MAX_BLOCK_SIDE} pixels"));
        }
        let scale = self.scale(spacing.size);
        let scaled = self.inner.as_scaled(scale);
        let mut data = vec![0.0f32; width * height];
        for (row, line) in block.lines.iter().enumerate() {
            let mut pen = line_offset(align, block.width, line.width);
            let baseline = block.ascent + row as f32 * block.line_pitch;
            let mut previous = None;
            for ch in line.text.chars() {
                let id = self.inner.glyph_id(ch);
                if let Some(left) = previous {
                    pen += scaled.kern(left, id) + spacing.letter_spacing;
                }
                let glyph = id.with_scale_and_position(scale, point(pen, baseline));
                if let Some(outline) = self.inner.outline_glyph(glyph) {
                    let bounds = outline.px_bounds();
                    let (left, top) = (bounds.min.x as i64, bounds.min.y as i64);
                    outline.draw(|gx, gy, coverage| {
                        let (x, y) = (left + i64::from(gx), top + i64::from(gy));
                        if x >= 0 && y >= 0 && (x as usize) < width && (y as usize) < height {
                            let cell = &mut data[y as usize * width + x as usize];
                            *cell = (*cell + coverage).min(1.0);
                        }
                    });
                }
                pen += scaled.h_advance(id);
                previous = Some(id);
            }
        }
        Ok(Mask::new(width, height, data)?)
    }
}

impl Metrics for Font {
    fn advance(&self, ch: char, size: f32) -> f32 {
        let scaled = self.inner.as_scaled(self.scale(size));
        scaled.h_advance(self.inner.glyph_id(ch))
    }

    fn ascent(&self, size: f32) -> f32 {
        self.inner.as_scaled(self.scale(size)).ascent()
    }

    fn descent(&self, size: f32) -> f32 {
        -self.inner.as_scaled(self.scale(size)).descent()
    }

    fn kerning(&self, left: char, right: char, size: f32) -> f32 {
        let scaled = self.inner.as_scaled(self.scale(size));
        scaled.kern(self.inner.glyph_id(left), self.inner.glyph_id(right))
    }
}
