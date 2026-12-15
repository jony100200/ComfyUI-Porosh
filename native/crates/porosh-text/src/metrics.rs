//! What text layout needs to know about a font, and a font-free stand-in.

/// Glyph measurements at a pixel size (the em size, as in CSS).
///
/// Layout is written against this trait so it can be tested without a font file;
/// [`crate::Font`] is the real implementation.
pub trait Metrics {
    /// How far the pen moves after `ch`.
    fn advance(&self, ch: char, size: f32) -> f32;
    /// Distance from the baseline up to the top of the line.
    fn ascent(&self, size: f32) -> f32;
    /// Distance from the baseline down to the bottom of the line, as a positive number.
    fn descent(&self, size: f32) -> f32;
    /// Adjustment between two neighbouring characters; zero when the font has none.
    fn kerning(&self, _left: char, _right: char, _size: f32) -> f32 {
        0.0
    }
}

/// Every character has the same advance: a fake font for layout arithmetic.
/// The three values are fractions of the text size.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedMetrics {
    pub advance: f32,
    pub ascent: f32,
    pub descent: f32,
}

#[cfg(test)]
impl Default for FixedMetrics {
    fn default() -> Self {
        Self {
            advance: 0.5,
            ascent: 0.8,
            descent: 0.2,
        }
    }
}

#[cfg(test)]
impl Metrics for FixedMetrics {
    fn advance(&self, _ch: char, size: f32) -> f32 {
        self.advance * size
    }

    fn ascent(&self, size: f32) -> f32 {
        self.ascent * size
    }

    fn descent(&self, size: f32) -> f32 {
        self.descent * size
    }
}
