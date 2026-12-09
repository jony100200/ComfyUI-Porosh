//! Text layout without pixels: line widths, wrapping, block size, anchors.

use crate::error::{invalid, Result};
use crate::metrics::Metrics;

/// Largest text size accepted, in pixels.
pub const MAX_TEXT_SIZE: f32 = 4096.0;

/// How the lines of a block sit against each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Align {
    #[default]
    Left,
    Center,
    Right,
}

/// Where a box sits on a canvas: three columns by three rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Anchor {
    TopLeft,
    Top,
    TopRight,
    Left,
    Center,
    Right,
    BottomLeft,
    Bottom,
    #[default]
    BottomRight,
}

/// The numbers that decide the size of a piece of text.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spacing {
    /// Text size in pixels (the em size).
    pub size: f32,
    /// Line pitch as a multiple of the size; 1.2 is the usual value.
    pub line_height: f32,
    /// Extra pixels between neighbouring characters.
    pub letter_spacing: f32,
}

impl Spacing {
    pub fn new(size: f32) -> Self {
        Self {
            size,
            line_height: 1.2,
            letter_spacing: 0.0,
        }
    }

    pub(crate) fn check(&self) -> Result<()> {
        if !self.size.is_finite() || self.size <= 0.0 || self.size > MAX_TEXT_SIZE {
            return invalid(format!(
                "text size must be above 0 and at most {MAX_TEXT_SIZE}"
            ));
        }
        if !self.line_height.is_finite() || self.line_height <= 0.0 {
            return invalid("line height must be above 0");
        }
        if !self.letter_spacing.is_finite() {
            return invalid("letter spacing must be a number");
        }
        Ok(())
    }
}

/// One laid-out line.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub text: String,
    pub width: f32,
}

/// A measured block of text. Its height is `ascent + descent + (lines - 1) * line_pitch`.
#[derive(Clone, Debug, PartialEq)]
pub struct TextBlock {
    pub lines: Vec<Line>,
    /// The widest line.
    pub width: f32,
    pub height: f32,
    pub ascent: f32,
    pub descent: f32,
    /// Distance between two baselines: the size times the line height, rounded.
    pub line_pitch: f32,
}

/// Width of one line: advances, kerning, and the letter spacing between characters.
pub fn line_width<M: Metrics + ?Sized>(metrics: &M, text: &str, spacing: &Spacing) -> f32 {
    let mut width = 0.0;
    let mut previous: Option<char> = None;
    for ch in text.chars() {
        if let Some(left) = previous {
            width += metrics.kerning(left, ch, spacing.size) + spacing.letter_spacing;
        }
        width += metrics.advance(ch, spacing.size);
        previous = Some(ch);
    }
    width
}

/// Split text into lines. Line breaks in the text are kept (an empty line stays empty);
/// with `max_width` each paragraph is also wrapped word by word. A single word wider than
/// the limit gets a line of its own and is not broken.
pub fn wrap<M: Metrics + ?Sized>(
    metrics: &M,
    text: &str,
    spacing: &Spacing,
    max_width: Option<f32>,
) -> Vec<String> {
    let mut lines = Vec::new();
    for paragraph in text.lines() {
        let Some(limit) = max_width else {
            lines.push(paragraph.to_string());
            continue;
        };
        let mut current = String::new();
        for word in paragraph.split_whitespace() {
            if current.is_empty() {
                current.push_str(word);
                continue;
            }
            let candidate = format!("{current} {word}");
            if line_width(metrics, &candidate, spacing) <= limit {
                current = candidate;
            } else {
                lines.push(std::mem::replace(&mut current, word.to_string()));
            }
        }
        lines.push(current);
    }
    lines
}

/// Measure text: its lines (wrapped when `max_width` is given) and the size of the block.
pub fn measure<M: Metrics + ?Sized>(
    metrics: &M,
    text: &str,
    spacing: &Spacing,
    max_width: Option<f32>,
) -> Result<TextBlock> {
    spacing.check()?;
    if max_width.is_some_and(|limit| !limit.is_finite() || limit <= 0.0) {
        return invalid("wrap width must be above 0");
    }
    let lines: Vec<Line> = wrap(metrics, text, spacing, max_width)
        .into_iter()
        .map(|text| {
            let width = line_width(metrics, &text, spacing);
            Line { text, width }
        })
        .collect();
    let width = lines.iter().map(|line| line.width).fold(0.0, f32::max);
    let ascent = metrics.ascent(spacing.size).max(0.0);
    let descent = metrics.descent(spacing.size).max(0.0);
    let line_pitch = (spacing.size * spacing.line_height).round();
    let extra = lines.len().saturating_sub(1) as f32 * line_pitch;
    Ok(TextBlock {
        lines,
        width,
        height: ascent + descent + extra,
        ascent,
        descent,
        line_pitch,
    })
}

/// Shorten `text` with `...` so it fits `width`; empty when not even the dots fit.
pub fn fit_ellipsis<M: Metrics + ?Sized>(
    metrics: &M,
    text: &str,
    spacing: &Spacing,
    width: f32,
) -> String {
    if line_width(metrics, text, spacing) <= width {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let shortened = |keep: usize| -> String {
        let mut out: String = chars[..keep].iter().collect();
        out.push_str("...");
        out
    };
    let (mut low, mut high) = (0, chars.len());
    while low < high {
        let middle = (low + high).div_ceil(2);
        if line_width(metrics, &shortened(middle), spacing) <= width {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    if low == 0 {
        String::new()
    } else {
        shortened(low)
    }
}

/// How far a line starts from the left edge of its block.
pub fn line_offset(align: Align, block_width: f32, line_width: f32) -> f32 {
    match align {
        Align::Left => 0.0,
        Align::Center => (block_width - line_width) / 2.0,
        Align::Right => block_width - line_width,
    }
}

/// Top-left corner of a `block` placed on a `canvas` by anchor. The margin applies on the
/// anchored sides only; centred axes ignore it.
pub fn anchor_origin(
    canvas: (usize, usize),
    block: (usize, usize),
    anchor: Anchor,
    margin: (i64, i64),
) -> (i64, i64) {
    use Anchor::*;
    let (cw, ch) = (canvas.0 as i64, canvas.1 as i64);
    let (bw, bh) = (block.0 as i64, block.1 as i64);
    let centre = |outer: i64, inner: i64| ((outer - inner) as f64 / 2.0).round() as i64;
    let x = match anchor {
        TopLeft | Left | BottomLeft => margin.0,
        Top | Center | Bottom => centre(cw, bw),
        TopRight | Right | BottomRight => cw - bw - margin.0,
    };
    let y = match anchor {
        TopLeft | Top | TopRight => margin.1,
        Left | Center | Right => centre(ch, bh),
        BottomLeft | Bottom | BottomRight => ch - bh - margin.1,
    };
    (x, y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::FixedMetrics;

    // Every character is 5 wide at size 10; ascent 8, descent 2.
    const M: FixedMetrics = FixedMetrics {
        advance: 0.5,
        ascent: 0.8,
        descent: 0.2,
    };

    fn spacing() -> Spacing {
        Spacing::new(10.0)
    }

    #[test]
    fn width_counts_spacing_between_characters_only() {
        assert_eq!(line_width(&M, "abcd", &spacing()), 20.0);
        let spaced = Spacing {
            letter_spacing: 2.0,
            ..spacing()
        };
        assert_eq!(line_width(&M, "abcd", &spaced), 26.0);
        assert_eq!(line_width(&M, "", &spaced), 0.0);
    }

    #[test]
    fn wrap_is_greedy_and_keeps_blank_lines() {
        // "aa bb" is 25 wide, "aa bb cc" is 40.
        let lines = wrap(&M, "aa bb cc\n\ndd", &spacing(), Some(25.0));
        assert_eq!(lines, ["aa bb", "cc", "", "dd"]);
        let unwrapped = wrap(&M, "aa bb cc\n\ndd", &spacing(), None);
        assert_eq!(unwrapped, ["aa bb cc", "", "dd"]);
    }

    #[test]
    fn a_word_wider_than_the_limit_keeps_its_own_line() {
        let lines = wrap(&M, "a longword b", &spacing(), Some(20.0));
        assert_eq!(lines, ["a", "longword", "b"]);
    }

    #[test]
    fn block_height_follows_the_line_pitch() {
        let block = measure(&M, "one\ntwo\nthree", &spacing(), None).unwrap();
        assert_eq!(block.lines.len(), 3);
        assert_eq!(block.line_pitch, 12.0);
        assert_eq!(block.height, 8.0 + 2.0 + 2.0 * 12.0);
        assert_eq!(block.width, 25.0);
    }

    #[test]
    fn bad_sizes_are_errors() {
        assert!(measure(&M, "a", &Spacing::new(0.0), None).is_err());
        assert!(measure(&M, "a", &Spacing::new(f32::NAN), None).is_err());
        assert!(measure(&M, "a", &spacing(), Some(0.0)).is_err());
    }

    #[test]
    fn ellipsis_keeps_what_fits() {
        // 30 wide holds six characters: three letters and the dots.
        assert_eq!(fit_ellipsis(&M, "abcdefgh", &spacing(), 30.0), "abc...");
        assert_eq!(fit_ellipsis(&M, "abc", &spacing(), 30.0), "abc");
        assert_eq!(fit_ellipsis(&M, "abcdefgh", &spacing(), 14.0), "");
    }

    #[test]
    fn anchors_cover_the_nine_positions() {
        let at = |anchor| anchor_origin((100, 60), (20, 10), anchor, (5, 3));
        assert_eq!(at(Anchor::TopLeft), (5, 3));
        assert_eq!(at(Anchor::Top), (40, 3));
        assert_eq!(at(Anchor::TopRight), (75, 3));
        assert_eq!(at(Anchor::Left), (5, 25));
        assert_eq!(at(Anchor::Center), (40, 25));
        assert_eq!(at(Anchor::Right), (75, 25));
        assert_eq!(at(Anchor::BottomLeft), (5, 47));
        assert_eq!(at(Anchor::Bottom), (40, 47));
        assert_eq!(at(Anchor::BottomRight), (75, 47));
    }

    #[test]
    fn alignment_offsets() {
        assert_eq!(line_offset(Align::Left, 30.0, 10.0), 0.0);
        assert_eq!(line_offset(Align::Center, 30.0, 10.0), 10.0);
        assert_eq!(line_offset(Align::Right, 30.0, 10.0), 20.0);
    }
}
