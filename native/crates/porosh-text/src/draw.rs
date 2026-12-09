//! Text drawn onto an image: fill, outline, shadow, background box, opacity, placement.

use porosh_image::mask_morph::grow;
use porosh_image::{Channels, Color, Image, Mask};

use crate::error::{invalid, Result};
use crate::font::Font;
use crate::layout::{anchor_origin, measure, Align, Anchor, Spacing};
use crate::metrics::Metrics;

/// Largest outline width and shadow offset accepted, in pixels.
pub const MAX_EFFECT: usize = 256;

/// A line around every glyph.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outline {
    pub width: usize,
    pub color: Color,
}

/// A copy of the text behind it, moved by (`dx`, `dy`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shadow {
    pub dx: i32,
    pub dy: i32,
    pub color: Color,
}

/// A filled box behind the text; its opacity is the colour's alpha.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Background {
    pub color: Color,
    pub pad_x: usize,
    pub pad_y: usize,
}

impl Background {
    /// The overlay's padding: 16 by 10 pixels.
    pub fn new(color: Color) -> Self {
        Self {
            color,
            pad_x: 16,
            pad_y: 10,
        }
    }
}

/// How a piece of text looks.
#[derive(Clone, Debug, PartialEq)]
pub struct TextStyle {
    /// Text size in pixels (the em size).
    pub size: f32,
    pub color: Color,
    /// Opacity of the whole layer (text, outline, shadow and box together), 0 to 1.
    pub opacity: f32,
    pub align: Align,
    pub line_height: f32,
    pub letter_spacing: f32,
    /// Wrap lines at this width; `None` breaks only where the text does.
    pub max_width: Option<f32>,
    pub outline: Option<Outline>,
    pub shadow: Option<Shadow>,
    pub background: Option<Background>,
}

impl Default for TextStyle {
    fn default() -> Self {
        Self {
            size: 64.0,
            color: [1.0, 1.0, 1.0, 1.0],
            opacity: 1.0,
            align: Align::Left,
            line_height: 1.2,
            letter_spacing: 0.0,
            max_width: None,
            outline: None,
            shadow: None,
            background: None,
        }
    }
}

impl TextStyle {
    pub fn spacing(&self) -> Spacing {
        Spacing {
            size: self.size,
            line_height: self.line_height,
            letter_spacing: self.letter_spacing,
        }
    }

    fn padding(&self) -> (usize, usize) {
        self.background.map_or((0, 0), |b| (b.pad_x, b.pad_y))
    }

    fn check(&self) -> Result<()> {
        self.spacing().check()?;
        if !self.opacity.is_finite() {
            return invalid("opacity must be a number");
        }
        let outline = self.outline.map_or(0, |o| o.width);
        let shadow = self
            .shadow
            .map_or(0, |s| s.dx.unsigned_abs().max(s.dy.unsigned_abs()) as usize);
        let (pad_x, pad_y) = self.padding();
        if outline.max(shadow).max(pad_x).max(pad_y) > MAX_EFFECT {
            return invalid(format!(
                "outline, shadow offset and padding are limited to {MAX_EFFECT} pixels"
            ));
        }
        Ok(())
    }
}

/// Where the text box goes on the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Position {
    /// Top-left corner of the box; may lie outside the image, the text is clipped.
    At { x: i64, y: i64 },
    /// One of nine anchors with a margin from the anchored edges.
    Anchored {
        anchor: Anchor,
        margin_x: i64,
        margin_y: i64,
    },
}

/// Where the box (text plus background padding) ended up.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Placed {
    pub x: i64,
    pub y: i64,
    pub width: usize,
    pub height: usize,
}

/// Size of the box `draw_text` would draw: the text block plus the background padding.
/// An empty text has no box.
pub fn text_box<M: Metrics + ?Sized>(
    metrics: &M,
    text: &str,
    style: &TextStyle,
) -> Result<(usize, usize)> {
    style.check()?;
    if text.is_empty() {
        return Ok((0, 0));
    }
    let block = measure(metrics, text, &style.spacing(), style.max_width)?;
    let (pad_x, pad_y) = style.padding();
    let side = |inner: f32, pad: usize| ((inner + 2.0 * pad as f32).round() as usize).max(1);
    Ok((side(block.width, pad_x), side(block.height, pad_y)))
}

/// Draw `text` onto a copy of `image`. Returns the new image and where the box landed.
pub fn draw_text(
    image: &Image,
    font: &Font,
    text: &str,
    position: Position,
    style: &TextStyle,
) -> Result<(Image, Placed)> {
    let (width, height) = text_box(font, text, style)?;
    if width == 0 || height == 0 {
        return Ok((image.clone(), Placed::default()));
    }
    let (x, y) = match position {
        Position::At { x, y } => (x, y),
        Position::Anchored {
            anchor,
            margin_x,
            margin_y,
        } => anchor_origin(image.size(), (width, height), anchor, (margin_x, margin_y)),
    };
    let spacing = style.spacing();
    let block = measure(font, text, &spacing, style.max_width)?;
    let coverage = font.rasterise(&block, &spacing, style.align)?;

    // Everything is drawn on a transparent layer first, so the opacity applies once.
    let outline = style.outline.map_or(0, |o| o.width);
    let reach = style
        .shadow
        .map_or(0, |s| s.dx.unsigned_abs().max(s.dy.unsigned_abs()) as usize);
    let margin = (outline + reach) as i64;
    let mut layer = Image::filled(
        width + 2 * margin as usize,
        height + 2 * margin as usize,
        Channels::Rgba,
        [0.0; 4],
    )?;
    if let Some(background) = style.background {
        fill_rect(&mut layer, margin, margin, width, height, background.color);
    }
    let (pad_x, pad_y) = style.padding();
    let (text_x, text_y) = (margin + pad_x as i64, margin + pad_y as i64);
    let grown = match style.outline {
        Some(o) if o.width > 0 => Some(grow(&padded(&coverage, o.width)?, o.width as i32, true)?),
        _ => None,
    };
    if let Some(shadow) = style.shadow {
        let (dx, dy) = (i64::from(shadow.dx), i64::from(shadow.dy));
        match &grown {
            Some(mask) => {
                let k = outline as i64;
                composite_mask(
                    &mut layer,
                    mask,
                    text_x - k + dx,
                    text_y - k + dy,
                    shadow.color,
                )
            }
            None => composite_mask(
                &mut layer,
                &coverage,
                text_x + dx,
                text_y + dy,
                shadow.color,
            ),
        }
    }
    if let (Some(mask), Some(o)) = (&grown, style.outline) {
        let k = outline as i64;
        composite_mask(&mut layer, mask, text_x - k, text_y - k, o.color);
    }
    composite_mask(&mut layer, &coverage, text_x, text_y, style.color);

    let mut out = image.clone();
    composite_layer(&mut out, &layer, x - margin, y - margin, style.opacity);
    Ok((
        out,
        Placed {
            x,
            y,
            width,
            height,
        },
    ))
}

/// The mask with `border` empty pixels added on every side.
fn padded(mask: &Mask, border: usize) -> Result<Mask> {
    let (w, h) = mask.size();
    let (pw, ph) = (w + 2 * border, h + 2 * border);
    let mut data = vec![0.0f32; pw * ph];
    for row in 0..h {
        let at = (row + border) * pw + border;
        data[at..at + w].copy_from_slice(&mask.data()[row * w..(row + 1) * w]);
    }
    Ok(Mask::new(pw, ph, data)?)
}

/// Source-over for one pixel of an RGB or RGBA image.
fn over(pixel: &mut [f32], color: &[f32], alpha: f32) {
    let alpha = alpha.clamp(0.0, 1.0);
    if alpha <= 0.0 {
        return;
    }
    if pixel.len() < 4 {
        for (dst, src) in pixel.iter_mut().zip(color) {
            *dst = *dst * (1.0 - alpha) + src * alpha;
        }
        return;
    }
    let below = pixel[3] * (1.0 - alpha);
    let total = alpha + below;
    if total > 0.0 {
        for (dst, src) in pixel.iter_mut().zip(color).take(3) {
            *dst = (src * alpha + *dst * below) / total;
        }
    }
    pixel[3] = total;
}

/// The part of a `w` by `h` source placed at (`x`, `y`) that lies inside the destination:
/// (first column, first row, one past the last column, one past the last row) in source
/// coordinates.
fn clip(dst: (usize, usize), x: i64, y: i64, w: usize, h: usize) -> (i64, i64, i64, i64) {
    let x0 = (-x).max(0);
    let y0 = (-y).max(0);
    let x1 = (dst.0 as i64 - x).min(w as i64);
    let y1 = (dst.1 as i64 - y).min(h as i64);
    (x0, y0, x1, y1)
}

/// Blend `color` over a rectangle; the colour's alpha is the strength.
pub(crate) fn fill_rect(image: &mut Image, x: i64, y: i64, w: usize, h: usize, color: Color) {
    let (iw, c) = (image.width(), image.channel_count());
    let (x0, y0, x1, y1) = clip(image.size(), x, y, w, h);
    let data = image.data_mut();
    for sy in y0..y1 {
        for sx in x0..x1 {
            let at = ((y + sy) as usize * iw + (x + sx) as usize) * c;
            over(&mut data[at..at + c], &color, color[3]);
        }
    }
}

/// Blend `color` through a coverage mask whose top-left corner is at (`x`, `y`).
pub(crate) fn composite_mask(image: &mut Image, mask: &Mask, x: i64, y: i64, color: Color) {
    let (iw, c) = (image.width(), image.channel_count());
    let (mw, mh) = mask.size();
    let (x0, y0, x1, y1) = clip(image.size(), x, y, mw, mh);
    let data = image.data_mut();
    for sy in y0..y1 {
        for sx in x0..x1 {
            let coverage = mask.data()[sy as usize * mw + sx as usize];
            let at = ((y + sy) as usize * iw + (x + sx) as usize) * c;
            over(&mut data[at..at + c], &color, coverage * color[3]);
        }
    }
}

/// Blend an RGBA layer over the image with one opacity for the whole layer.
pub(crate) fn composite_layer(image: &mut Image, layer: &Image, x: i64, y: i64, opacity: f32) {
    let (iw, c) = (image.width(), image.channel_count());
    let (lw, lh) = layer.size();
    let lc = layer.channel_count();
    let (x0, y0, x1, y1) = clip(image.size(), x, y, lw, lh);
    let data = image.data_mut();
    for sy in y0..y1 {
        for sx in x0..x1 {
            let from = (sy as usize * lw + sx as usize) * lc;
            let pixel = &layer.data()[from..from + lc];
            let alpha = if lc == 4 { pixel[3] } else { 1.0 };
            let at = ((y + sy) as usize * iw + (x + sx) as usize) * c;
            over(&mut data[at..at + c], pixel, alpha * opacity);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::FixedMetrics;

    #[test]
    fn box_adds_the_background_padding() {
        let metrics = FixedMetrics::default();
        let mut style = TextStyle {
            size: 10.0,
            ..TextStyle::default()
        };
        // Four characters of 5: 20 wide; ascent 8 + descent 2: 10 high.
        assert_eq!(text_box(&metrics, "abcd", &style).unwrap(), (20, 10));
        style.background = Some(Background::new([0.0, 0.0, 0.0, 1.0]));
        assert_eq!(text_box(&metrics, "abcd", &style).unwrap(), (52, 30));
        assert_eq!(text_box(&metrics, "", &style).unwrap(), (0, 0));
    }

    #[test]
    fn bad_style_values_are_errors() {
        let metrics = FixedMetrics::default();
        let style = TextStyle {
            opacity: f32::NAN,
            ..TextStyle::default()
        };
        assert!(text_box(&metrics, "a", &style).is_err());
        let style = TextStyle {
            outline: Some(Outline {
                width: MAX_EFFECT + 1,
                color: [0.0; 4],
            }),
            ..TextStyle::default()
        };
        assert!(text_box(&metrics, "a", &style).is_err());
    }

    #[test]
    fn over_blends_rgb_and_rgba() {
        let mut rgb = [0.0, 0.0, 0.0];
        over(&mut rgb, &[1.0, 1.0, 1.0, 1.0], 0.25);
        assert_eq!(rgb, [0.25, 0.25, 0.25]);
        let mut clear = [0.0, 0.0, 0.0, 0.0];
        over(&mut clear, &[1.0, 0.5, 0.0, 1.0], 0.5);
        assert_eq!(clear, [1.0, 0.5, 0.0, 0.5]);
    }

    #[test]
    fn rectangles_are_clipped_to_the_image() {
        let mut image = Image::filled(4, 4, Channels::Rgb, [0.0, 0.0, 0.0, 1.0]).unwrap();
        fill_rect(&mut image, -2, -2, 4, 4, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(image.pixel(1, 1).unwrap()[0], 1.0);
        assert_eq!(image.pixel(2, 2).unwrap()[0], 0.0);
        fill_rect(&mut image, 10, 10, 4, 4, [1.0, 1.0, 1.0, 1.0]);
        fill_rect(&mut image, -10, -10, 4, 4, [1.0, 1.0, 1.0, 1.0]);
    }
}
