//! Resize engine: one planner turns a mode into scale, crop and pad steps, so the
//! reported output size and the pixels always agree. Image and mask go through the
//! same steps; the mask is always resampled with nearest to keep hard edges.

use serde::{Deserialize, Serialize};

use crate::crop::{crop_image, crop_mask};
use crate::error::{check_same, invalid, Error, Result};
use crate::image::{Color, Image, Mask};
use crate::resample::{resize_image, resize_mask, Filter};

/// Smallest and largest side any mode may produce.
pub const MIN_SIDE: usize = 8;
pub const MAX_SIDE: usize = 16384;
/// No mode enlarges by more than this.
pub const MAX_FACTOR: f64 = 8.0;

/// Nine-position anchor. For cover/crop it names the part that is kept.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Anchor {
    TopLeft,
    Top,
    TopRight,
    Left,
    #[default]
    Center,
    Right,
    BottomLeft,
    Bottom,
    BottomRight,
}

impl Anchor {
    /// -1 = start, 0 = centre, 1 = end, for x and y.
    pub fn axes(self) -> (i8, i8) {
        match self {
            Anchor::TopLeft => (-1, -1),
            Anchor::Top => (0, -1),
            Anchor::TopRight => (1, -1),
            Anchor::Left => (-1, 0),
            Anchor::Center => (0, 0),
            Anchor::Right => (1, 0),
            Anchor::BottomLeft => (-1, 1),
            Anchor::Bottom => (0, 1),
            Anchor::BottomRight => (1, 1),
        }
    }

    /// Top-left offset that places an inner box inside an outer box.
    pub fn offset(self, outer: (usize, usize), inner: (usize, usize)) -> (usize, usize) {
        let place = |axis: i8, outer: usize, inner: usize| {
            let free = outer.saturating_sub(inner);
            match axis {
                -1 => 0,
                0 => free / 2,
                _ => free,
            }
        };
        let (ax, ay) = self.axes();
        (place(ax, outer.0, inner.0), place(ay, outer.1, inner.1))
    }
}

/// Filter choice. `Auto` = Lanczos when shrinking, bilinear otherwise.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Resample {
    #[default]
    Auto,
    Fixed(Filter),
}

impl Resample {
    pub fn pick(self, factor: f64) -> Filter {
        match self {
            Resample::Fixed(f) => f,
            Resample::Auto if factor < 1.0 => Filter::Lanczos,
            Resample::Auto => Filter::Bilinear,
        }
    }
}

/// What to do when the source does not have the wanted aspect ratio.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum RatioAction {
    /// Centre crop.
    Crop,
    /// Centre on a canvas of this colour; the new area is 1 in the mask.
    Pad(Color),
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ResizeMode {
    /// Keep the size (snap still applies).
    Off,
    /// Cap the pixel count; 1 megapixel = 1024 x 1024.
    MaxMegapixels(f64),
    LongestSide(usize),
    ScaleFactor(f64),
    FitInside {
        width: usize,
        height: usize,
    },
    /// Fill the box and crop the overflow at `anchor`. With `scale` false it is a pure crop.
    Cover {
        width: usize,
        height: usize,
        anchor: Anchor,
        scale: bool,
    },
    /// Exact size, aspect ignored. A zero side is derived from the source aspect.
    Stretch {
        width: usize,
        height: usize,
    },
    /// Same pixel count as `width * height`, source aspect kept.
    TotalPixels {
        width: usize,
        height: usize,
    },
    MatchRatio {
        ratio_w: usize,
        ratio_h: usize,
        action: RatioAction,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResizeParams {
    pub mode: ResizeMode,
    /// Floor both sides to a multiple of this (0 or 1 = off).
    pub snap: usize,
    /// Scale-type modes never enlarge unless this is set.
    pub allow_upscale: bool,
    pub resample: Resample,
}

impl ResizeParams {
    pub fn new(mode: ResizeMode) -> Self {
        Self {
            mode,
            snap: 0,
            allow_upscale: false,
            resample: Resample::Auto,
        }
    }
}

/// Resized image and its mask (zeros when no mask was given, 1 over padded area).
#[derive(Clone, Debug, PartialEq)]
pub struct Resized {
    pub image: Image,
    pub mask: Mask,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Rect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Canvas {
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    color: Color,
}

/// Steps applied in order: scale, crop, pad, then a last resize to `final_size`.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Plan {
    scaled: (usize, usize),
    crop: Option<Rect>,
    pad: Option<Canvas>,
    final_size: (usize, usize),
}

/// Rounds half up, as JavaScript `Math.round` does (not banker's rounding).
pub fn round_half_up(v: f64) -> usize {
    (v + 0.5).floor().max(0.0) as usize
}

fn snap_dim(v: usize, snap: usize) -> usize {
    if snap <= 1 {
        v
    } else {
        ((v / snap) * snap).max(MIN_SIDE)
    }
}

fn clamp_dim(v: usize) -> usize {
    v.clamp(MIN_SIDE, MAX_SIDE)
}

fn finish(size: (usize, usize), snap: usize) -> (usize, usize) {
    (
        clamp_dim(snap_dim(size.0, snap)),
        clamp_dim(snap_dim(size.1, snap)),
    )
}

fn scaled_plan(src: (usize, usize), factor: f64, p: &ResizeParams) -> Plan {
    let mut factor = factor;
    if !p.allow_upscale {
        factor = factor.min(1.0);
    }
    factor = factor.min(MAX_FACTOR);
    let size = (
        round_half_up(src.0 as f64 * factor),
        round_half_up(src.1 as f64 * factor),
    );
    let final_size = finish(size, p.snap);
    Plan {
        scaled: final_size,
        crop: None,
        pad: None,
        final_size,
    }
}

fn cover_plan(
    src: (usize, usize),
    target: (usize, usize),
    anchor: Anchor,
    scale: bool,
    p: &ResizeParams,
) -> Plan {
    let (tw, th) = (clamp_dim(target.0), clamp_dim(target.1));
    if !scale {
        let cw = snap_dim(tw.min(src.0), p.snap).clamp(1, src.0);
        let ch = snap_dim(th.min(src.1), p.snap).clamp(1, src.1);
        let (x, y) = anchor.offset(src, (cw, ch));
        return Plan {
            scaled: src,
            crop: Some(Rect { x, y, w: cw, h: ch }),
            pad: None,
            final_size: (clamp_dim(cw), clamp_dim(ch)),
        };
    }
    let fit = (tw as f64 / src.0 as f64, th as f64 / src.1 as f64);
    let factor = fit.0.max(fit.1);
    if !p.allow_upscale && factor > 1.0 {
        // Too small to fill the box without enlarging: degrade to fit-inside.
        return scaled_plan(src, fit.0.min(fit.1), p);
    }
    let factor = factor.min(MAX_FACTOR);
    let scaled = (
        round_half_up(src.0 as f64 * factor).max(1),
        round_half_up(src.1 as f64 * factor).max(1),
    );
    let (cw, ch) = (tw.min(scaled.0), th.min(scaled.1));
    let (x, y) = anchor.offset(scaled, (cw, ch));
    Plan {
        scaled,
        crop: Some(Rect { x, y, w: cw, h: ch }),
        pad: None,
        final_size: finish((cw, ch), p.snap),
    }
}

fn ratio_plan(src: (usize, usize), rw: usize, rh: usize, action: RatioAction, snap: usize) -> Plan {
    let target = rw.max(1) as f64 / rh.max(1) as f64;
    let wider = src.0 as f64 / src.1 as f64 > target;
    let by_height = (round_half_up(src.1 as f64 * target).max(1), src.1);
    let by_width = (src.0, round_half_up(src.0 as f64 / target).max(1));
    match action {
        RatioAction::Crop => {
            let (w, h) = if wider { by_height } else { by_width };
            let (w, h) = (w.min(src.0), h.min(src.1));
            let (x, y) = Anchor::Center.offset(src, (w, h));
            Plan {
                scaled: src,
                crop: Some(Rect { x, y, w, h }),
                pad: None,
                final_size: finish((w, h), snap),
            }
        }
        RatioAction::Pad(color) => {
            let (w, h) = if wider { by_width } else { by_height };
            let (w, h) = (w.max(src.0), h.max(src.1));
            let (x, y) = Anchor::Center.offset((w, h), src);
            Plan {
                scaled: src,
                crop: None,
                pad: Some(Canvas { w, h, x, y, color }),
                final_size: finish((w, h), snap),
            }
        }
    }
}

fn plan(src: (usize, usize), p: &ResizeParams) -> Result<Plan> {
    if src.0 == 0 || src.1 == 0 {
        return Err(Error::ZeroSize("source width and height"));
    }
    let (w, h) = (src.0 as f64, src.1 as f64);
    let direct = |size: (usize, usize)| {
        let final_size = finish(size, p.snap);
        Plan {
            scaled: final_size,
            crop: None,
            pad: None,
            final_size,
        }
    };
    Ok(match p.mode {
        ResizeMode::Off => direct(src),
        ResizeMode::MaxMegapixels(mp) => {
            if !mp.is_finite() {
                return invalid("megapixels must be finite");
            }
            let target = mp.clamp(0.01, 64.0) * 1024.0 * 1024.0;
            scaled_plan(src, (target / (w * h)).sqrt(), p)
        }
        ResizeMode::LongestSide(side) => scaled_plan(src, clamp_dim(side) as f64 / w.max(h), p),
        ResizeMode::ScaleFactor(f) => {
            if !f.is_finite() {
                return invalid("scale factor must be finite");
            }
            scaled_plan(src, f.max(0.01), p)
        }
        ResizeMode::FitInside { width, height } => {
            let f = (clamp_dim(width) as f64 / w).min(clamp_dim(height) as f64 / h);
            scaled_plan(src, f, p)
        }
        ResizeMode::Cover {
            width,
            height,
            anchor,
            scale,
        } => cover_plan(src, (width, height), anchor, scale, p),
        ResizeMode::Stretch { width, height } => match (width, height) {
            (0, 0) => direct(src),
            (0, th) => direct((round_half_up(th as f64 * w / h).max(1), th)),
            (tw, 0) => direct((tw, round_half_up(tw as f64 * h / w).max(1))),
            size => direct(size),
        },
        ResizeMode::TotalPixels { width, height } => {
            let total = width as f64 * height as f64;
            if total <= 0.0 {
                return Err(Error::ZeroSize("total pixel target"));
            }
            let aspect = w / h;
            direct((
                (total * aspect).sqrt() as usize,
                (total / aspect).sqrt() as usize,
            ))
        }
        ResizeMode::MatchRatio {
            ratio_w,
            ratio_h,
            action,
        } => ratio_plan(src, ratio_w, ratio_h, action, p.snap),
    })
}

/// The size [`resize`] will produce for a source of `width` x `height`.
pub fn output_size(width: usize, height: usize, params: &ResizeParams) -> Result<(usize, usize)> {
    Ok(plan((width, height), params)?.final_size)
}

fn pad_canvas(image: &Image, mask: &Mask, c: Canvas) -> Result<(Image, Mask)> {
    let mut out = Image::filled(c.w, c.h, image.channels(), c.color)?;
    let mut out_mask = Mask::filled(c.w, c.h, 1.0)?;
    let n = image.channel_count();
    let (w, h) = image.size();
    for y in 0..h {
        let dst = ((c.y + y) * c.w + c.x) * n;
        out.data_mut()[dst..dst + w * n].copy_from_slice(&image.data()[y * w * n..(y + 1) * w * n]);
        let dst = (c.y + y) * c.w + c.x;
        out_mask.data_mut()[dst..dst + w].copy_from_slice(&mask.data()[y * w..(y + 1) * w]);
    }
    Ok((out, out_mask))
}

/// Resizes an image and its mask with one mode. A missing mask is treated as all zero.
pub fn resize(image: &Image, mask: Option<&Mask>, params: &ResizeParams) -> Result<Resized> {
    let src = image.size();
    let mut cur_mask = match mask {
        Some(m) => {
            check_same("resize mask", src, m.size())?;
            m.clone()
        }
        None => Mask::filled(src.0, src.1, 0.0)?,
    };
    let plan = plan(src, params)?;
    let mut cur = image.clone();
    let step = |img: &mut Image, m: &mut Mask, size: (usize, usize)| -> Result<()> {
        if img.size() != size {
            let filter = params.resample.pick(size.0 as f64 / img.width() as f64);
            *img = resize_image(img, size.0, size.1, filter)?;
            *m = resize_mask(m, size.0, size.1, Filter::Nearest)?;
        }
        Ok(())
    };
    step(&mut cur, &mut cur_mask, plan.scaled)?;
    if let Some(r) = plan.crop {
        cur = crop_image(&cur, r.x, r.y, r.w, r.h)?;
        cur_mask = crop_mask(&cur_mask, r.x, r.y, r.w, r.h)?;
    }
    if let Some(canvas) = plan.pad {
        (cur, cur_mask) = pad_canvas(&cur, &cur_mask, canvas)?;
    }
    step(&mut cur, &mut cur_mask, plan.final_size)?;
    Ok(Resized {
        image: cur,
        mask: cur_mask,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Channels;

    fn size(w: usize, h: usize, mode: ResizeMode, snap: usize, up: bool) -> (usize, usize) {
        let p = ResizeParams {
            mode,
            snap,
            allow_upscale: up,
            resample: Resample::Auto,
        };
        output_size(w, h, &p).unwrap()
    }

    #[test]
    fn rounding_is_half_up() {
        assert_eq!(round_half_up(62.5), 63);
        assert_eq!(round_half_up(63.5), 64);
        assert_eq!(round_half_up(62.49), 62);
    }

    #[test]
    fn output_sizes_per_mode() {
        use ResizeMode::*;
        assert_eq!(size(1000, 500, Off, 0, false), (1000, 500));
        assert_eq!(size(1000, 500, Off, 64, false), (960, 448));
        // 1 MP = 1024 * 1024, so a 1024 square passes through and 2048 halves.
        assert_eq!(size(1024, 1024, MaxMegapixels(1.0), 0, false), (1024, 1024));
        assert_eq!(size(2048, 2048, MaxMegapixels(1.0), 0, false), (1024, 1024));
        assert_eq!(size(512, 512, MaxMegapixels(1.0), 0, false), (512, 512));
        assert_eq!(size(512, 512, MaxMegapixels(1.0), 0, true), (1024, 1024));
        assert_eq!(size(2000, 1000, LongestSide(1000), 0, false), (1000, 500));
        assert_eq!(size(125, 100, LongestSide(250), 0, true), (250, 200));
        assert_eq!(size(125, 100, ScaleFactor(0.5), 0, false), (63, 50));
        assert_eq!(size(100, 100, ScaleFactor(20.0), 0, true), (800, 800));
        assert_eq!(size(100, 100, ScaleFactor(2.0), 0, false), (100, 100));
        let fit = FitInside {
            width: 512,
            height: 512,
        };
        assert_eq!(size(2000, 1000, fit, 0, false), (512, 256));
        assert_eq!(size(2000, 1000, fit, 64, false), (512, 256));
        assert_eq!(size(1000, 1000, LongestSide(1000), 64, false), (960, 960));
        let stretch = |width, height| Stretch { width, height };
        assert_eq!(size(400, 200, stretch(300, 300), 0, false), (300, 300));
        assert_eq!(size(400, 200, stretch(300, 0), 0, false), (300, 150));
        assert_eq!(size(400, 200, stretch(0, 100), 0, false), (200, 100));
        let total = TotalPixels {
            width: 1024,
            height: 1024,
        };
        assert_eq!(size(2000, 1000, total, 0, false), (1448, 724));
        // Dimensions never leave 8..=16384.
        assert_eq!(size(100, 100, ScaleFactor(0.01), 0, false), (8, 8));
        assert_eq!(size(40, 40, Off, 64, false), (8, 8));
    }

    #[test]
    fn cover_sizes_and_fallback() {
        let cover = |width, height, scale| ResizeMode::Cover {
            width,
            height,
            anchor: Anchor::Center,
            scale,
        };
        assert_eq!(
            size(2000, 1000, cover(512, 512, true), 0, false),
            (512, 512)
        );
        // Too small and no upscale: falls back to fit-inside of the cover box.
        assert_eq!(size(200, 100, cover(512, 512, true), 0, false), (200, 100));
        assert_eq!(size(200, 100, cover(512, 512, true), 0, true), (512, 512));
        // Pure crop is limited to the pixels that exist.
        assert_eq!(size(200, 100, cover(512, 64, false), 0, false), (200, 64));
        assert_eq!(
            size(2000, 1000, cover(500, 300, true), 64, false),
            (448, 256)
        );
    }

    #[test]
    fn match_ratio_sizes() {
        let ratio = |action| ResizeMode::MatchRatio {
            ratio_w: 1,
            ratio_h: 1,
            action,
        };
        assert_eq!(
            size(300, 200, ratio(RatioAction::Crop), 0, false),
            (200, 200)
        );
        let pad = RatioAction::Pad([0.0, 0.0, 0.0, 1.0]);
        assert_eq!(size(300, 200, ratio(pad), 0, false), (300, 300));
        assert_eq!(size(200, 301, ratio(pad), 0, false), (301, 301));
    }

    fn columns(w: usize, h: usize) -> Image {
        // Red channel encodes the column, green the row.
        Image::from_fn(w, h, Channels::Rgb, |x, y| {
            [x as f32 / w as f32, y as f32 / h as f32, 0.0, 1.0]
        })
        .unwrap()
    }

    #[test]
    fn cover_anchor_keeps_the_named_side() {
        let img = columns(64, 16);
        let run = |anchor| {
            let mode = ResizeMode::Cover {
                width: 16,
                height: 16,
                anchor,
                scale: false,
            };
            resize(&img, None, &ResizeParams::new(mode)).unwrap().image
        };
        assert_eq!(run(Anchor::Left).pixel(0, 0).unwrap()[0], 0.0);
        assert_eq!(run(Anchor::Center).pixel(0, 0).unwrap()[0], 24.0 / 64.0);
        assert_eq!(run(Anchor::Right).pixel(15, 0).unwrap()[0], 63.0 / 64.0);
        assert_eq!(Anchor::BottomRight.offset((10, 10), (4, 6)), (6, 4));
        assert_eq!(Anchor::Top.offset((10, 10), (4, 6)), (3, 0));
    }

    #[test]
    fn mask_follows_image_and_pad_area_is_selected() {
        let img = columns(32, 16);
        let mask = Mask::from_fn(32, 16, |x, _| if x < 16 { 1.0 } else { 0.0 }).unwrap();
        let p = ResizeParams::new(ResizeMode::ScaleFactor(0.5));
        let out = resize(&img, Some(&mask), &p).unwrap();
        assert_eq!(out.image.size(), (16, 8));
        assert_eq!(out.mask.size(), (16, 8));
        assert_eq!(out.mask.get(7, 3), Some(1.0));
        assert_eq!(out.mask.get(8, 3), Some(0.0));

        let mode = ResizeMode::MatchRatio {
            ratio_w: 1,
            ratio_h: 1,
            action: RatioAction::Pad([1.0, 0.0, 0.0, 1.0]),
        };
        let out = resize(&img, None, &ResizeParams::new(mode)).unwrap();
        assert_eq!(out.image.size(), (32, 32));
        assert_eq!(out.mask.get(0, 0), Some(1.0));
        assert_eq!(out.mask.get(0, 8), Some(0.0));
        assert_eq!(out.image.pixel(5, 0).unwrap(), &[1.0, 0.0, 0.0]);
        assert_eq!(out.image.pixel(5, 8).unwrap()[0], 5.0 / 32.0);
        assert_eq!(out.mask.get(0, 24), Some(1.0));
    }

    #[test]
    fn bad_input_is_an_error() {
        let img = columns(16, 16);
        let wrong = Mask::filled(8, 8, 0.0).unwrap();
        let p = ResizeParams::new(ResizeMode::Off);
        assert!(resize(&img, Some(&wrong), &p).is_err());
        assert!(output_size(0, 10, &p).is_err());
        let nan = ResizeParams::new(ResizeMode::ScaleFactor(f64::NAN));
        assert!(output_size(10, 10, &nan).is_err());
        let zero = ResizeParams::new(ResizeMode::TotalPixels {
            width: 0,
            height: 10,
        });
        assert!(output_size(10, 10, &zero).is_err());
    }

    #[test]
    fn auto_filter_choice() {
        assert_eq!(Resample::Auto.pick(0.5), Filter::Lanczos);
        assert_eq!(Resample::Auto.pick(1.0), Filter::Bilinear);
        assert_eq!(Resample::Fixed(Filter::Area).pick(0.5), Filter::Area);
    }
}
