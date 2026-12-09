//! Mask grow, shrink, feather and hole filling. Growth is repeated 3x3 morphology,
//! so distances are diamond shaped with tapered corners and square without.

use serde::{Deserialize, Serialize};

use crate::error::{check_same, invalid, Result};
use crate::filter::{fill_holes, gaussian_plane, morph_step, square_extreme};
use crate::image::Mask;

/// Grows (`amount > 0`) or shrinks (`amount < 0`) a mask by that many pixels.
/// `tapered` uses a plus-shaped kernel (rounded corners); otherwise a full square.
pub fn grow(mask: &Mask, amount: i32, tapered: bool) -> Result<Mask> {
    let (w, h) = mask.size();
    let mut data = mask.data().to_vec();
    if data.iter().any(|&v| v > 0.0) {
        for _ in 0..amount.unsigned_abs() {
            data = morph_step(&data, w, h, tapered, amount > 0);
        }
    }
    Ok(Mask::from_parts(w, h, data))
}

/// Grows a mask with a `(2 * pixels + 1)` square maximum filter.
pub fn dilate_square(mask: &Mask, pixels: usize) -> Result<Mask> {
    let (w, h) = mask.size();
    Ok(Mask::from_parts(
        w,
        h,
        square_extreme(mask.data(), w, h, pixels, true),
    ))
}

/// Shrinks a mask with a `(2 * pixels + 1)` square minimum filter.
pub fn erode_square(mask: &Mask, pixels: usize) -> Result<Mask> {
    let (w, h) = mask.size();
    Ok(Mask::from_parts(
        w,
        h,
        square_extreme(mask.data(), w, h, pixels, false),
    ))
}

/// Softens a mask edge with a Gaussian of standard deviation `radius` pixels.
pub fn feather(mask: &Mask, radius: f32) -> Result<Mask> {
    if !radius.is_finite() || radius < 0.0 {
        return invalid("feather radius must be zero or positive");
    }
    let (w, h) = mask.size();
    let mut data = gaussian_plane(mask.data(), w, h, 1, radius);
    data.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
    Ok(Mask::from_parts(w, h, data))
}

/// Fills enclosed holes of the mask binarised at `threshold`; the result is 0 or 1.
/// `max_area` limits the fill to holes of at most that many pixels.
pub fn fill_mask_holes(mask: &Mask, threshold: f32, max_area: Option<usize>) -> Result<Mask> {
    let (w, h) = mask.size();
    let on: Vec<bool> = mask.data().iter().map(|&v| v > threshold).collect();
    let filled = fill_holes(&on, w, h, max_area);
    let data = filled.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
    Ok(Mask::from_parts(w, h, data))
}

/// Settings for [`grow_mask_with_blur`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GrowParams {
    /// Pixels to grow (positive) or shrink (negative); rounded to a whole number.
    pub expand: f32,
    /// Added to the amount after every frame, in the direction it already has.
    pub incremental_expandrate: f32,
    pub tapered_corners: bool,
    /// Invert every mask before growing.
    pub flip_input: bool,
    /// Gaussian feather applied last (0 = none).
    pub blur_radius: f32,
    /// Below 1, each frame is mixed with the previous output.
    pub lerp_alpha: f32,
    /// Below 1, the previous output is added back and the frame is normalised.
    pub decay_factor: f32,
    /// Fill enclosed holes (the mask is binarised at > 0).
    pub fill_holes: bool,
}

impl Default for GrowParams {
    fn default() -> Self {
        Self {
            expand: 0.0,
            incremental_expandrate: 0.0,
            tapered_corners: true,
            flip_input: false,
            blur_radius: 0.0,
            lerp_alpha: 1.0,
            decay_factor: 1.0,
            fill_holes: false,
        }
    }
}

/// Grows or shrinks each mask of a batch, with optional hole filling, frame blending and blur.
pub fn grow_mask_with_blur(masks: &[Mask], params: &GrowParams) -> Result<Vec<Mask>> {
    let Some(first) = masks.first() else {
        return Ok(Vec::new());
    };
    if !params.expand.is_finite() || !params.incremental_expandrate.is_finite() {
        return invalid("grow amount and rate must be finite");
    }
    for mask in masks {
        check_same("mask", first.size(), mask.size())?;
    }
    let rate = params.incremental_expandrate.abs();
    let mut amount = params.expand;
    let mut out: Vec<Mask> = Vec::with_capacity(masks.len());
    for mask in masks {
        let mut current = mask.clone();
        if params.flip_input {
            current.data_mut().iter_mut().for_each(|v| *v = 1.0 - *v);
        }
        current = grow(&current, amount.round() as i32, params.tapered_corners)?;
        amount += if amount >= 0.0 { rate } else { -rate };
        if params.fill_holes {
            current = fill_mask_holes(&current, 0.0, None)?;
        }
        if let Some(previous) = out.last() {
            mix_with_previous(&mut current, previous, params);
        }
        out.push(current);
    }
    if params.blur_radius > 0.0 {
        out = out
            .iter()
            .map(|m| feather(m, params.blur_radius))
            .collect::<Result<_>>()?;
    }
    Ok(out)
}

/// Temporal smoothing: a lerp towards the previous output, then decay and normalise.
fn mix_with_previous(current: &mut Mask, previous: &Mask, params: &GrowParams) {
    let alpha = params.lerp_alpha;
    if alpha < 1.0 {
        for (v, &p) in current.data_mut().iter_mut().zip(previous.data()) {
            *v = alpha * *v + (1.0 - alpha) * p;
        }
    }
    let decay = params.decay_factor;
    if decay < 1.0 {
        for (v, &p) in current.data_mut().iter_mut().zip(previous.data()) {
            *v += decay * p;
        }
        let peak = current
            .data()
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        if peak > 0.0 {
            current.data_mut().iter_mut().for_each(|v| *v /= peak);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(w: usize, h: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> Mask {
        Mask::from_fn(w, h, |x, y| {
            if x >= x0 && x < x1 && y >= y0 && y < y1 {
                1.0
            } else {
                0.0
            }
        })
        .unwrap()
    }

    fn disc(size: usize, r: f32) -> Mask {
        let c = size as f32 / 2.0;
        Mask::from_fn(size, size, |x, y| {
            let (dx, dy) = (x as f32 + 0.5 - c, y as f32 + 0.5 - c);
            if dx * dx + dy * dy <= r * r {
                1.0
            } else {
                0.0
            }
        })
        .unwrap()
    }

    #[test]
    fn grow_shapes_are_diamond_or_square() {
        let dot = rect(11, 11, 5, 5, 6, 6);
        assert_eq!(grow(&dot, 2, true).unwrap().count_above(0.5), 13);
        assert_eq!(grow(&dot, 2, false).unwrap().count_above(0.5), 25);
        assert_eq!(dilate_square(&dot, 3).unwrap().count_above(0.5), 49);
        assert_eq!(grow(&dot, -1, true).unwrap().count_above(0.5), 0);
        assert_eq!(grow(&dot, 0, true).unwrap(), dot);
    }

    #[test]
    fn grow_then_shrink_returns_the_shape() {
        let r = rect(40, 40, 12, 14, 28, 26);
        for tapered in [true, false] {
            let back = grow(&grow(&r, 5, tapered).unwrap(), -5, tapered).unwrap();
            assert_eq!(back, r);
        }
        assert_eq!(erode_square(&dilate_square(&r, 4).unwrap(), 4).unwrap(), r);
        let d = disc(64, 14.0);
        let back = grow(&grow(&d, 6, true).unwrap(), -6, true).unwrap();
        let diff = back
            .data()
            .iter()
            .zip(d.data())
            .filter(|(a, b)| a != b)
            .count();
        assert!(diff * 20 < d.count_above(0.5), "{diff} pixels differ");
    }

    #[test]
    fn feather_width_follows_the_radius() {
        // A vertical edge at x = 32: count the columns that are neither 0 nor 1.
        let edge = rect(64, 8, 32, 0, 64, 8);
        let width = |radius: f32| {
            let f = feather(&edge, radius).unwrap();
            (0..64)
                .filter(|&x| {
                    let v = f.get(x, 4).unwrap();
                    v > 0.02 && v < 0.98
                })
                .count()
        };
        // About 4 sigma of a Gaussian edge lies between 2 % and 98 %.
        assert!((7..=9).contains(&width(2.0)), "{}", width(2.0));
        assert!((15..=17).contains(&width(4.0)), "{}", width(4.0));
        let f = feather(&edge, 3.0).unwrap();
        assert!((f.get(31, 4).unwrap() + f.get(32, 4).unwrap() - 1.0).abs() < 1e-4);
        assert!(feather(&edge, -1.0).is_err());
    }

    #[test]
    fn incremental_growth_and_holes() {
        let dot = rect(21, 21, 10, 10, 11, 11);
        let p = GrowParams {
            expand: 1.0,
            incremental_expandrate: 1.0,
            ..GrowParams::default()
        };
        let out = grow_mask_with_blur(&[dot.clone(), dot.clone(), dot.clone()], &p).unwrap();
        let counts: Vec<usize> = out.iter().map(|m| m.count_above(0.5)).collect();
        assert_eq!(counts, vec![5, 13, 25]);

        let mut ring = rect(12, 12, 2, 2, 10, 10);
        ring.data_mut()[5 * 12 + 5] = 0.0;
        let filled = fill_mask_holes(&ring, 0.5, None).unwrap();
        assert_eq!(filled.get(5, 5), Some(1.0));
        let p = GrowParams {
            fill_holes: true,
            ..GrowParams::default()
        };
        assert_eq!(grow_mask_with_blur(&[ring], &p).unwrap()[0], filled);
        assert!(grow_mask_with_blur(&[], &p).unwrap().is_empty());
        let other = rect(5, 5, 1, 1, 2, 2);
        assert!(grow_mask_with_blur(&[dot, other], &p).is_err());
    }

    #[test]
    fn temporal_blend_mixes_with_the_previous_frame() {
        let a = Mask::filled(4, 4, 1.0).unwrap();
        let b = Mask::filled(4, 4, 0.0).unwrap();
        let p = GrowParams {
            lerp_alpha: 0.25,
            ..GrowParams::default()
        };
        let out = grow_mask_with_blur(&[a, b], &p).unwrap();
        assert_eq!(out[1].get(0, 0), Some(0.75));
    }
}
