//! Crop and uncrop. A crop returns a small record of where it came from, so the
//! (possibly edited, possibly resized) piece can be pasted back later.

use serde::{Deserialize, Serialize};

use crate::error::{check_same, out_of_range, Error, Result};
use crate::image::{Image, Mask};
use crate::resample::{resize_image, resize_mask, Filter};

/// Where a crop was taken from. Serialisable so it can travel between nodes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CropRecord {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
    pub orig_width: usize,
    pub orig_height: usize,
}

impl CropRecord {
    /// Checks that the rectangle is non-empty and inside the original.
    pub fn validate(&self) -> Result<()> {
        check_rect(
            (self.orig_width, self.orig_height),
            self.x,
            self.y,
            self.width,
            self.height,
        )
    }
}

/// A cropped image, its mask if one was given, and the record for [`uncrop`].
#[derive(Clone, Debug, PartialEq)]
pub struct Cropped {
    pub image: Image,
    pub mask: Option<Mask>,
    pub record: CropRecord,
}

fn check_rect(size: (usize, usize), x: usize, y: usize, w: usize, h: usize) -> Result<()> {
    if w == 0 || h == 0 {
        return Err(Error::ZeroSize("crop width and height"));
    }
    let fits = x.checked_add(w).is_some_and(|r| r <= size.0)
        && y.checked_add(h).is_some_and(|b| b <= size.1);
    if !fits {
        return out_of_range(format!(
            "crop {w}x{h} at ({x}, {y}) does not fit in {}x{}",
            size.0, size.1
        ));
    }
    Ok(())
}

fn crop_plane(
    data: &[f32],
    sw: usize,
    c: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
) -> Vec<f32> {
    let mut out = Vec::with_capacity(w * h * c);
    for row in y..y + h {
        let i = (row * sw + x) * c;
        out.extend_from_slice(&data[i..i + w * c]);
    }
    out
}

/// Copies a rectangle out of an image.
pub fn crop_image(image: &Image, x: usize, y: usize, w: usize, h: usize) -> Result<Image> {
    check_rect(image.size(), x, y, w, h)?;
    let c = image.channel_count();
    let data = crop_plane(image.data(), image.width(), c, x, y, w, h);
    Ok(Image::from_parts(w, h, image.channels(), data))
}

/// Copies a rectangle out of a mask.
pub fn crop_mask(mask: &Mask, x: usize, y: usize, w: usize, h: usize) -> Result<Mask> {
    check_rect(mask.size(), x, y, w, h)?;
    Ok(Mask::from_parts(
        w,
        h,
        crop_plane(mask.data(), mask.width(), 1, x, y, w, h),
    ))
}

/// Crops an image (and its mask) and returns the record needed to paste it back.
pub fn crop(
    image: &Image,
    mask: Option<&Mask>,
    x: usize,
    y: usize,
    width: usize,
    height: usize,
) -> Result<Cropped> {
    if let Some(m) = mask {
        check_same("crop mask", image.size(), m.size())?;
    }
    Ok(Cropped {
        image: crop_image(image, x, y, width, height)?,
        mask: mask
            .map(|m| crop_mask(m, x, y, width, height))
            .transpose()?,
        record: CropRecord {
            x,
            y,
            width,
            height,
            orig_width: image.width(),
            orig_height: image.height(),
        },
    })
}

/// Alpha that is 1 in the middle and ramps linearly to 0 at the rectangle edge
/// over `feather` pixels (`min(distance to edge) / feather`).
pub fn rect_feather(width: usize, height: usize, feather: usize) -> Result<Mask> {
    let limit = (width.min(height).saturating_sub(1) / 2).max(1);
    let k = feather.min(limit);
    Mask::from_fn(width, height, |x, y| {
        if k == 0 {
            return 1.0;
        }
        let d = x.min(width - 1 - x).min(y).min(height - 1 - y);
        (d as f32 / k as f32).min(1.0)
    })
}

/// Blends `patch` over `base` at (`x`, `y`) with a per-pixel alpha the size of the patch.
/// Pixels where the patch equals the base stay bit-exact.
pub fn paste(base: &mut Image, patch: &Image, x: usize, y: usize, alpha: &Mask) -> Result<()> {
    let (pw, ph) = patch.size();
    check_rect(base.size(), x, y, pw, ph)?;
    check_same("paste alpha", patch.size(), alpha.size())?;
    let (bc, pc) = (base.channel_count(), patch.channel_count());
    let shared = bc.min(pc);
    let bw = base.width();
    let out = base.data_mut();
    for row in 0..ph {
        for col in 0..pw {
            let a = alpha.data()[row * pw + col];
            if a <= 0.0 {
                continue;
            }
            let b = ((y + row) * bw + x + col) * bc;
            let p = (row * pw + col) * pc;
            for ch in 0..shared {
                let (old, new) = (out[b + ch], patch.data()[p + ch]);
                out[b + ch] = if a >= 1.0 { new } else { old + (new - old) * a };
            }
        }
    }
    Ok(())
}

/// Pastes a crop back into `base` at the recorded rectangle. The crop is resized
/// (bilinear) to the recorded size if it changed. `feather` fades the paste to
/// nothing at the rectangle edge; `mask` (crop sized) limits where it applies.
pub fn uncrop(
    base: &Image,
    patch: &Image,
    record: &CropRecord,
    feather: usize,
    mask: Option<&Mask>,
) -> Result<Image> {
    record.validate()?;
    check_same(
        "uncrop base",
        (record.orig_width, record.orig_height),
        base.size(),
    )?;
    let (w, h) = (record.width, record.height);
    let patch = resize_image(patch, w, h, Filter::Bilinear)?;
    let mut alpha = rect_feather(w, h, feather)?;
    if let Some(m) = mask {
        let m = resize_mask(m, w, h, Filter::Bilinear)?;
        for (a, v) in alpha.data_mut().iter_mut().zip(m.data()) {
            *a *= v.clamp(0.0, 1.0);
        }
    }
    let mut out = base.clone();
    paste(&mut out, &patch, record.x, record.y, &alpha)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Channels;

    fn noise(w: usize, h: usize, seed: u64) -> Image {
        let mut rng = crate::rng::Rng::new(seed);
        Image::from_fn(w, h, Channels::Rgb, |_, _| {
            [rng.uniform(), rng.uniform(), rng.uniform(), 1.0]
        })
        .unwrap()
    }

    #[test]
    fn crop_then_uncrop_restores_exactly() {
        let img = noise(40, 30, 1);
        let c = crop(&img, None, 7, 5, 20, 11).unwrap();
        assert_eq!(c.image.size(), (20, 11));
        assert_eq!(c.image.pixel(0, 0), img.pixel(7, 5));
        assert_eq!(c.image.pixel(19, 10), img.pixel(26, 15));
        for feather in [0, 4] {
            assert_eq!(
                uncrop(&img, &c.image, &c.record, feather, None).unwrap(),
                img
            );
        }
    }

    #[test]
    fn uncrop_replaces_the_rectangle_only() {
        let img = noise(32, 32, 2);
        let c = crop(&img, None, 8, 8, 16, 16).unwrap();
        let white = Image::filled(16, 16, Channels::Rgb, [1.0; 4]).unwrap();
        let out = uncrop(&img, &white, &c.record, 0, None).unwrap();
        assert_eq!(out.pixel(8, 8).unwrap(), &[1.0, 1.0, 1.0]);
        assert_eq!(out.pixel(23, 23).unwrap(), &[1.0, 1.0, 1.0]);
        assert_eq!(out.pixel(7, 8), img.pixel(7, 8));
        assert_eq!(out.pixel(24, 23), img.pixel(24, 23));
        // A resized patch is scaled back to the recorded size.
        let small = Image::filled(4, 4, Channels::Rgb, [1.0; 4]).unwrap();
        assert_eq!(uncrop(&img, &small, &c.record, 0, None).unwrap(), out);
    }

    #[test]
    fn feather_ramps_linearly_from_the_edge() {
        let f = rect_feather(20, 20, 4).unwrap();
        assert_eq!(f.get(0, 10), Some(0.0));
        assert_eq!(f.get(1, 10), Some(0.25));
        assert_eq!(f.get(2, 10), Some(0.5));
        assert_eq!(f.get(4, 10), Some(1.0));
        assert_eq!(f.get(10, 18), Some(0.25));
        assert_eq!(f.get(19, 19), Some(0.0));
        // The feather never exceeds what the rectangle can hold.
        assert_eq!(rect_feather(5, 5, 100).unwrap().get(2, 2), Some(1.0));
    }

    #[test]
    fn record_serialises_and_bad_rects_error() {
        let img = noise(10, 10, 3);
        let c = crop(&img, None, 1, 2, 3, 4).unwrap();
        let json = serde_json::to_string(&c.record).unwrap();
        assert_eq!(serde_json::from_str::<CropRecord>(&json).unwrap(), c.record);
        assert!(crop(&img, None, 8, 0, 3, 3).is_err());
        assert!(crop(&img, None, 0, 0, 0, 3).is_err());
        assert!(crop(&img, None, usize::MAX, 0, 2, 2).is_err());
        let other = noise(12, 10, 4);
        assert!(uncrop(&other, &c.image, &c.record, 0, None).is_err());
        let m = Mask::filled(4, 4, 1.0).unwrap();
        assert!(crop(&img, Some(&m), 0, 0, 2, 2).is_err());
    }
}
