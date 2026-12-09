//! Resampling kernels: the one place that scales pixel buffers. A convolution
//! resize (the kernel widens when shrinking, so downscales are antialiased).

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::image::{Image, Mask};

/// Resampling filter. `Area` is a box average.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Filter {
    Nearest,
    Bilinear,
    Bicubic,
    Lanczos,
    Area,
}

impl Filter {
    fn support(self) -> f32 {
        match self {
            Filter::Nearest | Filter::Area => 0.5,
            Filter::Bilinear => 1.0,
            Filter::Bicubic => 2.0,
            Filter::Lanczos => 3.0,
        }
    }

    fn weight(self, x: f32) -> f32 {
        let ax = x.abs();
        match self {
            Filter::Nearest | Filter::Area => {
                if x > -0.5 && x <= 0.5 {
                    1.0
                } else {
                    0.0
                }
            }
            Filter::Bilinear => (1.0 - ax).max(0.0),
            Filter::Bicubic => {
                let a = -0.5;
                if ax < 1.0 {
                    ((a + 2.0) * ax - (a + 3.0)) * ax * ax + 1.0
                } else if ax < 2.0 {
                    (((ax - 5.0) * ax + 8.0) * ax - 4.0) * a
                } else {
                    0.0
                }
            }
            Filter::Lanczos => {
                if ax < 1e-6 {
                    1.0
                } else if ax < 3.0 {
                    let px = std::f32::consts::PI * x;
                    3.0 * px.sin() * (px / 3.0).sin() / (px * px)
                } else {
                    0.0
                }
            }
        }
    }

    /// Bicubic and Lanczos can overshoot, so their output is clamped to 0..1.
    fn overshoots(self) -> bool {
        matches!(self, Filter::Bicubic | Filter::Lanczos)
    }
}

/// For each output index: first source index and the normalised weights.
fn coefficients(in_size: usize, out_size: usize, filter: Filter) -> Vec<(usize, Vec<f32>)> {
    let scale = in_size as f32 / out_size as f32;
    let filter_scale = scale.max(1.0);
    let support = filter.support() * filter_scale;
    (0..out_size)
        .map(|i| {
            let center = (i as f32 + 0.5) * scale;
            let lo = ((center - support + 0.5).floor().max(0.0) as usize).min(in_size - 1);
            let hi = ((center + support + 0.5).floor().max(0.0) as usize).clamp(lo + 1, in_size);
            let mut weights: Vec<f32> = (lo..hi)
                .map(|x| filter.weight((x as f32 - center + 0.5) / filter_scale))
                .collect();
            let sum: f32 = weights.iter().sum();
            if sum.abs() > 1e-8 {
                weights.iter_mut().for_each(|w| *w /= sum);
            } else {
                let n = weights.len() as f32;
                weights.iter_mut().for_each(|w| *w = 1.0 / n);
            }
            (lo, weights)
        })
        .collect()
}

fn nearest(src: &[f32], sw: usize, sh: usize, c: usize, dw: usize, dh: usize) -> Vec<f32> {
    let map = |i: usize, n_in: usize, n_out: usize| {
        (((i as f32 + 0.5) * n_in as f32 / n_out as f32) as usize).min(n_in - 1)
    };
    let xs: Vec<usize> = (0..dw).map(|x| map(x, sw, dw)).collect();
    let mut out = Vec::with_capacity(dw * dh * c);
    for y in 0..dh {
        let row = map(y, sh, dh) * sw;
        for &sx in &xs {
            let i = (row + sx) * c;
            out.extend_from_slice(&src[i..i + c]);
        }
    }
    out
}

/// Resizes an interleaved buffer of `c` channels from `sw`x`sh` to `dw`x`dh`.
/// All sizes must be positive and `src.len() == sw * sh * c`.
pub(crate) fn resample(
    src: &[f32],
    (sw, sh): (usize, usize),
    c: usize,
    (dw, dh): (usize, usize),
    filter: Filter,
) -> Vec<f32> {
    if (sw, sh) == (dw, dh) {
        return src.to_vec();
    }
    if filter == Filter::Nearest {
        return nearest(src, sw, sh, c, dw, dh);
    }
    // Horizontal pass: sw x sh -> dw x sh.
    let mut mid = vec![0.0f32; dw * sh * c];
    if sw == dw {
        mid.copy_from_slice(src);
    } else {
        let coeffs = coefficients(sw, dw, filter);
        for y in 0..sh {
            for (x, (lo, weights)) in coeffs.iter().enumerate() {
                let o = (y * dw + x) * c;
                for (k, w) in weights.iter().enumerate() {
                    let i = (y * sw + lo + k) * c;
                    for ch in 0..c {
                        mid[o + ch] += src[i + ch] * w;
                    }
                }
            }
        }
    }
    // Vertical pass: dw x sh -> dw x dh.
    let mut out = vec![0.0f32; dw * dh * c];
    if sh == dh {
        out.copy_from_slice(&mid);
    } else {
        let coeffs = coefficients(sh, dh, filter);
        for (y, (lo, weights)) in coeffs.iter().enumerate() {
            for (k, w) in weights.iter().enumerate() {
                let src_row = (lo + k) * dw * c;
                let dst_row = y * dw * c;
                for i in 0..dw * c {
                    out[dst_row + i] += mid[src_row + i] * w;
                }
            }
        }
    }
    if filter.overshoots() {
        out.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
    }
    out
}

fn check_target(width: usize, height: usize) -> Result<()> {
    if width == 0 || height == 0 {
        Err(Error::ZeroSize("resize target width and height"))
    } else {
        Ok(())
    }
}

/// Resizes an image to exactly `width` x `height`.
pub fn resize_image(image: &Image, width: usize, height: usize, filter: Filter) -> Result<Image> {
    check_target(width, height)?;
    if image.size() == (width, height) {
        // Same size: nothing to resample.
        return Ok(image.clone());
    }
    let c = image.channel_count();
    let data = resample(image.data(), image.size(), c, (width, height), filter);
    Ok(Image::from_parts(width, height, image.channels(), data))
}

/// Resizes a mask to exactly `width` x `height`.
pub fn resize_mask(mask: &Mask, width: usize, height: usize, filter: Filter) -> Result<Mask> {
    check_target(width, height)?;
    let data = resample(mask.data(), mask.size(), 1, (width, height), filter);
    Ok(Mask::from_parts(width, height, data))
}

/// Resizes a mask by nearest picks: `exact`
/// false is the "nearest" mode (the pixel at the start of every step), true
/// is "nearest-exact" (the pixel under the centre of every step).
pub fn resize_mask_nearest_floor(
    mask: &Mask,
    width: usize,
    height: usize,
    exact: bool,
) -> Result<Mask> {
    if width == 0 || height == 0 {
        return Err(crate::Error::ZeroSize("target width and height"));
    }
    let (w, h) = mask.size();
    let table = |from: usize, to: usize| -> Vec<usize> {
        let scale = from as f32 / to as f32;
        let offset = if exact { 0.5 } else { 0.0 };
        (0..to)
            .map(|i| (((i as f32 + offset) * scale).floor() as usize).min(from - 1))
            .collect()
    };
    let (xs, ys) = (table(w, width), table(h, height));
    let mut data = Vec::with_capacity(width * height);
    for &sy in &ys {
        data.extend(xs.iter().map(|&sx| mask.data()[sy * w + sx]));
    }
    Ok(Mask::from_parts(width, height, data))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp() -> Mask {
        // 8x1 ramp 0, 1/7, ... 1
        Mask::from_fn(8, 1, |x, _| x as f32 / 7.0).unwrap()
    }

    fn close(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() <= tol, "{a:?} vs {b:?}");
        }
    }

    // Reference numbers: float resize of the ramp 0..8 / 7 as an 8x1 image.
    #[test]
    fn shrink_matches_the_reference() {
        let m = ramp();
        let r = |f| resize_mask(&m, 4, 1, f).unwrap().into_data();
        close(
            &r(Filter::Nearest),
            &[0.142857, 0.428571, 0.714286, 1.0],
            1e-5,
        );
        close(
            &r(Filter::Area),
            &[0.071429, 0.357143, 0.642857, 0.928571],
            1e-5,
        );
        close(
            &r(Filter::Bilinear),
            &[0.102041, 0.357143, 0.642857, 0.897959],
            1e-5,
        );
        close(
            &r(Filter::Bicubic),
            &[0.077705, 0.351351, 0.648649, 0.922295],
            1e-5,
        );
        close(
            &r(Filter::Lanczos),
            &[0.072291, 0.349906, 0.650094, 0.927709],
            1e-5,
        );
    }

    #[test]
    fn enlarge_matches_the_reference() {
        let m = Mask::new(4, 1, vec![0.0, 0.25, 0.5, 1.0]).unwrap();
        let r = |f| resize_mask(&m, 8, 1, f).unwrap().into_data();
        close(
            &r(Filter::Bilinear),
            &[0.0, 0.0625, 0.1875, 0.3125, 0.4375, 0.625, 0.875, 1.0],
            1e-5,
        );
        close(
            &r(Filter::Nearest),
            &[0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 1.0, 1.0],
            1e-6,
        );
    }

    #[test]
    fn same_size_is_identity_and_zero_target_errors() {
        let img = Image::from_fn(5, 3, crate::Channels::Rgb, |x, y| {
            [x as f32 / 5.0, y as f32 / 3.0, 0.5, 1.0]
        })
        .unwrap();
        assert_eq!(resize_image(&img, 5, 3, Filter::Lanczos).unwrap(), img);
        assert!(resize_image(&img, 0, 3, Filter::Lanczos).is_err());
        let big = resize_image(&img, 11, 7, Filter::Bicubic).unwrap();
        assert_eq!(big.size(), (11, 7));
        assert!(big.data().iter().all(|v| (0.0..=1.0).contains(v)));
    }
}

#[cfg(test)]
mod nearest_floor_tests {
    use super::*;

    /// Reference hashes of nearest mask resizes on masks whose
    /// pixels are numbered: source size, target size, exact or not.
    #[test]
    fn nearest_picks_the_reference_pixels() {
        let cases = [
            ((13, 9), (8, 8), false, 0x31c6c0a3d584e9c5u64),
            ((13, 9), (20, 17), true, 0xcac4ce8e6743d617u64),
            ((13, 9), (5, 23), true, 0xd52c583a3e8855e3u64),
            ((13, 9), (13, 9), false, 0xa01e849dfc7ba781u64),
            ((13, 9), (97, 31), false, 0x22e3f3705c587debu64),
            ((13, 9), (3, 2), true, 0x8161a98324169701u64),
            ((64, 48), (8, 8), true, 0xaa54dbb1d61e4965u64),
            ((64, 48), (5, 23), false, 0x58b85b3de6ded468u64),
            ((64, 48), (33, 1), false, 0x22ba48e6ff1870f5u64),
            ((64, 48), (64, 48), true, 0x7351b9c205db7825u64),
            ((64, 48), (97, 31), true, 0x974fc6320ac3f2d1u64),
            ((7, 5), (8, 8), false, 0x95f859aeff3fe941u64),
            ((7, 5), (20, 17), false, 0x5ea074a87316aa60u64),
            ((7, 5), (5, 23), true, 0x8498f2ea9571e840u64),
            ((7, 5), (33, 1), true, 0x247a8d1f89c94e6cu64),
            ((7, 5), (97, 31), false, 0x8a648405717b5a63u64),
        ];
        for ((w, h), (nw, nh), exact, hash) in cases {
            let numbered = Mask::from_fn(w, h, |x, y| (y * w + x) as f32).unwrap();
            let out = resize_mask_nearest_floor(&numbered, nw, nh, exact).unwrap();
            let bytes: Vec<u8> = out
                .data()
                .iter()
                .flat_map(|v| (*v as i32).to_le_bytes())
                .collect();
            let what = format!("{w}x{h} to {nw}x{nh} exact {exact}");
            assert_eq!(crate::ref_kit::fnv(&bytes), hash, "{what}");
        }
        let mask = Mask::filled(4, 4, 1.0).unwrap();
        assert!(resize_mask_nearest_floor(&mask, 0, 4, true).is_err());
    }
}
