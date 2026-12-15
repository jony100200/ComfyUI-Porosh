//! Shared neighbourhood primitives: Gaussian and box blur, square and 3x3 morphology,
//! Euclidean distance transform, connected components and hole filling.
//! Every other module uses these instead of carrying its own copy.

use crate::error::Result;
use crate::image::{Image, Mask};

/// Normalised 1D Gaussian weights with radius `ceil(3 * sigma)`, at most `max_radius`.
pub(crate) fn gaussian_kernel(sigma: f32, max_radius: usize) -> Vec<f32> {
    let radius = ((sigma * 3.0).ceil().max(1.0) as usize).min(max_radius.max(1));
    let denom = 2.0 * sigma * sigma;
    let mut k: Vec<f32> = (0..=2 * radius)
        .map(|i| {
            let d = i as f32 - radius as f32;
            (-(d * d) / denom).exp()
        })
        .collect();
    let sum: f32 = k.iter().sum();
    k.iter_mut().for_each(|w| *w /= sum);
    k
}

/// Separable convolution with an odd kernel; edges repeat the border pixel.
pub(crate) fn convolve_separable(
    data: &[f32],
    w: usize,
    h: usize,
    c: usize,
    kernel: &[f32],
) -> Vec<f32> {
    let r = kernel.len() / 2;
    let mut mid = vec![0.0f32; data.len()];
    for y in 0..h {
        for x in 0..w {
            let o = (y * w + x) * c;
            for (k, wt) in kernel.iter().enumerate() {
                let sx = (x + k).saturating_sub(r).min(w - 1);
                let i = (y * w + sx) * c;
                for ch in 0..c {
                    mid[o + ch] += data[i + ch] * wt;
                }
            }
        }
    }
    let mut out = vec![0.0f32; data.len()];
    for y in 0..h {
        for (k, wt) in kernel.iter().enumerate() {
            let sy = (y + k).saturating_sub(r).min(h - 1);
            let (src, dst) = (sy * w * c, y * w * c);
            for i in 0..w * c {
                out[dst + i] += mid[src + i] * wt;
            }
        }
    }
    out
}

pub(crate) fn gaussian_plane(data: &[f32], w: usize, h: usize, c: usize, sigma: f32) -> Vec<f32> {
    if sigma <= 0.0 || !sigma.is_finite() {
        return data.to_vec();
    }
    // Past twice the image size the kernel only sees repeated border pixels.
    convolve_separable(data, w, h, c, &gaussian_kernel(sigma, 2 * w.max(h)))
}

/// Doubles an image with the 5-tap binomial filter (1 4 6 4 1), the upsampling
/// step of a Gaussian pyramid. Work is done on 8-bit levels with the
/// fixed-point rounding and border rule (mirror at the top and left, repeat
/// at the bottom and right) of the reference pyramid step.
pub fn pyr_up(image: &Image) -> Result<Image> {
    let (w, h) = image.size();
    let c = image.channel_count();
    if w * 2 > crate::resize::MAX_SIDE || h * 2 > crate::resize::MAX_SIDE {
        return crate::error::invalid("image is too large to double");
    }
    // Neighbours of index `i` on an axis of `n` samples.
    let near = |i: usize, n: usize| {
        let before = if i > 0 { i - 1 } else { 1.min(n - 1) };
        (before, (i + 1).min(n - 1))
    };
    let level = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as i32;
    // Horizontal pass: every source row becomes a row of 2w sums (scale 8).
    let mut wide = vec![0i32; 2 * w * h * c];
    for y in 0..h {
        for x in 0..w {
            let (l, r) = near(x, w);
            for ch in 0..c {
                let at = |sx: usize| level(image.data()[(y * w + sx) * c + ch]);
                let o = (y * 2 * w + 2 * x) * c + ch;
                wide[o] = at(l) + 6 * at(x) + at(r);
                wide[o + c] = 4 * (at(x) + at(r));
            }
        }
    }
    let row = 2 * w * c;
    let mut data = vec![0.0f32; 4 * w * h * c];
    for y in 0..h {
        let (u, d) = near(y, h);
        for i in 0..row {
            let (above, here, below) = (wide[u * row + i], wide[y * row + i], wide[d * row + i]);
            data[2 * y * row + i] = ((above + 6 * here + below + 32) >> 6) as f32 / 255.0;
            data[(2 * y + 1) * row + i] = ((4 * (here + below) + 32) >> 6) as f32 / 255.0;
        }
    }
    Image::new(2 * w, 2 * h, image.channels(), data)
}

/// Mean over a `(2r+1)` square window; the window shrinks at the borders.
pub(crate) fn box_plane(data: &[f32], w: usize, h: usize, c: usize, radius: usize) -> Vec<f32> {
    if radius == 0 {
        return data.to_vec();
    }
    let mut mid = vec![0.0f32; data.len()];
    let mut prefix = vec![0.0f64; w.max(h) + 1];
    for y in 0..h {
        for ch in 0..c {
            for x in 0..w {
                prefix[x + 1] = prefix[x] + f64::from(data[(y * w + x) * c + ch]);
            }
            for x in 0..w {
                let (lo, hi) = (
                    x.saturating_sub(radius),
                    x.saturating_add(radius).saturating_add(1).min(w),
                );
                mid[(y * w + x) * c + ch] = ((prefix[hi] - prefix[lo]) / (hi - lo) as f64) as f32;
            }
        }
    }
    let mut out = vec![0.0f32; data.len()];
    for x in 0..w {
        for ch in 0..c {
            for y in 0..h {
                prefix[y + 1] = prefix[y] + f64::from(mid[(y * w + x) * c + ch]);
            }
            for y in 0..h {
                let (lo, hi) = (
                    y.saturating_sub(radius),
                    y.saturating_add(radius).saturating_add(1).min(h),
                );
                out[(y * w + x) * c + ch] = ((prefix[hi] - prefix[lo]) / (hi - lo) as f64) as f32;
            }
        }
    }
    out
}

/// Gaussian blur with standard deviation `sigma` pixels (0 returns a copy).
pub fn gaussian_blur(image: &Image, sigma: f32) -> Result<Image> {
    let (w, h) = image.size();
    let data = gaussian_plane(image.data(), w, h, image.channel_count(), sigma);
    Ok(Image::from_parts(w, h, image.channels(), data))
}

/// Gaussian blur of a mask with standard deviation `sigma` pixels.
pub fn gaussian_blur_mask(mask: &Mask, sigma: f32) -> Result<Mask> {
    let (w, h) = mask.size();
    Ok(Mask::from_parts(
        w,
        h,
        gaussian_plane(mask.data(), w, h, 1, sigma),
    ))
}

/// Box blur over a `(2 * radius + 1)` square.
pub fn box_blur(image: &Image, radius: usize) -> Result<Image> {
    let (w, h) = image.size();
    let data = box_plane(image.data(), w, h, image.channel_count(), radius);
    Ok(Image::from_parts(w, h, image.channels(), data))
}

/// Maximum (`grow = true`) or minimum over a `(2r+1)` square; outside pixels are ignored.
pub(crate) fn square_extreme(data: &[f32], w: usize, h: usize, r: usize, grow: bool) -> Vec<f32> {
    if r == 0 {
        return data.to_vec();
    }
    let pick = |a: f32, b: f32| if grow { a.max(b) } else { a.min(b) };
    let mut mid = vec![0.0f32; data.len()];
    for y in 0..h {
        let row = &data[y * w..(y + 1) * w];
        for x in 0..w {
            let (lo, hi) = (
                x.saturating_sub(r),
                x.saturating_add(r).saturating_add(1).min(w),
            );
            mid[y * w + x] = row[lo..hi].iter().copied().fold(row[x], pick);
        }
    }
    let mut out = vec![0.0f32; data.len()];
    for y in 0..h {
        let (lo, hi) = (
            y.saturating_sub(r),
            y.saturating_add(r).saturating_add(1).min(h),
        );
        for x in 0..w {
            let mut v = mid[y * w + x];
            for sy in lo..hi {
                v = pick(v, mid[sy * w + x]);
            }
            out[y * w + x] = v;
        }
    }
    out
}

/// One 3x3 morphology step: a plus-shaped kernel when `cross`, the full square otherwise.
pub(crate) fn morph_step(data: &[f32], w: usize, h: usize, cross: bool, grow: bool) -> Vec<f32> {
    let pick = |a: f32, b: f32| if grow { a.max(b) } else { a.min(b) };
    let mut out = vec![0.0f32; data.len()];
    for y in 0..h {
        for x in 0..w {
            let mut v = data[y * w + x];
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    if cross && dx != 0 && dy != 0 {
                        continue;
                    }
                    let (sx, sy) = (x as i32 + dx, y as i32 + dy);
                    if sx >= 0 && sy >= 0 && (sx as usize) < w && (sy as usize) < h {
                        v = pick(v, data[sy as usize * w + sx as usize]);
                    }
                }
            }
            out[y * w + x] = v;
        }
    }
    out
}

/// 1D squared distance transform (Felzenszwalb and Huttenlocher).
fn edt_1d(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    let mut k = 0;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        loop {
            let p = v[k];
            let s =
                ((f[q] + (q * q) as f32) - (f[p] + (p * p) as f32)) / (2.0 * (q as f32 - p as f32));
            if s <= z[k] && k > 0 {
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    k = 0;
    for (q, o) in out.iter_mut().enumerate() {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let d = q as f32 - v[k] as f32;
        *o = d * d + f[v[k]];
    }
}

/// Euclidean distance from every `true` pixel to the nearest `false` pixel
/// (`false` pixels get 0). With no `false` pixel the distance is a large constant.
pub fn distance_transform(inside: &[bool], w: usize, h: usize) -> Vec<f32> {
    const FAR: f32 = 1e12;
    let n = w.max(h);
    let mut grid: Vec<f32> = inside.iter().map(|&b| if b { FAR } else { 0.0 }).collect();
    let (mut f, mut d) = (vec![0.0f32; n], vec![0.0f32; n]);
    let (mut v, mut z) = (vec![0usize; n], vec![0.0f32; n + 1]);
    for x in 0..w {
        for y in 0..h {
            f[y] = grid[y * w + x];
        }
        edt_1d(&f[..h], &mut d[..h], &mut v, &mut z);
        for y in 0..h {
            grid[y * w + x] = d[y];
        }
    }
    for y in 0..h {
        f[..w].copy_from_slice(&grid[y * w..(y + 1) * w]);
        edt_1d(&f[..w], &mut d[..w], &mut v, &mut z);
        grid[y * w..(y + 1) * w].copy_from_slice(&d[..w]);
    }
    grid.iter().map(|&sq| sq.min(FAR).sqrt()).collect()
}

/// Labels connected `true` regions 1..=count (0 = background), in scan order.
pub fn label_components(on: &[bool], w: usize, h: usize, eight: bool) -> (Vec<u32>, usize) {
    let mut labels = vec![0u32; on.len()];
    let mut count = 0usize;
    let mut stack = Vec::new();
    for start in 0..on.len().min(w * h) {
        if !on[start] || labels[start] != 0 {
            continue;
        }
        count += 1;
        labels[start] = count as u32;
        stack.push(start);
        while let Some(i) = stack.pop() {
            let (x, y) = ((i % w) as i32, (i / w) as i32);
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    if (dx == 0 && dy == 0) || (!eight && dx != 0 && dy != 0) {
                        continue;
                    }
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || nx as usize >= w || ny as usize >= h {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if on[j] && labels[j] == 0 {
                        labels[j] = count as u32;
                        stack.push(j);
                    }
                }
            }
        }
    }
    (labels, count)
}

/// Fills enclosed background regions. With `max_area`, only holes of at most
/// that many pixels are filled, so a large subject-shaped hole survives.
pub fn fill_holes(on: &[bool], w: usize, h: usize, max_area: Option<usize>) -> Vec<bool> {
    let background: Vec<bool> = on.iter().map(|&b| !b).collect();
    let (labels, count) = label_components(&background, w, h, false);
    let mut open = vec![false; count + 1];
    let mut area = vec![0usize; count + 1];
    for (i, &l) in labels.iter().enumerate() {
        let (x, y) = (i % w, i / w);
        area[l as usize] += 1;
        if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
            open[l as usize] = true;
        }
    }
    labels
        .iter()
        .zip(on)
        .map(|(&l, &b)| {
            let l = l as usize;
            b || (l != 0 && !open[l] && max_area.is_none_or(|m| area[l] <= m))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pyr_up_matches_the_reference() {
        // Reference pyramid step on these 8-bit pictures.
        let grey = |w: usize, h: usize, levels: &[u8]| {
            let bytes: Vec<u8> = levels.iter().flat_map(|&v| [v, v, v]).collect();
            Image::from_rgb8(w, h, &bytes).unwrap()
        };
        let red =
            |image: &Image| -> Vec<u8> { image.to_rgb8().iter().step_by(3).copied().collect() };
        let out = pyr_up(&grey(3, 2, &[10, 50, 200, 0, 100, 255])).unwrap();
        assert_eq!(out.size(), (6, 4));
        let expected = [
            [21, 35, 75, 138, 195, 214],
            [23, 40, 85, 151, 208, 228],
            [24, 48, 101, 171, 229, 248],
            [25, 50, 107, 178, 236, 255],
        ];
        assert_eq!(red(&out), expected.concat());
        let source = [10, 50, 200, 30, 0, 100, 255, 90, 7, 9, 11, 250];
        let expected = [
            [21, 35, 75, 138, 174, 129, 66, 45],
            [23, 40, 85, 151, 188, 144, 81, 60],
            [22, 42, 89, 150, 186, 160, 117, 103],
            [16, 29, 58, 94, 128, 152, 165, 170],
            [10, 13, 21, 31, 62, 136, 206, 230],
            [8, 8, 9, 10, 41, 131, 220, 250],
        ];
        assert_eq!(
            red(&pyr_up(&grey(4, 3, &source)).unwrap()),
            expected.concat()
        );
        // A single pixel doubles to four copies of itself.
        assert_eq!(red(&pyr_up(&grey(1, 1, &[77])).unwrap()), [77; 4]);
    }

    #[test]
    fn gaussian_keeps_constant_and_spreads_impulse() {
        let flat = vec![0.4f32; 9 * 7];
        let out = gaussian_plane(&flat, 9, 7, 1, 2.0);
        assert!(out.iter().all(|v| (v - 0.4).abs() < 1e-5));
        let mut imp = vec![0.0f32; 21 * 21];
        imp[10 * 21 + 10] = 1.0;
        let out = gaussian_plane(&imp, 21, 21, 1, 1.5);
        let sum: f32 = out.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);
        // Peak of a 2D Gaussian with sigma 1.5 is about 1 / (2 pi sigma^2).
        assert!((out[10 * 21 + 10] - 0.0707).abs() < 0.003);
        assert!((out[10 * 21 + 11] - out[11 * 21 + 10]).abs() < 1e-6);
    }

    #[test]
    fn box_blur_shrinks_window_at_edges() {
        let data = [0.0, 1.0, 2.0, 3.0, 4.0];
        let out = box_plane(&data, 5, 1, 1, 1);
        assert_eq!(out, vec![0.5, 1.0, 2.0, 3.0, 3.5]);
    }

    // Reference Euclidean distance transform on a 5x5 array with a zero at (0,0) and (4,2).
    #[test]
    fn distance_transform_matches_the_reference() {
        let mut on = vec![true; 25];
        on[0] = false;
        on[4 * 5 + 2] = false;
        let d = distance_transform(&on, 5, 5);
        const S2: f32 = std::f32::consts::SQRT_2;
        let expect = [
            0.0, 1.0, 2.0, 3.0, 4.0, 1.0, S2, 2.236068, 3.162278, 3.605551, 2.0, 2.236068, 2.0,
            2.236068, 2.828427, 2.236068, S2, 1.0, S2, 2.236068, 2.0, 1.0, 0.0, 1.0, 2.0,
        ];
        for (a, b) in d.iter().zip(expect) {
            assert!((a - b).abs() < 1e-4, "{d:?}");
        }
        assert!(distance_transform(&[true; 4], 2, 2)[0] > 1e5);
    }

    #[test]
    fn components_and_holes() {
        // Two blobs touching only diagonally, plus a ring with a one-pixel hole.
        let rows = [
            "11000000", "11000000", "00110000", "00110000", "00000111", "00000101", "00000111",
        ];
        let on: Vec<bool> = rows
            .iter()
            .flat_map(|r| r.bytes().map(|b| b == b'1'))
            .collect();
        assert_eq!(label_components(&on, 8, 7, false).1, 3);
        assert_eq!(label_components(&on, 8, 7, true).1, 2);
        let filled = fill_holes(&on, 8, 7, None);
        assert!(filled[5 * 8 + 6]);
        assert_eq!(filled.iter().filter(|&&b| b).count(), 17);
        assert!(!fill_holes(&on, 8, 7, Some(0))[5 * 8 + 6]);
    }

    #[test]
    fn square_and_cross_morphology() {
        let mut data = vec![0.0f32; 49];
        data[3 * 7 + 3] = 1.0;
        let sq = square_extreme(&data, 7, 7, 2, true);
        assert_eq!(sq.iter().filter(|&&v| v > 0.5).count(), 25);
        let cross = morph_step(&data, 7, 7, true, true);
        assert_eq!(cross.iter().filter(|&&v| v > 0.5).count(), 5);
        let full = morph_step(&data, 7, 7, false, true);
        assert_eq!(full.iter().filter(|&&v| v > 0.5).count(), 9);
        assert!(square_extreme(&sq, 7, 7, 2, false)[3 * 7 + 3] > 0.5);
    }
}
