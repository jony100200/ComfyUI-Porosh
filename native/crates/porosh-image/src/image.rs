//! The crate's two pixel types: `Image` (RGB or RGBA, f32 0..1) and `Mask` (one channel, 1 = selected).

use crate::error::{check_same, Error, Result};

/// An RGBA colour in 0..1. RGB images ignore the fourth value.
pub type Color = [f32; 4];

/// Channel layout of an [`Image`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channels {
    Rgb,
    Rgba,
}

impl Channels {
    pub fn count(self) -> usize {
        match self {
            Channels::Rgb => 3,
            Channels::Rgba => 4,
        }
    }
}

/// Owned image, row-major, interleaved f32 channels in 0..1.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    width: usize,
    height: usize,
    channels: Channels,
    data: Vec<f32>,
}

/// Owned single-channel mask, row-major, 0..1 where 1 means selected.
#[derive(Clone, Debug, PartialEq)]
pub struct Mask {
    width: usize,
    height: usize,
    data: Vec<f32>,
}

fn check_dims(width: usize, height: usize, per_pixel: usize, len: Option<usize>) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(Error::ZeroSize("image width and height"));
    }
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(per_pixel))
        .ok_or_else(|| Error::Invalid("image size overflows".into()))?;
    match len {
        Some(found) if found != expected => Err(Error::BufferLength { expected, found }),
        _ => Ok(()),
    }
}

pub(crate) fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

impl Image {
    pub fn new(width: usize, height: usize, channels: Channels, data: Vec<f32>) -> Result<Self> {
        check_dims(width, height, channels.count(), Some(data.len()))?;
        Ok(Self {
            width,
            height,
            channels,
            data,
        })
    }

    /// An image where every pixel is `color`.
    pub fn filled(width: usize, height: usize, channels: Channels, color: Color) -> Result<Self> {
        let c = channels.count();
        check_dims(width, height, c, None)?;
        let mut data = Vec::with_capacity(width * height * c);
        for _ in 0..width * height {
            data.extend_from_slice(&color[..c]);
        }
        Ok(Self {
            width,
            height,
            channels,
            data,
        })
    }

    /// Builds an image by calling `f(x, y)` for every pixel.
    pub fn from_fn(
        width: usize,
        height: usize,
        channels: Channels,
        mut f: impl FnMut(usize, usize) -> Color,
    ) -> Result<Self> {
        let mut img = Self::filled(width, height, channels, [0.0; 4])?;
        let c = channels.count();
        for y in 0..height {
            for x in 0..width {
                let px = f(x, y);
                let i = (y * width + x) * c;
                img.data[i..i + c].copy_from_slice(&px[..c]);
            }
        }
        Ok(img)
    }

    pub fn from_rgba8(width: usize, height: usize, bytes: &[u8]) -> Result<Self> {
        let data = bytes.iter().map(|&b| f32::from(b) / 255.0).collect();
        Self::new(width, height, Channels::Rgba, data)
    }

    pub fn from_rgb8(width: usize, height: usize, bytes: &[u8]) -> Result<Self> {
        let data = bytes.iter().map(|&b| f32::from(b) / 255.0).collect();
        Self::new(width, height, Channels::Rgb, data)
    }

    /// 8-bit RGBA bytes; an RGB image gets alpha 255.
    pub fn to_rgba8(&self) -> Vec<u8> {
        let c = self.channels.count();
        let mut out = Vec::with_capacity(self.width * self.height * 4);
        for px in self.data.chunks_exact(c) {
            out.extend([to_u8(px[0]), to_u8(px[1]), to_u8(px[2])]);
            out.push(if c == 4 { to_u8(px[3]) } else { 255 });
        }
        out
    }

    /// 8-bit RGB bytes; alpha is dropped.
    pub fn to_rgb8(&self) -> Vec<u8> {
        let c = self.channels.count();
        let mut out = Vec::with_capacity(self.width * self.height * 3);
        for px in self.data.chunks_exact(c) {
            out.extend([to_u8(px[0]), to_u8(px[1]), to_u8(px[2])]);
        }
        out
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    pub fn channels(&self) -> Channels {
        self.channels
    }

    pub fn channel_count(&self) -> usize {
        self.channels.count()
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Mutable pixel values; the length cannot change, so the size stays valid.
    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn into_data(self) -> Vec<f32> {
        self.data
    }

    /// The channel values of one pixel, or `None` outside the image.
    pub fn pixel(&self, x: usize, y: usize) -> Option<&[f32]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let c = self.channels.count();
        let i = (y * self.width + x) * c;
        self.data.get(i..i + c)
    }

    /// Same pixels as RGB (alpha dropped, not premultiplied).
    pub fn to_rgb(&self) -> Image {
        self.with_channels(Channels::Rgb)
    }

    /// Same pixels as RGBA (a missing alpha becomes 1).
    pub fn to_rgba(&self) -> Image {
        self.with_channels(Channels::Rgba)
    }

    pub fn with_channels(&self, channels: Channels) -> Image {
        if channels == self.channels {
            return self.clone();
        }
        let c = self.channels.count();
        let mut data = Vec::with_capacity(self.width * self.height * channels.count());
        for px in self.data.chunks_exact(c) {
            data.extend_from_slice(&px[..3]);
            if channels == Channels::Rgba {
                data.push(1.0);
            }
        }
        Image::from_parts(self.width, self.height, channels, data)
    }

    /// RGB with colour multiplied by alpha, as inpaint pipelines treat RGBA input.
    pub fn premultiplied_rgb(&self) -> Image {
        if self.channels == Channels::Rgb {
            return self.clone();
        }
        let mut data = Vec::with_capacity(self.width * self.height * 3);
        for px in self.data.as_chunks::<4>().0 {
            data.extend([px[0] * px[3], px[1] * px[3], px[2] * px[3]]);
        }
        Image::from_parts(self.width, self.height, Channels::Rgb, data)
    }

    /// The alpha channel as a mask, or `None` for RGB.
    pub fn alpha(&self) -> Option<Mask> {
        if self.channels == Channels::Rgb {
            return None;
        }
        let data = self
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[3])
            .collect();
        Some(Mask::from_parts(self.width, self.height, data))
    }

    /// Replaces (or adds) the alpha channel.
    pub fn with_alpha(&self, alpha: &Mask) -> Result<Image> {
        check_same("alpha mask", self.size(), alpha.size())?;
        let mut out = self.to_rgba();
        for (px, &a) in out.data.as_chunks_mut::<4>().0.iter_mut().zip(&alpha.data) {
            px[3] = a;
        }
        Ok(out)
    }

    pub(crate) fn from_parts(
        width: usize,
        height: usize,
        channels: Channels,
        data: Vec<f32>,
    ) -> Self {
        debug_assert_eq!(data.len(), width * height * channels.count());
        Self {
            width,
            height,
            channels,
            data,
        }
    }
}

impl Mask {
    pub fn new(width: usize, height: usize, data: Vec<f32>) -> Result<Self> {
        check_dims(width, height, 1, Some(data.len()))?;
        Ok(Self {
            width,
            height,
            data,
        })
    }

    pub fn filled(width: usize, height: usize, value: f32) -> Result<Self> {
        check_dims(width, height, 1, None)?;
        Ok(Self {
            width,
            height,
            data: vec![value; width * height],
        })
    }

    pub fn from_fn(
        width: usize,
        height: usize,
        mut f: impl FnMut(usize, usize) -> f32,
    ) -> Result<Self> {
        let mut mask = Self::filled(width, height, 0.0)?;
        for y in 0..height {
            for x in 0..width {
                mask.data[y * width + x] = f(x, y);
            }
        }
        Ok(mask)
    }

    pub fn from_luma8(width: usize, height: usize, bytes: &[u8]) -> Result<Self> {
        let data = bytes.iter().map(|&b| f32::from(b) / 255.0).collect();
        Self::new(width, height, data)
    }

    pub fn to_luma8(&self) -> Vec<u8> {
        self.data.iter().map(|&v| to_u8(v)).collect()
    }

    /// Grey RGB image of the mask.
    pub fn to_image(&self) -> Image {
        let mut data = Vec::with_capacity(self.data.len() * 3);
        for &v in &self.data {
            data.extend([v, v, v]);
        }
        Image::from_parts(self.width, self.height, Channels::Rgb, data)
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn into_data(self) -> Vec<f32> {
        self.data
    }

    /// The value at a pixel, or `None` outside the mask.
    pub fn get(&self, x: usize, y: usize) -> Option<f32> {
        if x >= self.width || y >= self.height {
            return None;
        }
        self.data.get(y * self.width + x).copied()
    }

    /// Number of pixels above `threshold`.
    pub fn count_above(&self, threshold: f32) -> usize {
        self.data.iter().filter(|&&v| v > threshold).count()
    }

    pub(crate) fn from_parts(width: usize, height: usize, data: Vec<f32>) -> Self {
        debug_assert_eq!(data.len(), width * height);
        Self {
            width,
            height,
            data,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_zero_size_and_bad_length() {
        assert!(Image::new(0, 4, Channels::Rgb, vec![]).is_err());
        assert!(Image::new(2, 2, Channels::Rgb, vec![0.0; 11]).is_err());
        assert!(Mask::new(2, 2, vec![0.0; 5]).is_err());
        assert!(Mask::filled(0, 1, 0.0).is_err());
        assert!(Image::from_rgba8(2, 2, &[0u8; 15]).is_err());
    }

    #[test]
    fn rgba8_round_trip_is_exact() {
        let bytes: Vec<u8> = (0..4 * 3 * 2).map(|i| (i * 11 % 256) as u8).collect();
        let img = Image::from_rgba8(3, 2, &bytes).unwrap();
        assert_eq!(img.to_rgba8(), bytes);
        let rgb = img.to_rgb();
        assert_eq!(rgb.channel_count(), 3);
        assert_eq!(rgb.to_rgba8()[3], 255);
    }

    #[test]
    fn alpha_and_premultiply() {
        let img = Image::filled(2, 1, Channels::Rgba, [1.0, 0.5, 0.0, 0.5]).unwrap();
        assert_eq!(img.alpha().unwrap().data(), &[0.5, 0.5]);
        assert_eq!(img.premultiplied_rgb().data()[..3], [0.5, 0.25, 0.0]);
        let m = Mask::filled(2, 1, 0.25).unwrap();
        assert_eq!(img.with_alpha(&m).unwrap().pixel(1, 0).unwrap()[3], 0.25);
        assert!(img.pixel(2, 0).is_none());
    }
}
