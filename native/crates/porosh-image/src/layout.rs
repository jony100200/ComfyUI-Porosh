//! Side-by-side joins, contact-sheet grids, and splitting a grid back into images.
//! Text labels are out of scope here (no font dependency).

use serde::{Deserialize, Serialize};

use crate::error::{invalid, Error, Result};
use crate::image::{Channels, Color, Image};
use crate::resample::{resize_image, Filter};

/// Where the second image goes relative to the first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Direction {
    Right,
    Down,
    Left,
    Up,
}

/// Common channel layout: RGBA if any input has alpha (missing alpha becomes 1).
fn common_channels(images: &[&Image]) -> Channels {
    if images.iter().any(|i| i.channels() == Channels::Rgba) {
        Channels::Rgba
    } else {
        Channels::Rgb
    }
}

/// Copies `src` into `dst` at (`x`, `y`); both must share a channel layout and `src` must fit.
fn blit(dst: &mut Image, src: &Image, x: usize, y: usize) {
    let c = dst.channel_count();
    let (dw, sw) = (dst.width(), src.width());
    for row in 0..src.height() {
        let d = ((y + row) * dw + x) * c;
        let s = row * sw * c;
        dst.data_mut()[d..d + sw * c].copy_from_slice(&src.data()[s..s + sw * c]);
    }
}

/// Joins two images. With `match_size` the second is resized (bicubic, aspect kept)
/// so the touching sides are equal; otherwise the smaller one is centred on `background`.
pub fn concat(
    first: &Image,
    second: &Image,
    direction: Direction,
    match_size: bool,
    background: Color,
) -> Result<Image> {
    let channels = common_channels(&[first, second]);
    let a = first.with_channels(channels);
    let mut b = second.with_channels(channels);
    let horizontal = matches!(direction, Direction::Left | Direction::Right);
    if match_size {
        let (bw, bh) = b.size();
        let (w, h) = if horizontal {
            (
                ((bw as f64 * a.height() as f64 / bh as f64) as usize).max(1),
                a.height(),
            )
        } else {
            (
                a.width(),
                ((bh as f64 * a.width() as f64 / bw as f64) as usize).max(1),
            )
        };
        b = resize_image(&b, w, h, Filter::Bicubic)?;
    }
    let (w, h) = if horizontal {
        (a.width() + b.width(), a.height().max(b.height()))
    } else {
        (a.width().max(b.width()), a.height() + b.height())
    };
    let mut out = Image::filled(w, h, channels, background)?;
    let (first_img, second_img) = match direction {
        Direction::Right | Direction::Down => (&a, &b),
        Direction::Left | Direction::Up => (&b, &a),
    };
    if horizontal {
        blit(&mut out, first_img, 0, (h - first_img.height()) / 2);
        blit(
            &mut out,
            second_img,
            first_img.width(),
            (h - second_img.height()) / 2,
        );
    } else {
        blit(&mut out, first_img, (w - first_img.width()) / 2, 0);
        blit(
            &mut out,
            second_img,
            (w - second_img.width()) / 2,
            first_img.height(),
        );
    }
    Ok(out)
}

/// Joins a list in order, each image placed in `direction` from the ones before it.
pub fn concat_many(
    images: &[Image],
    direction: Direction,
    match_size: bool,
    background: Color,
) -> Result<Image> {
    let (first, rest) = images.split_first().ok_or(Error::ZeroSize("image list"))?;
    rest.iter().try_fold(first.clone(), |acc, img| {
        concat(&acc, img, direction, match_size, background)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GridParams {
    /// Columns; 0 picks a count that keeps the sheet near a 1.2 aspect with few empty cells.
    pub columns: usize,
    /// Long side of a cell; 0 keeps the largest picture's size.
    pub cell: usize,
    /// Space between cells and around the sheet.
    pub gap: usize,
    pub background: Color,
    /// The sheet's sides never exceed this; cells shrink to fit.
    pub max_side: usize,
}

impl Default for GridParams {
    fn default() -> Self {
        Self {
            columns: 0,
            cell: 0,
            gap: 8,
            background: [0.0, 0.0, 0.0, 1.0],
            max_side: 8192,
        }
    }
}

/// Geometry of a grid, enough to cut it apart again with [`grid_cell`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GridLayout {
    pub columns: usize,
    pub rows: usize,
    pub cell_width: usize,
    pub cell_height: usize,
    pub gap: usize,
}

impl GridLayout {
    fn span(count: usize, cell: usize, gap: usize) -> usize {
        count
            .saturating_mul(cell)
            .saturating_add(count.saturating_add(1).saturating_mul(gap))
    }

    pub fn sheet_size(&self) -> (usize, usize) {
        (
            Self::span(self.columns, self.cell_width, self.gap),
            Self::span(self.rows, self.cell_height, self.gap),
        )
    }

    /// Top-left corner of cell `index` (row-major).
    pub fn cell_origin(&self, index: usize) -> (usize, usize) {
        let columns = self.columns.max(1);
        let (col, row) = (index % columns, index / columns);
        let at = |n: usize, cell: usize| {
            self.gap
                .saturating_add(n.saturating_mul(cell.saturating_add(self.gap)))
        };
        (at(col, self.cell_width), at(row, self.cell_height))
    }
}

/// Column count that minimises `|ln(aspect / 1.2)| + empty / n`.
pub fn auto_columns(count: usize, cell_width: usize, cell_height: usize) -> usize {
    let mut best = (f64::INFINITY, 1usize);
    for cols in 1..=count.max(1) {
        let rows = count.div_ceil(cols).max(1);
        let aspect = (cols * cell_width) as f64 / (rows * cell_height).max(1) as f64;
        let empty = (cols * rows).saturating_sub(count) as f64;
        let score = (aspect / 1.2).ln().abs() + empty / count.max(1) as f64;
        if score < best.0 {
            best = (score, cols);
        }
    }
    best.1
}

/// Works out rows, columns and cell size for a contact sheet.
pub fn grid_layout(sizes: &[(usize, usize)], p: &GridParams) -> Result<GridLayout> {
    if sizes.is_empty() {
        return Err(Error::ZeroSize("image list"));
    }
    if p.max_side == 0 {
        return Err(Error::ZeroSize("grid maximum side"));
    }
    let max_w = sizes.iter().map(|s| s.0).max().unwrap_or(1).max(1);
    let max_h = sizes.iter().map(|s| s.1).max().unwrap_or(1).max(1);
    let (mut cw, mut ch) = (max_w as f64, max_h as f64);
    if p.cell > 0 {
        let k = p.cell as f64 / cw.max(ch);
        cw *= k;
        ch *= k;
    }
    let round = |v: f64| (v.round() as usize).max(1);
    let columns = match p.columns {
        0 => auto_columns(sizes.len(), round(cw), round(ch)),
        n => n.min(sizes.len()),
    };
    let rows = sizes.len().div_ceil(columns);
    // Shrink the cells if the sheet would exceed the cap.
    let room =
        |n: usize| p.max_side.saturating_sub((n + 1).saturating_mul(p.gap)) as f64 / n as f64;
    let k = (room(columns) / cw).min(room(rows) / ch).min(1.0);
    if k <= 0.0 {
        return invalid("grid does not fit in the maximum side");
    }
    Ok(GridLayout {
        columns,
        rows,
        cell_width: round(cw * k),
        cell_height: round(ch * k),
        gap: p.gap,
    })
}

/// Builds a contact sheet. Pictures are scaled down to fit their cell (never
/// enlarged), centred, in row-major order.
pub fn grid(images: &[Image], p: &GridParams) -> Result<(Image, GridLayout)> {
    let sizes: Vec<(usize, usize)> = images.iter().map(Image::size).collect();
    let layout = grid_layout(&sizes, p)?;
    let refs: Vec<&Image> = images.iter().collect();
    let channels = common_channels(&refs);
    let (w, h) = layout.sheet_size();
    let mut sheet = Image::filled(w, h, channels, p.background)?;
    for (i, img) in images.iter().enumerate() {
        let (iw, ih) = img.size();
        let k = (layout.cell_width as f64 / iw as f64)
            .min(layout.cell_height as f64 / ih as f64)
            .min(1.0);
        let tw = ((iw as f64 * k).round() as usize).clamp(1, layout.cell_width);
        let th = ((ih as f64 * k).round() as usize).clamp(1, layout.cell_height);
        let thumb = resize_image(&img.with_channels(channels), tw, th, Filter::Lanczos)?;
        let (x, y) = layout.cell_origin(i);
        blit(
            &mut sheet,
            &thumb,
            x + (layout.cell_width - tw) / 2,
            y + (layout.cell_height - th) / 2,
        );
    }
    Ok((sheet, layout))
}

/// Cuts a grid image into `columns` x `rows` equal tiles, row-major. Pixels left
/// over when the size does not divide evenly are dropped from the right and bottom.
pub fn grid_to_batch(image: &Image, columns: usize, rows: usize) -> Result<Vec<Image>> {
    if columns == 0 || rows == 0 {
        return Err(Error::ZeroSize("grid columns and rows"));
    }
    let (tw, th) = (image.width() / columns, image.height() / rows);
    if tw == 0 || th == 0 {
        return invalid("grid has more cells than pixels");
    }
    let mut out = Vec::with_capacity(columns * rows);
    for row in 0..rows {
        for col in 0..columns {
            out.push(crate::crop::crop_image(image, col * tw, row * th, tw, th)?);
        }
    }
    Ok(out)
}

/// Cuts cell `index` out of a sheet built by [`grid`].
pub fn grid_cell(sheet: &Image, layout: &GridLayout, index: usize) -> Result<Image> {
    if layout.columns == 0 || index >= layout.columns * layout.rows {
        return Err(Error::OutOfRange(format!("grid cell {index}")));
    }
    let (x, y) = layout.cell_origin(index);
    crate::crop::crop_image(sheet, x, y, layout.cell_width, layout.cell_height)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: usize, h: usize, v: f32) -> Image {
        Image::filled(w, h, Channels::Rgb, [v, v, v, 1.0]).unwrap()
    }

    const BG: Color = [0.0, 0.0, 0.0, 1.0];

    #[test]
    fn concat_directions() {
        let (a, b) = (solid(4, 2, 0.25), solid(4, 2, 0.75));
        let right = concat(&a, &b, Direction::Right, false, BG).unwrap();
        assert_eq!(right.size(), (8, 2));
        assert_eq!(right.pixel(0, 0).unwrap()[0], 0.25);
        assert_eq!(right.pixel(4, 0).unwrap()[0], 0.75);
        let left = concat(&a, &b, Direction::Left, false, BG).unwrap();
        assert_eq!(left.pixel(0, 0).unwrap()[0], 0.75);
        let down = concat(&a, &b, Direction::Down, false, BG).unwrap();
        assert_eq!(down.size(), (4, 4));
        assert_eq!(down.pixel(0, 3).unwrap()[0], 0.75);
        let up = concat(&a, &b, Direction::Up, false, BG).unwrap();
        assert_eq!(up.pixel(0, 0).unwrap()[0], 0.75);
    }

    #[test]
    fn concat_size_handling() {
        let (a, b) = (solid(8, 8, 0.25), solid(4, 2, 0.75));
        // Aspect matching: 4x2 scaled to height 8 is 16 wide.
        let matched = concat(&a, &b, Direction::Right, true, BG).unwrap();
        assert_eq!(matched.size(), (24, 8));
        assert_eq!(
            concat(&a, &b, Direction::Down, true, BG).unwrap().size(),
            (8, 12)
        );
        // Without matching the smaller image is centred on the background.
        let centred = concat(&a, &b, Direction::Right, false, BG).unwrap();
        assert_eq!(centred.size(), (12, 8));
        assert_eq!(centred.pixel(9, 0).unwrap()[0], 0.0);
        assert_eq!(centred.pixel(9, 3).unwrap()[0], 0.75);
        assert_eq!(centred.pixel(9, 5).unwrap()[0], 0.0);
        // Mixed channel layouts become RGBA with opaque alpha.
        let rgba = concat(&a.to_rgba(), &b, Direction::Right, false, BG).unwrap();
        assert_eq!(rgba.pixel(9, 3).unwrap(), &[0.75, 0.75, 0.75, 1.0]);
        let many = concat_many(&[a.clone(), a.clone(), a], Direction::Right, false, BG).unwrap();
        assert_eq!(many.size(), (24, 8));
        assert!(concat_many(&[], Direction::Right, false, BG).is_err());
    }

    #[test]
    fn grid_geometry() {
        let p = GridParams {
            columns: 3,
            cell: 0,
            gap: 2,
            ..GridParams::default()
        };
        let l = grid_layout(&[(10, 6); 7], &p).unwrap();
        assert_eq!(
            (l.columns, l.rows, l.cell_width, l.cell_height),
            (3, 3, 10, 6)
        );
        assert_eq!(l.sheet_size(), (3 * 10 + 4 * 2, 3 * 6 + 4 * 2));
        assert_eq!(l.cell_origin(4), (14, 10));
        // Mixed orientations give a square cell; `cell` sets its long side.
        let p = GridParams { cell: 32, ..p };
        let l = grid_layout(&[(64, 32), (32, 64)], &p).unwrap();
        assert_eq!((l.cell_width, l.cell_height), (32, 32));
        // The cap shrinks cells.
        let p = GridParams {
            columns: 4,
            gap: 0,
            max_side: 100,
            cell: 0,
            ..GridParams::default()
        };
        let l = grid_layout(&[(50, 50); 4], &p).unwrap();
        assert_eq!((l.cell_width, l.cell_height), (25, 25));
        assert!(grid_layout(&[], &p).is_err());
    }

    #[test]
    fn auto_columns_prefers_a_wide_full_sheet() {
        assert_eq!(auto_columns(1, 10, 10), 1);
        assert_eq!(auto_columns(4, 10, 10), 2);
        assert_eq!(auto_columns(6, 10, 10), 3);
        assert_eq!(auto_columns(9, 10, 10), 3);
        // Wide cells stack; tall cells go side by side.
        assert_eq!(auto_columns(4, 40, 10), 1);
        assert_eq!(auto_columns(4, 10, 40), 4);
    }

    #[test]
    fn grid_round_trips_through_cells() {
        let images: Vec<Image> = (0..5).map(|i| solid(8, 6, i as f32 / 8.0)).collect();
        let p = GridParams {
            columns: 3,
            gap: 3,
            background: [1.0, 0.0, 1.0, 1.0],
            ..GridParams::default()
        };
        let (sheet, layout) = grid(&images, &p).unwrap();
        assert_eq!(sheet.size(), (3 * 8 + 4 * 3, 2 * 6 + 3 * 3));
        for (i, img) in images.iter().enumerate() {
            assert_eq!(&grid_cell(&sheet, &layout, i).unwrap(), img);
        }
        assert_eq!(sheet.pixel(0, 0).unwrap(), &[1.0, 0.0, 1.0]);
        // The unused sixth cell is background.
        assert_eq!(
            grid_cell(&sheet, &layout, 5).unwrap().pixel(4, 3).unwrap()[1],
            0.0
        );
        assert!(grid_cell(&sheet, &layout, 6).is_err());

        // A grid without gaps splits back with grid_to_batch.
        let p = GridParams {
            columns: 2,
            gap: 0,
            ..GridParams::default()
        };
        let (sheet, _) = grid(&images[..4], &p).unwrap();
        assert_eq!(grid_to_batch(&sheet, 2, 2).unwrap(), images[..4].to_vec());
        assert!(grid_to_batch(&sheet, 0, 2).is_err());
        assert!(grid_to_batch(&sheet, 100, 2).is_err());
    }

    #[test]
    fn grid_thumbnails_are_centred_and_never_enlarged() {
        let p = GridParams {
            columns: 2,
            gap: 0,
            ..GridParams::default()
        };
        let (sheet, layout) = grid(&[solid(16, 16, 0.5), solid(4, 4, 1.0)], &p).unwrap();
        assert_eq!((layout.cell_width, layout.cell_height), (16, 16));
        assert_eq!(sheet.pixel(16, 0).unwrap()[0], 0.0);
        assert_eq!(sheet.pixel(16 + 6, 6).unwrap()[0], 1.0);
        assert_eq!(sheet.pixel(16 + 9, 9).unwrap()[0], 1.0);
        assert_eq!(sheet.pixel(16 + 10, 10).unwrap()[0], 0.0);
    }
}
