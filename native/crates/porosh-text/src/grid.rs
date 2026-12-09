//! A contact sheet with a label for every picture and an optional title.
//!
//! The pictures are laid out by `porosh_image::layout::grid`; this module adds the room
//! for the text and draws it.

use porosh_image::layout::{grid, grid_layout, GridLayout, GridParams};
use porosh_image::{Color, Image};

use crate::draw::{draw_text, Position, TextStyle};
use crate::error::{invalid, Result};
use crate::font::Font;
use crate::layout::{fit_ellipsis, line_width, Spacing};

/// Where a picture's label goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LabelPlacement {
    /// No labels and no room for them.
    Hidden,
    #[default]
    Below,
    Above,
}

/// Text sizes of a labelled grid, all derived from the long side of a cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GridTextSizes {
    pub label_font: usize,
    pub label_height: usize,
    pub title_font: usize,
    pub title_height: usize,
}

/// Label font `max(11, cell / 16)`; label row 1.7 and title row 2.6 times that; the title
/// font is 1.5 times the label font.
pub fn grid_text_sizes(cell_long_side: usize) -> GridTextSizes {
    let font = (cell_long_side / 16).max(11);
    GridTextSizes {
        label_font: font,
        label_height: font * 17 / 10,
        title_font: font * 3 / 2,
        title_height: font * 26 / 10,
    }
}

/// Background and text colour of a named sheet theme: `dark`, `white`, `black` or `grey`.
pub fn grid_theme(name: &str) -> Option<(Color, Color)> {
    let grey = |level: u8| {
        let v = f32::from(level) / 255.0;
        [v, v, v, 1.0]
    };
    match name {
        "dark" => Some((grey(30), grey(225))),
        "white" => Some((grey(255), grey(35))),
        "black" => Some((grey(0), grey(230))),
        "grey" => Some((grey(72), grey(240))),
        _ => None,
    }
}

/// The label of one picture: its name, or its number (from 1) when it has none. A picture
/// that is frame `frame` (from 0) of a batch of several gets ` (frame + 1)` appended.
pub fn grid_label(name: Option<&str>, item: usize, frame: usize, frames_in_item: usize) -> String {
    let name = match name {
        Some(name) if !name.is_empty() => name.to_string(),
        _ => (item + 1).to_string(),
    };
    if frames_in_item > 1 {
        format!("{name} ({})", frame + 1)
    } else {
        name
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LabelledGridParams {
    /// Columns, cell size, gap, background and size cap of the sheet.
    pub grid: GridParams,
    pub labels: LabelPlacement,
    /// A title across the top; empty for none.
    pub title: String,
    pub text_color: Color,
}

impl Default for LabelledGridParams {
    fn default() -> Self {
        Self {
            grid: GridParams::default(),
            labels: LabelPlacement::Below,
            title: String::new(),
            text_color: [0.88, 0.88, 0.88, 1.0],
        }
    }
}

/// Geometry of a labelled sheet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LabelledLayout {
    /// The picture grid alone, before the text rows were added.
    pub pictures: GridLayout,
    pub sizes: GridTextSizes,
    /// Height of the label row of each cell; 0 when labels are hidden.
    pub label_height: usize,
    /// Height of the title band; 0 without a title.
    pub title_height: usize,
    pub width: usize,
    pub height: usize,
}

impl LabelledLayout {
    /// Top-left corner of picture cell `index` (row-major).
    pub fn picture_origin(&self, index: usize, labels: LabelPlacement) -> (usize, usize) {
        let (x, _) = self.pictures.cell_origin(index);
        let row = index / self.pictures.columns.max(1);
        let above = if labels == LabelPlacement::Above {
            self.label_height
        } else {
            0
        };
        (x, self.row_top(row) + above)
    }

    fn row_height(&self) -> usize {
        self.pictures.cell_height + self.label_height
    }

    fn row_top(&self, row: usize) -> usize {
        self.title_height + self.pictures.gap + row * (self.row_height() + self.pictures.gap)
    }
}

#[cfg(test)]
/// Work out a labelled sheet without drawing it. The cells shrink until the whole sheet,
/// text rows included, fits `grid.max_side`.
pub fn labelled_layout(
    sizes: &[(usize, usize)],
    params: &LabelledGridParams,
) -> Result<LabelledLayout> {
    Ok(plan(sizes, params)?.0)
}

/// The layout, and the picture-grid settings that produce it.
fn plan(
    sizes: &[(usize, usize)],
    params: &LabelledGridParams,
) -> Result<(LabelledLayout, GridParams)> {
    let mut grid_params = params.grid;
    for _ in 0..16 {
        let pictures = grid_layout(sizes, &grid_params)?;
        let text = grid_text_sizes(pictures.cell_width.max(pictures.cell_height));
        let label_height = match params.labels {
            LabelPlacement::Hidden => 0,
            _ => text.label_height,
        };
        let title_height = if params.title.is_empty() {
            0
        } else {
            text.title_height
        };
        let (width, picture_height) = pictures.sheet_size();
        let height = picture_height + title_height + pictures.rows * label_height;
        if width.max(height) <= params.grid.max_side {
            let layout = LabelledLayout {
                pictures,
                sizes: text,
                label_height,
                title_height,
                width,
                height,
            };
            return Ok((layout, grid_params));
        }
        let over = width.max(height) as f64;
        let smaller = (grid_params.max_side as f64 * params.grid.max_side as f64 / over) as usize;
        grid_params.max_side = smaller.min(grid_params.max_side.saturating_sub(1));
        if grid_params.max_side == 0 {
            break;
        }
    }
    invalid("the labelled grid does not fit in the maximum side")
}

/// Build a contact sheet with labels. `labels[i]` belongs to `images[i]`; a missing or
/// empty label draws nothing. Labels that are too wide for their cell end in `...`.
pub fn labelled_grid(
    images: &[Image],
    labels: &[String],
    font: &Font,
    params: &LabelledGridParams,
) -> Result<(Image, LabelledLayout)> {
    let sizes: Vec<(usize, usize)> = images.iter().map(Image::size).collect();
    let (layout, grid_params) = plan(&sizes, params)?;
    let pictures = layout.pictures;
    // The picture grid alone first; then one row band at a time is moved down to make
    // room for the text.
    let (plain, drawn) = grid(images, &grid_params)?;
    if drawn != pictures {
        return invalid("the picture grid changed size between planning and drawing");
    }
    let mut sheet = Image::filled(
        layout.width,
        layout.height,
        plain.channels(),
        params.grid.background,
    )?;
    let above = match params.labels {
        LabelPlacement::Above => layout.label_height,
        _ => 0,
    };
    let row_values = layout.width * sheet.channel_count();
    for row in 0..pictures.rows {
        let from = pictures.gap + row * (pictures.cell_height + pictures.gap);
        let to = layout.row_top(row) + above;
        for line in 0..pictures.cell_height {
            let source = (from + line) * row_values;
            let target = (to + line) * row_values;
            sheet.data_mut()[target..target + row_values]
                .copy_from_slice(&plain.data()[source..source + row_values]);
        }
    }
    let style = |size: usize| TextStyle {
        size: size as f32,
        color: params.text_color,
        ..TextStyle::default()
    };
    if layout.title_height > 0 {
        let size = layout.sizes.title_font;
        let room = layout.width.saturating_sub(2 * pictures.gap) as f32;
        let title = fit_ellipsis(font, &params.title, &Spacing::new(size as f32), room);
        let at = Position::At {
            x: pictures.gap as i64,
            y: pictures.gap as i64 + (layout.title_height as i64 - size as i64) / 2,
        };
        sheet = draw_text(&sheet, font, &title, at, &style(size))?.0;
    }
    if layout.label_height > 0 {
        let size = layout.sizes.label_font;
        let spacing = Spacing::new(size as f32);
        for (index, label) in labels.iter().enumerate().take(images.len()) {
            let text = fit_ellipsis(font, label, &spacing, pictures.cell_width as f32);
            if text.is_empty() {
                continue;
            }
            let (x, _) = pictures.cell_origin(index);
            let row_top = layout.row_top(index / pictures.columns.max(1));
            let band_top = match params.labels {
                LabelPlacement::Above => row_top,
                _ => row_top + pictures.cell_height,
            };
            let slack = pictures.cell_width as f32 - line_width(font, &text, &spacing);
            let at = Position::At {
                x: x as i64 + (slack / 2.0).round() as i64,
                y: band_top as i64 + (layout.label_height as i64 - size as i64) / 2 - 1,
            };
            sheet = draw_text(&sheet, font, &text, at, &style(size))?.0;
        }
    }
    Ok((sheet, layout))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_sizes_follow_the_cell() {
        let sizes = grid_text_sizes(384);
        assert_eq!(sizes.label_font, 24);
        assert_eq!(sizes.label_height, 40);
        assert_eq!(sizes.title_font, 36);
        assert_eq!(sizes.title_height, 62);
        assert_eq!(grid_text_sizes(64).label_font, 11);
    }

    #[test]
    fn labels_are_names_or_numbers() {
        assert_eq!(grid_label(Some("kitchen"), 0, 0, 1), "kitchen");
        assert_eq!(grid_label(None, 2, 0, 1), "3");
        assert_eq!(grid_label(Some(""), 2, 1, 4), "3 (2)");
    }

    #[test]
    fn layout_adds_rows_for_text() {
        let sizes = [(64, 64); 4];
        let mut params = LabelledGridParams {
            grid: GridParams {
                columns: 2,
                gap: 4,
                ..GridParams::default()
            },
            title: "Sheet".into(),
            ..LabelledGridParams::default()
        };
        let layout = labelled_layout(&sizes, &params).unwrap();
        // Font 11: label row 18, title band 28. Two rows of 64 + 18, three gaps of 4.
        assert_eq!((layout.label_height, layout.title_height), (18, 28));
        assert_eq!((layout.width, layout.height), (140, 28 + 2 * 82 + 12));
        assert_eq!(layout.picture_origin(3, params.labels), (72, 28 + 4 + 86));
        params.labels = LabelPlacement::Above;
        assert_eq!(layout.picture_origin(0, params.labels), (4, 28 + 4 + 18));
        params.labels = LabelPlacement::Hidden;
        params.title.clear();
        let plain = labelled_layout(&sizes, &params).unwrap();
        assert_eq!((plain.width, plain.height), (140, 140));
    }

    #[test]
    fn a_sheet_over_the_cap_shrinks_its_cells() {
        let sizes = [(100, 100); 4];
        let params = LabelledGridParams {
            grid: GridParams {
                columns: 2,
                gap: 0,
                max_side: 200,
                ..GridParams::default()
            },
            ..LabelledGridParams::default()
        };
        let layout = labelled_layout(&sizes, &params).unwrap();
        assert!(layout.height <= 200 && layout.width <= 200);
        assert!(layout.pictures.cell_height < 100);
        assert!(grid_theme("dark").is_some() && grid_theme("none").is_none());
    }
}
